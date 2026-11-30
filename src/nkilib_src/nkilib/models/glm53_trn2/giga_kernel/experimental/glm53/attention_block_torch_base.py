# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Torch reference for the LNC2 attention layer, ``glm53_dsa_attention_decode_layer_trn2_kernel``.

Same signature as the kernel. Mirrors its collective structure through ``torch.distributed`` (the test
framework's SimDistAdapter in simulation, a real backend on hardware) via ``get_pg``, and delegates
every piece of math to the validated GLM5.3 sub-kernel references -- so the golden checks the
*combined* collective + compute result rather than one rank's local arithmetic.

Two deliberate departures from the kernel's instruction stream, both exact:

* **The CP combine calls ``mla_cp_combine_torch_ref`` with this rank's TRUE index**, where the kernel
  inlines the same arithmetic with ``lse_local`` as the numerator. That makes the golden an INDEPENDENT
  check of the inlined combine rather than a restatement of it. The true index is recovered from
  ``cp_pos_offset``, which is ``(cp_degree - cp_rank) * block_size`` by construction.
* **The two latent gathers stay FUSED** exactly as they are in the kernel: the test framework's simulated
  collectives replay by a per-rank call counter, so the reference keeps the kernel's collective count.

Four of the gathers concatenate on a feature axis, which no HBM collective can do. Both sides express
them the same way -- gather the token axis, then transpose the leading two axes of the result -- so
:func:`_all_gather_columns` is the numpy image of the kernel's strided repack DMA, not an independent
derivation of the same answer.

The one place the reference cannot be exact is precision. Hardware carries bf16 between stages while
these references compute in fp32 and narrow once; every value is therefore narrowed to bf16 at each
collective boundary, so the collectives at least see the same precision the kernel's do, and the
whole-layer comparison runs at a tolerance rather than a tight bound.

**Not modeled: the CP4 pair (``head_shard == 2``).** At two nodes the CP4 variant splits each CP
group's query heads over the chip pair, and its block-sharded exit gathers the two head halves before
o_proj. The reference covers ``head_shard == 1`` only (CP8, and CP4 with one CP group per query
group, as the one-node layer test runs it) and raises otherwise. The head-split exit runs only at 128 ranks, which one node cannot
execute; the CP4 pair is verified instead on two nodes, by the teacher-forced 1- and 6-layer window
equivalence and greedy decode accuracy recorded in the model README.
"""

import neuron_dtypes as ndt
import nki.language as nl
import numpy as np
import torch
import torch.distributed as dist

from ...core.attention.indexer_tkg.indexer_constants import SNAKE_PARTITIONS
from ...core.attention.indexer_tkg.indexer_torch import (
    indexer_kv_score_reference,
    indexer_q_proj_torch_ref,
    indexer_residency_mask_np,
    indexer_topk_local_reference,
    indexer_topk_merge_torch_ref,
)
from ...core.attention.mla_tkg.mla_decode_attention_torch import mla_decode_attention_torch_ref
from ...core.attention.mla_tkg.mla_proj_torch import (
    _rmsnorm,
    mla_cp_combine_torch_ref,
    mla_decode_down_proj_torch_ref,
    mla_decode_out_proj_torch_ref,
    mla_decode_q_kv_up_torch_ref,
)
from ...core.utils.torch_ref_wrapper import torch_ref_wrapper
from ..collectives.distributed_adapter import get_pg
from .collectives_torch import all_gather_rows, reduce_scatter_rows

_P_MAX = 128


def _all_gather_columns(shard: np.ndarray, group_size: int, pg) -> np.ndarray:
    """AllGather a ``[T, W]`` COLUMN shard and concatenate on the FEATURE axis.

    The numpy image of the kernel's ``all_gather_columns``: gather the token axis, then swap the
    leading two axes of the result, because rank ``r``'s block arrives at rows ``[T*r, T*(r+1))`` while
    its columns belong at ``[W*r, W*(r+1))``.

    Args:
        shard (np.ndarray): [T, W] this rank's column slice.
        group_size (int): Ranks in the collective group, in column order.
        pg: The torch process group.

    Returns:
        np.ndarray: [T, group_size * W] complete.
    """
    tokens, width = shard.shape
    rows = all_gather_rows(shard, group_size, pg)
    return np.ascontiguousarray(rows.reshape(group_size, tokens, width).transpose(1, 0, 2)).reshape(
        tokens, group_size * width
    )


def _all_gather_absorbed_heads(
    q_absorbed_local: np.ndarray,
    q_pe_local: np.ndarray,
    num_heads: int,
    pg,
) -> tuple[np.ndarray, np.ndarray]:
    """Gather rank-local query heads exactly like the Trn2 kernel path."""
    heads_local = q_absorbed_local.shape[-1]
    degree = num_heads // heads_local
    if degree * heads_local != num_heads or q_pe_local.shape[-1] != heads_local:
        raise ValueError(
            "query-head shard mismatch: "
            f"q_absorbed={q_absorbed_local.shape}, q_pe={q_pe_local.shape}, "
            f"num_heads={num_heads}"
        )

    absorbed = torch.from_numpy(np.ascontiguousarray(q_absorbed_local).astype(np.float32))
    rope = torch.from_numpy(np.ascontiguousarray(q_pe_local).astype(np.float32))
    absorbed_gathered = [torch.zeros_like(absorbed) for _ in range(degree)]
    rope_gathered = [torch.zeros_like(rope) for _ in range(degree)]
    dist.all_gather(absorbed_gathered, absorbed, group=pg)
    dist.all_gather(rope_gathered, rope, group=pg)
    return (
        ndt.static_cast(torch.cat(absorbed_gathered, dim=-1).numpy(), q_absorbed_local.dtype),
        ndt.static_cast(torch.cat(rope_gathered, dim=-1).numpy(), q_pe_local.dtype),
    )


def _all_to_all_rows(blocks: np.ndarray, group_size: int, pg) -> np.ndarray:
    """Send block ``d`` of ``blocks`` to group position ``d`` and return the blocks received.

    The numpy image of ``ncc.all_to_all`` on ``collective_dim=0``: the row axis is split into
    ``group_size`` equal blocks by DESTINATION on the way out and concatenated by SOURCE on the way
    back, which transposes the (source, destination) pair and nothing else.

    Args:
        blocks (np.ndarray): [group_size * rows, W] this rank's blocks, in destination order.
        group_size (int): Ranks in the collective group.
        pg: The torch process group.

    Returns:
        np.ndarray: [group_size * rows, W] fp32, in SOURCE order.
    """
    local = torch.from_numpy(np.ascontiguousarray(blocks).astype(np.float32))
    try:
        backend = dist.get_backend(pg)
    except ValueError:
        # A group outside the default world map, such as the collective test harness's simulated one,
        # has no registered backend; it implements all_to_all itself.
        backend = None
    if backend == "gloo":
        # Gloo has no all_to_all implementation. Gathering every source's
        # complete send buffer and selecting this rank's destination block is
        # algebraically identical: output remains concatenated in source order.
        gathered = [torch.zeros_like(local) for _ in range(group_size)]
        dist.all_gather(gathered, local, group=pg)
        position = dist.get_rank(pg)
        return torch.cat(
            [source.chunk(group_size, dim=0)[position] for source in gathered],
            dim=0,
        ).numpy()

    src = list(local.chunk(group_size, dim=0))
    dst = [torch.zeros_like(src[0]) for _ in range(group_size)]
    dist.all_to_all(dst, src, group=pg)
    return torch.cat(dst, dim=0).numpy()


def _offset_live_positions(positions: np.ndarray, offset: int) -> np.ndarray:
    """Add ``offset`` to every non-negative entry, leaving -1 sentinels at -1.

    The numpy image of the kernel's ``offset_live_positions``. The conditional is what makes it
    correct: a dead slot carries -1 and every consumer tests ``< 0``, so offsetting it would turn "not
    selected" into a real key.

    Args:
        positions (np.ndarray): int32 positions, -1 where unselected.
        offset (int): The amount to add to live entries.

    Returns:
        np.ndarray: int32, same shape.
    """
    out = np.asarray(positions, dtype=np.int64) + offset
    return np.where(np.asarray(positions) >= 0, out, -1).astype(np.int32)


def glm53_dsa_attention_decode_layer_torch_ref(
    x_shard: np.ndarray,
    input_norm_w: np.ndarray,
    wq_a: np.ndarray,
    wkv_a: np.ndarray,
    q_norm_w: np.ndarray,
    kv_norm_w: np.ndarray,
    wq_b: np.ndarray,
    q_absorb_w: np.ndarray,
    out_absorb_w: np.ndarray,
    o_proj_w: np.ndarray,
    cos: np.ndarray,
    sin: np.ndarray,
    idx_wq_b: np.ndarray,
    idx_wk: np.ndarray,
    idx_k_norm_w: np.ndarray,
    idx_k_norm_b: np.ndarray,
    idx_weights_proj: np.ndarray,
    idx_cos: np.ndarray,
    idx_sin: np.ndarray,
    kv_cache: np.ndarray,
    kv_new_slot_mapping: np.ndarray,
    block_table: np.ndarray,
    positions: np.ndarray,
    idx_k_cache: np.ndarray,
    idx_new_slot_mapping: np.ndarray,
    idx_positions: np.ndarray,
    key_offset: np.ndarray,
    cp_pos_offset: np.ndarray,
    token_replica_group,
    cp_replica_group,
    key_replica_group,
    cp_degree: int,
    head_shard: int,
    token_shard: int,
    key_size: int,
    num_heads: int,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    kv_lora_rank: int,
    idx_n_heads: int,
    idx_rope_dim: int,
    index_topk: int,
    spec: int,
    softmax_scale: float,
    kv_scale: float,
    input_norm_eps: float,
    latent_norm_eps: float,
    idx_norm_eps: float,
    prev_gather_indices: np.ndarray = None,
    oproj_replica_group=None,
    full_precision: bool = False,
) -> dict:
    """Reference matching ``glm53_dsa_attention_decode_layer_trn2_kernel`` (see the module docstring).

    Returns:
        dict: ``{"attn_out": [T_shard, H], "gather_indices_out": [1, spec, index_topk],
        "kv_cache": [num_blocks, 1, block_size, 640], "idx_k_cache": [idx_keys, idx_head_dim]}``.
    """
    token_pg = get_pg(token_replica_group)
    cp_pg = get_pg(cp_replica_group)
    key_pg = get_pg(key_replica_group)

    io_dtype = x_shard.dtype
    T_shard = x_shard.shape[0]
    token_group = cp_degree * head_shard
    T_local = T_shard * token_group
    if T_local != spec:
        raise ValueError(f"the kernel holds one sequence of {spec} rows per CP group, got {T_local} rows")
    q_lora_shard, kv_row_shard = wq_a.shape[1], wkv_a.shape[1]
    block_size = kv_cache.shape[2]

    # This rank's CP position. A reference runs per rank in Python, so it may read it; the kernel
    # cannot, which is why the host passes the offset tensors.
    # cp_pos_offset == (cp_degree - cp_rank) * block_size by construction.
    cp_rank = cp_degree - int(np.asarray(cp_pos_offset).reshape(-1)[0]) // block_size
    # A shared layer runs no indexer and so is handed no key_offset.
    key_off = 0 if key_offset is None else int(np.asarray(key_offset).reshape(-1)[0])

    # ── input_layernorm on this rank's rows, then C1: rebuild this DP group's token block ──
    # Norming before the gather is exact (the norm reduces over the unsharded hidden width) and the
    # gathered result feeds BOTH the down-projections and the indexer, which is why it is not left
    # folded inside mla_decode_down_proj. Uses the shared _rmsnorm so the arithmetic is the same
    # function the projection references use, not a second implementation of it.
    x_normed = ndt.static_cast(
        _rmsnorm(
            torch.from_numpy(np.ascontiguousarray(x_shard).astype(np.float32)),
            torch.from_numpy(np.ascontiguousarray(input_norm_w).astype(np.float32)),
            input_norm_eps,
        ).numpy(),
        io_dtype,
    )
    hidden = all_gather_rows(x_normed, token_group, token_pg)  # [T_local, H]

    # ── Down-projections, then C2: one gather carries both latents ──
    down = torch_ref_wrapper(mla_decode_down_proj_torch_ref)(
        hidden_states=hidden, wq_a=wq_a, wkv_a=wkv_a, input_norm_w=None, norm_eps=input_norm_eps
    )
    pair = np.concatenate(
        [ndt.static_cast(down["q_latent_shard"], io_dtype), ndt.static_cast(down["kv_row_shard"], io_dtype)], axis=1
    )
    pair_all = _all_gather_columns(pair, token_group, token_pg)  # [T_local, token_group * (qw + kvw)]
    pair_3d = pair_all.reshape(T_local, token_group, q_lora_shard + kv_row_shard)
    q_latent = np.ascontiguousarray(pair_3d[:, :, :q_lora_shard]).reshape(T_local, token_group * q_lora_shard)
    kv_row = np.ascontiguousarray(pair_3d[:, :, q_lora_shard:]).reshape(T_local, token_group * kv_row_shard)

    # ── Up-projection, RoPE, W_UK absorb. Also the only producer of the NORMALIZED latent. ──
    up = torch_ref_wrapper(mla_decode_q_kv_up_torch_ref)(
        q_latent=q_latent,
        kv_row=kv_row,
        q_norm_w=q_norm_w,
        kv_norm_w=kv_norm_w,
        wq_b=wq_b,
        q_absorb_w=q_absorb_w,
        cos=cos,
        sin=sin,
        num_heads=num_heads,
        qk_nope_head_dim=qk_nope_head_dim,
        qk_rope_head_dim=qk_rope_head_dim,
        kv_lora_rank=kv_lora_rank,
        norm_eps=latent_norm_eps,
    )
    q_absorbed, q_pe = _all_gather_absorbed_heads(
        np.asarray(up["q_absorbed"]),
        np.asarray(up["q_pe"]),
        num_heads,
        token_pg,
    )

    # ── The indexer, over the key group (C3..C6) ──
    # An ``indexer_types == "shared"`` layer runs none of this: the reference has no indexer submodule
    # and reuses ``prev_topk_indices`` (modeling_glm_moe_dsa.py:443-446), which is what
    # ``prev_gather_indices`` carries. Its four collectives disappear with it.
    if prev_gather_indices is None:
        gather_indices_true, idx_cache_out = _indexer_ref(
            q_resid=np.ascontiguousarray(ndt.static_cast(up["q_latent_normed"], io_dtype)),
            hidden=np.ascontiguousarray(hidden),
            idx_wq_b=idx_wq_b,
            idx_wk=idx_wk,
            idx_k_norm_w=idx_k_norm_w,
            idx_k_norm_b=idx_k_norm_b,
            idx_weights_proj=idx_weights_proj,
            idx_cos=idx_cos,
            idx_sin=idx_sin,
            idx_k_cache=idx_k_cache,
            idx_new_slot_mapping=idx_new_slot_mapping,
            idx_positions=idx_positions,
            key_off=key_off,
            key_pg=key_pg,
            key_size=key_size,
            idx_n_heads=idx_n_heads,
            idx_rope_dim=idx_rope_dim,
            index_topk=index_topk,
            spec=spec,
            idx_norm_eps=idx_norm_eps,
            full_precision=full_precision,
        )
    else:
        gather_indices_true = np.asarray(prev_gather_indices, dtype=np.int32).reshape(T_local, index_topk)
        idx_cache_out = None

    # ── MLA attention. cp_rank is 0 because every position it sees is CP-shifted. ──
    attn = torch_ref_wrapper(mla_decode_attention_torch_ref)(
        q_absorbed=ndt.static_cast(q_absorbed, io_dtype),
        q_pe=ndt.static_cast(q_pe, io_dtype),
        kv_cache=kv_cache,
        kv_row_new=ndt.static_cast(
            up["kv_row_new"],
            io_dtype if full_precision else nl.bfloat16,
        ).reshape(1, spec, qk_rope_head_dim + kv_lora_rank),
        new_slot_mapping=kv_new_slot_mapping,
        gather_indices=_offset_live_positions(gather_indices_true, (cp_degree - cp_rank) * block_size).reshape(
            1, spec, index_topk
        ),
        block_table=block_table,
        positions=positions,
        softmax_scale=softmax_scale,
        kv_scale=kv_scale,
        spec=spec,
        kv_lora_rank=kv_lora_rank,
        cp_degree=cp_degree,
        cp_rank=0,
    )

    # ── C7 + combine: the CP softmax merge needs every rank's log-sum-exp. ──
    # Called with the TRUE cp_rank, which makes this an independent check of the kernel's inlined
    # combine rather than a restatement of it.
    lse_all = all_gather_rows(np.asarray(attn["lse"], dtype=np.float32), cp_degree, cp_pg).reshape(
        cp_degree, T_local, num_heads
    )
    combine = torch_ref_wrapper(mla_cp_combine_torch_ref)(
        ctx_local=ndt.static_cast(attn["ctx"], io_dtype), lse_all=lse_all, cp_rank=cp_rank
    )

    # ── C8 .. C10: the exit. Which one depends on how many heads out_absorb_w carries (the kernel
    # reads the same operand). ──
    nh_out = out_absorb_w.shape[1]
    oproj_tp = num_heads // nh_out
    # HEAD-MAJOR, matching the kernel: the collective splits dim 0, so scattering heads means the head
    # axis leads. It still sums exactly the same CP key-partials.
    scaled = np.ascontiguousarray(
        ndt.static_cast(combine["scaled_ctx"], io_dtype).transpose(1, 0, 2).reshape(num_heads, T_local * kv_lora_rank)
    )
    # The block-sharded exit: heads over oproj_tp consecutive ranks (the CP group x token slices). The kernel
    # runs it only, with o_proj TP16 wider than the CP group. Mirrors the kernel's _run_block_out_proj step for step,
    # collectives included (C8 all_to_all, C9 block ReduceScatter).
    slices = oproj_tp // cp_degree
    if oproj_tp * nh_out != num_heads or oproj_tp % cp_degree != 0 or token_shard % slices != 0 or head_shard != 1:
        raise ValueError(
            f"block-sharded o_proj needs nh_out | num_heads, cp_degree | oproj_tp, slices | token_shard and "
            f"head_shard == 1 (the CP4 pair's head-split exit is not modeled, see the module docstring), got "
            f"{(nh_out, num_heads, cp_degree, token_shard, head_shard)}"
        )
    block_pg = get_pg(oproj_replica_group)
    T_all = slices * T_local
    # C8: block d (heads [d*nh_out, (d+1)*nh_out)) to position d; block s back from source s =
    # (slice, cp): that slice's partial cp of THIS rank's heads.
    recv = _all_to_all_rows(scaled, oproj_tp, block_pg).reshape(slices, cp_degree, nh_out, T_local, kv_lora_rank)
    # The CP combine on chip: the partials summed in fp32 in cp order, rounded once, as the kernel's
    # three tensor_tensor adds do.
    ctx_sum = recv[:, 0].astype(np.float32)
    for cp in range(1, cp_degree):
        ctx_sum = ctx_sum + recv[:, cp].astype(np.float32)
    ctx_sum = ndt.static_cast(ctx_sum, io_dtype)  # [slices, nh_out, T_local, C]
    # Token-major over the block, token (slice, t) at row slice * T_local + t.
    ctx_tok_major = np.ascontiguousarray(ctx_sum.transpose(0, 2, 1, 3).reshape(T_all, nh_out, kv_lora_rank))
    out = torch_ref_wrapper(mla_decode_out_proj_torch_ref)(
        ctx=ndt.static_cast(ctx_tok_major, io_dtype), out_absorb_w=out_absorb_w, o_proj_w=o_proj_w
    )
    # C9: the head sum over the block group; position p keeps rows [p*T_shard, (p+1)*T_shard) =
    # slice p // cp_degree, local tokens of cp p mod cp_degree -- its MoE rows.
    attn_out = reduce_scatter_rows(ndt.static_cast(out["attn_out"], io_dtype), oproj_tp, block_pg)

    if prev_gather_indices is not None:
        # Shared layer: the selection is handed straight back, uncopied, exactly as the reference
        # propagates the identical ``topk_indices`` object through consecutive shared layers.
        return {
            "attn_out": ndt.static_cast(attn_out, io_dtype),
            "gather_indices_out": gather_indices_true,
            "kv_cache": np.asarray(attn["kv_cache"], dtype=np.uint8),
            "idx_k_cache": None,
        }

    # The kernel also publishes the selection key-major, [p, t, i] being slot p * (topk / P_MAX) + i of
    # row t.
    rows = gather_indices_true.reshape(spec, _P_MAX, index_topk // _P_MAX)
    positions_km = np.ascontiguousarray(rows.transpose(1, 0, 2))
    return {
        "attn_out": ndt.static_cast(attn_out, io_dtype),
        "gather_indices_out": gather_indices_true.reshape(1, spec, index_topk),
        "positions_km_out": positions_km,
        "kv_cache": np.asarray(attn["kv_cache"], dtype=np.uint8),
        "idx_k_cache": idx_cache_out,
    }


def _indexer_ref(
    q_resid: np.ndarray,
    hidden: np.ndarray,
    idx_wq_b: np.ndarray,
    idx_wk: np.ndarray,
    idx_k_norm_w: np.ndarray,
    idx_k_norm_b: np.ndarray,
    idx_weights_proj: np.ndarray,
    idx_cos: np.ndarray,
    idx_sin: np.ndarray,
    idx_k_cache: np.ndarray,
    idx_new_slot_mapping: np.ndarray,
    idx_positions: np.ndarray,
    key_off: int,
    key_pg,
    key_size: int,
    idx_n_heads: int,
    idx_rope_dim: int,
    index_topk: int,
    spec: int,
    idx_norm_eps: float,
    full_precision: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Reference for the indexer half: q projection, score, two-stage top-k, four collectives.

    ``key_base`` is 0 on both sides: the residency threshold rides ``idx_positions`` and the position
    labels are offset afterwards, which is what makes the kernel's ``key_base`` rank-invariant.

    Args:
        q_resid (np.ndarray): [spec, q_lora_rank] this sequence's NORMALIZED query latent.
        hidden (np.ndarray): [spec, H] this sequence's normed residual stream.
        idx_wq_b (np.ndarray): [q_lora_rank, idx_q_shard] this rank's query-projection columns.
        idx_wk (np.ndarray): [H, idx_head_dim] replicated key projection.
        idx_k_norm_w (np.ndarray): [1, idx_head_dim] LayerNorm gain.
        idx_k_norm_b (np.ndarray): [1, idx_head_dim] LayerNorm bias.
        idx_weights_proj (np.ndarray): [H, idx_n_heads] per-head mixing weights.
        idx_cos (np.ndarray): [spec, idx_rope // 2] cosine table.
        idx_sin (np.ndarray): [spec, idx_rope // 2] sine table.
        idx_k_cache (np.ndarray): [idx_keys, idx_head_dim] this rank's key range.
        idx_new_slot_mapping (np.ndarray): [spec] destination rows, negative to skip.
        idx_positions (np.ndarray): [spec] KEY-SHIFTED positions; element 0 is the residency threshold.
        key_off (int): ``key_rank * idx_keys``, added back to the local position labels.
        key_pg: Process group over key shards.
        key_size (int): Key-shard degree.
        idx_n_heads (int): Indexer query heads.
        idx_rope_dim (int): Indexer rotated width.
        index_topk (int): Global selection budget.
        spec (int): Padded token slots per sequence.
        idx_norm_eps (float): LayerNorm epsilon.

    Returns:
        tuple[np.ndarray, np.ndarray]: (gather_indices [T_local, index_topk] int32 in TRUE
        global positions, idx_k_cache after this step's write).
    """
    # ── C3: the query up-projection is column-sharded over the key group ──
    q_shard = torch_ref_wrapper(indexer_q_proj_torch_ref)(q_resid=q_resid, wq_b=idx_wq_b)["q_shard"]
    q_idx = _all_gather_columns(ndt.static_cast(q_shard, q_resid.dtype), key_size, key_pg)

    score = torch_ref_wrapper(indexer_kv_score_reference)(
        q=q_idx,
        hidden_states=hidden,
        wk=idx_wk,
        k_norm_weight=idx_k_norm_w,
        k_norm_bias=idx_k_norm_b,
        weights_proj=idx_weights_proj,
        cos=idx_cos,
        sin=idx_sin,
        k_cache=idx_k_cache,
        new_slot_mapping=idx_new_slot_mapping,
        positions=idx_positions,
        # The reference reads the keep set off the same additive mask the kernel consumes, so the
        # residency decision is shared rather than re-derived on each side. Host twin of
        # indexer_residency_mask; key_base is 0 here, as in the kernel call.
        mask_add=indexer_residency_mask_np(idx_positions, 0, idx_k_cache.shape[0], idx_positions.shape[0]),
        num_heads=idx_n_heads,
        rope_dim=idx_rope_dim,
        key_base=0,
        norm_eps=idx_norm_eps,
    )

    # ── Stage 1, then C4/C5: every key shard offers the FULL budget ──
    score_dtype = np.float32 if full_precision else nl.bfloat16
    local = torch_ref_wrapper(indexer_topk_local_reference)(
        index_scores=ndt.static_cast(score["index_scores"], score_dtype),
        topk=index_topk,
        key_base=0,
        rank_in_bf16=not full_precision,
    )
    cand_positions_local = np.asarray(local["cand_positions"], dtype=np.int32).reshape(spec, index_topk)
    cand_values = _all_gather_columns(
        ndt.static_cast(local["cand_values"], score_dtype).reshape(spec, index_topk),
        key_size,
        key_pg,
    )
    cand_positions = _all_gather_columns(_offset_live_positions(cand_positions_local, key_off), key_size, key_pg)

    # ── Stage 2, then C6: gather the sequence axis back to the MLA view ──
    merged = torch_ref_wrapper(indexer_topk_merge_torch_ref)(
        cand_values=cand_values, cand_positions=cand_positions, topk=index_topk
    )["topk_positions"]
    selected = np.asarray(merged, dtype=np.int32).reshape(spec, SNAKE_PARTITIONS * (index_topk // SNAKE_PARTITIONS))
    return selected.astype(np.int32), np.asarray(score["k_cache"], dtype=idx_k_cache.dtype)
