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

"""Trn2 implementation of the GLM5.3 DSA decode-attention layer, for LNC2.

One logical model rank is one two-program SPMD launch, in one of these topologies:

=========  =======  ==========  ========
launch     T_shard  cp_degree   key_size
=========  =======  ==========  ========
CP4        2        4           4
CP8        1        8           8
=========  =======  ==========  ========

A CP group holds one sequence and gathers its 8 rows, so a rank lands ``T_local = 8`` rows, and every
stage runs on every program over its own private copies. The two programs meet only at the
cross-program plumbing:

* **Collectives.** The in-node ones run SBUF to SBUF, which is LANE-LOCAL: each
  program is its own participant, so each gathers its own copy. An HBM
  collective runs from program 0's buffers only, so program 0 alone runs the CP
  combine behind the exit's HBM AllToAll and hands the combined context to
  program 1; both programs then project their own half of the output columns.
* **The MLA core.** Each program scores half the token pairs
  (:func:`_pair_window`); program 0 receives the other half over ``sendrecv``
  for the AllToAll. In production the context travels unscaled with its lse and
  each receiver runs the CP combine (:func:`_pack_context_lnc2`).
* **SBUF relays** (:func:`assemble_full_input`,
  :func:`_reduce_scatter_publish_attn_out`) exchange the two programs' halves
  of a row over ``nisa.sendrecv``.
* **Fences** (:func:`_core_fence`) order the two programs' writes to the
  layer's shared-HBM outputs.

No program reads an internal tensor the other one wrote: a shared-HBM tensor
published by program 0 under a program-specific branch does not read back
correctly on program 1, so the only cross-program paths are ``sendrecv`` and the
kernel outputs.
"""

import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl
from nki.collectives import ReplicaGroup

from ...core.attention.indexer_tkg.indexer_constants import SNAKE_PARTITIONS
from ...core.attention.mla_tkg.mla_decode_attention import SelectionCarry, mla_decode_attention
from ...core.attention.mla_tkg.mla_decode_down_proj import mla_decode_down_proj
from ...core.attention.mla_tkg.mla_decode_out_proj import mla_decode_out_proj
from ...core.attention.mla_tkg.mla_decode_q_kv_up import mla_decode_q_kv_up
from ...core.utils.kernel_assert import kernel_assert
from ...core.utils.kernel_helpers import get_program_sharding_info
from ...core.utils.trace_names import unique_name
from .attention_indexer import resident_capacity, run_attention_indexer
from .attention_state import AttentionState, kernel_sbuf_tile, own_rows_hbm, own_rows_view
from .residual_stream import load_lane_residual_lnc2, residual_rows, rmsnorm_residual, store_rows

_ERROR_PREFIX = "[GLM5.3 DSA Attention Decode Layer Trn2 Kernel]"
_P_MAX = 128


_LNC_CORES = (0, 1)
_INPUT_PUBLICATION_RELAY_PIPE_ID = 8
_CTX_RELAY_PIPE_ID = 12
_KEY_HALF_RELAY_PIPE_ID = 13
_CTX_SHARE_PIPE_ID = 14
_HEAD_HALF_RELAY_PIPE_ID = 15


_LSE_WORDS = 2
"""bf16 words one fp32 lse occupies in a packed context row (see ``_pack_context_lnc2``)."""

# The supported launches: (T_shard, cp_degree, key_size) triples.
_TOPOLOGIES = ((2, 4, 4), (1, 8, 8))
# LNC seams


def _core_fence(data: nl.NkiTensor) -> None:
    """
    Order the two cores' writes to one shared-HBM tensor before either reads it.

    Args:
        data (nl.NkiTensor): The shared-HBM tensor both programs write disjointly.
    """
    nisa.core_barrier(data=data, cores=_LNC_CORES)


# Local attention composition helpers


def _gather_latents_lnc2(
    pair_sb: nl.NkiTensor,
    replica_group: ReplicaGroup,
    group_size: int,
    q_cols: int,
) -> tuple[nl.NkiTensor, nl.NkiTensor]:
    """
    Gather the token group's down-projection pairs at LNC2 and split them into complete latents, in SBUF.

    ``pair_sb`` is ``[tokens, q_cols + kv_cols]``: this rank's query-latent columns then its cache-row
    columns. The lane-local AllGather gives each program every rank's pair, and two free-axis copies
    lay them out as the complete latents, rank by rank.

    Returns:
        (q_latent [tokens, group_size * q_cols], kv_row [tokens, group_size * kv_cols]) @ SBUF.
    """
    tokens, pair = pair_sb.shape
    kv_cols = pair - q_cols
    gathered = nl.ndarray((tokens, group_size, pair), dtype=pair_sb.dtype, buffer=nl.sbuf)
    ncc.all_gather(
        srcs=[pair_sb],
        dsts=[gathered.reshape((tokens, group_size * pair))],
        replica_group=replica_group,
        collective_dim=1,
    )
    q_latent = nl.ndarray((tokens, group_size, q_cols), dtype=pair_sb.dtype, buffer=nl.sbuf)
    kv_row = nl.ndarray((tokens, group_size, kv_cols), dtype=pair_sb.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=q_latent, src=gathered[0:tokens, 0:group_size, 0:q_cols])
    nisa.tensor_copy(dst=kv_row, src=gathered[0:tokens, 0:group_size, q_cols:pair])
    return q_latent.reshape((tokens, group_size * q_cols)), kv_row.reshape((tokens, group_size * kv_cols))


def _gather_absorbed_heads_lnc2(
    q_absorbed_local: nl.NkiTensor,
    q_pe_local: nl.NkiTensor,
    replica_group: ReplicaGroup,
    num_heads: int,
    qk_rope_dim: int,
    prg_id: int,
    own_tokens: int = 0,
    own_start: nl.NkiTensor = None,
) -> tuple[nl.NkiTensor, nl.NkiTensor]:
    """
    Gather every rank's query heads at LNC2, where program ``p`` built the ``p``-th half of its rank's.

    ``q_absorbed_local`` ``[P_MAX, C / P_MAX, T, heads_local]`` and ``q_pe_local`` ``[P_MAX, T,
    heads_local]`` are ``mla_decode_q_kv_up``'s SBUF tiles. q_pe rides as one extra latent tile, so a
    single lane-local SBUF AllGather collects both from every rank and a single ``sendrecv`` swaps the
    result with the other program. Rank ``r``'s heads are ``[r * heads_rank, (r + 1) * heads_rank)``,
    program ``p``'s half of them the ``p``-th ``heads_local`` run.

    With ``own_tokens``, the query group spans several CP groups: the gather holds every CP group's
    tokens, and only this rank's CP group's ``own_tokens`` of them, from the runtime index ``own_start``,
    are written out.

    Returns:
        (q_absorbed [P_MAX, C / P_MAX, T, num_heads], q_pe [P_MAX, T, num_heads]): the SBUF tiles the MLA core
        reads in place, q_pe with ones in partitions ``[qk_rope_dim, P_MAX)``; with ``own_tokens``, private
        HBM copies of those tokens.
    """
    partitions, latent_tiles, tokens, heads_local = q_absorbed_local.shape
    halves = len(_LNC_CORES)
    heads_rank = heads_local * halves
    degree = num_heads // heads_rank
    slots = latent_tiles + 1
    kernel_assert(partitions == _P_MAX, f"{_ERROR_PREFIX} absorbed-query partition axis must be P_MAX")
    kernel_assert(
        q_pe_local.shape == (_P_MAX, tokens, heads_local),
        f"{_ERROR_PREFIX} local q_pe must be the P_MAX-tall SBUF tile",
    )
    kernel_assert(degree * heads_rank == num_heads, f"{_ERROR_PREFIX} query-head shard does not divide num_heads")

    local = nl.ndarray((_P_MAX, slots, tokens, heads_local), dtype=q_absorbed_local.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=local[0:_P_MAX, 0:latent_tiles], src=q_absorbed_local)
    nisa.tensor_copy(dst=local[0:_P_MAX, latent_tiles], src=q_pe_local)
    width = slots * tokens * heads_local
    own = nl.ndarray((_P_MAX, degree * slots, tokens, heads_local), dtype=q_absorbed_local.dtype, buffer=nl.sbuf)
    ncc.all_gather(
        srcs=[local.reshape((_P_MAX, width))],
        dsts=[own.reshape((_P_MAX, degree * width))],
        replica_group=replica_group,
        collective_dim=1,
    )
    peer = nl.ndarray(own.shape, dtype=q_absorbed_local.dtype, buffer=nl.sbuf)
    nisa.sendrecv(
        src=own.reshape((_P_MAX, degree * width)),
        dst=peer.reshape((_P_MAX, degree * width)),
        send_to_rank=1 - prg_id,
        recv_from_rank=1 - prg_id,
        pipe_id=_HEAD_HALF_RELAY_PIPE_ID,
    )
    # by_half[p] holds program p's half of every rank's heads.
    by_half = [own, peer] if prg_id == 0 else [peer, own]

    q_absorbed_sb = nl.ndarray((_P_MAX, latent_tiles, tokens, num_heads), dtype=q_absorbed_local.dtype, buffer=nl.sbuf)
    q_pe_sb = nl.ndarray((_P_MAX, tokens, num_heads), dtype=q_pe_local.dtype, buffer=nl.sbuf)
    # Partitions [qk_rope_dim, P_MAX) of q_pe hold the ones row the MLA core's bias contraction reads.
    nisa.memset(q_pe_sb[0:_P_MAX, 0:tokens, 0:num_heads], 1.0)
    for rank in range(degree):
        for half, gathered in enumerate(by_half):
            h0 = rank * heads_rank + half * heads_local
            nisa.tensor_copy(
                dst=q_absorbed_sb[0:_P_MAX, 0:latent_tiles, 0:tokens, h0 : h0 + heads_local],
                src=gathered[0:_P_MAX, rank * slots : rank * slots + latent_tiles, 0:tokens, 0:heads_local],
            )
            nisa.tensor_copy(
                dst=q_pe_sb[0:qk_rope_dim, 0:tokens, h0 : h0 + heads_local],
                src=gathered[0:qk_rope_dim, rank * slots + latent_tiles, 0:tokens, 0:heads_local],
            )
    if not own_tokens:
        return q_absorbed_sb, q_pe_sb
    tokens_out = own_tokens
    q_absorbed = nl.ndarray(
        (_P_MAX, latent_tiles, tokens_out, num_heads),
        dtype=q_absorbed_local.dtype,
        buffer=nl.private_hbm,
        name=unique_name("trn2_q_absorbed"),
    )
    q_pe = nl.ndarray(
        (_P_MAX, tokens_out, num_heads), dtype=q_pe_local.dtype, buffer=nl.private_hbm, name=unique_name("trn2_q_pe")
    )
    nisa.dma_copy(dst=q_absorbed, src=own_rows_view(q_absorbed_sb, 2, own_tokens, own_start))
    nisa.dma_copy(dst=q_pe, src=own_rows_view(q_pe_sb, 1, own_tokens, own_start))
    return q_absorbed, q_pe


def _pair_window(n_tokens: int, n_prgs: int, prg_id: int) -> tuple[int, int]:
    """
    ``(tok_start, tok_count)`` of the query tokens program ``prg_id`` scores, in whole token pairs.

    The MLA core scores two tokens at a time on the two PE column bands, sharing one PSUM tile, one
    softmax and one set of weight transposes, so a pair is never split. The remainder goes to the low
    programs, so program 0 -- which also owns the cache write -- is never the short one.
    """
    n_pairs = (n_tokens + 1) // 2
    base, extra = n_pairs // n_prgs, n_pairs % n_prgs
    pair_lo = prg_id * base + min(prg_id, extra)
    pair_hi = pair_lo + base + (1 if prg_id < extra else 0)
    tok_start = min(2 * pair_lo, n_tokens)
    return tok_start, max(0, min(2 * (pair_hi - pair_lo), n_tokens - tok_start))


def _pack_context_lnc2(
    ctx_pack: nl.NkiTensor,
    prg_id: int,
    tokens: int,
    num_heads: int,
    latent_dim: int,
) -> nl.NkiTensor:
    """
    Assemble both programs' UNSCALED contexts with their lse into the o_proj AllToAll's source.

    With the lse inside the AllToAll, each receiver forms the CP softmax weights of the partials it sums
    (:func:`_combine_cp_partials_lnc2`), so the CP lse AllGather, and the scaling that waits on it, leave
    the critical path. ``ctx_pack`` ``[P_MAX, pairs, C + 2]`` is this program's window as the attention
    core wrote it (``mla_decode_attention(ctx_pack=...)``): one ``C + 2``-word slot per token pair per head,
    the pair's two tokens on the two partition bands, each slot the context then its fp32 lse as two bf16
    words. The two windows meet on program 0 over one SBUF ``sendrecv`` per pair and land with one DMA per
    token; the AllToAll is an HBM collective, which runs from program 0's buffers only.

    Returns:
        [num_heads, tokens * (latent_dim + 2)] @ private HBM, complete on program 0.
    """
    heads, C = num_heads, latent_dim
    slot = C + _LSE_WORDS
    band = _P_MAX // 2
    tok_start, tok_count = _pair_window(tokens, len(_LNC_CORES), prg_id)
    peer_start, peer_count = _pair_window(tokens, len(_LNC_CORES), 1 - prg_id)
    pairs = (tok_count + 1) // 2
    kernel_assert(
        tok_count == peer_count and heads <= band and tuple(ctx_pack.shape) == (_P_MAX, pairs, slot),
        f"{_ERROR_PREFIX} the LNC2 context pack needs equal windows, each token's heads within one band",
    )
    packed = nl.ndarray(
        (heads, tokens * slot),
        dtype=ctx_pack.dtype,
        buffer=nl.private_hbm,
        name=unique_name("trn2_ctx_lse_packed"),
    )

    def write_pair(window: nl.NkiTensor, start: int, j: int) -> None:
        # Band ``b`` of pair slot ``j`` is token ``start + 2 j + b``.
        for b in range(min(2, tok_count - 2 * j)):
            nisa.dma_copy(
                dst=packed[0:heads, (start + 2 * j + b) * slot : (start + 2 * j + b + 1) * slot],
                src=window[b * band : b * band + heads, j, 0:slot],
                dge_mode=nisa.dge_mode.none,
            )

    # One exchange per pair, each as soon as the core has written its pair, so that only the last pair's
    # crosses after the core: the whole window in one exchange took ~11 us past it. Program 0's own pairs
    # go out first, while the exchanges are in flight.
    peer_sb = nl.ndarray((_P_MAX, pairs, slot), dtype=ctx_pack.dtype, buffer=nl.sbuf)
    for j in range(pairs):
        if prg_id == 0:
            write_pair(ctx_pack, tok_start, j)
        nisa.sendrecv(
            src=ctx_pack[0:_P_MAX, j, 0:slot],
            dst=peer_sb[0:_P_MAX, j, 0:slot],
            send_to_rank=1 - prg_id,
            recv_from_rank=1 - prg_id,
            pipe_id=_CTX_RELAY_PIPE_ID,
        )
    if prg_id == 0:
        for j in range(pairs):
            write_pair(peer_sb, peer_start, j)
    return packed


def _cp_partial_weights(
    lse_sb: nl.NkiTensor, tiles: int, rows: int, cols: int, cp_degree: int, quadrants: int = 0
) -> list:
    """
    The CP softmax weight of each partial, one partition quadrant per CP rank, for each of ``tiles`` tiles.

    Quadrant ``j`` of tile ``i`` holds CP rank ``i * quadrants + j``'s partials. ``lse_sb`` is
    ``[quadrants * rows, cols, cp_degree]`` fp32 SBUF and holds every CP rank's lse on every quadrant, which
    is all any tile needs, so the softmax runs once. Returns per tile ``[quadrants * rows, cols, 1]`` fp32
    SBUF, where quadrant ``j`` holds ``exp(lse_q - max) / sum_r exp(lse_r - max)``: the same instructions, on
    the same values, as each CP rank's own softmax weight of its partial. The exponential runs before the reciprocal, so the Scalar engine loads each activation table once.
    """
    quadrants = quadrants or cp_degree
    parts = quadrants * rows
    max_sbuf = nl.ndarray((_P_MAX, cols, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(max_sbuf[0:parts, 0:cols, 0:1], op=nl.max, data=lse_sb[0:parts, 0:cols, 0:cp_degree], axis=2)
    shifted_sbuf = nl.ndarray((_P_MAX, cols, cp_degree), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(
        dst=shifted_sbuf[0:parts, 0:cols, 0:cp_degree],
        data1=lse_sb[0:parts, 0:cols, 0:cp_degree],
        data2=max_sbuf[0:parts, 0:cols, 0:1].broadcast(2, cp_degree),
        op=nl.subtract,
    )
    exp_sbuf = nl.ndarray((_P_MAX, cols, cp_degree), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(exp_sbuf[0:parts, 0:cols, 0:cp_degree], op=nl.exp, data=shifted_sbuf[0:parts, 0:cols, 0:cp_degree])
    sum_sbuf = nl.ndarray((_P_MAX, cols, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(sum_sbuf[0:parts, 0:cols, 0:1], op=nl.add, data=exp_sbuf[0:parts, 0:cols, 0:cp_degree], axis=2)
    reciprocal_sbuf = nl.ndarray((_P_MAX, cols, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(reciprocal_sbuf[0:parts, 0:cols, 0:1], op=nl.reciprocal, data=sum_sbuf[0:parts, 0:cols, 0:1])
    weights = []
    for tile in range(tiles):
        weight_sbuf = nl.ndarray((_P_MAX, cols, 1), dtype=nl.float32, buffer=nl.sbuf)
        for j in range(quadrants):
            quadrant, q = slice(j * rows, (j + 1) * rows), tile * quadrants + j
            nisa.tensor_tensor(
                dst=weight_sbuf[quadrant, 0:cols, 0:1],
                data1=exp_sbuf[quadrant, 0:cols, q : q + 1],
                data2=reciprocal_sbuf[quadrant, 0:cols, 0:1],
                op=nl.multiply,
            )
        weights.append(weight_sbuf)
    return weights


def _combine_cp_partials_lnc2(
    ctx_a2a: nl.NkiTensor,
    rows: int,
    slices: int,
    cp_degree: int,
    nh_out: int,
    T_local: int,
    latent_dim: int,
) -> nl.NkiTensor:
    """
    Weigh and sum the CP partials the o_proj AllToAll delivered packed with their lse.

    Source rank ``s * cp_degree + q`` of the AllToAll is CP rank ``q`` of token slice ``s``. A partition
    tile holds as many CP ranks as fit, one per quadrant: rank ``q``'s rows land on quadrant
    ``q % quadrants`` of tile ``q // quadrants``, partition ``h * T_local + t`` within it. Each quadrant
    scales by its own per-partition weight in one instruction and one fold matmul per slice and tile sums
    the quadrants on the otherwise idle PE; CP8's two tiles then add in fp32. Every partial is rounded to
    the context dtype before the sum, as when each CP rank scaled its own.

    Returns:
        [P_MAX, slices, latent_dim] SBUF, the combined context on partitions ``[0, rows)``.
    """
    C = latent_dim
    slot = C + _LSE_WORDS
    chunk = nh_out * T_local * slot
    quadrants = min(cp_degree, _P_MAX // rows)
    tiles = cp_degree // quadrants
    parts = quadrants * rows
    kernel_assert(
        rows <= _P_MAX and rows & (rows - 1) == 0 and quadrants * tiles == cp_degree,
        f"{_ERROR_PREFIX} the CP fold needs a power-of-two row count whose quadrants tile the CP ranks",
    )

    # fold[j * rows + r, r] = 1: a matmul against it sums the quadrants partition by partition.
    fold_i = nl.ndarray((_P_MAX, rows), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(fold_i[0:parts, 0:rows], pattern=[[-1, rows]], offset=rows, channel_multiplier=1)
    nisa.tensor_scalar(dst=fold_i[0:parts, 0:rows], data=fold_i[0:parts, 0:rows], op0=nl.bitwise_and, operand0=rows - 1)
    fold = nl.ndarray((_P_MAX, rows), dtype=ctx_a2a.dtype, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=fold[0:parts, 0:rows], data=fold_i[0:parts, 0:rows], op0=nl.equal, operand0=0)

    lse_rows = ctx_a2a.view(nl.float32)
    acc_f32 = nl.ndarray((_P_MAX, slices, C), dtype=nl.float32, buffer=nl.sbuf) if tiles > 1 else None
    ctx_sum_sb = nl.ndarray((_P_MAX, slices, C), dtype=ctx_a2a.dtype, buffer=nl.sbuf)
    # Every quadrant needs every CP rank's lse, whatever its tile: one copy per quadrant serves all tiles.
    # Static addresses, so precomputed descriptors: hardware DGE held the in-order queue ~0.6 us a load.
    lse_sb = nl.ndarray((_P_MAX, slices, cp_degree), dtype=nl.float32, buffer=nl.sbuf)
    for j in range(quadrants):
        nisa.dma_copy(
            dst=lse_sb[j * rows : (j + 1) * rows, 0:slices, 0:cp_degree],
            src=lse_rows.ap(
                pattern=[[slot // 2, rows], [cp_degree * chunk // 2, slices], [chunk // 2, cp_degree]],
                offset=C // 2,
            ),
            dge_mode=nisa.dge_mode.none,
        )
    ctx_tiles = []
    for tile in range(tiles):
        ctx_sb = nl.ndarray((_P_MAX, slices, C), dtype=ctx_a2a.dtype, buffer=nl.sbuf)
        for j in range(quadrants):
            quadrant, q = slice(j * rows, (j + 1) * rows), tile * quadrants + j
            nisa.dma_copy(
                dst=ctx_sb[quadrant, 0:slices, 0:C],
                src=ctx_a2a.ap(pattern=[[slot, rows], [cp_degree * chunk, slices], [1, C]], offset=q * chunk),
                dge_mode=nisa.dge_mode.none,
            )
        ctx_tiles.append(ctx_sb)
    weights = _cp_partial_weights(lse_sb, tiles, rows, slices, cp_degree, quadrants)
    for tile, (ctx_sb, weight_sbuf) in enumerate(zip(ctx_tiles, weights)):
        scaled_sb = nl.ndarray((_P_MAX, slices, C), dtype=ctx_a2a.dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(
            dst=scaled_sb[0:parts, 0:slices, 0:C],
            data1=ctx_sb[0:parts, 0:slices, 0:C],
            data2=weight_sbuf[0:parts, 0:slices, 0:1].broadcast(2, C),
            op=nl.multiply,
        )
        for s in range(slices):
            sum_psum = nl.ndarray((_P_MAX, C), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(
                dst=sum_psum[0:rows, 0:C], stationary=fold[0:parts, 0:rows], moving=scaled_sb[0:parts, s, 0:C]
            )
            if tiles == 1:
                nisa.tensor_copy(dst=ctx_sum_sb[0:rows, s, 0:C], src=sum_psum[0:rows, 0:C])
            elif tile == 0:
                nisa.tensor_copy(dst=acc_f32[0:rows, s, 0:C], src=sum_psum[0:rows, 0:C])
            else:
                nisa.tensor_tensor(
                    dst=acc_f32[0:rows, s, 0:C], data1=acc_f32[0:rows, s, 0:C], data2=sum_psum[0:rows, 0:C], op=nl.add
                )
    if tiles > 1:
        nisa.tensor_copy(dst=ctx_sum_sb[0:rows, 0:slices, 0:C], src=acc_f32[0:rows, 0:slices, 0:C])
    return ctx_sum_sb


# Validation


def _validate_topology(
    *,
    x_shard: nl.NkiTensor,
    wq_a: nl.NkiTensor,
    wkv_a: nl.NkiTensor,
    idx_wq_b: nl.NkiTensor,
    idx_wk: nl.NkiTensor,
    out_absorb_w: nl.NkiTensor,
    o_proj_w: nl.NkiTensor,
    positions: nl.NkiTensor,
    cos: nl.NkiTensor,
    query_slot: nl.NkiTensor,
    token_replica_group: ReplicaGroup,
    cp_replica_group: ReplicaGroup,
    key_replica_group: ReplicaGroup,
    oproj_replica_group: ReplicaGroup,
    cp_degree: int,
    head_shard: int,
    token_shard: int,
    key_size: int,
    num_heads: int,
    index_topk: int,
    spec: int,
    run_indexer: bool,
) -> None:
    """Validate the frozen production topology and the reduced correctness topology."""
    kernel_assert(
        nisa.get_nc_version() == nisa.nc_version.gen3,
        f"{_ERROR_PREFIX} targets Trn2/NeuronCore-v3",
    )

    T_shard, _ = residual_rows(x_shard)
    token_group = cp_degree * head_shard
    T_local = T_shard * cp_degree
    nh_out = out_absorb_w.shape[1]
    oproj_tp = num_heads // nh_out

    # Every launch gathers its sequence's 8 rows over its CP group: on 4 ranks of 2 (CP4) or on 8 ranks of
    # 1 (CP8).
    kernel_assert(
        (T_shard, cp_degree, key_size) in _TOPOLOGIES,
        f"{_ERROR_PREFIX} supports (T_shard, CP, key_size) in {_TOPOLOGIES}, got {(T_shard, cp_degree, key_size)}",
    )
    # head_shard > 1 shares one query projection between that many CP groups (see _run_graph): CP4
    # with its query path on the chip pair.
    kernel_assert(
        head_shard == 1 or (head_shard == 2 and (T_shard, cp_degree, key_size) == (2, 4, 4)),
        f"{_ERROR_PREFIX} head_shard {head_shard} needs LNC2 CP4 with key4 and two CP groups per query group",
    )
    kernel_assert(
        cos.shape[0] == T_shard * token_group,
        f"{_ERROR_PREFIX} the query RoPE rows must cover the query group's {T_shard * token_group} rows",
    )
    kernel_assert(
        (head_shard > 1) == (query_slot is not None),
        f"{_ERROR_PREFIX} a query group spanning CP groups needs query_slot, and only it",
    )
    kernel_assert(spec == 8, f"{_ERROR_PREFIX} requires padded speculation length 8")
    kernel_assert(
        T_local == spec,
        f"{_ERROR_PREFIX} a CP group holds one sequence of T_local = {spec} rows, got T_local={T_local}",
    )
    kernel_assert(positions.shape[0] == T_local, f"{_ERROR_PREFIX} positions must have {T_local} rows")
    kernel_assert(index_topk % nl.tile_size.pmax == 0, f"{_ERROR_PREFIX} index_topk must be 128-aligned")
    kernel_assert(
        spec * SNAKE_PARTITIONS <= nl.tile_size.pmax,
        f"{_ERROR_PREFIX} top-k query rows exceed the partition tile",
    )
    kernel_assert(
        token_shard in (8, 16),
        f"{_ERROR_PREFIX} supports token8 (CP8) or token16 (CP4), got token{token_shard}",
    )
    # The output projection block-shards over 16 consecutive ranks, wider than any CP group.
    kernel_assert(oproj_tp == 16, f"{_ERROR_PREFIX} requires o_proj TP16, got TP{oproj_tp}")
    kernel_assert(
        wq_a.shape[1] * token_group == 2048,
        f"{_ERROR_PREFIX} q down-projection shards must reconstruct q_lora_rank=2048",
    )
    kernel_assert(
        wkv_a.shape[1] * token_group == 576,
        f"{_ERROR_PREFIX} KV down-projection shards must reconstruct 64+512 columns",
    )
    kernel_assert(
        o_proj_w.shape[0] == nh_out * out_absorb_w.shape[2],
        f"{_ERROR_PREFIX} o_proj rows must match this rank's output heads",
    )
    if run_indexer:
        # The indexer query shards over the key group, or over the query group when it spans CP groups.
        idx_q_degree = token_group if head_shard > 1 else key_size
        kernel_assert(
            idx_wq_b.shape[1] * idx_q_degree == 32 * idx_wk.shape[1],
            f"{_ERROR_PREFIX} indexer query shards must reconstruct 32 heads",
        )

    world_ranks = sum(len(group) for group in token_replica_group._value)
    kernel_assert(
        sorted(r for group in token_replica_group._value for r in group) == list(range(world_ranks)),
        f"{_ERROR_PREFIX} token groups must cover exactly {world_ranks} global ranks",
    )
    kernel_assert(
        all(len(group) == token_group for group in token_replica_group._value),
        f"{_ERROR_PREFIX} token groups must have {token_group} ranks",
    )
    kernel_assert(
        all(len(group) == cp_degree for group in cp_replica_group._value),
        f"{_ERROR_PREFIX} CP groups must have {cp_degree} ranks",
    )
    if head_shard > 1:
        # The query group's rows are its CP groups' rows in order, so query_slot indexes them.
        kernel_assert(
            all(list(group) == list(range(group[0], group[0] + token_group)) for group in token_replica_group._value)
            and all(
                list(group) == list(range(group[0], group[0] + cp_degree)) and group[0] % cp_degree == 0
                for group in cp_replica_group._value
            ),
            f"{_ERROR_PREFIX} query groups must be contiguous blocks of {token_group} ranks made of contiguous "
            f"CP{cp_degree} groups",
        )
    kernel_assert(
        all(len(group) == key_size for group in key_replica_group._value),
        f"{_ERROR_PREFIX} key groups must have {key_size} ranks",
    )
    kernel_assert(
        all(
            len(group) == oproj_tp and list(group) == list(range(group[0], group[0] + oproj_tp))
            for group in oproj_replica_group._value
        ),
        f"{_ERROR_PREFIX} o_proj groups must be contiguous blocks of {oproj_tp} ranks",
    )


# Copy and collective helpers


def _query_slot_start(query_slot: nl.NkiTensor, rows: int) -> nl.NkiTensor:
    """``query_slot * rows`` as a [1, 1] uint32 SBUF index.

    ``query_slot`` is this rank's CP group's position in its query group, so the result is the first of
    the CP group's ``rows`` token rows in the query group's row order.
    """
    slot_sb = nl.ndarray((1, 1), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.dma_copy(dst=slot_sb, src=query_slot[0:1, 0:1])
    start_sb = nl.ndarray((1, 1), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=start_sb, data=slot_sb, op0=nl.multiply, operand0=rows)
    return start_sb


def _copy_hbm_2d(dst: nl.NkiTensor, src: nl.NkiTensor, rows: int, cols: int) -> None:
    """Copy into a shared-HBM kernel output, bouncing through SBUF: the direct HBM->HBM form has not been
    validated on that path."""
    scratch = nl.ndarray((rows, cols), dtype=src.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=scratch[0:rows, 0:cols], src=src[0:rows, 0:cols])
    nisa.dma_copy(dst=dst[0:rows, 0:cols], src=scratch[0:rows, 0:cols])


def _reduce_scatter_publish_attn_out(
    attn_out: nl.NkiTensor,
    attn_partial: nl.NkiTensor,
    rows: int,
    replica_group: ReplicaGroup,
    degree: int,
    prg_id: int,
) -> None:
    """Reduce the local partials across the exit group and publish the layer output.

    Each program holds, in SBUF, the partial of the output columns its lane owns, ``[rows, columns / 2]``,
    so each lane's ReduceScatter produces its half directly and no relay follows.
    """
    n_prgs = len(_LNC_CORES)
    columns = attn_out.shape[1]
    kernel_assert(rows % degree == 0, f"{_ERROR_PREFIX} attention rows must divide by {degree}")
    output_rows = rows // degree
    output_shape = attn_out.shape
    kernel_assert(
        output_shape[0] == output_rows and output_shape[1] == columns,
        f"{_ERROR_PREFIX} attention output shape must equal ({output_rows}, {columns})",
    )
    half = columns // n_prgs
    lane_columns = slice(prg_id * half, (prg_id + 1) * half)
    reduced_sb = nl.ndarray((output_rows, half), dtype=attn_out.dtype, buffer=nl.sbuf)
    ncc.reduce_scatter(
        srcs=[attn_partial],
        dsts=[reduced_sb],
        op=nl.add,
        replica_group=replica_group,
        collective_dim=0,
    )
    nisa.dma_copy(dst=attn_out[0:output_rows, lane_columns], src=reduced_sb, dge_mode=nisa.dge_mode.none)
    _core_fence(attn_out)


def assemble_full_input(
    x_shard: nl.NkiTensor,
    rows: int,
    columns: int,
    prg_id: int,
) -> nl.NkiTensor:
    """Assemble this rank's full LNC2 residual row into one SBUF tile on every program.

    The row arrives split: each lane owns a disjoint half of ``x_shard``'s columns (the nested output
    contract the previous layer published), so the halves are exchanged over SBUF and reassembled.
    """
    n_prgs = len(_LNC_CORES)
    input_rows, input_columns = x_shard.shape
    kernel_assert(input_rows == rows, f"{_ERROR_PREFIX} input rows must equal {rows}")
    kernel_assert(input_columns == columns, f"{_ERROR_PREFIX} input columns must equal {columns}")
    kernel_assert(rows <= _P_MAX, f"{_ERROR_PREFIX} input rows must be <= {_P_MAX}")

    assembled_input_sb = nl.ndarray((_P_MAX, columns), dtype=x_shard.dtype, buffer=nl.sbuf)
    kernel_assert(
        columns % n_prgs == 0,
        f"{_ERROR_PREFIX} input columns must divide evenly across LNC programs",
    )
    columns_per_program = columns // n_prgs
    owned_start = prg_id * columns_per_program
    owned_end = owned_start + columns_per_program
    peer_program = 1 - prg_id

    owned_input_sb = nl.ndarray((rows, columns_per_program), dtype=x_shard.dtype, buffer=nl.sbuf)
    peer_input_sb = nl.ndarray((rows, columns_per_program), dtype=x_shard.dtype, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=owned_input_sb,
        src=x_shard[0:rows, owned_start:owned_end],
    )
    nisa.sendrecv(
        src=owned_input_sb,
        dst=peer_input_sb,
        send_to_rank=peer_program,
        recv_from_rank=peer_program,
        pipe_id=_INPUT_PUBLICATION_RELAY_PIPE_ID,
    )

    peer_start = peer_program * columns_per_program
    nisa.tensor_copy(dst=assembled_input_sb[0:rows, owned_start:owned_end], src=owned_input_sb)
    nisa.tensor_copy(
        dst=assembled_input_sb[0:rows, peer_start : peer_start + columns_per_program],
        src=peer_input_sb,
    )
    return assembled_input_sb


def _all_to_all_rows(
    src: nl.NkiTensor,
    replica_group: ReplicaGroup,
    name: str,
) -> nl.NkiTensor:
    """Run the HBM-only AllToAll from a private source on every program.

    This is the one collective handed an HBM operand directly rather than an SBUF tile, and
    ``all_to_all`` requires a private one. At LNC2 an HBM collective runs from program 0's buffers, so
    only program 0's result is live.
    """
    rows, width = src.shape
    dst = nl.ndarray(
        (rows, width),
        dtype=src.dtype,
        buffer=nl.private_hbm,
        name=unique_name(name),
    )
    ncc.all_to_all(
        srcs=[src],
        dsts=[dst],
        replica_group=replica_group,
        collective_dim=0,
    )
    return dst


# Attention stages


def _run_block_out_proj(
    *,
    prg_id: int,
    attn_out: nl.NkiTensor,
    ctx: nl.NkiTensor,
    out_absorb_w: nl.NkiTensor,
    o_proj_w: nl.NkiTensor,
    block_replica_group: ReplicaGroup,
    T_local: int,
    oproj_tp: int,
    cp_degree: int,
    nh_out: int,
    latent_dim: int,
) -> None:
    """
    TP16 block-sharded output projection: one AllToAll in, one ReduceScatter out.

    ``ctx`` is the unscaled context packed with its lse by :func:`_pack_context_lnc2`, which the receiver
    combines itself.
    """
    slices = oproj_tp // cp_degree
    T_all = slices * T_local
    C = latent_dim
    rows = nh_out * T_local
    ctx_a2a = _all_to_all_rows(
        ctx,
        block_replica_group,
        "trn2_ctx_a2a",
    )

    attn_partial = None
    ctx_sum_sb = None
    if prg_id == 0:
        ctx_sum_sb = _combine_cp_partials_lnc2(ctx_a2a, rows, slices, cp_degree, nh_out, T_local, C)
    ctx_sum_sb = _share_context_lnc2(ctx_sum_sb, rows, slices, C, ctx.dtype, prg_id)
    hidden = o_proj_w.shape[1] // len(_LNC_CORES)
    o_proj_w = o_proj_w[0 : o_proj_w.shape[0], prg_id * hidden : (prg_id + 1) * hidden]
    # The combined context stays on chip: transposed straight into the layout the absorb contracts.
    attn_partial = mla_decode_out_proj(
        ctx=((T_all, nh_out, C), ctx.dtype),
        out_absorb_w=out_absorb_w,
        o_proj_w=o_proj_w,
        output_buffer=nl.sbuf,
        ctx_t_sbuf=_transpose_context_lnc2(ctx_sum_sb, nh_out, T_local, slices, C, ctx.dtype),
    )

    _reduce_scatter_publish_attn_out(
        attn_out,
        attn_partial,
        T_all,
        block_replica_group,
        degree=oproj_tp,
        prg_id=prg_id,
    )


def _transpose_context_lnc2(
    ctx_sum_sb: nl.NkiTensor, nh_out: int, T_local: int, slices: int, latent_dim: int, dtype
) -> nl.NkiTensor:
    """
    The combined context ``ctx_sum_sb`` (``[P_MAX, slices, C]`` SBUF, head ``h``'s token ``t`` of slice ``s`` on
    partition ``h * T_local + t``) in ``mla_decode_out_proj``'s transposed layout, without the HBM round trip:
    latent ``c * 128 + l`` on partition ``l``, column ``(c * nh_out + h) * T_all + s * T_local + t``. One PE
    transpose per slice and latent tile, the same count as the kernel's own per-head load.

    Returns:
        [P_MAX, (C / 128) * nh_out * T_all] SBUF.
    """
    rows = nh_out * T_local
    n_chunks = latent_dim // _P_MAX
    ctx_t = nl.ndarray((_P_MAX, n_chunks, nh_out, slices, T_local), dtype=dtype, buffer=nl.sbuf)
    for s in range(slices):
        for c in range(n_chunks):
            ps = nl.ndarray((_P_MAX, nh_out, T_local), dtype=dtype, buffer=nl.psum)
            nisa.nc_transpose(
                ps.reshape((_P_MAX, rows))[0:_P_MAX, 0:rows],
                ctx_sum_sb[0:rows, s, c * _P_MAX : (c + 1) * _P_MAX],
            )
            nisa.tensor_copy(dst=ctx_t[0:_P_MAX, c, 0:nh_out, s, 0:T_local], src=ps[0:_P_MAX, 0:nh_out, 0:T_local])
    return ctx_t.reshape((_P_MAX, n_chunks * nh_out * slices * T_local))


def _share_context_lnc2(
    ctx_sum_sb: nl.NkiTensor,
    rows: int,
    slices: int,
    latent_dim: int,
    dtype,
    prg_id: int,
) -> nl.NkiTensor:
    """
    Hand program 0's combined context to program 1 over one SBUF ``sendrecv``, so that both programs
    project it: each computes the output columns its lane owns.

    Returns:
        [P_MAX, slices, latent_dim] SBUF on both programs, the combined context on ``[0, rows)``.
    """
    width = slices * latent_dim
    if prg_id == 1:
        # Program 1 sends nothing useful; an initialized tile keeps its half of the pairing anchored.
        ctx_sum_sb = nl.ndarray((_P_MAX, slices, latent_dim), dtype=dtype, buffer=nl.sbuf)
        nisa.memset(dst=ctx_sum_sb[0:rows, 0:slices, 0:latent_dim], value=0.0)
    peer_sb = nl.ndarray((_P_MAX, slices, latent_dim), dtype=dtype, buffer=nl.sbuf)
    nisa.sendrecv(
        src=ctx_sum_sb.reshape((_P_MAX, width))[0:rows, 0:width],
        dst=peer_sb.reshape((_P_MAX, width))[0:rows, 0:width],
        send_to_rank=1 - prg_id,
        recv_from_rank=1 - prg_id,
        pipe_id=_CTX_SHARE_PIPE_ID,
    )
    return ctx_sum_sb if prg_id == 0 else peer_sb


def _selection_view(selection: nl.NkiTensor, spec: int, topk: int, cap: int) -> nl.NkiTensor:
    """``selection`` as the core's ``[1, spec, topk]`` (one sequence), cut to its first ``cap`` slots when the
    resident capacity is on: the core sizes its prior tiles by the selection's shape."""
    rows = selection.reshape((1, spec, topk))
    return rows[0:1, 0:spec, 0:cap] if cap else rows


def _run_graph(
    *,
    prg_id: int,
    attn_out: nl.NkiTensor,
    gather_indices_out: nl.NkiTensor,
    x_shard: nl.NkiTensor,
    input_norm_w: nl.NkiTensor,
    wq_a: nl.NkiTensor,
    wkv_a: nl.NkiTensor,
    q_norm_w: nl.NkiTensor,
    kv_norm_w: nl.NkiTensor,
    wq_b: nl.NkiTensor,
    q_absorb_w: nl.NkiTensor,
    out_absorb_w: nl.NkiTensor,
    o_proj_w: nl.NkiTensor,
    cos: nl.NkiTensor,
    sin: nl.NkiTensor,
    idx_wq_b: nl.NkiTensor,
    idx_wk: nl.NkiTensor,
    idx_k_norm_w: nl.NkiTensor,
    idx_k_norm_b: nl.NkiTensor,
    idx_weights_proj: nl.NkiTensor,
    idx_cos: nl.NkiTensor,
    idx_sin: nl.NkiTensor,
    kv_cache: nl.NkiTensor,
    kv_new_slot_mapping: nl.NkiTensor,
    block_table: nl.NkiTensor,
    positions: nl.NkiTensor,
    idx_k_cache: nl.NkiTensor,
    idx_new_slot_mapping: nl.NkiTensor,
    idx_positions: nl.NkiTensor,
    idx_mask_add: nl.NkiTensor,
    key_offset: nl.NkiTensor,
    cp_pos_offset: nl.NkiTensor,
    token_replica_group: ReplicaGroup,
    cp_replica_group: ReplicaGroup,
    key_replica_group: ReplicaGroup,
    oproj_replica_group: ReplicaGroup,
    cp_degree: int,
    head_shard: int,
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
    prev_gather_indices: nl.NkiTensor,
    prev_positions_km: nl.NkiTensor,
    positions_km_out: nl.NkiTensor,
    selection_carry: SelectionCarry,
    indexer_key_limit: int,
    own_keys: AttentionState,
    resident_select: bool = False,
    query_slot: nl.NkiTensor = None,
    idx_rr_block: int = 0,
    x_tile: nl.NkiTensor = None,
) -> None:
    """
    Execute every stage on every program.

    Both programs run the same code over their own copies: each in-node collective is SBUF to
    SBUF and so lane-local, giving every program the data its MLA token window needs without either
    reading the other's HBM. Only the CP combine, behind the exit's HBM AllToAll, runs on program 0.

    ``resident_select``: an indexer layer builds this rank's MLA tables from its own winners into
    ``selection_carry`` (``ResidentSelect``) and publishes only its share of the selection; the group's
    share layers reuse the carry. Every layer of the group attends ``resident_capacity`` prior keys.

    With ``head_shard`` > 1 the query group spans that many CP groups. Its hidden rows, latents, query
    up-projection and head gather cover all ``T_query`` rows, so each rank streams ``1 / token_group``
    of the query weights. Each rank then keeps its own CP group's ``T_local`` rows (``query_slot``) for
    the cache rows, the indexer and the core, which run on its own sequence over the CP group.
    """
    T_shard, H = residual_rows(x_shard)
    token_group = cp_degree * head_shard
    T_local = T_shard * cp_degree
    T_query = T_shard * token_group
    query_own_start = _query_slot_start(query_slot, T_local) if head_shard > 1 else None
    q_lora_shard, kv_row_shard = wq_a.shape[1], wkv_a.shape[1]
    nh_out = out_absorb_w.shape[1]
    run_indexer = prev_gather_indices is None
    # The whole index-share group attends the resident tables, sized by the capacity.
    if resident_select:
        kernel_assert(
            selection_carry is not None and key_size == cp_degree and idx_rr_block == kv_cache.shape[2],
            f"{_ERROR_PREFIX} the resident select needs a selection carry and the "
            f"indexer keys dealt on the latent's blocks (idx_rr_block={idx_rr_block}, block "
            f"{kv_cache.shape[2]}, key_size={key_size}, cp_degree={cp_degree})",
        )
    resident_cap = resident_capacity(index_topk, key_size) if resident_select else 0
    resident_select = resident_select and run_indexer

    # The norm on the 128-partition residual tile, then back to rows for the gather through this
    # program's own HBM: on the row's own lane it walked the whole row on one partition (~13 us).
    if x_tile is None:
        x_tile = load_lane_residual_lnc2(x_shard, _INPUT_PUBLICATION_RELAY_PIPE_ID)
    normed_tile = rmsnorm_residual(x_tile, input_norm_w, input_norm_eps)
    normed_rows = nl.ndarray(
        (T_shard, H), dtype=x_shard.dtype, buffer=nl.private_hbm, name=unique_name("trn2_normed_rows")
    )
    store_rows(normed_rows, normed_tile)
    x_sb = nl.ndarray((_P_MAX, H), dtype=x_shard.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x_sb[0:T_shard, 0:H], src=normed_rows, dge_mode=nisa.dge_mode.none)
    # SBUF to SBUF, so lane-local: each program gathers its own copy, and consumers load the tile.
    hidden = kernel_sbuf_tile(own_keys, "trn2_hidden", (T_query, H), x_shard.dtype)
    ncc.all_gather(srcs=[x_sb[0:T_shard, 0:H]], dsts=[hidden], replica_group=token_replica_group, collective_dim=0)
    if head_shard > 1 and run_indexer:
        # The indexer keys are this CP group's rows only: an on-chip gather over the CP group gives them
        # in place, without cutting the query group's tile at a runtime offset.
        hidden_own = kernel_sbuf_tile(own_keys, "trn2_hidden_own", (T_local, H), x_shard.dtype)
        ncc.all_gather(srcs=[x_sb[0:T_shard, 0:H]], dsts=[hidden_own], replica_group=cp_replica_group, collective_dim=0)

    pair_sb = nl.ndarray(
        (T_query, q_lora_shard + kv_row_shard),
        dtype=x_shard.dtype,
        buffer=nl.sbuf,
    )
    # The projections land in the SBUF tile the lane-local gather reads: no HBM round trip.
    mla_decode_down_proj(
        hidden_states=hidden,
        wq_a=wq_a,
        wkv_a=wkv_a,
        input_norm_w=None,
        norm_eps=input_norm_eps,
        out_pair_sbuf=pair_sb,
    )
    q_latent, kv_row = _gather_latents_lnc2(pair_sb, token_replica_group, token_group, q_lora_shard)

    # Each program up-projects and absorbs half of the rank's query heads, so the two stream disjoint
    # halves of wq_b and q_absorb_w instead of both streaming all of them.
    n_prgs = len(_LNC_CORES)
    up_cols, heads_own = wq_b.shape[1] // n_prgs, q_absorb_w.shape[0] // n_prgs
    wq_b_own = wq_b[0 : wq_b.shape[0], prg_id * up_cols : (prg_id + 1) * up_cols]
    q_absorb_own = q_absorb_w[
        prg_id * heads_own : (prg_id + 1) * heads_own, 0 : q_absorb_w.shape[1], 0 : q_absorb_w.shape[2]
    ]
    q_absorbed_local, q_pe_local, kv_row_new_flat, q_latent_normed = mla_decode_q_kv_up(
        q_latent=q_latent,
        kv_row=kv_row,
        q_norm_w=q_norm_w,
        kv_norm_w=kv_norm_w,
        wq_b=wq_b_own,
        q_absorb_w=q_absorb_own,
        cos=cos,
        sin=sin,
        num_heads=num_heads,
        qk_nope_head_dim=qk_nope_head_dim,
        qk_rope_head_dim=qk_rope_head_dim,
        kv_lora_rank=kv_lora_rank,
        norm_eps=latent_norm_eps,
        query_in_sbuf=True,
    )
    q_absorbed, q_pe = _gather_absorbed_heads_lnc2(
        q_absorbed_local,
        q_pe_local,
        token_replica_group,
        num_heads,
        qk_rope_head_dim,
        prg_id,
        own_tokens=T_local if head_shard > 1 else 0,
        own_start=query_own_start,
    )

    if head_shard > 1:
        # This CP group's rows of the cache rows the query group projected.
        kv_row_new_flat = own_rows_hbm(kv_row_new_flat, T_local, query_own_start, "trn2_kv_row_new_own")

    if run_indexer:
        idx_q_shard = idx_wq_b.shape[1]
        gather_indices_true, gather_indices_km = run_attention_indexer(
            prg_id=prg_id,
            q_latent_normed=q_latent_normed,
            hidden=hidden_own if head_shard > 1 else hidden,
            query_gather=(token_replica_group, token_group, query_own_start) if head_shard > 1 else None,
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
            idx_mask_add=idx_mask_add,
            key_offset=key_offset,
            key_replica_group=key_replica_group,
            key_size=key_size,
            idx_n_heads=idx_n_heads,
            idx_rope_dim=idx_rope_dim,
            index_topk=index_topk,
            spec=spec,
            idx_norm_eps=idx_norm_eps,
            idx_q_shard=idx_q_shard,
            key_limit=indexer_key_limit,
            cc_state=own_keys,
            resident_select=resident_select,
            idx_rr_block=idx_rr_block,
        )
    else:
        gather_indices_true = prev_gather_indices
        gather_indices_km = prev_positions_km

    # Each program scores its own token pairs. Both outputs stay private to the program that wrote them: the CP combine below runs per
    # program over its own window, so neither core ever reads the other's attention results.
    tok_start, tok_count = _pair_window(T_local, n_prgs, prg_id)
    resident = None
    if resident_select:
        # The window's tables resolve now, while the value exchange runs; the core traces the merge and the
        # keep at its resolve point. Until published, the output only sizes the core's shapes.
        resident, gather_indices_true = gather_indices_true, gather_indices_out.reshape((T_local, index_topk))
        resident.defer_tables(
            selection_carry,
            gather_indices=_selection_view(gather_indices_out, spec, index_topk, resident_cap),
            block_table=block_table,
            positions=positions,
            pos_offset=cp_pos_offset,
            kv_cache=kv_cache,
            kv_lora_rank=kv_lora_rank,
            qk_rope_dim=qk_rope_head_dim,
            num_heads=num_heads,
            dtype=x_shard.dtype,
            cp_degree=cp_degree,
            tok_start=tok_start,
            tok_count=tok_count,
        )
    oproj_tp = num_heads // nh_out
    kernel_assert(oproj_tp != cp_degree, f"{_ERROR_PREFIX} the block exit needs o_proj TP wider than the CP group")
    # The block exit carries the lse inside its AllToAll and each receiver runs the CP combine;
    # the attention core writes straight into the exchange tile.
    ctx_pack = nl.ndarray(
        (_P_MAX, (tok_count + 1) // 2, kv_lora_rank + _LSE_WORDS), dtype=x_shard.dtype, buffer=nl.sbuf
    )
    mla_args = dict(
        q_absorbed=q_absorbed,
        q_pe=q_pe,
        kv_cache=kv_cache,
        kv_row_new=kv_row_new_flat.reshape((1, spec, qk_rope_head_dim + kv_lora_rank)),
        new_slot_mapping=kv_new_slot_mapping,
        gather_indices=_selection_view(gather_indices_true, spec, index_topk, resident_cap),
        positions_km=gather_indices_km,
        pos_offset=cp_pos_offset,
        block_table=block_table,
        positions=positions,
        softmax_scale=softmax_scale,
        kv_scale=kv_scale,
        spec=spec,
        kv_lora_rank=kv_lora_rank,
        cp_degree=cp_degree,
        cp_rank=0,
        tok_start=tok_start,
        tok_count=tok_count,
        # The scatter is whole-step and idempotent, so exactly one program owns it.
        write_kv_cache=prg_id == 0,
        selection_carry=selection_carry,
        ctx_pack=ctx_pack,
        # GpSimd is idle here; on Vector the fills held the queue ~7 us ahead of the query RoPE that the
        # absorbed-head AllGather waits on.
        zero_engine=nisa.engine.gpsimd,
    )
    mla_decode_attention(**mla_args)
    # Both programs publish the identical selection. The layers that reuse it read the published copy
    # back on both programs, and program 1 does not read shared HBM that only program 0 wrote.
    if resident is not None:
        # The rank's share, global positions: the group's share layers attend from the carry, and no
        # trunk consumer needs the global selection (the MTP draft layer runs its own indexer).
        resident.publish(gather_indices_out)
    elif run_indexer:
        _copy_hbm_2d(
            gather_indices_out.reshape((T_local, index_topk)),
            gather_indices_true,
            T_local,
            index_topk,
        )
        if positions_km_out is not None and gather_indices_km is not None:
            # One partition tile: the LNC2 copy bounces through SBUF.
            km_cols = spec * (index_topk // _P_MAX)
            _copy_hbm_2d(
                positions_km_out.reshape((_P_MAX, km_cols)),
                gather_indices_km.reshape((_P_MAX, km_cols)),
                _P_MAX,
                km_cols,
            )

    _core_fence(kv_cache)
    if run_indexer:
        _core_fence(gather_indices_out)
        if positions_km_out is not None:
            _core_fence(positions_km_out)
        _core_fence(idx_k_cache)

    exit_ctx = _pack_context_lnc2(ctx_pack, prg_id, T_local, num_heads, kv_lora_rank)
    _run_block_out_proj(
        prg_id=prg_id,
        attn_out=attn_out,
        ctx=exit_ctx,
        out_absorb_w=out_absorb_w,
        o_proj_w=o_proj_w,
        block_replica_group=oproj_replica_group,
        T_local=T_local,
        oproj_tp=oproj_tp,
        cp_degree=cp_degree,
        nh_out=nh_out,
        latent_dim=kv_lora_rank,
    )


# Public entrypoint


@nki.jit
def glm53_dsa_attention_decode_layer_trn2_kernel(
    x_shard: nl.NkiTensor,
    input_norm_w: nl.NkiTensor,
    wq_a: nl.NkiTensor,
    wkv_a: nl.NkiTensor,
    q_norm_w: nl.NkiTensor,
    kv_norm_w: nl.NkiTensor,
    wq_b: nl.NkiTensor,
    q_absorb_w: nl.NkiTensor,
    out_absorb_w: nl.NkiTensor,
    o_proj_w: nl.NkiTensor,
    cos: nl.NkiTensor,
    sin: nl.NkiTensor,
    idx_wq_b: nl.NkiTensor,
    idx_wk: nl.NkiTensor,
    idx_k_norm_w: nl.NkiTensor,
    idx_k_norm_b: nl.NkiTensor,
    idx_weights_proj: nl.NkiTensor,
    idx_cos: nl.NkiTensor,
    idx_sin: nl.NkiTensor,
    kv_cache: nl.NkiTensor,
    kv_new_slot_mapping: nl.NkiTensor,
    block_table: nl.NkiTensor,
    positions: nl.NkiTensor,
    idx_k_cache: nl.NkiTensor,
    idx_new_slot_mapping: nl.NkiTensor,
    idx_positions: nl.NkiTensor,
    idx_mask_add: nl.NkiTensor,
    key_offset: nl.NkiTensor,
    cp_pos_offset: nl.NkiTensor,
    token_replica_group: ReplicaGroup,
    cp_replica_group: ReplicaGroup,
    key_replica_group: ReplicaGroup,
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
    oproj_replica_group: ReplicaGroup = None,
    prev_gather_indices: nl.NkiTensor = None,
    prev_positions_km: nl.NkiTensor = None,
    selection_carry: SelectionCarry = None,
    indexer_key_limit: int = 0,
    own_keys: AttentionState = None,
    resident_select: bool = False,
    query_slot: nl.NkiTensor = None,
    idx_rr_block: int = 0,
    x_tile: nl.NkiTensor = None,
):
    """Run one frozen GLM5.3 attention rank on Trn2, under a two-program LNC2 launch.

    The 64-rank-per-node LNC2 contract runs at ``T_shard=2`` with CP4 and key4, or ``T_shard=1`` with CP8
    and key8. A CP group holds one sequence of 8 rows.

    Dimensions:
        T_shard: Token rows per logical rank -- 2 at CP4, 1 at CP8.
        T_local: Token rows after CP input gathering, the sequence's 8.
        T_query: Token rows the query path runs, ``T_local * head_shard``: the query group's CP groups'
            rows in order.
        H: Hidden size 6144 in the production topology.

    Args:
        x_shard: Rank-local residual input. Each lane owns a disjoint half of its columns (the nested
            output contract).
        idx_cos, idx_sin, positions, idx_positions, idx_new_slot_mapping: ``T_local`` rows.
            ``kv_new_slot_mapping`` and ``block_table`` have one row.
        kv_cache: The sequence's paged latent pool, through ``block_table``.
        idx_k_cache: [keys, 128], the sequence's slice of keys.
        idx_mask_add: ``indexer_residency_masks`` of the step, or None to build it here.
        prev_gather_indices: Carried selection for a shared-indexer layer, [T_local, index_topk].
        prev_positions_km: The same carried selection key-major; see ``indexer_topk_merge``.
            ``None`` runs the full indexer and publishes a new selection.
        selection_carry: One ``SelectionCarry`` shared by every layer of an index-share group, so
            only the group's first layer derives the MLA selection tables. None builds them per layer.
        indexer_key_limit: A sequence bucket: score only the keys at positions below
            ``indexer_key_limit``, which is exact for a step whose positions all stay below it (see
            ``run_attention_indexer``); 0 scores every key.
        own_keys: The kernel's ``AttentionState`` (the kernel-lifetime collective destinations and
            constant tiles); None allocates them per layer.
        resident_select: Every layer of the index-share group, with ``idx_rr_block`` and one local
            sequence. On an indexer layer each rank keeps its own winners (``indexer_resident``):
            ``selection_carry`` receives the tables, ``gather_indices_out`` holds only this rank's share
            of the selection and ``positions_km_out`` is None. The MLA core attends
            ``resident_capacity`` prior keys per token.
        query_slot: With ``head_shard`` > 1 only: [1, 1] int32, this rank's CP group's position in its
            query group. The query group (``token_replica_group``, ``cp_degree * head_shard`` ranks)
            runs the down projections, the query up-projection and the head gather over all of its CP
            groups' rows; the core, the indexer and the caches run on this CP group's own sequence. The
            per-row inputs are this CP group's ``T_local`` rows, except ``cos`` and ``sin``, which
            cover the query group's rows, CP group by CP group.
        idx_rr_block: 0 when key rank ``r`` holds indexer positions ``[r * keys, (r + 1) * keys)``. Else
            the indexer keys are dealt over the key group in blocks of this many positions, round-robin,
            like the latent cache, so the keys a rank scores are the latent rows it holds: local row
            ``l`` of key rank ``r`` is position ``l + (l // block) * block * (key_size - 1) + r * block``.
            The host lays out ``idx_new_slot_mapping``, the ``idx_positions`` thresholds (the rank's last
            row at or below each query) and ``key_offset`` (``r * block``) to match.
        x_tile: ``x_shard`` as the residual tile both programs already hold
            (``residual_stream`` layout, ``[P_MAX, T_shard, H / P_MAX]``), so the norm reads it from SBUF
            instead of loading the two lanes back from HBM.

    Returns:
        tuple: ``(attn_out, gather_indices_out, positions_km_out, kv_cache, idx_k_cache)`` with
        the same ordering and cache aliases as the baseline attention kernel.

    Notes:
        - Every program runs every stage and the identical collective sequence; the two split the
          MLA token pairs and the output columns, and program 0 alone runs the CP combine.
        - This component returns the attention delta. The caller owns the
          post-attention residual add.
    """
    _, n_prgs, prg_id = get_program_sharding_info()
    run_indexer = prev_gather_indices is None
    kernel_assert(n_prgs == len(_LNC_CORES), f"{_ERROR_PREFIX} requires a one-dimensional LNC2 launch")
    _validate_topology(
        x_shard=x_shard,
        wq_a=wq_a,
        wkv_a=wkv_a,
        idx_wq_b=idx_wq_b,
        idx_wk=idx_wk,
        out_absorb_w=out_absorb_w,
        o_proj_w=o_proj_w,
        positions=positions,
        cos=cos,
        query_slot=query_slot,
        token_replica_group=token_replica_group,
        cp_replica_group=cp_replica_group,
        key_replica_group=key_replica_group,
        oproj_replica_group=oproj_replica_group,
        cp_degree=cp_degree,
        head_shard=head_shard,
        token_shard=token_shard,
        key_size=key_size,
        num_heads=num_heads,
        index_topk=index_topk,
        spec=spec,
        run_indexer=run_indexer,
    )

    T_shard, H = residual_rows(x_shard)
    attn_out = nl.ndarray(
        (T_shard, H),
        dtype=x_shard.dtype,
        buffer=nl.shared_hbm,
        name=unique_name("trn2_attn_layer_out"),
    )
    gather_indices_out = (
        nl.ndarray(
            (1, spec, index_topk),
            dtype=nl.int32,
            buffer=nl.shared_hbm,
            name=unique_name("trn2_gather_indices_out"),
        )
        if run_indexer
        else prev_gather_indices
    )
    # Key-major twin of the selection, carried across the index-share group alongside it so that every
    # layer -- not just the one that runs the indexer -- resolves the prior index from a contiguous read.
    positions_km_out = (
        nl.ndarray(
            (_P_MAX, spec, index_topk // _P_MAX),
            dtype=nl.int32,
            buffer=nl.shared_hbm,
            name=unique_name("trn2_positions_km_out"),
        )
        if run_indexer and not resident_select
        else prev_positions_km
    )

    _run_graph(
        prg_id=prg_id,
        attn_out=attn_out,
        gather_indices_out=gather_indices_out,
        x_shard=x_shard,
        input_norm_w=input_norm_w,
        wq_a=wq_a,
        wkv_a=wkv_a,
        q_norm_w=q_norm_w,
        kv_norm_w=kv_norm_w,
        wq_b=wq_b,
        q_absorb_w=q_absorb_w,
        out_absorb_w=out_absorb_w,
        o_proj_w=o_proj_w,
        cos=cos,
        sin=sin,
        idx_wq_b=idx_wq_b,
        idx_wk=idx_wk,
        idx_k_norm_w=idx_k_norm_w,
        idx_k_norm_b=idx_k_norm_b,
        idx_weights_proj=idx_weights_proj,
        idx_cos=idx_cos,
        idx_sin=idx_sin,
        kv_cache=kv_cache,
        kv_new_slot_mapping=kv_new_slot_mapping,
        block_table=block_table,
        positions=positions,
        idx_k_cache=idx_k_cache,
        idx_new_slot_mapping=idx_new_slot_mapping,
        idx_positions=idx_positions,
        idx_mask_add=idx_mask_add,
        key_offset=key_offset,
        cp_pos_offset=cp_pos_offset,
        token_replica_group=token_replica_group,
        cp_replica_group=cp_replica_group,
        key_replica_group=key_replica_group,
        oproj_replica_group=oproj_replica_group,
        cp_degree=cp_degree,
        head_shard=head_shard,
        key_size=key_size,
        num_heads=num_heads,
        qk_nope_head_dim=qk_nope_head_dim,
        qk_rope_head_dim=qk_rope_head_dim,
        kv_lora_rank=kv_lora_rank,
        idx_n_heads=idx_n_heads,
        idx_rope_dim=idx_rope_dim,
        index_topk=index_topk,
        spec=spec,
        softmax_scale=softmax_scale,
        kv_scale=kv_scale,
        input_norm_eps=input_norm_eps,
        latent_norm_eps=latent_norm_eps,
        idx_norm_eps=idx_norm_eps,
        prev_gather_indices=prev_gather_indices,
        prev_positions_km=prev_positions_km,
        positions_km_out=positions_km_out,
        selection_carry=selection_carry,
        indexer_key_limit=indexer_key_limit,
        own_keys=own_keys,
        resident_select=resident_select,
        query_slot=query_slot,
        idx_rr_block=idx_rr_block,
        x_tile=x_tile,
    )

    # Final ABI fences for shared outputs and cache aliases.
    _core_fence(attn_out)
    _core_fence(kv_cache)
    if run_indexer:
        _core_fence(gather_indices_out)
        _core_fence(idx_k_cache)

    return attn_out, gather_indices_out, positions_km_out, kv_cache, idx_k_cache
