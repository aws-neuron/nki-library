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

"""GLM5.3 MTP draft layer and draft chain, composition tier, at LNC2.

    embed (vocab-sharded) -> enorm/hnorm + eh_proj (column-sharded) -> AllGather
      -> layer-78 attention + residual -> layer-78 MoE + residual -> norm + lm_head -> next token

Layer-tier sibling of ``attention_block.py``: ``core/`` kernels stay collective-free, this file owns the
collectives and replica groups. In the FP8 checkpoint layer 78's experts have the same block-FP8 layout as
layers 3..77, so the block calls the same composers the giga kernel does.

The draft chain follows GLM-5.3's IndexShare + KVShare. Let N-1 be the last position with a target
hidden. MTP_0 runs the block over the sequence's rows (one per target hidden), runs the indexer and writes
the layer-78 caches. MTP_1..K-1 each run one row per sequence that reuses MTP_0's selection for row N-1,
writes no cache, and attends only to cache rows <= N-1 -- never to its own key or an earlier draft's.
Each step carries the previous step's live hidden AFTER ``shared_head.norm`` into its ``hnorm``, as
SGLang's GLM MTP does; carrying it before the norm (vLLM ``deepseek_mtp``) costs about 0.8 tokens
of acceptance length per round.

The verify pass the decode gigakernel wraps around its trunk is in ``mtp_verify.py``, and the row
helpers both use are in ``mtp_rows.py``.

Gotchas, each load-bearing:

* ``embed_vocab_base`` != ``head_vocab_base``. Embedding is sharded over the 8-rank query group and
  ``lm_head`` over the node's 64-rank vocab group, so rank ``r`` holds slice ``r % 8`` of one and
  ``r % 64`` of the other.
* The eh_proj gather CONCATENATES (``collective_dim=1``); the ranks hold disjoint features, not
  partial sums. It cannot be deferred past the block, whose ``input_layernorm`` needs all H.
* ``hidden_replica_group`` is the 8-rank query group: a feature-axis gather is only valid across ranks
  sharing token rows, and the query group owns its sequences' rows. A wider group spans two query
  groups, so it is not a valid group.

A query group owns ``S`` sequences, one at CP8 or two at the CP4 pair (one per CP group), and every
per-sequence tensor holds them sequence-major: ``8 * S`` rows of ``previous_hidden`` and ``next_hidden``,
``S`` rows of ``accepted`` and ``drafts``. Sequence ``s`` of the group is ``token_ids`` rows
``seq_base + 8 s ..``, the slots of ranks ``8 s / T_shard ..`` of the group. At the CP4 pair each draft
step carries one live row per sequence: every slot of a sequence holds its row, so a rank still routes
one row through the MoE.

A CP4 group owns one sequence and each rank two of its slots. Both programs run every MTP-only
stage (embed, prologue, head, accept) whole on their own lane: each collective there is SBUF to SBUF and
so lane-local, and neither program reads HBM only the other wrote. The layer-78 block runs the LNC2
attention and MoE layers, whose residual is shared-HBM rows with each program owning a column half.
"""

from typing import NamedTuple

import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl
from nki.collectives import ReplicaGroup

from ...core.attention.mla_tkg.mla_decode_attention import SelectionCarry
from ...core.mtp_embed.mtp_embed_gather import glm53_mtp_embed_gather
from ...core.mtp_prologue.mtp_prologue import mtp_prologue
from ...core.mtp_tail.mtp_greedy_tail import glm53_mtp_greedy_tail
from ...core.utils.kernel_assert import kernel_assert
from ...core.utils.trace_names import unique_name
from .attention_block import glm53_dsa_attention_decode_layer_trn2_kernel
from .attention_indexer import indexer_residency_masks
from .moe_block import HierarchicalMoeExchange, glm53_moe_decode_layer_hierarchical_lnc2
from .mtp_rows import (
    gather_head_rows,
    int32_constant,
    live_row_indices,
    repeat_row_lnc2,
    repeat_rows,
    rms_norm_rows,
    select_row_copies,
    select_rows,
    sequence_first_rows,
    shift_positions,
)
from .residual_stream import residual_add

_ERROR_PREFIX = "[GLM5.3 MTP Draft Layer]"
_PROLOGUE_RELAY_PIPE_ID = 17
"""LNC2 sendrecv pipe for the two programs' eh_proj column halves."""


@nki.jit
def glm53_mtp_draft_prologue_trn2_kernel(
    token_ids: nl.NkiTensor,
    embed_table: nl.NkiTensor,
    vocab_base: nl.NkiTensor,
    seq_base: nl.NkiTensor,
    previous_hidden: nl.NkiTensor,
    positions: nl.NkiTensor,
    enorm_weights: nl.NkiTensor,
    hnorm_weights: nl.NkiTensor,
    eh_proj_weights: nl.NkiTensor,
    embed_replica_group: ReplicaGroup,
    hidden_replica_group: ReplicaGroup,
    num_rows: int = 1,
    eps: float = 1e-5,
    output_dtype: nki.dtype = None,
) -> nl.NkiTensor:
    """
    Embed the query group's tokens and project them to the layer-78 block's input rows.

    T = rows to embed (8 S at MTP_0, S at a later draft step), H = 6144, H_out = H / N (768 at
    N = 8), V_s = V / W (19360 at W = 8).

    Args:
        token_ids (nl.NkiTensor): [T_all, 1] int32 @ HBM, replicated across the group.
        embed_table (nl.NkiTensor): [V_s, H] @ HBM, this rank's ``embed_tokens`` slice.
        vocab_base (nl.NkiTensor): [1, 1] int32 @ HBM, global id of this rank's row 0. A TENSOR: one
            NEFF is traced from rank 0 and shipped to all 128, so an int folds to rank 0's value.
        seq_base (nl.NkiTensor): [1, 1] int32 @ HBM, first ``token_ids`` row this rank wants. Ditto.
        previous_hidden (nl.NkiTensor): [T, H] @ HBM, the carried hidden after its final norm
            (``model.norm`` at MTP_0, ``shared_head.norm`` at a later step).
        positions (nl.NkiTensor): [T, 1] int32 @ HBM, tested only against zero.
        enorm_weights (nl.NkiTensor): [1, H] @ HBM.
        hnorm_weights (nl.NkiTensor): [1, H] @ HBM.
        eh_proj_weights (nl.NkiTensor): [2H, H_out] @ HBM, transposed and column-sharded; ``H_out``
            sets the degree, which must match ``hidden_replica_group``.
        embed_replica_group (ReplicaGroup): the W ranks holding the vocab (the query group).
        hidden_replica_group (ReplicaGroup): the N ranks holding the eh_proj columns AND sharing this
            rank's token rows (the query group).
        num_rows (int): T.
        eps (float): RMSNorm epsilon for both norms.
        output_dtype (nki.dtype): defaults to ``previous_hidden``'s.

    Returns:
        nl.NkiTensor: [T, H] @ shared HBM, identical across ``hidden_replica_group``.
    """

    io_dtype = previous_hidden.dtype
    if output_dtype is None:
        output_dtype = io_dtype

    T = num_rows
    H = previous_hidden.shape[1]
    H_out = eh_proj_weights.shape[1]
    degree = H // H_out
    _validate_draft_prologue(previous_hidden, hidden_replica_group, T, H, H_out, degree)

    # io_dtype, not output_dtype: the embedding feeds enorm, not the result.
    embeds = glm53_mtp_embed_gather(
        token_ids=token_ids,
        embed_table=embed_table,
        vocab_base=vocab_base,
        seq_base=seq_base,
        embed_replica_group=embed_replica_group,
        num_rows=T,
        output_dtype=io_dtype,
    )

    x_local = mtp_prologue(
        inputs_embeds=embeds,
        previous_hidden=previous_hidden,
        positions=positions,
        enorm_weights=enorm_weights,
        hnorm_weights=hnorm_weights,
        eh_proj_weights=eh_proj_weights,
        eps=eps,
        output_dtype=output_dtype,
    )

    # Named by shape: the backend pairs the two programs' shared tensors by name.
    out = nl.ndarray((T, H), dtype=output_dtype, buffer=nl.shared_hbm, name=unique_name(f"mtp_draft_rows{T}"))
    _all_gather_columns_lnc2(out, x_local, hidden_replica_group, T, H_out, degree)
    return out


class _BlockOutputs(NamedTuple):
    """One draft step's results. ``logits`` is None unless the head emitted it."""

    tokens: nl.NkiTensor
    logits: nl.NkiTensor
    all_hidden: nl.NkiTensor
    selection: nl.NkiTensor
    kv_cache: nl.NkiTensor
    idx_k_cache: nl.NkiTensor


def run_draft_chain(
    *,
    token_ids,
    embed_table,
    embed_vocab_base,
    seq_base,
    previous_hidden,
    mtp_positions,
    slot_index,
    enorm_weights,
    hnorm_weights,
    eh_proj_weights,
    accepted,
    step_cos,
    step_sin,
    embed_replica_group,
    hidden_replica_group,
    num_drafts,
    emit_step_outputs,
    **block_args,
) -> tuple:
    """The MTP draft chain: MTP_0 over the query group's rows, then ``num_drafts - 1`` KVShare steps.

    The ``mtp_*`` inputs of ``glm53_decode_giga_kernel`` without the prefix; ``block_args`` are
    ``_draft_block``'s, plus ``ep_size`` for the steps' one-row MoE exchange.
    """

    spec = block_args["spec"]
    index_topk = block_args["index_topk"]
    group_rows, H = previous_hidden.shape
    num_seqs = group_rows // spec
    # The group is the query group: with paired CP groups (head_shard > 1) its rows are both CP groups'
    # sequences, and the attention's per-row inputs and selection are this rank's CP group's alone.
    head_shard = block_args["head_shard"]
    t_shard = group_rows // (block_args["cp_degree"] * head_shard)
    own_rows, own_seqs = group_rows // head_shard, num_seqs // head_shard
    head_rows = len(block_args["vocab_replica_group"]._value[0]) * t_shard
    v_s = block_args["lm_head_weight_t"].shape[1]
    _validate_draft_chain(accepted, step_cos, step_sin, block_args["cos"], num_drafts, spec, num_seqs)
    block_args["emit_logits"] = emit_step_outputs
    ep_size = block_args.pop("ep_size")

    prologue_args = {
        "embed_table": embed_table,
        "vocab_base": embed_vocab_base,
        "enorm_weights": enorm_weights,
        "hnorm_weights": hnorm_weights,
        "eh_proj_weights": eh_proj_weights,
        "embed_replica_group": embed_replica_group,
        "hidden_replica_group": hidden_replica_group,
        "eps": block_args["rms_norm_eps"],
    }

    drafts = nl.ndarray((num_seqs, num_drafts), dtype=nl.uint32, buffer=nl.shared_hbm, name=unique_name("mtp_drafts"))
    step_logits = None
    step_hidden = None
    if emit_step_outputs:
        step_logits = nl.ndarray(
            (num_drafts, head_rows, v_s), dtype=nl.float32, buffer=nl.shared_hbm, name=unique_name("mtp_step_logits")
        )
        step_hidden = nl.ndarray(
            (num_drafts, head_rows, H), dtype=nl.bfloat16, buffer=nl.shared_hbm, name=unique_name("mtp_step_hidden")
        )

    # ---- MTP_0: every target row, the indexer, both cache writes ----
    x_seq = glm53_mtp_draft_prologue_trn2_kernel(
        token_ids=token_ids,
        seq_base=seq_base,
        previous_hidden=previous_hidden,
        positions=mtp_positions,
        num_rows=group_rows,
        **prologue_args,
    )
    first = _draft_block(
        x_shard=select_rows(x_seq, slot_index, "mtp_block_rows", count=t_shard), prev_gather_indices=None, **block_args
    )

    # Head outputs are in rank order, so sequence s's live row is seq_base + spec * s + accepted[s].
    live_rows = live_row_indices(seq_base, accepted, spec)
    tokens = _record_step(drafts, step_logits, step_hidden, first, live_rows, 0)

    # ---- MTP_1..: KVShare. Everything below is invariant across the steps ----
    own_accepted = accepted
    if head_shard > 1:
        own_accepted = select_rows(accepted, block_args["query_slot"], "mtp_own_accepted")
    carried_args = dict(block_args)
    carried_args.update(
        {
            # Each sequence's live-row selection on every one of its slots. It holds only positions
            # <= N - 1, so these steps see exactly the keys MTP_0's live row did and none of MTP_0's
            # later (dead) rows.
            "prev_gather_indices": select_row_copies(
                first.selection.reshape((own_rows, index_topk)),
                live_row_indices(None, own_accepted, spec),
                spec,
                "mtp_step_selection",
            ),
            # Negative slots skip the write: the steps add nothing to the cache.
            "kv_new_slot_mapping": int32_constant((own_seqs, spec), -1, "mtp_no_cache_write"),
            # Masking positions only. Shifted past every selected key so all of them pass the causal
            # test and none is classified as a current-step sibling, which would attend to this
            # step's own key. RoPE comes from step_cos/step_sin, not from these.
            "positions": shift_positions(block_args["positions"], spec),
            "kv_cache": first.kv_cache,
            "idx_wq_b": None,
            "idx_wk": None,
            "idx_k_norm_w": None,
            "idx_k_norm_b": None,
            "idx_weights_proj": None,
            "idx_cos": None,
            "idx_sin": None,
            "idx_k_cache": None,
            "idx_new_slot_mapping": None,
            "idx_positions": None,
            "key_offset": None,
            # Every step attends over the same carried selection at the same positions, so the first
            # of them builds the MLA selection tables and the rest reuse them.
            "selection_carry": SelectionCarry(),
            # One live row per sequence, copied into all of its slots, and a rank's slots all
            # belong to one sequence: route only one per rank, through an exchange sized for one row.
            "unique_rows": True,
            "moe_exchange": HierarchicalMoeExchange(ep_size, 1, H, block_args["router_weights"].shape[-1]),
        }
    )
    # A step's query sits at N - 1 + k >= 1, so its embedding is never position-0 masked.
    nonzero_position = int32_constant((num_seqs, 1), 1, "mtp_step_position")
    step_seq_base = int32_constant((1, 1), 0, "mtp_step_seq_base")
    hidden = _carried_hidden(first, live_rows, block_args)
    # Every slot of a sequence carries the same row; its slot 0 is the canonical one.
    canonical_rows = sequence_first_rows(seq_base, num_seqs, spec)

    for step in range(1, num_drafts):
        x_rows = glm53_mtp_draft_prologue_trn2_kernel(
            token_ids=tokens,
            seq_base=step_seq_base,
            previous_hidden=hidden,
            positions=nonzero_position,
            num_rows=num_seqs,
            **prologue_args,
        )
        if num_seqs > 1:
            # Each sequence's row on every one of its slots, then this rank's slots of them.
            x_shard = select_rows(
                repeat_rows(x_rows, spec, "mtp_step_group_rows"), slot_index, "mtp_block_rows", count=t_shard
            )
        else:
            kernel_assert(t_shard == 1, f"{_ERROR_PREFIX} a lone query-group sequence holds one row per rank")
            x_shard = x_rows
        carried_args["cos"] = step_cos[step - 1]
        carried_args["sin"] = step_sin[step - 1]
        out = _draft_block(x_shard=x_shard, **carried_args)
        tokens = _record_step(drafts, step_logits, step_hidden, out, canonical_rows, step)
        hidden = _carried_hidden(out, canonical_rows, block_args)

    if emit_step_outputs:
        return drafts, step_logits, step_hidden, first.kv_cache, first.idx_k_cache
    return drafts, first.kv_cache, first.idx_k_cache


def _carried_hidden(out: _BlockOutputs, live_rows: list, block_args: dict) -> nl.NkiTensor:
    """Each sequence's live-row hidden after ``shared_head.norm``, [S, H]: what the next draft step's
    ``hnorm`` takes."""
    return rms_norm_rows(
        out.all_hidden, live_rows, 1, block_args["shared_head_norm_w"], block_args["rms_norm_eps"], "mtp_carried_hidden"
    )


def _draft_block(
    *,
    x_shard,
    positions,
    input_norm_w,
    wq_a,
    wkv_a,
    q_norm_w,
    kv_norm_w,
    wq_b,
    q_absorb_w,
    out_absorb_w,
    o_proj_w,
    cos,
    sin,
    idx_wq_b,
    idx_wk,
    idx_k_norm_w,
    idx_k_norm_b,
    idx_weights_proj,
    idx_cos,
    idx_sin,
    kv_cache,
    kv_new_slot_mapping,
    block_table,
    idx_k_cache,
    idx_new_slot_mapping,
    idx_positions,
    key_offset,
    cp_pos_offset,
    prev_gather_indices,
    gamma,
    router_weights,
    router_bias,
    routed_gate_up_weights,
    routed_gate_up_weights_scale,
    routed_down_weights,
    routed_down_weights_scale,
    shared_gate_up_weights,
    shared_gate_up_weights_scale,
    shared_down_weights,
    shared_down_weights_scale,
    rank_id,
    shared_head_norm_w,
    lm_head_weight_t,
    head_vocab_base,
    token_replica_group,
    cp_replica_group,
    key_replica_group,
    oproj_replica_group,
    vocab_replica_group,
    cp_degree,
    head_shard,
    token_shard,
    key_size,
    num_heads,
    qk_nope_head_dim,
    qk_rope_head_dim,
    kv_lora_rank,
    idx_n_heads,
    idx_rope_dim,
    index_topk,
    spec,
    softmax_scale,
    kv_scale,
    top_k,
    routed_scaling_factor,
    vocab_size,
    rms_norm_eps,
    latent_norm_eps,
    idx_norm_eps,
    emit_logits,
    moe_exchange,
    selection_carry=None,
    unique_rows=False,
    indexer_key_limit=0,
    query_slot=None,
) -> _BlockOutputs:
    """Layer-78 attention + MoE on this rank's slots, then the vocab-parallel head over every slot.

    ``prev_gather_indices`` None runs the indexer and publishes a new selection; otherwise the indexer
    tensors must be None and the carried selection is attended as-is. ``indexer_key_limit`` bounds the
    indexer scan as in ``glm53_dsa_attention_decode_layer_trn2_kernel``. ``moe_exchange`` is the dense
    two-level MoE's; ``unique_rows`` says every row of a rank is the same row, so only the first is
    routed, and ``moe_exchange`` must be sized for one row. Each per-row tensor holds
    ``spec`` rows per local sequence, sequence-major. ``query_slot`` is the attention kernel's, for CP
    groups that pair into query groups (``head_shard`` > 1).
    """

    rows, H = x_shard.shape
    # The indexer keys are dealt on the latent cache's blocks.
    idx_rr_block = kv_cache.shape[2]

    # Built in-kernel exactly as the giga does: it depends only on idx_positions and the key slice.
    idx_mask_add = None
    if prev_gather_indices is None:
        idx_mask_add = indexer_residency_masks(idx_positions, idx_k_cache, spec, idx_new_slot_mapping, idx_rr_block)

    # The drafts occupy real spec slots, so the current-sibling mask is live here in a way it never is
    # in a single-token replay.
    residual = x_shard
    attn_out, selection, _selection_km, kv_cache_out, idx_cache_out = glm53_dsa_attention_decode_layer_trn2_kernel(
        x_shard=residual,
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
        token_shard=token_shard,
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
        input_norm_eps=rms_norm_eps,
        latent_norm_eps=latent_norm_eps,
        idx_norm_eps=idx_norm_eps,
        prev_gather_indices=prev_gather_indices,
        selection_carry=selection_carry,
        indexer_key_limit=indexer_key_limit,
        query_slot=query_slot,
        idx_rr_block=idx_rr_block,
    )
    residual = residual_add(residual, attn_out, "mtp_attn_residual")

    moe_inputs = {
        "x_shard": residual,
        "gamma": gamma,
        "router_weights": router_weights,
        "router_bias": router_bias,
        "routed_gate_up_weights": routed_gate_up_weights.view(nl.float8_e4m3),
        "routed_gate_up_weights_scale": routed_gate_up_weights_scale,
        "routed_down_weights": routed_down_weights.view(nl.float8_e4m3),
        "routed_down_weights_scale": routed_down_weights_scale,
        "shared_gate_up_weights": shared_gate_up_weights.view(nl.float8_e4m3),
        "shared_gate_up_weights_scale": shared_gate_up_weights_scale,
        "shared_down_weights": shared_down_weights.view(nl.float8_e4m3),
        "shared_down_weights_scale": shared_down_weights_scale,
        "rank_id": rank_id,
        "top_k": top_k,
        "eps": rms_norm_eps,
        "routed_scaling_factor": routed_scaling_factor,
    }
    if unique_rows:
        # Every row of this rank is the same row: route one through an exchange sized for one row.
        moe_inputs["x_shard"] = residual[0:1, 0:H]
        moe_row = glm53_moe_decode_layer_hierarchical_lnc2(**moe_inputs, exchange=moe_exchange)
        moe_out = repeat_row_lnc2(moe_row, rows, "mtp_moe_rows")
    else:
        moe_out = glm53_moe_decode_layer_hierarchical_lnc2(**moe_inputs, exchange=moe_exchange)

    hidden = residual_add(residual, moe_out, "mtp_moe_residual")

    # The head holds a vocab slice and so needs EVERY slot's row: gather [rows, H] -> [R * rows, H].
    all_hidden = gather_head_rows(hidden, vocab_replica_group, rows, H)

    # shared_head.norm, not model.norm: this is layer 78's own final norm, and lm_head is tied to it.
    head = glm53_mtp_greedy_tail(
        hidden_states=all_hidden,
        gamma=shared_head_norm_w,
        lm_head_weight_t=lm_head_weight_t,
        vocab_base=head_vocab_base,
        vocab_replica_group=vocab_replica_group,
        vocab_size=vocab_size,
        eps=rms_norm_eps,
        emit_logits=emit_logits,
    )
    logits = head[0] if emit_logits else None
    tokens = head[1] if emit_logits else head[0]
    return _BlockOutputs(
        tokens=tokens,
        logits=logits,
        all_hidden=all_hidden,
        selection=selection,
        kv_cache=kv_cache_out,
        idx_k_cache=idx_cache_out,
    )


def _record_step(
    drafts: nl.NkiTensor,
    step_logits: nl.NkiTensor,
    step_hidden: nl.NkiTensor,
    out: _BlockOutputs,
    live_rows: list,
    step: int,
) -> nl.NkiTensor:
    """Store each sequence's draft for ``step`` and, when gating, the step's head outputs.

    Returns:
        nl.NkiTensor: [S, 1] uint32 @ shared HBM, the drafts, the next step's token ids.
    """
    num_seqs = len(live_rows)
    step_tokens = select_row_copies(out.tokens, live_rows, 1, "mtp_draft_tokens")
    nisa.dma_copy(dst=drafts[0:num_seqs, step : step + 1], src=step_tokens[0:num_seqs, 0:1])
    if step_logits is not None:
        rows, v_s = out.logits.shape
        H = out.all_hidden.shape[1]
        # Each program wrote, and so copies, its own half of the shard's columns.
        cols = v_s // 2
        col0 = nl.program_id(0) * cols
        nisa.dma_copy(dst=step_logits[step, 0:rows, col0 : col0 + cols], src=out.logits[0:rows, col0 : col0 + cols])
        nisa.dma_copy(dst=step_hidden[step, 0:rows, 0:H], src=out.all_hidden[0:rows, 0:H])
    return step_tokens


def _all_gather_columns_lnc2(
    out: nl.NkiTensor,
    src: nl.NkiTensor,
    group: ReplicaGroup,
    T: int,
    H_out: int,
    degree: int,
) -> None:
    """Concatenate every rank's eh_proj columns into ``out`` [T, H], in group order, when each program
    computed half of ``src``'s columns.

    Each lane gathers its halves from the group over SBUF, the programs swap what they gathered, and
    both write the whole ``out``.
    """
    half = H_out // 2
    pid = nl.program_id(0)
    own_sb = nl.ndarray((T, half), dtype=src.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=own_sb[0:T, 0:half], src=src[0:T, pid * half : (pid + 1) * half])
    own_all = nl.ndarray((T, degree * half), dtype=src.dtype, buffer=nl.sbuf)
    ncc.all_gather(srcs=[own_sb], dsts=[own_all], replica_group=group, collective_dim=1)
    peer_all = nl.ndarray((T, degree * half), dtype=src.dtype, buffer=nl.sbuf)
    peer_program = 1 - pid
    nisa.sendrecv(
        src=own_all,
        dst=peer_all,
        send_to_rank=peer_program,
        recv_from_rank=peer_program,
        pipe_id=_PROLOGUE_RELAY_PIPE_ID,
    )
    full = nl.ndarray((T, degree * H_out), dtype=src.dtype, buffer=nl.sbuf)
    for q in range(degree):
        for program, gathered in ((pid, own_all), (peer_program, peer_all)):
            start = q * H_out + program * half
            nisa.tensor_copy(dst=full[0:T, start : start + half], src=gathered[0:T, q * half : (q + 1) * half])
    nisa.dma_copy(dst=out[0:T, 0 : degree * H_out], src=full[0:T, 0 : degree * H_out])


def _validate_draft_prologue(
    previous_hidden: nl.NkiTensor,
    hidden_replica_group: ReplicaGroup,
    T: int,
    H: int,
    H_out: int,
    degree: int,
) -> None:
    """Rejects the launches and shardings this composition does not handle."""

    kernel_assert(
        nl.program_ndim() == 1 and nl.num_programs(axes=0) == 2,
        f"{_ERROR_PREFIX} runs as a one-dimensional LNC2 launch of two programs",
    )
    kernel_assert(
        nisa.get_nc_version() == nisa.nc_version.gen3,
        f"{_ERROR_PREFIX} only supports Trn2 (gen3) but got {nisa.get_nc_version()=}",
    )
    kernel_assert(
        previous_hidden.shape == (T, H),
        f"{_ERROR_PREFIX} previous_hidden must be ({T}, {H}), got {previous_hidden.shape}",
    )
    # A ragged shard would make the gathered width disagree with H, so the block's norm would run over
    # the wrong feature count.
    kernel_assert(
        H_out * degree == H,
        f"{_ERROR_PREFIX} eh_proj column count {H_out} must divide H={H} evenly, got degree={degree}",
    )
    # Indexed, not a comprehension: the tracer parses a restricted Python subset and rejects set or
    # generator expressions in a kernel body with "unsupported expression".
    # ReplicaGroup exposes its rank lists only as its ``_value`` dataclass field.
    group_size = len(hidden_replica_group._value[0])
    kernel_assert(
        degree > 1,
        f"{_ERROR_PREFIX} eh_proj must be column-sharded over the hidden group, got H_out = H = {H}",
    )
    kernel_assert(
        group_size == degree,
        f"{_ERROR_PREFIX} hidden_replica_group must have {degree} ranks per group to match the "
        f"eh_proj column shard (H={H}, H_out={H_out}), got {group_size}",
    )


def _validate_draft_chain(
    accepted: nl.NkiTensor,
    step_cos: nl.NkiTensor,
    step_sin: nl.NkiTensor,
    cos: nl.NkiTensor,
    num_drafts: int,
    spec: int,
    num_seqs: int,
) -> None:
    """Rejects chain lengths and per-step RoPE tables that do not match."""

    # The verify pass fills every spec slot: the committed token plus the drafts.
    kernel_assert(
        num_drafts == spec - 1,
        f"{_ERROR_PREFIX} num_drafts must be spec - 1 = {spec - 1}, got {num_drafts}",
    )
    kernel_assert(
        accepted.shape == (num_seqs, 1) and accepted.dtype == nl.int32,
        f"{_ERROR_PREFIX} accepted must be a ({num_seqs}, 1) int32 tensor, got {accepted.shape} {accepted.dtype}",
    )
    kernel_assert(
        cos.shape[0] == num_seqs * spec,
        f"{_ERROR_PREFIX} cos must hold {spec} rows for each of {num_seqs} sequences, got {cos.shape}",
    )
    expected = (num_drafts - 1, cos.shape[0], cos.shape[1])
    kernel_assert(
        step_cos.shape == expected and step_sin.shape == expected,
        f"{_ERROR_PREFIX} step_cos/step_sin must be {expected}, got {step_cos.shape} / {step_sin.shape}",
    )


__all__ = [
    "glm53_mtp_draft_prologue_trn2_kernel",
    "run_draft_chain",
]
