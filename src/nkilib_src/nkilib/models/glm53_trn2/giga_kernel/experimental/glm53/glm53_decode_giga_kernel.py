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

"""The GLM-5.2/5.3 Trn2 decode gigakernel: LNC2 on two Trn2 nodes, at CP8 or as CP4 chip pairs.

Model layers 0..2 use the bf16 dense layer, whose output already owns the MLP residual. Model layers 3..77
use the dense two-level block-FP8 MoE, which adds the residual itself.

Expert payloads cross the ABI as raw ``uint8`` Trn2 E4M3 bytes with the checkpoint's fp32 128x128 block
scales. The payload stack is reinterpreted as ``nl.float8_e4m3`` before a layer is selected, without a copy.

The trace-time ``enable_mtp`` flag turns one call into a speculative round: layer-78 MTP drafts, the full
stack verifying them, then the greedy head and accept (``mtp_block.py``). Off, the traced graph is the plain
decode step.
"""

import nki
import nki.isa as nisa
import nki.language as nl
from nki.collectives import ReplicaGroup

from ...core.attention.mla_tkg.mla_decode_attention import SelectionCarry
from ...core.utils.kernel_assert import kernel_assert
from ...core.utils.trace_names import reset_trace_names, unique_name
from .attention_block import glm53_dsa_attention_decode_layer_trn2_kernel
from .attention_indexer import indexer_residency_masks
from .attention_state import AttentionState
from .dense_block import glm53_dense_decode_layer_tp_bf16_trn2_kernel
from .glm53_decode_giga_kernel_config import (
    HIDDEN_SIZE,
    INDEX_TOPK,
    MTP_NUM_DRAFTS,
    NUM_EXPERTS,
    SPEC,
    layer_plan,
    lnc2_token_topology,
    num_full_layers,
    selected_lnc2_world_size,
)
from .glm53_decode_giga_kernel_validation import (
    validate_exact_replica_groups,
    validate_frozen_scalar_topology,
    validate_frozen_tensor_abi,
    validate_frozen_window,
    validate_mtp_round,
)
from .moe_block import HierarchicalMoeExchange, glm53_moe_decode_layer_hierarchical_lnc2
from .mtp_block import run_draft_chain
from .mtp_verify import mtp_verify_entry, mtp_verify_head
from .residual_stream import residual_add

_ERROR_PREFIX = "[GLM5.3 Decode Giga Kernel]"
_LNC_CORES = (0, 1)


def _query_slot(rank_id: nl.NkiTensor, cp_degree: int, head_shard: int) -> nl.NkiTensor:
    """``(rank // cp_degree) % head_shard`` as a [1, 1] uint32 SBUF value: the rank's CP group's position
    in its query group (see ``lnc2_head_shard``)."""
    kernel_assert(
        cp_degree & (cp_degree - 1) == 0 and head_shard & (head_shard - 1) == 0,
        f"{_ERROR_PREFIX} CP degree and head shard must be powers of two",
    )
    rank_sb = nl.ndarray((1, 1), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.dma_copy(dst=rank_sb, src=rank_id[0:1, 0:1])
    slot = nl.ndarray((1, 1), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=slot,
        data=rank_sb,
        op0=nl.right_shift,
        operand0=cp_degree.bit_length() - 1,
        op1=nl.bitwise_and,
        operand1=head_shard - 1,
    )
    return slot


# Residual and output publication


def _publish_output_lnc2(
    dst: nl.NkiTensor,
    src: nl.NkiTensor,
) -> None:
    """Publish a BF16 residual stream through disjoint LNC-owned H/2 slices."""
    program_id = nl.program_id(0)
    width_per_program = HIDDEN_SIZE // len(_LNC_CORES)
    owned_start = program_id * width_per_program
    owned_end = owned_start + width_per_program
    output_sb = nl.ndarray(
        (src.shape[0], width_per_program),
        dtype=nl.bfloat16,
        buffer=nl.sbuf,
    )
    nisa.dma_copy(
        dst=output_sb,
        src=src.slice(dim=1, start=owned_start, end=owned_end),
    )
    nisa.dma_copy(
        dst=dst.slice(dim=1, start=owned_start, end=owned_end),
        src=output_sb,
    )
    nisa.core_barrier(data=dst, cores=_LNC_CORES)


# Public entrypoint


@nki.jit
def glm53_decode_giga_kernel(
    x_shard: nl.NkiTensor,
    input_norm_w_all: nl.NkiTensor,
    wq_a_all: nl.NkiTensor,
    wkv_a_all: nl.NkiTensor,
    q_norm_w_all: nl.NkiTensor,
    kv_norm_w_all: nl.NkiTensor,
    wq_b_all: nl.NkiTensor,
    q_absorb_w_all: nl.NkiTensor,
    out_absorb_w_all: nl.NkiTensor,
    o_proj_w_all: nl.NkiTensor,
    cos: nl.NkiTensor,
    sin: nl.NkiTensor,
    idx_wq_b_all: nl.NkiTensor,
    idx_wk_all: nl.NkiTensor,
    idx_k_norm_w_all: nl.NkiTensor,
    idx_k_norm_b_all: nl.NkiTensor,
    idx_weights_proj_all: nl.NkiTensor,
    idx_cos: nl.NkiTensor,
    idx_sin: nl.NkiTensor,
    kv_cache_all: nl.NkiTensor,
    idx_k_cache_all: nl.NkiTensor,
    kv_new_slot_mapping: nl.NkiTensor,
    block_table: nl.NkiTensor,
    positions: nl.NkiTensor,
    idx_new_slot_mapping: nl.NkiTensor,
    idx_positions: nl.NkiTensor,
    key_offset: nl.NkiTensor,
    cp_pos_offset: nl.NkiTensor,
    gamma_all: nl.NkiTensor,
    router_weights_all: nl.NkiTensor,
    router_bias_all: nl.NkiTensor,
    routed_gate_up_weights_all: nl.NkiTensor,
    routed_gate_up_weights_scale_all: nl.NkiTensor,
    routed_down_weights_all: nl.NkiTensor,
    routed_down_weights_scale_all: nl.NkiTensor,
    shared_gate_up_weights_all: nl.NkiTensor,
    shared_gate_up_weights_scale_all: nl.NkiTensor,
    shared_down_weights_all: nl.NkiTensor,
    shared_down_weights_scale_all: nl.NkiTensor,
    dense_gamma_all: nl.NkiTensor,
    dense_gate_weights_all: nl.NkiTensor,
    dense_up_weights_all: nl.NkiTensor,
    dense_down_weights_all: nl.NkiTensor,
    rank_id: nl.NkiTensor,
    token_replica_group: ReplicaGroup,
    cp_replica_group: ReplicaGroup,
    key_replica_group: ReplicaGroup,
    oproj_replica_group: ReplicaGroup,
    tp_replica_group: ReplicaGroup,
    num_layers: int,
    layer_offset: int,
    index_share_period: int,
    index_skip_topk_offset: int,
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
    rms_norm_eps: float,
    latent_norm_eps: float,
    idx_norm_eps: float,
    ep_size: int,
    top_k: int,
    routed_scaling_factor: float,
    prev_gather_indices: nl.NkiTensor = None,
    indexer_key_limit: int = 0,
    # ---- speculative decode (enable_mtp only) ----
    enable_mtp: bool = False,
    emit_mtp_logits: bool = False,
    mtp_token_ids: nl.NkiTensor = None,
    mtp_previous_hidden: nl.NkiTensor = None,
    mtp_accepted: nl.NkiTensor = None,
    mtp_forced_drafts: nl.NkiTensor = None,
    mtp_force_drafts: nl.NkiTensor = None,
    mtp_seq_base: nl.NkiTensor = None,
    mtp_slot_index: nl.NkiTensor = None,
    mtp_row_positions: nl.NkiTensor = None,
    mtp_step_cos: nl.NkiTensor = None,
    mtp_step_sin: nl.NkiTensor = None,
    mtp_positions: nl.NkiTensor = None,
    mtp_cos: nl.NkiTensor = None,
    mtp_sin: nl.NkiTensor = None,
    mtp_idx_cos: nl.NkiTensor = None,
    mtp_idx_sin: nl.NkiTensor = None,
    mtp_kv_new_slot_mapping: nl.NkiTensor = None,
    mtp_idx_new_slot_mapping: nl.NkiTensor = None,
    mtp_idx_positions: nl.NkiTensor = None,
    mtp_kv_cache: nl.NkiTensor = None,
    mtp_idx_k_cache: nl.NkiTensor = None,
    mtp_enorm_w: nl.NkiTensor = None,
    mtp_hnorm_w: nl.NkiTensor = None,
    mtp_eh_proj_w: nl.NkiTensor = None,
    mtp_input_norm_w: nl.NkiTensor = None,
    mtp_wq_a: nl.NkiTensor = None,
    mtp_wkv_a: nl.NkiTensor = None,
    mtp_q_norm_w: nl.NkiTensor = None,
    mtp_kv_norm_w: nl.NkiTensor = None,
    mtp_wq_b: nl.NkiTensor = None,
    mtp_q_absorb_w: nl.NkiTensor = None,
    mtp_out_absorb_w: nl.NkiTensor = None,
    mtp_o_proj_w: nl.NkiTensor = None,
    mtp_idx_wq_b: nl.NkiTensor = None,
    mtp_idx_wk: nl.NkiTensor = None,
    mtp_idx_k_norm_w: nl.NkiTensor = None,
    mtp_idx_k_norm_b: nl.NkiTensor = None,
    mtp_idx_weights_proj: nl.NkiTensor = None,
    mtp_gamma: nl.NkiTensor = None,
    mtp_router_weights: nl.NkiTensor = None,
    mtp_router_bias: nl.NkiTensor = None,
    mtp_routed_gate_up_weights: nl.NkiTensor = None,
    mtp_routed_gate_up_weights_scale: nl.NkiTensor = None,
    mtp_routed_down_weights: nl.NkiTensor = None,
    mtp_routed_down_weights_scale: nl.NkiTensor = None,
    mtp_shared_gate_up_weights: nl.NkiTensor = None,
    mtp_shared_gate_up_weights_scale: nl.NkiTensor = None,
    mtp_shared_down_weights: nl.NkiTensor = None,
    mtp_shared_down_weights_scale: nl.NkiTensor = None,
    mtp_head_norm_w: nl.NkiTensor = None,
    embed_table: nl.NkiTensor = None,
    embed_vocab_base: nl.NkiTensor = None,
    model_norm_w: nl.NkiTensor = None,
    lm_head_weight_t: nl.NkiTensor = None,
    head_vocab_base: nl.NkiTensor = None,
    vocab_replica_group: ReplicaGroup = None,
    vocab_size: int = 0,
    kv_cache_hi_all: nl.NkiTensor = None,
    kv_cache_hi2_all: nl.NkiTensor = None,
    kv_cache_hi3_all: nl.NkiTensor = None,
):
    """GLM-5.2/5.3 decode on two trn2.48xlarge nodes (128 LNC2 ranks) as one NEFF.

    Runs a contiguous window of the 78 model layers for one decode step, or, with ``enable_mtp``, one
    MTP speculative round: layer 78 drafts ``MTP_NUM_DRAFTS`` tokens per sequence, all 78 layers verify
    the committed token plus the drafts, and a greedy head accepts. Two variants, chosen by
    ``cp_degree``: CP8 (16 sequences, one per CP group of 8 ranks) and the CP4 pair (32 sequences, one
    per CP group of 4 ranks, query heads split over the chip pair). Contexts up to 1M positions.

    Dimensions:
        L: Number of model layers in this invocation.
        L_full: Full-indexer layers in the window, or one dummy entry.
        L_dense: Dense layers in the window, or one dummy entry.
        L_sparse: Sparse-MoE layers in the window, or one dummy entry.
        S: Sequences of the query group: one at CP8, two (one per CP group) at the CP4 pair.
        T: Token rows per rank: two at CP4, one at CP8.
        H: Hidden size 6144.
        R: Verify rows of the round, ``8 * S`` per query group.

    Args:
        x_shard (nl.NkiTensor): [T, H] bf16 entry residual stream; None with ``enable_mtp``.
        *_all (nl.NkiTensor): Per-layer weights. Attention tensors use the window's ``L`` axis; dense,
            sparse-MoE and indexer tensors use the compact ``L_dense``, ``L_sparse`` and ``L_full`` axes.
        kv_cache_all (nl.NkiTensor): [L, blocks, 1, 32, 640] uint8, the CP group's sequence's paged latent
            pool through ``block_table`` [1, blocks + 1] int32.
        idx_k_cache_all (nl.NkiTensor): [L_full, keys, 128] bf16, the sequence's slice of indexer keys.
        idx_cos, idx_sin, positions, idx_positions, idx_new_slot_mapping (nl.NkiTensor): The sequence's 8
            rows; ``kv_new_slot_mapping`` is [1, 8] int32. ``cos`` and ``sin`` cover the query group's
            ``8 * S`` rows, CP group by CP group.
        routed_*_weights_all, shared_*_weights_all (nl.NkiTensor): Raw uint8 Trn2 E4M3 expert payloads.
        routed_*_weights_scale_all, shared_*_weights_scale_all (nl.NkiTensor): fp32 128x128 block scales.
        rank_id (nl.NkiTensor): [1, 1] int32, this rank's global rank.
        *_replica_group (ReplicaGroup): The exact groups ``validate_exact_replica_groups`` checks.
        num_layers (int): Length of the contiguous model-layer window.
        layer_offset (int): First model-layer index in the window.
        ep_size (int): Expert-parallel degree, which spans the world: 128.
        prev_gather_indices (nl.NkiTensor): Required only when ``layer_offset`` starts on a
            shared-indexer layer.
        indexer_key_limit (int): Trace-time sequence bucket: every indexer layer scores only the keys at
            positions below it, which is exact for a step whose positions all stay below it. 0 scores the
            whole cache.
        enable_mtp (bool): Trace one speculative round over all 78 layers; off, the plain decode step.
        emit_mtp_logits (bool): Also return the verify and draft logits and the draft hiddens.
        mtp_* (nl.NkiTensor): The draft chain's inputs, named as in ``mtp_block.run_draft_chain`` without
            the prefix. Layer 78's weights and caches are its own; its runtime tensors (positions, RoPE,
            slot mappings) describe the previous round's verify rows. ``block_table``, ``key_offset``,
            ``cp_pos_offset`` and ``rank_id`` are shared with the stack.
        mtp_token_ids (nl.NkiTensor): [R, 1] int32, the previous round's ``tokens``.
        mtp_previous_hidden (nl.NkiTensor): [8 * S, H] bf16, the previous round's ``next_hidden``.
        mtp_accepted (nl.NkiTensor): [S, 1] int32, the previous round's ``accepted``.
        mtp_forced_drafts, mtp_force_drafts (nl.NkiTensor): Optional [S, 7] int32 tokens and a [1, 1] int32
            flag. A flag of 1 verifies those tokens in slots 1..7 instead of the drafts, so a round runs
            a prefill chunk through the full stack; 0 is a speculative round. None traces neither.
        mtp_seq_base (nl.NkiTensor): [1, 1] int32, the query group's first row of ``mtp_token_ids``;
            sequence ``s`` of the group starts ``8 * s`` rows later.
        embed_table, embed_vocab_base (nl.NkiTensor): ``embed_tokens`` vocab-sharded over the query group.
        model_norm_w (nl.NkiTensor): [1, H] the target's final norm.
        lm_head_weight_t, head_vocab_base (nl.NkiTensor): ``lm_head`` vocab-sharded over one 64-rank
            group per node, shared by the draft and verify heads.
        vocab_replica_group (ReplicaGroup): One group of the 64 ranks of each node, in rank order.
        vocab_size (int): Global vocab.
        kv_cache_hi_all, kv_cache_hi2_all, kv_cache_hi3_all (nl.NkiTensor): The upper latent-cache stacks,
            in layer order, when the cache exceeds one 4 GiB stack; see ``kv_cache_stack_starts``.
            Aliased in place and appended to the outputs.

    Returns:
        tuple: ``(out, kv_cache_all, idx_k_cache_all, *upper stacks)``. ``out`` [T, H] bf16 is the exit
        residual stream; the caches keep their input aliases after the in-place updates.

        With ``enable_mtp``, ``MTP_OUTPUT_NAMES``: those three, layer 78's two caches (aliased),
        ``tokens`` [R, 1] uint32 (the target's argmax for every row), ``accepted`` [S, 1] int32 (drafts
        kept, so sequence ``s`` commits ``tokens[seq_base + 8 s : seq_base + 8 s + accepted[s] + 1]``),
        ``next_hidden`` [8 * S, H] bf16 and ``drafts`` [S, 7] uint32, then the upper stacks. With
        ``emit_mtp_logits``, ``MTP_GATING_OUTPUT_NAMES`` adds ``verify_logits`` [R, V_s] fp32 and the
        chain's ``step_logits`` and ``step_hidden``.

    Notes:
        - Trn2 only, LNC2 only, two programs per rank; the latent cache is Trn2 E4M3 in 640-byte rows.
        - CP8 is DP2 x CP8 x token8 with EP128: each node serves 8 sequences and each rank caches 1/8
          of one. The CP4 pair runs 32 sequences, one per chip, each rank caching 1/4 of one; each chip
          pair is a query group (``lnc2_head_shard``) whose down projections, query up-projection and
          head gather span both chips' rows. The MoE is the dense two-level one over all rows (128 at
          CP8, 256 compacted at CP4), two whole experts per rank; the shared expert and the dense layers
          run at TP8, the attention exit's o_proj at TP16.
        - Dense layers return the residual with their MLP added. Sparse layers fold the attention delta
          and their own output into the residual inside the MoE.

    Pseudocode:
        hidden = mtp_verify_entry(run_draft_chain(...)) if enable_mtp else x_shard
        for layer in window:
            attn = attention_block(hidden)          # indexer every 4th layer, its selection reused
            hidden = dense_block(hidden + attn) if layer < 3 else moe_block(hidden, attn)
        out = publish(hidden)
        if enable_mtp:
            tokens, accepted, next_hidden = mtp_verify_head(out, drafts)
    """
    kernel_assert(block_table.shape[0] == 1, f"{_ERROR_PREFIX} a CP group holds one sequence")
    t_shard = lnc2_token_topology(selected_lnc2_world_size(ep_size), cp_degree)[0]
    expected_programs = 2
    kv_cache_upper = tuple(
        stack for stack in (kv_cache_hi_all, kv_cache_hi2_all, kv_cache_hi3_all) if stack is not None
    )
    num_programs = nl.num_programs(axes=0) if nl.program_ndim() != 0 else 1

    # The LNC programs are traced separately. Restart their shared monotonic
    # naming sequence so private-HBM collective buffers receive identical
    # names on both physical cores and can be paired by the backend.
    reset_trace_names()
    kernel_assert(
        num_programs == expected_programs,
        f"{_ERROR_PREFIX} selected topology requires {expected_programs} program(s)",
    )
    kernel_assert(
        nisa.get_nc_version() == nisa.nc_version.gen3,
        f"{_ERROR_PREFIX} targets Trn2/NeuronCore-v3",
    )
    validate_frozen_scalar_topology(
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
        ep_size,
        top_k,
    )
    validate_frozen_window(
        num_layers,
        layer_offset,
        index_share_period,
        index_skip_topk_offset,
        prev_gather_indices is not None,
    )
    validate_exact_replica_groups(
        token_replica_group,
        cp_replica_group,
        key_replica_group,
        oproj_replica_group,
        tp_replica_group,
        ep_size,
    )
    validate_frozen_tensor_abi(
        x_shard=x_shard,
        input_norm_w_all=input_norm_w_all,
        wq_a_all=wq_a_all,
        wkv_a_all=wkv_a_all,
        q_norm_w_all=q_norm_w_all,
        kv_norm_w_all=kv_norm_w_all,
        wq_b_all=wq_b_all,
        q_absorb_w_all=q_absorb_w_all,
        out_absorb_w_all=out_absorb_w_all,
        o_proj_w_all=o_proj_w_all,
        cos=cos,
        sin=sin,
        idx_wq_b_all=idx_wq_b_all,
        idx_wk_all=idx_wk_all,
        idx_k_norm_w_all=idx_k_norm_w_all,
        idx_k_norm_b_all=idx_k_norm_b_all,
        idx_weights_proj_all=idx_weights_proj_all,
        idx_cos=idx_cos,
        idx_sin=idx_sin,
        kv_cache_all=kv_cache_all,
        idx_k_cache_all=idx_k_cache_all,
        kv_new_slot_mapping=kv_new_slot_mapping,
        block_table=block_table,
        positions=positions,
        idx_new_slot_mapping=idx_new_slot_mapping,
        idx_positions=idx_positions,
        key_offset=key_offset,
        cp_pos_offset=cp_pos_offset,
        gamma_all=gamma_all,
        router_weights_all=router_weights_all,
        router_bias_all=router_bias_all,
        routed_gate_up_weights_all=routed_gate_up_weights_all,
        routed_gate_up_weights_scale_all=routed_gate_up_weights_scale_all,
        routed_down_weights_all=routed_down_weights_all,
        routed_down_weights_scale_all=routed_down_weights_scale_all,
        shared_gate_up_weights_all=shared_gate_up_weights_all,
        shared_gate_up_weights_scale_all=shared_gate_up_weights_scale_all,
        shared_down_weights_all=shared_down_weights_all,
        shared_down_weights_scale_all=shared_down_weights_scale_all,
        dense_gamma_all=dense_gamma_all,
        dense_gate_weights_all=dense_gate_weights_all,
        dense_up_weights_all=dense_up_weights_all,
        dense_down_weights_all=dense_down_weights_all,
        rank_id=rank_id,
        num_layers=num_layers,
        layer_offset=layer_offset,
        prev_gather_indices=prev_gather_indices,
        ep_size=ep_size,
        kv_cache_upper=kv_cache_upper,
        cp_degree=cp_degree,
    )
    validate_mtp_round(enable_mtp, x_shard, num_layers, layer_offset, spec, vocab_replica_group)

    attention_layer = glm53_dsa_attention_decode_layer_trn2_kernel
    dense_layer = glm53_dense_decode_layer_tp_bf16_trn2_kernel
    # The dense two-level MoE's exchange buffers are written by peers and live for the whole kernel.
    moe_exchange = HierarchicalMoeExchange(ep_size, t_shard, HIDDEN_SIZE, NUM_EXPERTS)
    # The upper stacks are aliased in place like the lower one and appended to the outputs.
    kv_stacks = (kv_cache_all, *kv_cache_upper)
    kv_stack_of_layer = []
    for stack_index, stack in enumerate(kv_stacks):
        kv_stack_of_layer += [(stack_index, local) for local in range(stack.shape[0])]

    hidden = x_shard
    # Paired CP groups: every attention layer keeps its own CP group's rows of the query group's.
    query_slot = _query_slot(rank_id, cp_degree, head_shard) if head_shard > 1 else None
    if enable_mtp:
        chain = run_draft_chain(
            token_ids=mtp_token_ids,
            embed_table=embed_table,
            embed_vocab_base=embed_vocab_base,
            seq_base=mtp_seq_base,
            previous_hidden=mtp_previous_hidden,
            mtp_positions=mtp_row_positions,
            slot_index=mtp_slot_index,
            enorm_weights=mtp_enorm_w,
            hnorm_weights=mtp_hnorm_w,
            eh_proj_weights=mtp_eh_proj_w,
            accepted=mtp_accepted,
            step_cos=mtp_step_cos,
            step_sin=mtp_step_sin,
            # The MTP rows are the token (query) group's: a chip pair's two sequences at two-node CP4.
            embed_replica_group=token_replica_group,
            hidden_replica_group=token_replica_group,
            num_drafts=MTP_NUM_DRAFTS,
            emit_step_outputs=emit_mtp_logits,
            indexer_key_limit=indexer_key_limit,
            positions=mtp_positions,
            input_norm_w=mtp_input_norm_w,
            wq_a=mtp_wq_a,
            wkv_a=mtp_wkv_a,
            q_norm_w=mtp_q_norm_w,
            kv_norm_w=mtp_kv_norm_w,
            wq_b=mtp_wq_b,
            q_absorb_w=mtp_q_absorb_w,
            out_absorb_w=mtp_out_absorb_w,
            o_proj_w=mtp_o_proj_w,
            cos=mtp_cos,
            sin=mtp_sin,
            idx_wq_b=mtp_idx_wq_b,
            idx_wk=mtp_idx_wk,
            idx_k_norm_w=mtp_idx_k_norm_w,
            idx_k_norm_b=mtp_idx_k_norm_b,
            idx_weights_proj=mtp_idx_weights_proj,
            idx_cos=mtp_idx_cos,
            idx_sin=mtp_idx_sin,
            kv_cache=mtp_kv_cache,
            kv_new_slot_mapping=mtp_kv_new_slot_mapping,
            block_table=block_table,
            idx_k_cache=mtp_idx_k_cache,
            idx_new_slot_mapping=mtp_idx_new_slot_mapping,
            idx_positions=mtp_idx_positions,
            key_offset=key_offset,
            cp_pos_offset=cp_pos_offset,
            gamma=mtp_gamma,
            router_weights=mtp_router_weights,
            router_bias=mtp_router_bias,
            routed_gate_up_weights=mtp_routed_gate_up_weights,
            routed_gate_up_weights_scale=mtp_routed_gate_up_weights_scale,
            routed_down_weights=mtp_routed_down_weights,
            routed_down_weights_scale=mtp_routed_down_weights_scale,
            shared_gate_up_weights=mtp_shared_gate_up_weights,
            shared_gate_up_weights_scale=mtp_shared_gate_up_weights_scale,
            shared_down_weights=mtp_shared_down_weights,
            shared_down_weights_scale=mtp_shared_down_weights_scale,
            rank_id=rank_id,
            shared_head_norm_w=mtp_head_norm_w,
            lm_head_weight_t=lm_head_weight_t,
            head_vocab_base=head_vocab_base,
            token_replica_group=token_replica_group,
            cp_replica_group=cp_replica_group,
            key_replica_group=key_replica_group,
            oproj_replica_group=oproj_replica_group,
            vocab_replica_group=vocab_replica_group,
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
            ep_size=ep_size,
            top_k=top_k,
            routed_scaling_factor=routed_scaling_factor,
            vocab_size=vocab_size,
            rms_norm_eps=rms_norm_eps,
            latent_norm_eps=latent_norm_eps,
            idx_norm_eps=idx_norm_eps,
            moe_exchange=moe_exchange,
            query_slot=query_slot,
        )
        drafts = chain[0]
        mtp_kv_cache_out = chain[-2]
        mtp_idx_k_cache_out = chain[-1]
        hidden = mtp_verify_entry(
            token_ids=mtp_token_ids,
            accepted=mtp_accepted,
            seq_base=mtp_seq_base,
            slot_index=mtp_slot_index,
            drafts=drafts,
            embed_table=embed_table,
            embed_vocab_base=embed_vocab_base,
            embed_replica_group=token_replica_group,
            forced_drafts=mtp_forced_drafts,
            force_drafts=mtp_force_drafts,
        )
    carried_indices = prev_gather_indices
    carried_positions_km = None
    # The layers of an index-share group also share the MLA tables derived from the selection.
    selection_carry = SelectionCarry()
    # The kernel-lifetime collective destinations live here.
    own_keys = AttentionState()
    # The indexer keys are dealt on the latent's blocks, and every trunk layer runs the resident select on them.
    idx_rr_block = kv_cache_all.shape[3]

    # One key-residency mask for the whole step: it depends only on the sequence's first position and this
    # rank's key slice, so every indexer layer of the step shares it. Both programs build it: the mask is a
    # shared-HBM allocation, which must be symmetric across the launch, and both write the same values.
    idx_mask_add = None
    if num_full_layers(num_layers, index_share_period, index_skip_topk_offset, layer_offset) > 0:
        idx_mask_add = indexer_residency_masks(
            idx_positions, idx_k_cache_all[0], spec, idx_new_slot_mapping, idx_rr_block
        )

    residual = hidden
    residual_tile = None
    plan = layer_plan(num_layers, layer_offset, index_share_period, index_skip_topk_offset)
    for layer, (model_layer, kind, is_full, full_index, dense_index, sparse_index) in enumerate(plan):
        # A full-indexer layer starts a new index-share group, and so a new set of shared tables.
        if is_full:
            selection_carry = SelectionCarry()
        (
            attn_out,
            selection,
            selection_km,
            _kv_cache,
            _idx_cache,
        ) = attention_layer(
            x_shard=residual,
            x_tile=residual_tile,
            input_norm_w=input_norm_w_all[layer],
            wq_a=wq_a_all[layer],
            wkv_a=wkv_a_all[layer],
            q_norm_w=q_norm_w_all[layer],
            kv_norm_w=kv_norm_w_all[layer],
            wq_b=wq_b_all[layer],
            q_absorb_w=q_absorb_w_all[layer],
            out_absorb_w=out_absorb_w_all[layer],
            o_proj_w=o_proj_w_all[layer],
            cos=cos,
            sin=sin,
            idx_wq_b=idx_wq_b_all[full_index] if is_full else None,
            idx_wk=idx_wk_all[full_index] if is_full else None,
            idx_k_norm_w=idx_k_norm_w_all[full_index] if is_full else None,
            idx_k_norm_b=idx_k_norm_b_all[full_index] if is_full else None,
            idx_weights_proj=idx_weights_proj_all[full_index] if is_full else None,
            idx_cos=idx_cos if is_full else None,
            idx_sin=idx_sin if is_full else None,
            kv_cache=kv_stacks[kv_stack_of_layer[layer][0]][kv_stack_of_layer[layer][1]],
            kv_new_slot_mapping=kv_new_slot_mapping,
            block_table=block_table,
            positions=positions,
            idx_k_cache=idx_k_cache_all[full_index] if is_full else None,
            idx_new_slot_mapping=idx_new_slot_mapping if is_full else None,
            idx_positions=idx_positions if is_full else None,
            idx_mask_add=idx_mask_add if is_full else None,
            key_offset=key_offset if is_full else None,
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
            prev_gather_indices=None if is_full else carried_indices,
            prev_positions_km=None if is_full else carried_positions_km,
            selection_carry=selection_carry,
            indexer_key_limit=indexer_key_limit,
            own_keys=own_keys,
            # The trunk only: the MTP draft layer's later steps read MTP_0's global selection.
            resident_select=True,
            query_slot=query_slot,
            idx_rr_block=idx_rr_block,
        )
        # The tile is the residual this attention read; only the dense two-level MoE makes the next one.
        residual_tile = None
        carried_indices = selection.reshape((SPEC, INDEX_TOPK))
        carried_positions_km = selection_km
        # The dense two-level MoE adds the attention delta itself, on chip, ahead of its norm.
        if kind == "dense":
            residual = residual_add(residual, attn_out, f"giga_trn2_attn_residual_L{model_layer}")
            # The dense component already returns hidden + dense_mlp(hidden).
            # Assign it directly: a second outer add would duplicate residual.
            residual = dense_layer(
                x_shard=residual,
                gamma=dense_gamma_all[dense_index],
                gate_weights=dense_gate_weights_all[dense_index],
                up_weights=dense_up_weights_all[dense_index],
                down_weights=dense_down_weights_all[dense_index],
                tp_replica_group=tp_replica_group,
                eps=rms_norm_eps,
            )
        else:
            # Reinterpret each whole stack before selecting its layer view.
            moe_inputs = {
                "x_shard": residual,
                "gamma": gamma_all[sparse_index],
                "router_weights": router_weights_all[sparse_index],
                "router_bias": router_bias_all[sparse_index],
                "routed_gate_up_weights": routed_gate_up_weights_all.view(nl.float8_e4m3)[sparse_index],
                "routed_gate_up_weights_scale": routed_gate_up_weights_scale_all[sparse_index],
                "routed_down_weights": routed_down_weights_all.view(nl.float8_e4m3)[sparse_index],
                "routed_down_weights_scale": routed_down_weights_scale_all[sparse_index],
                "shared_gate_up_weights": shared_gate_up_weights_all.view(nl.float8_e4m3)[sparse_index],
                "shared_gate_up_weights_scale": shared_gate_up_weights_scale_all[sparse_index],
                "shared_down_weights": shared_down_weights_all.view(nl.float8_e4m3)[sparse_index],
                "shared_down_weights_scale": shared_down_weights_scale_all[sparse_index],
                "rank_id": rank_id,
                "top_k": top_k,
                "eps": rms_norm_eps,
                "routed_scaling_factor": routed_scaling_factor,
            }
            # The dense two-level MoE adds the residual itself, saving a pass over HBM, and hands the next
            # layer's norm the new residual as an SBUF tile.
            residual, residual_tile = glm53_moe_decode_layer_hierarchical_lnc2(
                **moe_inputs, exchange=moe_exchange, attn_delta=attn_out
            )

    out = nl.ndarray(
        (t_shard, HIDDEN_SIZE),
        dtype=nl.bfloat16,
        buffer=nl.shared_hbm,
        name=unique_name("giga_trn2_fp8_out"),
    )
    _publish_output_lnc2(dst=out, src=residual)
    if not enable_mtp:
        return (out, kv_cache_all, idx_k_cache_all, *kv_cache_upper)

    tokens, accepted, next_hidden, verify_logits = mtp_verify_head(
        hidden=out,
        drafts=drafts,
        seq_base=mtp_seq_base,
        model_norm_w=model_norm_w,
        lm_head_weight_t=lm_head_weight_t,
        head_vocab_base=head_vocab_base,
        vocab_replica_group=vocab_replica_group,
        vocab_size=vocab_size,
        eps=rms_norm_eps,
        emit_logits=emit_mtp_logits,
    )
    if emit_mtp_logits:
        return (
            out,
            kv_cache_all,
            idx_k_cache_all,
            mtp_kv_cache_out,
            mtp_idx_k_cache_out,
            tokens,
            accepted,
            next_hidden,
            drafts,
            verify_logits,
            chain[1],
            chain[2],
            *kv_cache_upper,
        )
    return (
        out,
        kv_cache_all,
        idx_k_cache_all,
        mtp_kv_cache_out,
        mtp_idx_k_cache_out,
        tokens,
        accepted,
        next_hidden,
        drafts,
        *kv_cache_upper,
    )


__all__ = ["glm53_decode_giga_kernel"]
