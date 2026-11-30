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

"""Trace-time validation of the GLM5.3 Trn2 decode gigakernel's scalars, replica groups and tensor ABI."""

import nki.language as nl
from nki.collectives import ReplicaGroup

from ...core.utils.kernel_assert import kernel_assert
from .glm53_decode_giga_kernel_config import (
    HIDDEN_SIZE,
    IDX_HEAD_DIM,
    IDX_N_HEADS,
    IDX_ROPE_DIM,
    INDEX_SHARE_PERIOD,
    INDEX_SKIP_TOPK_OFFSET,
    INDEX_TOPK,
    KV_CACHE_ROW_BYTES,
    KV_CACHE_STACK_OUTPUT_NAMES,
    KV_LORA_RANK,
    MTP_NUM_DRAFTS,
    NODE_RANKS,
    NUM_EXPERTS,
    NUM_HEADS,
    NUM_MODEL_LAYERS,
    OPROJ_TP,
    QK_NOPE_HEAD_DIM,
    QK_ROPE_HEAD_DIM,
    SPEC,
    TOTAL_DENSE_INTERMEDIATE,
    TP_SIZE,
    frozen_scalar_topology,
    is_full_layer,
    kv_cache_stack_starts,
    lnc2_head_shard,
    lnc2_moe_widths,
    lnc2_token_topology,
    num_dense_layers,
    num_full_layers,
    num_sparse_layers,
    selected_lnc2_world_size,
)

_ERROR_PREFIX = "[GLM5.3 Decode Giga Kernel]"


def validate_frozen_window(
    num_layers: int,
    layer_offset: int,
    index_share_period: int,
    index_skip_topk_offset: int,
    has_prev_indices: bool,
) -> None:
    """Validate the exact GLM5.3 layer schedule and one contiguous window."""
    kernel_assert(num_layers >= 1, f"{_ERROR_PREFIX} num_layers must be at least 1")
    kernel_assert(layer_offset >= 0, f"{_ERROR_PREFIX} layer_offset must be non-negative")
    kernel_assert(
        layer_offset + num_layers <= NUM_MODEL_LAYERS,
        f"{_ERROR_PREFIX} layer window must stay inside model layers [0, {NUM_MODEL_LAYERS})",
    )
    kernel_assert(
        index_share_period == INDEX_SHARE_PERIOD,
        f"{_ERROR_PREFIX} requires index_share_period={INDEX_SHARE_PERIOD}",
    )
    kernel_assert(
        index_skip_topk_offset == INDEX_SKIP_TOPK_OFFSET,
        f"{_ERROR_PREFIX} requires index_skip_topk_offset={INDEX_SKIP_TOPK_OFFSET}",
    )
    starts_shared = not is_full_layer(
        0,
        index_share_period,
        index_skip_topk_offset,
        layer_offset,
    )
    kernel_assert(
        starts_shared == has_prev_indices,
        f"{_ERROR_PREFIX} prev_gather_indices must be supplied exactly when the window starts on a shared layer",
    )


def validate_frozen_scalar_topology(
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
    ep_size: int,
    top_k: int,
) -> None:
    """Reject every scalar topology other than the selected production point."""
    global_ranks = selected_lnc2_world_size(ep_size)
    expected = frozen_scalar_topology(global_ranks, cp_degree)
    kernel_assert(
        (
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
        == expected,
        f"{_ERROR_PREFIX} scalar topology must match the selected {global_ranks}-rank GLM5.3 decode point",
    )


def validate_exact_replica_groups(
    token_replica_group: ReplicaGroup,
    cp_replica_group: ReplicaGroup,
    key_replica_group: ReplicaGroup,
    oproj_replica_group: ReplicaGroup,
    tp_replica_group: ReplicaGroup,
    ep_size: int,
) -> None:
    """Validate exact global-rank IDs and selected group ordering."""
    global_ranks = selected_lnc2_world_size(ep_size)
    # The CP group's width is validated against the scalars; the token (query) group is that many CP
    # groups' blocks side by side.
    cp_degree = len(cp_replica_group._value[0])
    lnc2_token_topology(global_ranks, cp_degree)
    token_group = cp_degree * lnc2_head_shard(global_ranks, cp_degree)
    oproj_tp = OPROJ_TP
    cp_groups = [list(range(group_start, group_start + cp_degree)) for group_start in range(0, global_ranks, cp_degree)]
    token_groups = [
        list(range(group_start, group_start + token_group)) for group_start in range(0, global_ranks, token_group)
    ]
    oproj_groups = [
        list(range(group_start, group_start + oproj_tp)) for group_start in range(0, global_ranks, oproj_tp)
    ]
    tp_groups = [list(range(group_start, group_start + TP_SIZE)) for group_start in range(0, global_ranks, TP_SIZE)]

    kernel_assert(
        token_replica_group._value == token_groups,
        f"{_ERROR_PREFIX} token groups must be contiguous blocks of {token_group} ranks",
    )
    kernel_assert(
        cp_replica_group._value == cp_groups,
        f"{_ERROR_PREFIX} CP groups must be contiguous CP{cp_degree} blocks",
    )
    kernel_assert(
        key_replica_group._value == cp_groups,
        f"{_ERROR_PREFIX} key groups must be contiguous key{cp_degree} blocks",
    )
    kernel_assert(
        oproj_replica_group._value == oproj_groups,
        f"{_ERROR_PREFIX} o_proj groups must be contiguous TP{oproj_tp} blocks",
    )
    kernel_assert(
        tp_replica_group._value == tp_groups,
        f"{_ERROR_PREFIX} shared/dense TP groups must be contiguous TP{TP_SIZE} blocks",
    )


def validate_layer_axes(
    *,
    num_layers: int,
    layer_offset: int,
    full_axis: int,
    idx_cache_axis: int,
    dense_axis: int,
    attention_axis: int,
    sparse_axis: int,
    kv_cache_axis: int,
) -> None:
    """Validate compact and full per-layer tensor axes."""
    expected_full = max(num_full_layers(num_layers, layer_offset=layer_offset), 1)
    expected_dense = max(num_dense_layers(num_layers, layer_offset), 1)
    expected_sparse = max(num_sparse_layers(num_layers, layer_offset), 1)
    kernel_assert(
        attention_axis == num_layers and kv_cache_axis == num_layers,
        f"{_ERROR_PREFIX} attention and KV-cache axes must equal num_layers={num_layers}",
    )
    kernel_assert(
        full_axis == expected_full and idx_cache_axis == expected_full,
        f"{_ERROR_PREFIX} indexer axes must equal {expected_full} for this model-layer window",
    )
    kernel_assert(
        dense_axis == expected_dense,
        f"{_ERROR_PREFIX} dense axes must equal {expected_dense} for this model-layer window",
    )
    kernel_assert(
        sparse_axis == expected_sparse,
        f"{_ERROR_PREFIX} sparse-MoE axes must equal {expected_sparse} for this model-layer window",
    )


def validate_frozen_tensor_abi(
    *,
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
    num_layers: int,
    layer_offset: int,
    prev_gather_indices: nl.NkiTensor,
    ep_size: int,
    kv_cache_upper: tuple = (),
    cp_degree: int | None = None,
) -> None:
    """Validate exact tensor shapes and dtypes at the full-stack boundary.

    The context length is read off ``kv_cache_all``, the CP group's one sequence's block pool; every
    other context-sized tensor must agree. Per-row runtime tensors hold the sequence's ``SPEC`` rows.
    The query weights shard over the token (query) group, and
    ``cos``/``sin`` cover its rows; with paired CP groups (``lnc2_head_shard``) that is both CP groups'.
    """
    global_ranks = selected_lnc2_world_size(ep_size)
    t_shard, cp_degree, _, key_size = lnc2_token_topology(global_ranks, cp_degree)
    head_shard = lnc2_head_shard(global_ranks, cp_degree)
    token_group = cp_degree * head_shard
    local_experts, routed_intermediate, shared_experts, shared_intermediate = lnc2_moe_widths(global_ranks)
    oproj_tp = OPROJ_TP
    dense_intermediate = TOTAL_DENSE_INTERMEDIATE // TP_SIZE
    oproj_heads = NUM_HEADS // oproj_tp
    q_lora_shard = 2048 // token_group
    kv_row_shard = (QK_ROPE_HEAD_DIM + KV_LORA_RANK) // token_group
    q_up_shard = NUM_HEADS * (QK_NOPE_HEAD_DIM + QK_ROPE_HEAD_DIM) // token_group
    absorbed_heads = NUM_HEADS // token_group
    # The indexer query shards over the key group, or over the query group when it pairs CP groups.
    idx_q_shard = IDX_N_HEADS * IDX_HEAD_DIM // (token_group if head_shard > 1 else key_size)
    rows = SPEC
    query_rows = rows * head_shard
    kv_blocks = kv_cache_all.shape[1]
    context = kv_blocks * 32 * cp_degree
    stacks = (kv_cache_all, *kv_cache_upper)
    kv_cache_layers = sum(stack.shape[0] for stack in stacks)
    layer_bytes = kv_blocks * 32 * KV_CACHE_ROW_BYTES
    starts = kv_cache_stack_starts(num_layers, layer_bytes)
    bounds = (0, *starts, num_layers)
    kernel_assert(
        len(stacks) == len(bounds) - 1
        and all(stack.shape[0] == bounds[i + 1] - bounds[i] for i, stack in enumerate(stacks))
        and all(stack.shape[1:] == kv_cache_all.shape[1:] and stack.dtype == kv_cache_all.dtype for stack in stacks),
        f"{_ERROR_PREFIX} a {num_layers}-layer cache of {layer_bytes}-byte layers must be split at layers "
        f"{starts} into kv_cache_all and {KV_CACHE_STACK_OUTPUT_NAMES[: len(starts)]}",
    )
    kernel_assert(
        context >= 131072 and context % (32 * cp_degree * key_size) == 0,
        f"{_ERROR_PREFIX} kv_cache_all implies context {context}; it must be >= 131072 and shard evenly",
    )
    idx_keys = context // key_size
    block_table_width = kv_blocks + 1

    full_axis = idx_wq_b_all.shape[0]
    dense_axis = dense_gamma_all.shape[0]
    sparse_axis = gamma_all.shape[0]
    validate_layer_axes(
        num_layers=num_layers,
        layer_offset=layer_offset,
        full_axis=full_axis,
        idx_cache_axis=idx_k_cache_all.shape[0],
        dense_axis=dense_axis,
        attention_axis=input_norm_w_all.shape[0],
        sparse_axis=sparse_axis,
        kv_cache_axis=kv_cache_layers,
    )

    # None only under enable_mtp, which builds the entry itself.
    if x_shard is not None:
        kernel_assert(
            x_shard.shape == (t_shard, HIDDEN_SIZE) and x_shard.dtype == nl.bfloat16,
            f"{_ERROR_PREFIX} x_shard must be [{t_shard}, 6144] BF16",
        )
    kernel_assert(
        input_norm_w_all.shape == (num_layers, 1, HIDDEN_SIZE) and input_norm_w_all.dtype == nl.bfloat16,
        f"{_ERROR_PREFIX} input_norm_w_all must be [L, 1, 6144] BF16",
    )
    kernel_assert(
        wq_a_all.shape == (num_layers, HIDDEN_SIZE, q_lora_shard) and wq_a_all.dtype == nl.bfloat16,
        f"{_ERROR_PREFIX} wq_a_all must be [L, 6144, {q_lora_shard}] BF16",
    )
    kernel_assert(
        wkv_a_all.shape == (num_layers, HIDDEN_SIZE, kv_row_shard) and wkv_a_all.dtype == nl.bfloat16,
        f"{_ERROR_PREFIX} wkv_a_all must be [L, 6144, {kv_row_shard}] BF16",
    )
    kernel_assert(
        q_norm_w_all.shape == (num_layers, 1, 2048) and q_norm_w_all.dtype == nl.float32,
        f"{_ERROR_PREFIX} q_norm_w_all must be [L, 1, 2048] FP32",
    )
    kernel_assert(
        kv_norm_w_all.shape == (num_layers, 1, KV_LORA_RANK) and kv_norm_w_all.dtype == nl.float32,
        f"{_ERROR_PREFIX} kv_norm_w_all must be [L, 1, 512] FP32",
    )
    kernel_assert(
        wq_b_all.shape == (num_layers, 2048, q_up_shard) and wq_b_all.dtype == nl.bfloat16,
        f"{_ERROR_PREFIX} wq_b_all must be [L, 2048, {q_up_shard}] BF16",
    )
    kernel_assert(
        q_absorb_w_all.shape == (num_layers, absorbed_heads, QK_NOPE_HEAD_DIM, KV_LORA_RANK)
        and q_absorb_w_all.dtype == nl.bfloat16,
        f"{_ERROR_PREFIX} q_absorb_w_all must be [L, {absorbed_heads}, 192, 512] BF16",
    )
    kernel_assert(
        out_absorb_w_all.shape == (num_layers, KV_LORA_RANK, oproj_heads, 256)
        and out_absorb_w_all.dtype == nl.bfloat16,
        f"{_ERROR_PREFIX} out_absorb_w_all must be [L, 512, {oproj_heads}, 256] BF16",
    )
    kernel_assert(
        o_proj_w_all.shape == (num_layers, oproj_heads * 256, HIDDEN_SIZE) and o_proj_w_all.dtype == nl.bfloat16,
        f"{_ERROR_PREFIX} o_proj_w_all must be [L, {oproj_heads * 256}, 6144] BF16",
    )
    kernel_assert(
        cos.shape == (query_rows, QK_ROPE_HEAD_DIM // 2)
        and sin.shape == cos.shape
        and cos.dtype == nl.float32
        and sin.dtype == nl.float32,
        f"{_ERROR_PREFIX} cos/sin must be [{query_rows}, 32] FP32",
    )

    kernel_assert(
        idx_wq_b_all.shape == (full_axis, 2048, idx_q_shard) and idx_wq_b_all.dtype == nl.bfloat16,
        f"{_ERROR_PREFIX} idx_wq_b_all must be [L_full, 2048, {idx_q_shard}] BF16",
    )
    kernel_assert(
        idx_wk_all.shape == (full_axis, HIDDEN_SIZE, IDX_HEAD_DIM) and idx_wk_all.dtype == nl.bfloat16,
        f"{_ERROR_PREFIX} idx_wk_all must be [L_full, 6144, 128] BF16",
    )
    kernel_assert(
        idx_weights_proj_all.shape == (full_axis, HIDDEN_SIZE, IDX_N_HEADS)
        and idx_weights_proj_all.dtype == nl.bfloat16,
        f"{_ERROR_PREFIX} idx_weights_proj_all must be [L_full, 6144, 32] BF16",
    )
    kernel_assert(
        idx_k_norm_w_all.shape == (full_axis, 1, IDX_HEAD_DIM)
        and idx_k_norm_b_all.shape == idx_k_norm_w_all.shape
        and idx_k_norm_w_all.dtype == nl.float32
        and idx_k_norm_b_all.dtype == nl.float32,
        f"{_ERROR_PREFIX} indexer norm stacks must be [L_full, 1, 128] FP32",
    )
    kernel_assert(
        idx_cos.shape == (rows, IDX_ROPE_DIM // 2)
        and idx_sin.shape == idx_cos.shape
        and idx_cos.dtype == nl.float32
        and idx_sin.dtype == nl.float32,
        f"{_ERROR_PREFIX} idx_cos/idx_sin must be [{rows}, 32] FP32",
    )

    kernel_assert(
        kv_cache_all.shape[1:] == (kv_blocks, 1, 32, KV_CACHE_ROW_BYTES) and kv_cache_all.dtype == nl.uint8,
        f"{_ERROR_PREFIX} kv_cache_all must be [L, {kv_blocks}, 1, 32, 640] uint8",
    )
    kernel_assert(
        idx_k_cache_all.shape == (full_axis, idx_keys, IDX_HEAD_DIM) and idx_k_cache_all.dtype == nl.bfloat16,
        f"{_ERROR_PREFIX} idx_k_cache_all must be [L_full, {idx_keys}, 128] BF16",
    )
    kernel_assert(
        kv_new_slot_mapping.shape == (1, SPEC)
        and block_table.shape == (1, block_table_width)
        and positions.shape == (rows,),
        f"{_ERROR_PREFIX} KV runtime tensors must use one local sequence of eight token rows",
    )
    kernel_assert(
        idx_new_slot_mapping.shape == (rows,)
        and idx_positions.shape == (rows,)
        and key_offset.shape == (1, 1)
        and cp_pos_offset.shape == (1, 1),
        f"{_ERROR_PREFIX} indexer runtime tensors have invalid shapes",
    )
    kernel_assert(
        kv_new_slot_mapping.dtype == nl.int32
        and block_table.dtype == nl.int32
        and positions.dtype == nl.int32
        and idx_new_slot_mapping.dtype == nl.int32
        and idx_positions.dtype == nl.int32
        and key_offset.dtype == nl.int32
        and cp_pos_offset.dtype == nl.int32,
        f"{_ERROR_PREFIX} runtime indices and offsets must be INT32",
    )

    kernel_assert(
        gamma_all.shape == (sparse_axis, 1, HIDDEN_SIZE) and gamma_all.dtype == nl.bfloat16,
        f"{_ERROR_PREFIX} gamma_all must be [L_sparse, 1, 6144] BF16",
    )
    kernel_assert(
        router_weights_all.shape == (sparse_axis, HIDDEN_SIZE, NUM_EXPERTS) and router_weights_all.dtype == nl.bfloat16,
        f"{_ERROR_PREFIX} router_weights_all must be [L_sparse, 6144, 256] BF16",
    )
    kernel_assert(
        router_bias_all.shape == (sparse_axis, 1, NUM_EXPERTS) and router_bias_all.dtype == nl.float32,
        f"{_ERROR_PREFIX} router_bias_all must be [L_sparse, 1, 256] FP32",
    )

    kernel_assert(
        routed_gate_up_weights_all.shape
        == (
            sparse_axis,
            local_experts,
            HIDDEN_SIZE,
            2,
            routed_intermediate,
        )
        and routed_gate_up_weights_all.dtype == nl.uint8,
        f"{_ERROR_PREFIX} routed gate/up payload must be "
        f"[L_sparse, {local_experts}, 6144, 2, {routed_intermediate}] uint8",
    )
    routed_block_scales = routed_gate_up_weights_scale_all.shape == (
        sparse_axis,
        local_experts,
        2,
        routed_intermediate // 128,
        HIDDEN_SIZE // 128,
    ) and routed_down_weights_scale_all.shape == (
        sparse_axis,
        local_experts,
        HIDDEN_SIZE // 128,
        routed_intermediate // 128,
    )
    kernel_assert(
        routed_gate_up_weights_scale_all.dtype == nl.float32
        and routed_down_weights_scale_all.dtype == nl.float32
        and routed_block_scales,
        f"{_ERROR_PREFIX} routed scales must be the checkpoint's 128x128 block scales",
    )
    kernel_assert(
        routed_down_weights_all.shape
        == (
            sparse_axis,
            local_experts,
            routed_intermediate,
            HIDDEN_SIZE,
        )
        and routed_down_weights_all.dtype == nl.uint8,
        f"{_ERROR_PREFIX} routed down payload must be [L_sparse, {local_experts}, {routed_intermediate}, 6144] uint8",
    )
    kernel_assert(
        shared_gate_up_weights_all.shape
        == (
            sparse_axis,
            shared_experts,
            HIDDEN_SIZE,
            2,
            shared_intermediate,
        )
        and shared_gate_up_weights_all.dtype == nl.uint8,
        f"{_ERROR_PREFIX} shared gate/up payload must be "
        f"[L_sparse, {shared_experts}, 6144, 2, {shared_intermediate}] uint8",
    )
    shared_block_scales = shared_gate_up_weights_scale_all.shape == (
        sparse_axis,
        shared_experts,
        2,
        shared_intermediate // 128,
        HIDDEN_SIZE // 128,
    ) and shared_down_weights_scale_all.shape == (
        sparse_axis,
        shared_experts,
        HIDDEN_SIZE // 128,
        shared_intermediate // 128,
    )
    kernel_assert(
        shared_gate_up_weights_scale_all.dtype == nl.float32
        and shared_down_weights_scale_all.dtype == nl.float32
        and shared_block_scales,
        f"{_ERROR_PREFIX} shared scales must be the checkpoint's 128x128 block scales",
    )
    kernel_assert(
        shared_down_weights_all.shape
        == (
            sparse_axis,
            shared_experts,
            shared_intermediate,
            HIDDEN_SIZE,
        )
        and shared_down_weights_all.dtype == nl.uint8,
        f"{_ERROR_PREFIX} shared down payload must be [L_sparse, {shared_experts}, {shared_intermediate}, 6144] uint8",
    )
    kernel_assert(
        dense_gamma_all.shape == (dense_axis, 1, HIDDEN_SIZE) and dense_gamma_all.dtype == nl.bfloat16,
        f"{_ERROR_PREFIX} dense_gamma_all must be [L_dense, 1, 6144] BF16",
    )
    kernel_assert(
        dense_gate_weights_all.shape == (dense_axis, HIDDEN_SIZE, dense_intermediate)
        and dense_gate_weights_all.dtype == nl.bfloat16,
        f"{_ERROR_PREFIX} dense_gate_weights_all must be [L_dense, 6144, {dense_intermediate}] BF16",
    )
    kernel_assert(
        dense_up_weights_all.shape == dense_gate_weights_all.shape and dense_up_weights_all.dtype == nl.bfloat16,
        f"{_ERROR_PREFIX} dense_up_weights_all must match dense_gate_weights_all",
    )
    kernel_assert(
        dense_down_weights_all.shape == (dense_axis, dense_intermediate, HIDDEN_SIZE)
        and dense_down_weights_all.dtype == nl.bfloat16,
        f"{_ERROR_PREFIX} dense_down_weights_all must be [L_dense, {dense_intermediate}, 6144] BF16",
    )
    kernel_assert(
        rank_id.shape == (1, 1) and rank_id.dtype == nl.uint32,
        f"{_ERROR_PREFIX} rank_id must be [1, 1] UINT32",
    )
    if prev_gather_indices is not None:
        kernel_assert(
            prev_gather_indices.shape == (rows, INDEX_TOPK) and prev_gather_indices.dtype == nl.int32,
            f"{_ERROR_PREFIX} prev_gather_indices must be [{rows}, 2048] INT32",
        )


def validate_mtp_round(
    enable_mtp: bool,
    x_shard: nl.NkiTensor,
    num_layers: int,
    layer_offset: int,
    spec: int,
    vocab_replica_group: ReplicaGroup,
) -> None:
    """The speculative round runs over the whole stack, and owns the entry residual.

    The head is node-local: ``vocab_replica_group`` is one group per node, so the vocab gather and
    the greedy reduction never cross nodes.
    """
    if not enable_mtp:
        kernel_assert(x_shard is not None, f"{_ERROR_PREFIX} x_shard is required without enable_mtp")
        return
    kernel_assert(x_shard is None, f"{_ERROR_PREFIX} enable_mtp embeds its own entry; x_shard must be None")
    node_ranks = NODE_RANKS
    kernel_assert(
        all(
            list(group) == list(range(group[0], group[0] + node_ranks)) and group[0] % node_ranks == 0
            for group in vocab_replica_group._value
        ),
        f"{_ERROR_PREFIX} enable_mtp needs one vocab group of {node_ranks} contiguous ranks per node",
    )
    kernel_assert(
        num_layers == NUM_MODEL_LAYERS and layer_offset == 0,
        f"{_ERROR_PREFIX} enable_mtp verifies through all {NUM_MODEL_LAYERS} layers",
    )
    kernel_assert(
        MTP_NUM_DRAFTS + 1 == spec,
        f"{_ERROR_PREFIX} enable_mtp fills every spec slot: 1 committed token + {MTP_NUM_DRAFTS} drafts",
    )
