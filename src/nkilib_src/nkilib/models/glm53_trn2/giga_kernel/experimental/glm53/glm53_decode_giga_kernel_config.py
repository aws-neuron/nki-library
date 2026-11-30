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

"""The GLM5.3 Trn2 decode gigakernel's frozen model contract, topology and layer schedule."""

from ...core.utils.kernel_assert import kernel_assert

_ERROR_PREFIX = "[GLM5.3 Decode Giga Kernel]"

# Frozen model contract

NODE_RANKS = 64
"""LNC2 ranks of one trn2.48xlarge node."""
WORLD_RANKS = 2 * NODE_RANKS
"""The two-node world: EP spans it."""
NUM_MODEL_LAYERS = 78
FIRST_DENSE_LAYERS = 3
INDEX_SHARE_PERIOD = 4
INDEX_SKIP_TOPK_OFFSET = 3

HIDDEN_SIZE = 6144
SPEC = 8
NUM_HEADS = 64
QK_NOPE_HEAD_DIM = 192
QK_ROPE_HEAD_DIM = 64
KV_LORA_RANK = 512
IDX_N_HEADS = 32
IDX_HEAD_DIM = 128
IDX_ROPE_DIM = 64
INDEX_TOPK = 2048

TP_SIZE = 8
OPROJ_TP = 16
NUM_EXPERTS = 256
TOP_K = 8
ROUTED_INTERMEDIATE = 2048
SHARED_INTERMEDIATE = 256
DENSE_INTERMEDIATE = 1536
KV_CACHE_ROW_BYTES = 640

TOTAL_DENSE_INTERMEDIATE = DENSE_INTERMEDIATE * TP_SIZE

CHIP_RANKS = 4
"""LNC2 ranks of one trn2 chip."""

# CP8: each sequence spans two chips, one token row per rank; 16 sequences.
CP8_T_SHARD = 1
CP8_CP_DEGREE = 8
CP8_HEAD_SHARD = 1
CP8_TOKEN_SHARD = 8
CP8_KEY_SIZE = 8
# The CP4 pair: each sequence on one chip as CP4, two token rows per rank, 32 sequences. The query path
# keeps the CP8 point's width: each chip pair is one query group that projects, up-projects and gathers
# the query heads of both its sequences, so a rank holds an eighth of the query weights, as at CP8.
CP4_T_SHARD = 2
CP4_CP_DEGREE = 4
CP4_HEAD_SHARD = 2
CP4_TOKEN_SHARD = 16
CP4_KEY_SIZE = 4

DEFAULT_OUTPUT_NAMES = (
    "out",
    "kv_cache_all",
    "idx_k_cache_all",
)
KV_CACHE_STACK_OUTPUT_NAMES = ("kv_cache_hi_all", "kv_cache_hi2_all", "kv_cache_hi3_all")
"""The upper latent-cache stacks, appended to the outputs in order when the cache is split; see
``kv_cache_stack_starts``."""
KV_CACHE_STACK_LIMIT_BYTES = 1 << 32
"""Largest stacked latent cache one tensor may hold: a layer's view is addressed by its byte offset
into the stack, and the DMA descriptor's offset field does not reach past 4 GiB."""


def kv_cache_stack_starts(num_layers: int, layer_bytes: int) -> tuple[int, ...]:
    """First layer of each upper latent-cache stack; empty when one stack fits under the limit.

    The layers split as evenly as the fewest stacks under ``KV_CACHE_STACK_LIMIT_BYTES`` allow:
    two at the CP8 1M point, four at the CP4 1M point.
    """
    for stacks in range(1, len(KV_CACHE_STACK_OUTPUT_NAMES) + 2):
        per_stack = -(-num_layers // stacks)
        if per_stack * layer_bytes < KV_CACHE_STACK_LIMIT_BYTES:
            return tuple(range(per_stack, num_layers, per_stack))
    kernel_assert(
        False,
        f"{_ERROR_PREFIX} {num_layers} cache layers of {layer_bytes} bytes need more than "
        f"{len(KV_CACHE_STACK_OUTPUT_NAMES) + 1} stacks",
    )


MTP_NUM_DRAFTS = SPEC - 1
MTP_OUTPUT_NAMES = (
    *DEFAULT_OUTPUT_NAMES,
    "mtp_kv_cache",
    "mtp_idx_k_cache",
    "tokens",
    "accepted",
    "next_hidden",
    "drafts",
)
MTP_GATING_OUTPUT_NAMES = (
    *MTP_OUTPUT_NAMES,
    "verify_logits",
    "step_logits",
    "step_hidden",
)


def lnc2_token_topology(global_ranks: int, cp_degree: int | None = None) -> tuple[int, int, int, int]:
    """``(T_shard, cp_degree, token_shard, key_size)`` of the selected LNC2 world.

    Each CP group holds one sequence. CP4 runs two token rows per rank: 16 sequences per node, each on
    one chip. CP8 runs one row per rank on a CP group of two chips: 8 sequences per node. A sequence's
    8 rows gather to every rank of its CP group (``T_local = 8``), and ``token_shard`` counts the node's
    CP groups. The world runs CP8 unless ``cp_degree`` asks for CP4, which pairs its CP groups into query
    groups (``lnc2_head_shard``).
    """
    selected_lnc2_world_size(global_ranks)
    if cp_degree is None:
        cp_degree = CP8_CP_DEGREE
    kernel_assert(
        cp_degree in (CP4_CP_DEGREE, CP8_CP_DEGREE),
        f"{_ERROR_PREFIX} an LNC2 world of {global_ranks} ranks does not run CP{cp_degree}",
    )
    if cp_degree == CP8_CP_DEGREE:
        return CP8_T_SHARD, CP8_CP_DEGREE, CP8_TOKEN_SHARD, CP8_KEY_SIZE
    return CP4_T_SHARD, CP4_CP_DEGREE, CP4_TOKEN_SHARD, CP4_KEY_SIZE


def lnc2_head_shard(global_ranks: int, cp_degree: int) -> int:
    """CP groups per query group: two at CP4, whose chip pairs share the query path; one at CP8."""
    selected_lnc2_world_size(global_ranks)
    return CP4_HEAD_SHARD if cp_degree == CP4_CP_DEGREE else CP8_HEAD_SHARD


def frozen_scalar_topology(global_ranks: int, cp_degree: int | None = None) -> tuple[int, ...]:
    """Return the LNC2 scalar topology for one selected world size and CP degree: EP spans the world."""
    _, cp_degree, token_shard, key_size = lnc2_token_topology(global_ranks, cp_degree)
    return (
        cp_degree,
        lnc2_head_shard(global_ranks, cp_degree),
        token_shard,
        key_size,
        NUM_HEADS,
        QK_NOPE_HEAD_DIM,
        QK_ROPE_HEAD_DIM,
        KV_LORA_RANK,
        IDX_N_HEADS,
        IDX_ROPE_DIM,
        INDEX_TOPK,
        SPEC,
        global_ranks,
        TOP_K,
    )


def selected_lnc2_world_size(ep_size: int) -> int:
    """Return the LNC2 world size the caller selected through its EP degree: the two-node world."""
    kernel_assert(
        ep_size == WORLD_RANKS,
        f"{_ERROR_PREFIX} LNC2 EP degree must be {WORLD_RANKS}, got {ep_size}",
    )
    return ep_size


def lnc2_moe_widths(global_ranks: int) -> tuple[int, int, int, int]:
    """``(local experts, routed intermediate, shared sub-experts, shared intermediate)`` per LNC2 rank.

    The dense two-level MoE gives each rank ``E / world`` whole experts, two on two nodes. It splits the
    shared expert four ways over the chip, as two TP8 shards per rank: each shard keeps its own scales,
    so the pair runs as two sub-experts rather than one requantized shard.
    """
    return NUM_EXPERTS // global_ranks, ROUTED_INTERMEDIATE, TP_SIZE // CHIP_RANKS, SHARED_INTERMEDIATE


# Layer scheduling


def is_full_layer(
    layer: int,
    index_share_period: int = INDEX_SHARE_PERIOD,
    index_skip_topk_offset: int = INDEX_SKIP_TOPK_OFFSET,
    layer_offset: int = 0,
) -> bool:
    """Return whether one stack layer owns a full DSA indexer."""
    if index_share_period <= 0:
        return False
    model_layer = layer + layer_offset
    return max(model_layer - index_skip_topk_offset + 1, 0) % index_share_period == 0


def is_dense_layer(layer: int, layer_offset: int = 0) -> bool:
    """Return whether one stack layer is model layer 0, 1, or 2."""
    return layer + layer_offset < FIRST_DENSE_LAYERS


def num_full_layers(
    num_layers: int,
    index_share_period: int = INDEX_SHARE_PERIOD,
    index_skip_topk_offset: int = INDEX_SKIP_TOPK_OFFSET,
    layer_offset: int = 0,
) -> int:
    """Count full-indexer layers in a stack prefix."""
    return sum(
        1
        for layer in range(num_layers)
        if is_full_layer(
            layer,
            index_share_period,
            index_skip_topk_offset,
            layer_offset,
        )
    )


def num_dense_layers(num_layers: int, layer_offset: int = 0) -> int:
    """Count dense layers in a stack prefix."""
    return sum(1 for layer in range(num_layers) if is_dense_layer(layer, layer_offset))


def num_sparse_layers(num_layers: int, layer_offset: int = 0) -> int:
    """Count sparse-MoE layers in a stack prefix."""
    return num_layers - num_dense_layers(num_layers, layer_offset)


def layer_plan(
    num_layers: int,
    layer_offset: int = 0,
    index_share_period: int = INDEX_SHARE_PERIOD,
    index_skip_topk_offset: int = INDEX_SKIP_TOPK_OFFSET,
) -> tuple[tuple[int, str, bool, int | None, int | None, int | None], ...]:
    """Return pure trace-time layer dispatch and compact-axis indices.

    Each entry is ``(model_layer, kind, is_full, full_index, dense_index, sparse_index)``.
    ``full_index``, ``dense_index`` and ``sparse_index`` address the compact indexer, dense and
    sparse-MoE axes, respectively.
    """
    plan = []
    full_index = 0
    dense_index = 0
    sparse_index = 0
    for layer in range(num_layers):
        model_layer = layer + layer_offset
        is_full = is_full_layer(
            layer,
            index_share_period,
            index_skip_topk_offset,
            layer_offset,
        )
        is_dense = is_dense_layer(layer, layer_offset)
        plan.append(
            (
                model_layer,
                "dense" if is_dense else "sparse",
                is_full,
                full_index if is_full else None,
                dense_index if is_dense else None,
                None if is_dense else sparse_index,
            )
        )
        full_index += int(is_full)
        dense_index += int(is_dense)
        sparse_index += int(not is_dense)
    return tuple(plan)
