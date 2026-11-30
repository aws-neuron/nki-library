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

"""Pure shape helpers and store-backed inputs for the Trn2 FP8 giga stack."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import ml_dtypes
import numpy as np
import torch
from nki.collectives import ReplicaGroup
from nkilib.models.glm53_trn2.giga_kernel.core.attention.mla_tkg.mla_decode_attention_torch import (
    pack_kv_rows,
)
from nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.glm53_decode_giga_kernel_config import (
    CHIP_RANKS,
    CP4_T_SHARD,
    FIRST_DENSE_LAYERS,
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
    NODE_RANKS,
    NUM_EXPERTS,
    NUM_HEADS,
    NUM_MODEL_LAYERS,
    OPROJ_TP,
    QK_NOPE_HEAD_DIM,
    QK_ROPE_HEAD_DIM,
    ROUTED_INTERMEDIATE,
    SHARED_INTERMEDIATE,
    SPEC,
    TOP_K,
    TOTAL_DENSE_INTERMEDIATE,
    TP_SIZE,
    is_dense_layer,
    is_full_layer,
    kv_cache_stack_starts,
    lnc2_head_shard,
    lnc2_token_topology,
    num_dense_layers,
    num_full_layers,
    num_sparse_layers,
)

from test.integration.nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.idx_layout import (
    rr_local,
    rr_owner,
    rr_threshold,
)
from test.integration.nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.test_attention_block_utils import (
    DsaAttentionLayerConfig,
    _idx_slot_mapping,
    _kv_slot_mapping,
    _replica_groups,
)

_BF16_LAYER_FILES = (
    "input_norm_w_all",
    "wq_a_all",
    "wkv_a_all",
    "wq_b_all",
    "q_absorb_w_all",
    "out_absorb_w_all",
    "o_proj_w_all",
    "gamma_all",
    "router_weights_all",
)
_FP32_LAYER_FILES = (
    "q_norm_w_all",
    "kv_norm_w_all",
    "router_bias_all",
    "routed_gate_up_weights_scale_all",
    "routed_down_weights_scale_all",
    "shared_gate_up_weights_scale_all",
    "shared_down_weights_scale_all",
)
_FP8_PAYLOAD_LAYER_FILES = (
    "routed_gate_up_weights_all",
    "routed_down_weights_all",
    "shared_gate_up_weights_all",
    "shared_down_weights_all",
)
_SPARSE_LAYER_FILES = (
    "gamma_all",
    "router_weights_all",
    "router_bias_all",
    *_FP8_PAYLOAD_LAYER_FILES,
    "routed_gate_up_weights_scale_all",
    "routed_down_weights_scale_all",
    "shared_gate_up_weights_scale_all",
    "shared_down_weights_scale_all",
)
"""Per-layer files of the sparse-MoE layers only, which the kernel takes on a compact axis."""
_ROUTED_EXPERT_FILES = (
    "routed_gate_up_weights_all",
    "routed_down_weights_all",
    "routed_gate_up_weights_scale_all",
    "routed_down_weights_scale_all",
)
"""Per-layer files whose axis 1 is the rank's share of the 256 routed experts."""

BLOCK_FP8_STORE_FORMAT = "glm53-trn2-block-fp8-v1"
"""``store_config.json`` format of a store with block-FP8 experts, the only one the kernel takes."""


_BF16_DENSE_FILES = (
    "dense_gamma_all",
    "dense_gate_weights_all",
    "dense_up_weights_all",
    "dense_down_weights_all",
)
_BF16_INDEXER_FILES = (
    "idx_wq_b_all",
    "idx_wk_all",
    "idx_weights_proj_all",
)
_FP32_INDEXER_FILES = (
    "idx_k_norm_w_all",
    "idx_k_norm_b_all",
)


MTP_MODEL_LAYERS = 1
"""Model layers past the 78 target layers: the MTP draft layer (78)."""
TOTAL_SHARED_INTERMEDIATE = SHARED_INTERMEDIATE * TP_SIZE


@dataclass(frozen=True)
class Trn2Fp8GigaConfig:
    """One contiguous window of the frozen 78-layer model, optionally including the MTP layer."""

    num_layers: int
    layer_offset: int = 0
    share_rank_weights: bool = False
    nodes: int = 2
    """Trn2 node count, two: a 128-rank CP8 world, one row per rank, with the dense two-level MoE (two
    whole experts per rank)."""
    lnc2_cp_degree: int | None = None
    """LNC2 CP degree; None selects CP8 (see ``lnc2_token_topology``). CP4 runs two rows per rank and
    twice the sequences, with chip pairs sharing the query path (``query_cp_groups``)."""
    lnc2_cp_seqs: int = 1
    """Sequences per CP group: one."""
    context: int = 131072
    deterministic_inputs: bool = False
    """Pin every rank to shard position 0 so one weight set is built. Profiling only.

    See ``DsaAttentionLayerConfig.share_rank_weights``: byte counts and the whole
    schedule are unchanged, only the values repeat, and structural tensors keep
    their true per-rank coordinates.
    """

    def __post_init__(self) -> None:
        if self.num_layers < 1:
            raise ValueError("num_layers must be at least 1")
        if self.layer_offset < 0:
            raise ValueError("layer_offset must be non-negative")
        # +1 admits model layer 78, the MTP draft layer, whose tensors have the same layout as layers
        # 3..77 and so extend the same layer axis. Only stores built with GLM53_NUM_LAYERS=79
        # contain it.
        if self.layer_offset + self.num_layers > NUM_MODEL_LAYERS + MTP_MODEL_LAYERS:
            raise ValueError(
                f"layer window [{self.layer_offset}, {self.layer_offset + self.num_layers}) exceeds "
                f"{NUM_MODEL_LAYERS + MTP_MODEL_LAYERS}"
            )
        if self.nodes != 2:
            raise ValueError(f"the decode gigakernel runs on two nodes; got nodes={self.nodes}")
        if self.lnc2_cp_seqs != 1:
            raise ValueError(f"a CP group holds one sequence; got lnc2_cp_seqs={self.lnc2_cp_seqs}")
        context_alignment = self.cp_degree * 32
        if self.context < SPEC:
            raise ValueError(f"context must be at least spec={SPEC}, got {self.context}")
        if self.context % context_alignment:
            raise ValueError(
                f"context must be divisible by cp_degree * block_size = {context_alignment}, got {self.context}"
            )

    @property
    def model_layers(self) -> tuple[int, ...]:
        return tuple(
            range(
                self.layer_offset,
                self.layer_offset + self.num_layers,
            )
        )

    @property
    def full_layers(self) -> tuple[int, ...]:
        return tuple(
            model_layer
            for local_layer, model_layer in enumerate(self.model_layers)
            if is_full_layer(
                local_layer,
                INDEX_SHARE_PERIOD,
                INDEX_SKIP_TOPK_OFFSET,
                self.layer_offset,
            )
        )

    @property
    def dense_layers(self) -> tuple[int, ...]:
        return tuple(
            model_layer
            for local_layer, model_layer in enumerate(self.model_layers)
            if is_dense_layer(local_layer, self.layer_offset)
        )

    @property
    def sparse_layers(self) -> tuple[int, ...]:
        return tuple(
            model_layer
            for local_layer, model_layer in enumerate(self.model_layers)
            if not is_dense_layer(local_layer, self.layer_offset)
        )

    @property
    def full_axis(self) -> int:
        return max(len(self.full_layers), 1)

    @property
    def dense_axis(self) -> int:
        return max(len(self.dense_layers), 1)

    @property
    def sparse_axis(self) -> int:
        return max(len(self.sparse_layers), 1)

    @property
    def starts_shared(self) -> bool:
        return not is_full_layer(
            0,
            INDEX_SHARE_PERIOD,
            INDEX_SKIP_TOPK_OFFSET,
            self.layer_offset,
        )

    @property
    def global_ranks(self) -> int:
        return self.node_ranks * self.nodes

    @property
    def node_ranks(self) -> int:
        return NODE_RANKS

    @property
    def _lnc2_topology(self) -> tuple[int, int, int, int]:
        """``lnc2_token_topology`` of this point: ``(T_shard, cp_degree, token_shard, key_size)``."""
        return lnc2_token_topology(self.global_ranks, self.lnc2_cp_degree)

    @property
    def cp_degree(self) -> int:
        return self._lnc2_topology[1]

    @property
    def t_shard(self) -> int:
        return self._lnc2_topology[0]

    @property
    def token_shard(self) -> int:
        """Token groups per node."""
        return self._lnc2_topology[2]

    @property
    def key_size(self) -> int:
        return self._lnc2_topology[3]

    @property
    def query_cp_groups(self) -> int:
        """CP groups sharing one query projection, the kernel's ``head_shard`` (``lnc2_head_shard``)."""
        return lnc2_head_shard(self.global_ranks, self.cp_degree)

    @property
    def global_rows(self) -> int:
        """Token rows across the world."""
        return self.global_ranks * self.t_shard

    @property
    def tp_size(self) -> int:
        """Shared-expert and dense-MLP TP."""
        return TP_SIZE

    @property
    def oproj_tp(self) -> int:
        return OPROJ_TP

    @property
    def local_experts(self) -> int:
        return NUM_EXPERTS // self.global_ranks

    @property
    def shared_tp(self) -> int:
        """Ranks sharing the shared expert: the chip."""
        return CHIP_RANKS

    @property
    def routed_intermediate(self) -> int:
        return ROUTED_INTERMEDIATE

    @property
    def shared_experts(self) -> int:
        """Shared sub-experts per rank: the store's TP8 shards a narrower shared TP stacks."""
        return max(TP_SIZE // self.shared_tp, 1)

    @property
    def shared_intermediate(self) -> int:
        return TOTAL_SHARED_INTERMEDIATE // (self.shared_tp * self.shared_experts)

    @property
    def dense_intermediate(self) -> int:
        return TOTAL_DENSE_INTERMEDIATE // self.tp_size

    @property
    def kv_cache_stack_starts(self) -> tuple[int, ...]:
        """First layer of each upper latent-cache stack; empty for one stack."""
        attention = self.attention
        return kv_cache_stack_starts(self.num_layers, attention.num_blocks * attention.block_size * KV_CACHE_ROW_BYTES)

    @property
    def kv_cache_stacks(self) -> tuple[tuple[str, int, int], ...]:
        """``(input name, first layer, end layer)`` of every latent-cache stack, lowest first."""
        bounds = (0, *self.kv_cache_stack_starts, self.num_layers)
        names = ("kv_cache_all", *KV_CACHE_STACK_OUTPUT_NAMES)
        return tuple((names[i], bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1))

    @property
    def attention(self) -> DsaAttentionLayerConfig:
        return DsaAttentionLayerConfig(
            ranks=self.global_ranks,
            dp_size=self.global_ranks // (self.cp_degree * self.token_shard),
            cp_degree=self.cp_degree,
            head_shard=1,
            t_shard=self.t_shard,
            oproj_tp=self.oproj_tp,
            kv_scale=2.0**-6,
            share_rank_weights=self.share_rank_weights,
            context=self.context,
            key_shard=self.key_size,
            query_cp_groups=self.query_cp_groups,
            # The kernel's indexer key layout: round-robin on the latent cache's blocks.
            idx_round_robin=True,
        )


def all_full_model_layers() -> tuple[int, ...]:
    """Return the shipped model's exact full-indexer layer sequence."""
    return tuple(
        layer
        for layer in range(NUM_MODEL_LAYERS)
        if is_full_layer(
            layer,
            INDEX_SHARE_PERIOD,
            INDEX_SKIP_TOPK_OFFSET,
            0,
        )
    )


def indexer_owner_layers() -> tuple[int, ...]:
    """Return the full layer whose selection each model layer consumes."""
    owners = []
    current = None
    for layer in range(NUM_MODEL_LAYERS):
        if layer in all_full_model_layers():
            current = layer
        if current is None:
            raise AssertionError("model must start with a full indexer")
        owners.append(current)
    return tuple(owners)


def exact_replica_groups(cfg: Trn2Fp8GigaConfig | None = None) -> dict[str, ReplicaGroup]:
    """Build all frozen groups with their global rank IDs unchanged."""
    selected = cfg or Trn2Fp8GigaConfig(1)
    attention_groups = _replica_groups(selected.attention)
    return {
        **attention_groups,
        "tp": ReplicaGroup(
            [
                list(range(group_start, group_start + selected.tp_size))
                for group_start in range(0, selected.global_ranks, selected.tp_size)
            ]
        ),
    }


def expected_tensor_specs(cfg: Trn2Fp8GigaConfig) -> dict[str, tuple[np.dtype, tuple[int, ...]]]:
    """Return exact kernel-boundary dtypes and shapes without allocating tensors."""
    attention = cfg.attention
    bf16 = np.dtype(ml_dtypes.bfloat16)
    fp32 = np.dtype(np.float32)
    uint8 = np.dtype(np.uint8)
    uint32 = np.dtype(np.uint32)
    int32 = np.dtype(np.int32)
    layers = cfg.num_layers
    full = cfg.full_axis
    dense = cfg.dense_axis
    sparse = cfg.sparse_axis
    local_experts = cfg.local_experts
    t_shard = cfg.t_shard
    routed_gate_up_scale_shape = (
        sparse,
        local_experts,
        2,
        cfg.routed_intermediate // 128,
        HIDDEN_SIZE // 128,
    )
    routed_down_scale_shape = (
        sparse,
        local_experts,
        HIDDEN_SIZE // 128,
        cfg.routed_intermediate // 128,
    )
    shared_gate_up_scale_shape = (
        sparse,
        cfg.shared_experts,
        2,
        cfg.shared_intermediate // 128,
        HIDDEN_SIZE // 128,
    )
    shared_down_scale_shape = (
        sparse,
        cfg.shared_experts,
        HIDDEN_SIZE // 128,
        cfg.shared_intermediate // 128,
    )

    return {
        "x_shard": (bf16, (t_shard, HIDDEN_SIZE)),
        "input_norm_w_all": (bf16, (layers, 1, HIDDEN_SIZE)),
        "wq_a_all": (bf16, (layers, HIDDEN_SIZE, attention.q_lora_shard)),
        "wkv_a_all": (bf16, (layers, HIDDEN_SIZE, attention.kv_row_shard)),
        "q_norm_w_all": (fp32, (layers, 1, 2048)),
        "kv_norm_w_all": (fp32, (layers, 1, KV_LORA_RANK)),
        "wq_b_all": (bf16, (layers, 2048, attention.wq_b_shard)),
        "q_absorb_w_all": (
            bf16,
            (layers, NUM_HEADS // attention.query_group, QK_NOPE_HEAD_DIM, KV_LORA_RANK),
        ),
        "out_absorb_w_all": (bf16, (layers, KV_LORA_RANK, attention.nh_out, 256)),
        "o_proj_w_all": (bf16, (layers, attention.nh_out * 256, HIDDEN_SIZE)),
        "cos": (fp32, (attention.t_local, QK_ROPE_HEAD_DIM // 2)),
        "sin": (fp32, (attention.t_local, QK_ROPE_HEAD_DIM // 2)),
        "idx_wq_b_all": (bf16, (full, 2048, attention.idx_q_shard)),
        "idx_wk_all": (bf16, (full, HIDDEN_SIZE, IDX_HEAD_DIM)),
        "idx_k_norm_w_all": (fp32, (full, 1, IDX_HEAD_DIM)),
        "idx_k_norm_b_all": (fp32, (full, 1, IDX_HEAD_DIM)),
        "idx_weights_proj_all": (bf16, (full, HIDDEN_SIZE, IDX_N_HEADS)),
        "idx_cos": (fp32, (attention.t_local, IDX_ROPE_DIM // 2)),
        "idx_sin": (fp32, (attention.t_local, IDX_ROPE_DIM // 2)),
        "kv_cache_all": (
            uint8,
            (
                cfg.kv_cache_stacks[0][2],
                attention.num_blocks,
                1,
                attention.block_size,
                KV_CACHE_ROW_BYTES,
            ),
        ),
        "idx_k_cache_all": (
            bf16,
            (full, attention.idx_cache_rows, IDX_HEAD_DIM),
        ),
        "gamma_all": (bf16, (sparse, 1, HIDDEN_SIZE)),
        "router_weights_all": (
            bf16,
            (sparse, HIDDEN_SIZE, NUM_EXPERTS),
        ),
        "router_bias_all": (fp32, (sparse, 1, NUM_EXPERTS)),
        "routed_gate_up_weights_all": (
            uint8,
            (
                sparse,
                local_experts,
                HIDDEN_SIZE,
                2,
                cfg.routed_intermediate,
            ),
        ),
        "routed_gate_up_weights_scale_all": (
            fp32,
            routed_gate_up_scale_shape,
        ),
        "routed_down_weights_all": (
            uint8,
            (
                sparse,
                local_experts,
                cfg.routed_intermediate,
                HIDDEN_SIZE,
            ),
        ),
        "routed_down_weights_scale_all": (
            fp32,
            routed_down_scale_shape,
        ),
        "shared_gate_up_weights_all": (
            uint8,
            (
                sparse,
                cfg.shared_experts,
                HIDDEN_SIZE,
                2,
                cfg.shared_intermediate,
            ),
        ),
        "shared_gate_up_weights_scale_all": (
            fp32,
            shared_gate_up_scale_shape,
        ),
        "shared_down_weights_all": (
            uint8,
            (
                sparse,
                cfg.shared_experts,
                cfg.shared_intermediate,
                HIDDEN_SIZE,
            ),
        ),
        "shared_down_weights_scale_all": (
            fp32,
            shared_down_scale_shape,
        ),
        "dense_gamma_all": (bf16, (dense, 1, HIDDEN_SIZE)),
        "dense_gate_weights_all": (
            bf16,
            (dense, HIDDEN_SIZE, cfg.dense_intermediate),
        ),
        "dense_up_weights_all": (
            bf16,
            (dense, HIDDEN_SIZE, cfg.dense_intermediate),
        ),
        "dense_down_weights_all": (
            bf16,
            (dense, cfg.dense_intermediate, HIDDEN_SIZE),
        ),
        "rank_id": (uint32, (1, 1)),
        "kv_new_slot_mapping": (int32, (attention.num_seqs_local, SPEC)),
        "block_table": (int32, (attention.num_seqs_local, attention.table_width)),
        "positions": (int32, (attention.t_local,)),
        "idx_new_slot_mapping": (int32, (attention.t_local,)),
        "idx_positions": (int32, (attention.t_local,)),
        "key_offset": (int32, (1, 1)),
        "cp_pos_offset": (int32, (1, 1)),
        **{
            name: (
                uint8,
                (end - start, attention.num_blocks, 1, attention.block_size, KV_CACHE_ROW_BYTES),
            )
            for name, start, end in cfg.kv_cache_stacks[1:]
        },
    }


def stack_dir_from_env() -> Path | None:
    """Resolve the optional pre-sharded store used by hardware progression."""
    value = (os.environ.get("GLM53_TRN2_FP8_STACK_DIR") or os.environ.get("GLM53_STACK_DIR") or "").strip()
    return Path(value) if value else None


def validate_stack_store(stack_dir: Path, cfg: Trn2Fp8GigaConfig | None = None) -> None:
    """Reject a store from another format or topology."""
    selected = cfg or Trn2Fp8GigaConfig(1)
    metadata_path = stack_dir / "store_config.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"missing Trn2 FP8 store metadata: {metadata_path}")
    with metadata_path.open(encoding="utf-8") as stream:
        metadata = json.load(stream)
    if metadata.get("format") != BLOCK_FP8_STORE_FORMAT:
        raise ValueError(
            f"{metadata_path} has store format {metadata.get('format')!r}; the kernel takes block-FP8 experts "
            f"({BLOCK_FP8_STORE_FORMAT!r})"
        )
    # A store built for a narrower world, at the narrow TP widths, stands in for a wider point of
    # the same LNC: ``_load_resharded`` re-slices its expert, o_proj and shared/dense shards. The
    # attention and cache shards repeat with the CP group, so they carry over unchanged. LNC2 stores
    # are one node wide at CP4 or two nodes wide at CP8; the CP degree itself is checked below.
    store_ranks = int(metadata.get("ranks", NODE_RANKS))
    if store_ranks not in (NODE_RANKS, 2 * NODE_RANKS, selected.global_ranks) or (selected.global_ranks % store_ranks):
        raise ValueError(f"{metadata_path} reports an unusable LNC2 store world size {store_ranks}")
    # Exactly two store topologies are valid: the frozen 78 layers, or those plus the MTP layer (78),
    # which is a full-indexer layer. A window that reaches layer 78 therefore requires the latter.
    store_layers = NUM_MODEL_LAYERS
    full_layers = list(all_full_model_layers())
    if metadata.get("layers") == NUM_MODEL_LAYERS + MTP_MODEL_LAYERS:
        store_layers = NUM_MODEL_LAYERS + MTP_MODEL_LAYERS
        full_layers = full_layers + [NUM_MODEL_LAYERS]
    if selected.layer_offset + selected.num_layers > store_layers:
        raise ValueError(f"{metadata_path} holds {store_layers} layers; window {selected.model_layers} needs more")
    # Paired CP groups read the CP8 store of their world: their query shards are its CP8 shards, and
    # its caches, sized for CP8, are replaced by empty CP4 ones (see build_trn2_fp8_giga_inputs).
    expected = {
        "use_lnc2": True,
        "ranks": store_ranks,
        "cp_degree": selected.cp_degree * selected.query_cp_groups,
        "token_shard": selected.token_shard // selected.query_cp_groups,
        "oproj_tp": selected.oproj_tp,
        "ep": store_ranks,
        "tp": TP_SIZE,
        "layers": store_layers,
        "first_dense": FIRST_DENSE_LAYERS,
        "full_layers": full_layers,
    }
    mismatches = {key: (metadata.get(key), value) for key, value in expected.items() if metadata.get(key) != value}
    if mismatches:
        raise ValueError(f"{metadata_path} does not match frozen Trn2 FP8 topology: {mismatches}")


def store_world_size(stack_dir: Path) -> int:
    """The world size a store's per-rank shards were built for."""
    with (stack_dir / "store_config.json").open(encoding="utf-8") as stream:
        return int(json.load(stream)["ranks"])


def _load_window(
    stack_dir: Path,
    rank_id: int,
    name: str,
    window: slice,
    *,
    bf16: bool,
) -> np.ndarray:
    path = stack_dir / f"rank{rank_id:02d}" / f"{name}.npy"
    if not path.is_file():
        raise FileNotFoundError(f"missing rank tensor: {path}")
    value = np.load(path, mmap_mode="r")
    if bf16:
        value = value.view(ml_dtypes.bfloat16)
    return value[window]


_SHARED_LAYER_FILES = (
    "shared_gate_up_weights_all",
    "shared_gate_up_weights_scale_all",
    "shared_down_weights_all",
    "shared_down_weights_scale_all",
)


def replica_source_rank(cfg: Trn2Fp8GigaConfig, rank_id: int) -> int:
    """The one-node rank whose DATA (residual rows, cache contents) this rank carries.

    Multi-node DP replicas reuse the one-node batch, so every rank is checkable against the one-node
    reference of this rank, but each node ROTATES the sequences by its own amount. Identical replicas
    would hide an inter-node gather that mixes up nodes; rotated ones make it change the answer. The
    rank keeps its CP position, so its attention shards are the source rank's.
    """
    if cfg.global_rows == NODE_RANKS * CP4_T_SHARD:
        # The world carries the one-node batch exactly once: every rank holds its own rows.
        return rank_id
    node, local = divmod(rank_id, cfg.node_ranks)
    group, position = divmod(local, cfg.cp_degree)
    groups = cfg.node_ranks // cfg.cp_degree
    return ((group + node * groups // cfg.nodes) % groups) * cfg.cp_degree + position


def _replica_rank(rank_id: int, store_ranks: int) -> int:
    """The store rank holding this rank's attention and cache shards: same CP/key position."""
    return rank_id % store_ranks


def _slice_last(value: np.ndarray, axis: int, part: int, width: int) -> np.ndarray:
    index = [slice(None)] * value.ndim
    index[axis] = slice(part * width, (part + 1) * width)
    return value[tuple(index)]


def _load_resharded(cfg: Trn2Fp8GigaConfig, rank_id: int, stack_dir: Path, *, windows: dict) -> dict:
    """Load one rank's weight windows, re-slicing a narrower-world store to this point.

    A store holds shards for ``store_ranks`` ranks at shared/dense TP8 and o_proj TP16. A wider point
    takes each rank's shard out of the store rank holding the enclosing narrow shard:

    * attention and the replicated tensors: the store rank at the same CP/key position;
    * shared expert at TP4: TP8 positions ``2p`` and ``2p + 1`` side by side;
    * routed experts: the store ranks holding this rank's experts.
    """
    store_ranks = store_world_size(stack_dir)
    weight_rank = 0 if cfg.share_rank_weights else rank_id
    base_rank = _replica_rank(weight_rank, store_ranks)

    def load(name: str, window: slice, store_rank: int, bf16: bool) -> np.ndarray:
        return _load_window(stack_dir, store_rank, name, window, bf16=bf16)

    # A shared expert narrower than the store's TP8 stacks its TP8 shards as sub-experts: each shard
    # keeps the block scales it was quantized with.
    narrow_shared = {}
    if cfg.shared_tp < TP_SIZE:
        positions = [(weight_rank % cfg.shared_tp) * cfg.shared_experts + part for part in range(cfg.shared_experts)]
        for name in _SHARED_LAYER_FILES:
            narrow_shared[name] = np.concatenate([load(name, windows["sparse"], p, False) for p in positions], axis=1)
    inputs = {}
    for name in _BF16_LAYER_FILES + _FP32_LAYER_FILES + _FP8_PAYLOAD_LAYER_FILES:
        bf16 = name in _BF16_LAYER_FILES
        window = windows["sparse"] if name in _SPARSE_LAYER_FILES else windows["layer"]
        if name in _SHARED_LAYER_FILES and cfg.shared_tp < TP_SIZE:
            value = narrow_shared[name]
        elif name in _ROUTED_EXPERT_FILES:
            # The rank's experts may span several store ranks: a chip's 8 under two-node LNC2.
            store_experts = NUM_EXPERTS // store_ranks
            first_expert = weight_rank * cfg.local_experts
            last_expert = first_expert + cfg.local_experts
            parts = []
            for store_rank in range(first_expert // store_experts, -(-last_expert // store_experts)):
                part = load(name, window, store_rank, bf16)
                lo = max(first_expert - store_rank * store_experts, 0)
                hi = min(last_expert - store_rank * store_experts, store_experts)
                parts.append(part[:, lo:hi])
            value = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=1)
        else:
            value = load(name, window, base_rank, bf16)
        inputs[name] = value
    for name in _BF16_DENSE_FILES:
        inputs[name] = load(name, windows["dense"], base_rank, True)
    for name in _BF16_INDEXER_FILES + _FP32_INDEXER_FILES:
        inputs[name] = load(name, windows["indexer"], base_rank, name in _BF16_INDEXER_FILES)
    return inputs


def _round_robin_indexer_inputs(attention, cp_rank: int, key_rank: int, positions: np.ndarray) -> dict:
    """The indexer slots, thresholds and key offset of the round-robin key layout (``idx_layout``), or {}."""
    rr = attention.idx_rr_block
    if not rr:
        return {}
    if key_rank != cp_rank or rr != attention.block_size:
        raise ValueError(f"the round-robin indexer layout needs key rank == CP rank and block {attention.block_size}")
    ranks = attention.cp_degree
    slots = [
        rr_local(int(p), rr, ranks)
        if rr_owner(int(p), rr, ranks) == cp_rank and rr_local(int(p), rr, ranks) < attention.idx_keys
        else -1
        for p in positions
    ]
    return {
        "idx_new_slot_mapping": np.array(slots, dtype=np.int32),
        "idx_positions": np.array([rr_threshold(int(p), cp_rank, rr, ranks) for p in positions], dtype=np.int32),
        "key_offset": np.array([[cp_rank * rr]], dtype=np.int32),
    }


def _synthetic_weights(cfg: Trn2Fp8GigaConfig) -> dict:
    """Zero weights of the exact kernel-boundary shapes and dtypes, for compile-only targets."""
    specs = expected_tensor_specs(cfg)
    names = (
        _BF16_LAYER_FILES
        + _FP32_LAYER_FILES
        + _FP8_PAYLOAD_LAYER_FILES
        + _BF16_DENSE_FILES
        + _BF16_INDEXER_FILES
        + _FP32_INDEXER_FILES
    )
    return {name: np.zeros(specs[name][1], dtype=specs[name][0]) for name in names}


def build_trn2_fp8_giga_inputs(
    cfg: Trn2Fp8GigaConfig,
    rank_id: int,
    *,
    stack_dir: Path | None,
) -> dict:
    """Load one global rank's model window and build its structural tensors.

    ``stack_dir`` None builds zero weights and caches of the same shapes and dtypes: the compiled graph
    depends only on those, so a compile-only target needs no store.
    """
    if not 0 <= rank_id < cfg.global_ranks:
        raise ValueError(f"rank_id must be in [0, {cfg.global_ranks}), got {rank_id}")
    if stack_dir is None and cfg.deterministic_inputs:
        raise ValueError("deterministic_inputs needs a store")
    if stack_dir is not None:
        validate_stack_store(stack_dir, cfg)

    # Shared rank weights read shard position 0 for every rank (see ``_load_resharded``). Every
    # rank window has identical shapes, so byte counts and the schedule are untouched and one
    # store window serves all of them. Structural tensors below keep the true
    # rank_id -- pinning kv_new_slot_mapping would make every CP rank write the
    # cache and inflate the very traffic a profile exists to measure.
    data_rank = replica_source_rank(cfg, rank_id)

    attention = cfg.attention
    groups = exact_replica_groups(cfg)
    layer_window = slice(
        cfg.layer_offset,
        cfg.layer_offset + cfg.num_layers,
    )
    dense_window = (
        slice(
            cfg.layer_offset,
            cfg.layer_offset + len(cfg.dense_layers),
        )
        if cfg.dense_layers
        else slice(0, 1)
    )
    # The store keeps every model layer on its sparse-MoE axis, zero-padded at the dense layers; the
    # kernel takes only the window's sparse layers. A window without any reads slot 0 as its dummy.
    sparse_window = slice(cfg.sparse_layers[0], cfg.sparse_layers[-1] + 1) if cfg.sparse_layers else slice(0, 1)
    all_full = all_full_model_layers()
    indexer_base = sum(layer < cfg.layer_offset for layer in all_full)
    indexer_window = slice(
        indexer_base,
        indexer_base + cfg.full_axis,
    )

    if stack_dir is None:
        inputs = _synthetic_weights(cfg)
    else:
        inputs = _load_resharded(
            cfg,
            rank_id,
            stack_dir,
            windows={"layer": layer_window, "dense": dense_window, "sparse": sparse_window, "indexer": indexer_window},
        )

    if cfg.deterministic_inputs:
        cache_rng = np.random.default_rng(0x53A000 + data_rank)
        logical_cache = cache_rng.normal(
            scale=0.125,
            size=(
                cfg.num_layers,
                attention.num_blocks * attention.block_size,
                attention.kv_row_dim,
            ),
        ).astype(np.float32)
        packed_cache = [
            pack_kv_rows(
                torch.from_numpy(layer_cache),
                attention.kv_scale,
                attention.qk_rope_head_dim,
                attention.kv_lora_rank,
            )
            .numpy()
            .reshape(
                attention.num_blocks,
                1,
                attention.block_size,
                KV_CACHE_ROW_BYTES,
            )
            for layer_cache in logical_cache
        ]
        inputs["kv_cache_all.must_alias_input"] = np.stack(packed_cache)
        inputs["idx_k_cache_all.must_alias_input"] = np.asarray(
            cache_rng.normal(
                scale=0.125,
                size=(
                    cfg.full_axis,
                    attention.idx_cache_rows,
                    attention.idx_head_dim,
                ),
            ),
            dtype=np.float32,
        ).astype(ml_dtypes.bfloat16)
    else:
        kv_shape = (cfg.num_layers, attention.num_blocks, 1, attention.block_size, KV_CACHE_ROW_BYTES)
        kv_cache = (
            np.zeros(kv_shape, dtype=np.uint8)
            if stack_dir is None
            else _load_window(
                stack_dir,
                _replica_rank(0 if cfg.share_rank_weights else data_rank, store_world_size(stack_dir)),
                "kv_cache_all",
                layer_window,
                bf16=False,
            )
        )
        if kv_cache.shape != kv_shape:
            # The store's caches are sized for its own context; any other context runs on an empty
            # cache of the right size. Profiling and compilation only: there is no golden for it.
            kv_cache = np.zeros(kv_shape, dtype=np.uint8)
        inputs["kv_cache_all.must_alias_input"] = kv_cache
        inputs["idx_k_cache_all.must_alias_input"] = np.zeros(
            (
                cfg.full_axis,
                attention.idx_cache_rows,
                attention.idx_head_dim,
            ),
            dtype=ml_dtypes.bfloat16,
        )
    kv_cache = inputs["kv_cache_all.must_alias_input"]
    for name, start, end in cfg.kv_cache_stacks:
        inputs[f"{name}.must_alias_input"] = kv_cache[start:end]

    coords = attention.coords(rank_id)
    cp_rank = coords["cp"]
    key_rank = coords["key_rank"]
    block_table = np.full(
        (attention.num_seqs_local, attention.table_width),
        -1,
        dtype=np.int32,
    )
    block_table[:, 1:] = np.arange(
        attention.num_blocks,
        dtype=np.int32,
    ).reshape(
        attention.num_seqs_local,
        attention.local_blocks_per_seq,
    )
    cp_shift = (attention.cp_degree - cp_rank) * attention.block_size
    key_base = key_rank * attention.idx_keys
    # Every local sequence's spec rows at the same positions, sequence-major.
    positions = np.tile(
        np.arange(attention.prior_len, attention.prior_len + attention.spec, dtype=np.int32),
        attention.num_seqs_local,
    )

    if cfg.deterministic_inputs:
        columns = np.arange(HIDDEN_SIZE, dtype=np.float32)
        x_shard = np.stack(
            [
                np.sin(columns * np.float32(1.0 / 257.0) + np.float32(data_rank * cfg.t_shard + row))
                for row in range(cfg.t_shard)
            ]
        ).astype(ml_dtypes.bfloat16)
    else:
        x_shard = np.zeros(
            (cfg.t_shard, HIDDEN_SIZE),
            dtype=ml_dtypes.bfloat16,
        )

    inputs.update(
        {
            "x_shard": x_shard,
            # The query path's RoPE rows: its query group's token slices.
            "cos": np.ones(
                (attention.query_rows, QK_ROPE_HEAD_DIM // 2),
                dtype=np.float32,
            ),
            "sin": np.zeros(
                (attention.query_rows, QK_ROPE_HEAD_DIM // 2),
                dtype=np.float32,
            ),
            "idx_cos": np.ones(
                (attention.t_local, IDX_ROPE_DIM // 2),
                dtype=np.float32,
            ),
            "idx_sin": np.zeros(
                (attention.t_local, IDX_ROPE_DIM // 2),
                dtype=np.float32,
            ),
            "kv_new_slot_mapping": _kv_slot_mapping(
                attention,
                cp_rank,
                block_table,
            ),
            "block_table": block_table,
            "positions": positions + cp_shift,
            "idx_new_slot_mapping": np.tile(_idx_slot_mapping(attention, key_rank), attention.idx_seqs),
            "idx_positions": positions - key_base,
            "key_offset": np.array([[key_base]], dtype=np.int32),
            **_round_robin_indexer_inputs(attention, cp_rank, key_rank, positions),
            "cp_pos_offset": np.array([[cp_shift]], dtype=np.int32),
            "rank_id": np.array([[rank_id]], dtype=np.uint32),
            "token_replica_group": groups["token"],
            "cp_replica_group": groups["cp"],
            "key_replica_group": groups["key"],
            "oproj_replica_group": groups["oproj"],
            "tp_replica_group": groups["tp"],
            "num_layers": cfg.num_layers,
            "layer_offset": cfg.layer_offset,
            "index_share_period": INDEX_SHARE_PERIOD,
            "index_skip_topk_offset": INDEX_SKIP_TOPK_OFFSET,
            "cp_degree": cfg.cp_degree,
            "head_shard": cfg.query_cp_groups,
            "token_shard": cfg.token_shard,
            "key_size": cfg.key_size,
            "num_heads": NUM_HEADS,
            "qk_nope_head_dim": QK_NOPE_HEAD_DIM,
            "qk_rope_head_dim": QK_ROPE_HEAD_DIM,
            "kv_lora_rank": KV_LORA_RANK,
            "idx_n_heads": IDX_N_HEADS,
            "idx_rope_dim": IDX_ROPE_DIM,
            "index_topk": INDEX_TOPK,
            "spec": SPEC,
            "softmax_scale": (QK_NOPE_HEAD_DIM + QK_ROPE_HEAD_DIM) ** -0.5,
            "kv_scale": attention.kv_scale,
            "rms_norm_eps": 1e-5,
            "latent_norm_eps": 1e-6,
            "idx_norm_eps": 1e-6,
            "ep_size": cfg.global_ranks,
            "top_k": TOP_K,
            "routed_scaling_factor": 2.5,
        }
    )
    if cfg.starts_shared:
        selection = np.full((attention.t_local, INDEX_TOPK), -1, dtype=np.int32)
        live_keys = min(attention.prior_len, INDEX_TOPK)
        selection[:, :live_keys] = np.arange(live_keys, dtype=np.int32)
        inputs["prev_gather_indices"] = selection

    expected_specs = expected_tensor_specs(cfg)
    for name in _FP32_LAYER_FILES + _FP8_PAYLOAD_LAYER_FILES:
        expected_dtype, expected_shape = expected_specs[name]
        value = inputs[name]
        if value.dtype != expected_dtype or value.shape != expected_shape:
            raise ValueError(
                f"{name} from {stack_dir} has dtype={value.dtype} shape={value.shape}, "
                f"expected dtype={expected_dtype} shape={expected_shape}"
            )
    return inputs


def layer_axis_indices(
    cfg: Trn2Fp8GigaConfig,
) -> tuple[tuple[int, int, int | None, int | None, int | None], ...]:
    """Return ``(local, model, full_index, dense_index, sparse_index)`` for each layer."""
    result = []
    for local_layer, model_layer in enumerate(cfg.model_layers):
        full_index = (
            num_full_layers(
                local_layer,
                INDEX_SHARE_PERIOD,
                INDEX_SKIP_TOPK_OFFSET,
                cfg.layer_offset,
            )
            if is_full_layer(
                local_layer,
                INDEX_SHARE_PERIOD,
                INDEX_SKIP_TOPK_OFFSET,
                cfg.layer_offset,
            )
            else None
        )
        is_dense = is_dense_layer(local_layer, cfg.layer_offset)
        dense_index = num_dense_layers(local_layer, cfg.layer_offset) if is_dense else None
        sparse_index = None if is_dense else num_sparse_layers(local_layer, cfg.layer_offset)
        result.append(
            (
                local_layer,
                model_layer,
                full_index,
                dense_index,
                sparse_index,
            )
        )
    return tuple(result)
