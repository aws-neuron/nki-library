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

"""The canonical per-rank inputs of the GLM5.3 gigakernel, shared by the compile targets and the two-node
harness.

``InputContract.digest`` identifies one input set (layers, positions, batch, world), so a harness can key
golden caches by it; ``BUILDER_VERSION`` changes whenever the builder's output does.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

BUILDER_VERSION = 4
MODEL_LAYERS = 78
CURRENT_TOKENS = 8
HIDDEN_SIZE = 6144
PRODUCTION_CONTEXT = 131072
BATCH_SIZES = (16, 32)
"""Sequences the two-node world serves: 16 at CP8, 32 as the CP4 pair."""
NODE_COUNTS = (2,)


def selected_lnc2_cp_degree(nodes: int, cp_degree: int | None = None) -> int:
    """The CP degree of the two-node LNC2 world: CP8 unless it asks for the CP4 pair.

    The kernel's ``lnc2_token_topology`` applies the same defaults.
    """
    if nodes not in NODE_COUNTS or cp_degree not in (None, 4, 8):
        raise ValueError(f"an LNC2 world of {nodes} nodes does not run CP{cp_degree}")
    return cp_degree or 8


def world_batch_size(lnc: int, nodes: int, cp_degree: int | None = None, cp_seqs: int = 1) -> int:
    """Sequences the selected LNC2 world serves: 16 per node as the CP4 pair, 8 per node at CP8. ``cp_seqs``
    must be 1 (one sequence per CP group)."""
    if lnc != 2:
        raise ValueError(f"lnc must be 2, got {lnc}")
    if selected_lnc2_cp_degree(nodes, cp_degree) == 8:
        return 8 * cp_seqs * nodes
    return 16 * nodes


@dataclass(frozen=True)
class CanonicalInputContract:
    """Topology-independent numerical identity for reusable F/Q goldens."""

    num_layers: int = 1
    layer_offset: int = 3
    prior_tokens: int = 248
    current_tokens: int = CURRENT_TOKENS
    context: int = PRODUCTION_CONTEXT
    batch_size: int = 16

    def __post_init__(self) -> None:
        if self.num_layers < 1:
            raise ValueError("num_layers must be positive")
        if self.layer_offset < 0 or self.layer_offset + self.num_layers > MODEL_LAYERS:
            raise ValueError(
                f"layer window [{self.layer_offset}, {self.layer_offset + self.num_layers}) exceeds {MODEL_LAYERS}"
            )
        if self.current_tokens != CURRENT_TOKENS:
            raise ValueError(
                f"compiled gigakernel ABI requires current_tokens={CURRENT_TOKENS}, got {self.current_tokens}"
            )
        if self.batch_size not in BATCH_SIZES:
            raise ValueError(f"compiled gigakernel ABI requires batch_size in {BATCH_SIZES}, got {self.batch_size}")
        if self.prior_tokens < 0 or self.prior_tokens + self.current_tokens > self.context:
            raise ValueError(
                f"prior_tokens must be in [0, {self.context - self.current_tokens}], got {self.prior_tokens}"
            )

    @property
    def output_shape(self) -> tuple[int, int]:
        return (self.batch_size * self.current_tokens, HIDDEN_SIZE)

    @property
    def scope(self) -> str:
        return "layer" if self.num_layers == 1 else "full78"

    def identity(self) -> dict[str, Any]:
        return {
            "builder": "input_contract.build_inputs",
            "builder_version": BUILDER_VERSION,
            "weights": "block_fp8_store",
            "cache": "existing_production_size",
            "rope": "generated_identity",
            "logical_layout": "[batch,current_tokens,hidden]",
            **asdict(self),
            "output_shape": list(self.output_shape),
        }

    def digest(self) -> str:
        encoded = json.dumps(
            self.identity(),
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class InputContract:
    """Canonical numerical contract plus one selected device materialization. ``lnc`` must be 2."""

    lnc: int
    num_layers: int = 1
    layer_offset: int = 3
    prior_tokens: int = 248
    current_tokens: int = CURRENT_TOKENS
    context: int = PRODUCTION_CONTEXT
    batch_size: int = 16
    nodes: int = 2
    lnc2_cp_degree: int | None = None
    """LNC2 CP degree; None selects the world's own (see ``selected_lnc2_cp_degree``)."""
    lnc2_cp_seqs: int = 1
    """Sequences per CP group; must be 1."""

    def __post_init__(self) -> None:
        if self.lnc != 2:
            raise ValueError(f"lnc must be 2, got {self.lnc}")
        if self.lnc2_cp_seqs != 1:
            raise ValueError(f"a CP group holds one sequence, got lnc2_cp_seqs={self.lnc2_cp_seqs}")
        if self.nodes not in NODE_COUNTS:
            raise ValueError(f"nodes must be one of {NODE_COUNTS}, got {self.nodes}")
        if self.world_size * self.token_rows_per_rank != self.batch_size * self.current_tokens:
            raise ValueError(
                f"{self.world_size} ranks x {self.token_rows_per_rank} rows "
                f"!= batch {self.batch_size} x {self.current_tokens} current tokens"
            )
        if self.num_layers < 1:
            raise ValueError("num_layers must be positive")
        if self.layer_offset < 0 or self.layer_offset + self.num_layers > MODEL_LAYERS:
            raise ValueError(
                f"layer window [{self.layer_offset}, {self.layer_offset + self.num_layers}) exceeds {MODEL_LAYERS}"
            )
        if self.current_tokens != CURRENT_TOKENS:
            raise ValueError(
                f"compiled gigakernel ABI requires current_tokens={CURRENT_TOKENS}, got {self.current_tokens}"
            )
        if self.batch_size not in BATCH_SIZES:
            raise ValueError(f"compiled gigakernel ABI requires batch_size in {BATCH_SIZES}, got {self.batch_size}")
        if self.prior_tokens < 0 or self.prior_tokens + self.current_tokens > self.context:
            raise ValueError(
                f"prior_tokens must be in [0, {self.context - self.current_tokens}], got {self.prior_tokens}"
            )

    @property
    def world_size(self) -> int:
        return 64 * self.nodes

    @property
    def token_rows_per_rank(self) -> int:
        """One at CP8; two at CP4."""
        return 1 if selected_lnc2_cp_degree(self.nodes, self.lnc2_cp_degree) == 8 else 2

    @property
    def output_shape(self) -> tuple[int, int]:
        return (self.token_rows_per_rank, HIDDEN_SIZE)

    @property
    def scope(self) -> str:
        return "layer" if self.num_layers == 1 else "full78"

    @property
    def canonical(self) -> CanonicalInputContract:
        return CanonicalInputContract(
            num_layers=self.num_layers,
            layer_offset=self.layer_offset,
            prior_tokens=self.prior_tokens,
            current_tokens=self.current_tokens,
            context=self.context,
            batch_size=self.batch_size,
        )

    def identity(self) -> dict[str, Any]:
        return {
            **self.canonical.identity(),
            "materialization": {
                "lnc": self.lnc,
                "nodes": self.nodes,
                "world_size": self.world_size,
                "token_rows_per_rank": self.token_rows_per_rank,
                "lnc2_cp_seqs": self.lnc2_cp_seqs,
                "rank_output_shape": list(self.output_shape),
            },
            "world_size": self.world_size,
        }

    def digest(self) -> str:
        encoded = json.dumps(
            self.identity(),
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


def build_inputs(
    contract: InputContract,
    rank_id: int,
    *,
    stack_dir: Path | None,
    share_rank_weights: bool = False,
    copy_aliases: bool = True,
) -> dict[str, Any]:
    """Build one rank by sharding the canonical 128-row logical input; ``stack_dir`` None builds zero weights."""
    from nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.glm53_decode_giga_kernel_config import (
        HIDDEN_SIZE as KERNEL_HIDDEN_SIZE,
    )
    from nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.glm53_decode_giga_kernel_config import (
        IDX_ROPE_DIM,
        INDEX_TOPK,
        QK_ROPE_HEAD_DIM,
        SPEC,
    )

    from test.integration.nkilib.models.glm53_trn2.giga_kernel.experimental.glm53 import (
        test_glm53_decode_giga_kernel_utils as input_utils,
    )

    if KERNEL_HIDDEN_SIZE != HIDDEN_SIZE or SPEC != contract.current_tokens:
        raise ValueError(
            f"input contract constants differ from the compiled kernel: hidden={KERNEL_HIDDEN_SIZE}, spec={SPEC}"
        )
    config = input_utils.Trn2Fp8GigaConfig(
        num_layers=contract.num_layers,
        layer_offset=contract.layer_offset,
        share_rank_weights=share_rank_weights,
        nodes=contract.nodes,
        lnc2_cp_degree=contract.lnc2_cp_degree,
        lnc2_cp_seqs=contract.lnc2_cp_seqs,
        context=contract.context,
        deterministic_inputs=False,
    )
    if config.global_ranks != contract.world_size:
        raise ValueError(
            f"builder topology exposes {config.global_ranks} ranks, contract requires {contract.world_size}"
        )
    inputs = input_utils.build_trn2_fp8_giga_inputs(
        config,
        rank_id,
        stack_dir=stack_dir,
    )

    # References and NRT both update aliases. Never write through store memmaps.
    if copy_aliases:
        for name in (
            "kv_cache_all.must_alias_input",
            "idx_k_cache_all.must_alias_input",
        ):
            inputs[name] = np.array(inputs[name], copy=True)

    # Multi-node replicas carry a rotation of the one-node batch; see ``replica_source_rank``.
    data_rank = input_utils.replica_source_rank(config, rank_id)
    x_shard = np.empty((config.t_shard, HIDDEN_SIZE), dtype=inputs["x_shard"].dtype)
    columns = np.arange(HIDDEN_SIZE, dtype=np.float32)
    for local_row in range(config.t_shard):
        global_row = data_rank * config.t_shard + local_row
        x_shard[local_row] = np.sin(columns * np.float32(1.0 / 257.0) + np.float32(global_row)).astype(x_shard.dtype)
    inputs["x_shard"] = x_shard

    attention = config.attention
    rows = attention.t_local
    # The query path's RoPE rows cover its query group's token slices.
    inputs["cos"] = np.ones(
        (attention.query_rows, QK_ROPE_HEAD_DIM // 2),
        dtype=np.float32,
    )
    inputs["sin"] = np.zeros(
        (attention.query_rows, QK_ROPE_HEAD_DIM // 2),
        dtype=np.float32,
    )
    inputs["idx_cos"] = np.ones(
        (rows, IDX_ROPE_DIM // 2),
        dtype=np.float32,
    )
    inputs["idx_sin"] = np.zeros(
        (rows, IDX_ROPE_DIM // 2),
        dtype=np.float32,
    )

    coordinates = attention.coords(rank_id)
    cp_rank = coordinates["cp"]
    key_rank = coordinates["key_rank"]
    positions = np.arange(
        contract.prior_tokens,
        contract.prior_tokens + SPEC,
        dtype=np.int32,
    )
    cp_shift = (attention.cp_degree - cp_rank) * attention.block_size
    key_base = key_rank * attention.idx_keys
    block_table = inputs["block_table"]

    kv_slots = np.full(
        (attention.num_seqs_local, SPEC),
        -1,
        dtype=np.int32,
    )
    for sequence in range(attention.num_seqs_local):
        for row, position in enumerate(positions):
            global_block = int(position) // attention.block_size
            if global_block % attention.cp_degree != cp_rank:
                continue
            local_block = global_block // attention.cp_degree
            if local_block >= attention.local_blocks_per_seq:
                continue
            kv_slots[sequence, row] = (
                int(block_table[sequence, local_block + 1]) * attention.block_size
                + int(position) % attention.block_size
            )

    idx_slots = np.full((SPEC,), -1, dtype=np.int32)
    for row, position in enumerate(positions):
        local_position = int(position) - key_base
        if 0 <= local_position < attention.idx_keys:
            idx_slots[row] = local_position

    # The CP group's one sequence.
    inputs["kv_new_slot_mapping"] = kv_slots
    inputs["positions"] = np.tile(positions + cp_shift, attention.num_seqs_local)
    inputs["idx_new_slot_mapping"] = np.tile(idx_slots, attention.num_seqs_local)
    inputs["idx_positions"] = np.tile(positions - key_base, attention.num_seqs_local)
    if config.starts_shared:
        selection = np.full((rows, INDEX_TOPK), -1, dtype=np.int32)
        live_keys = min(contract.prior_tokens, INDEX_TOPK)
        selection[:, :live_keys] = np.arange(live_keys, dtype=np.int32)
        inputs["prev_gather_indices"] = selection
    return inputs
