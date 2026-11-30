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

"""Input and topology helpers for the Trn2/LNC2 dense decode tests."""

from dataclasses import dataclass

import ml_dtypes
import numpy as np
from nki.collectives import ReplicaGroup
from nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.dense_block import (
    HIDDEN_SIZE,
    INTERMEDIATE_SHARD,
    T_SHARD,
    TP_SIZE,
    TP_TOKENS,
    WORLD_RANKS,
)


@dataclass(frozen=True)
class DenseDecodeTestConfig:
    """Dense decode dimensions; production tensor widths remain the default."""

    ranks: int = TP_SIZE
    hidden: int = HIDDEN_SIZE
    intermediate: int = INTERMEDIATE_SHARD
    t_shard: int = T_SHARD
    eps: float = 1e-5

    @property
    def tp_tokens(self) -> int:
        return self.t_shard * TP_SIZE


def contiguous_tp8_groups(ranks: int = WORLD_RANKS) -> list[list[int]]:
    """Return the consecutive TP8 rank groups the GLM5.3 dense layer uses."""
    if ranks <= 0 or ranks % TP_SIZE:
        raise ValueError(f"ranks must be a positive multiple of {TP_SIZE}, got {ranks}")
    return [list(range(start, start + TP_SIZE)) for start in range(0, ranks, TP_SIZE)]


def tp8_replica_group(ranks: int = WORLD_RANKS) -> ReplicaGroup:
    """Build a ReplicaGroup whose order preserves contiguous global token rows."""
    return ReplicaGroup(contiguous_tp8_groups(ranks))


def global_token_rows(rank_id: int, t_shard: int = T_SHARD) -> tuple[int, int]:
    """Return the half-open global token interval owned by one logical rank."""
    return rank_id * t_shard, (rank_id + 1) * t_shard


def _bf16_random(rng: np.random.Generator, shape: tuple[int, ...], scale: float) -> np.ndarray:
    values = rng.standard_normal(shape, dtype=np.float32) * scale
    return values.astype(ml_dtypes.bfloat16)


def build_local_inputs(
    *,
    hidden: int = 512,
    intermediate: int = 128,
    tokens: int = TP_TOKENS,
    seed: int = 17,
) -> dict:
    """Build one rank-local RMSNorm+MLP test point."""
    rng = np.random.default_rng(seed)
    return {
        "hidden": _bf16_random(rng, (tokens, hidden), 0.2),
        "gamma": _bf16_random(rng, (1, hidden), 0.05) + ml_dtypes.bfloat16(1.0),
        "gate_weights": _bf16_random(rng, (hidden, intermediate), 0.02),
        "up_weights": _bf16_random(rng, (hidden, intermediate), 0.02),
        "down_weights": _bf16_random(rng, (intermediate, hidden), 0.02),
        "eps": 1e-5,
    }


def build_exact_local_compile_inputs(_) -> dict:
    """Allocate exact H=6144/I=1536 tensors for rank-local LNC2 compilation."""
    bf16 = ml_dtypes.bfloat16
    return {
        "hidden": np.zeros((TP_TOKENS, HIDDEN_SIZE), dtype=bf16),
        "gamma": np.ones((1, HIDDEN_SIZE), dtype=bf16),
        "gate_weights": np.zeros((HIDDEN_SIZE, INTERMEDIATE_SHARD), dtype=bf16),
        "up_weights": np.zeros((HIDDEN_SIZE, INTERMEDIATE_SHARD), dtype=bf16),
        "down_weights": np.zeros((INTERMEDIATE_SHARD, HIDDEN_SIZE), dtype=bf16),
        "eps": 1e-5,
    }


def build_dense_decode_inputs(cfg: DenseDecodeTestConfig, rank_id: int) -> dict:
    """Build an exact-width TP8 correctness input for one logical rank."""
    rng = np.random.default_rng(1009 + rank_id)
    gamma_rng = np.random.default_rng(2003)
    return {
        "x_shard": _bf16_random(rng, (cfg.t_shard, cfg.hidden), 0.2),
        # RMSNorm weights are replicated, not TP-sharded.
        "gamma": _bf16_random(gamma_rng, (1, cfg.hidden), 0.03) + ml_dtypes.bfloat16(1.0),
        "gate_weights": _bf16_random(rng, (cfg.hidden, cfg.intermediate), 0.01),
        "up_weights": _bf16_random(rng, (cfg.hidden, cfg.intermediate), 0.01),
        "down_weights": _bf16_random(rng, (cfg.intermediate, cfg.hidden), 0.01),
        "tp_replica_group": tp8_replica_group(cfg.ranks),
        "eps": cfg.eps,
    }


def build_all_gather_probe_inputs(cfg: DenseDecodeTestConfig, rank_id: int) -> dict:
    """Build distinct exact-width rank rows for the symmetric SBUF probe."""
    rng = np.random.default_rng(3001 + rank_id)
    return {
        "x_shard": _bf16_random(rng, (cfg.t_shard, cfg.hidden), 0.2),
        "tp_replica_group": tp8_replica_group(cfg.ranks),
    }


def build_reduce_scatter_probe_inputs(cfg: DenseDecodeTestConfig, rank_id: int) -> dict:
    """Build exactly representable rank/row/column-coded reduction inputs."""
    rank_code = np.float32(rank_id + 1)
    row_code = np.arange(cfg.tp_tokens, dtype=np.float32)[:, None]
    column_index = np.arange(cfg.hidden, dtype=np.int32)
    column_code = (column_index % TP_SIZE + (column_index >= cfg.hidden // 2).astype(np.int32) * 4).astype(np.float32)[
        None, :
    ]
    partial = (rank_code + row_code + column_code).astype(ml_dtypes.bfloat16)
    return {
        "partial_shared": partial,
        "tp_replica_group": tp8_replica_group(cfg.ranks),
    }


def build_exact_production_compile_inputs(rank_id: int = 0, t_shard: int = T_SHARD) -> dict:
    """Allocate one rank's dense inputs at the gigakernel's shapes: ``t_shard`` rows, the world's TP8 groups."""
    del rank_id
    bf16 = ml_dtypes.bfloat16
    return {
        "x_shard": np.zeros((t_shard, HIDDEN_SIZE), dtype=bf16),
        "gamma": np.ones((1, HIDDEN_SIZE), dtype=bf16),
        "gate_weights": np.zeros((HIDDEN_SIZE, INTERMEDIATE_SHARD), dtype=bf16),
        "up_weights": np.zeros((HIDDEN_SIZE, INTERMEDIATE_SHARD), dtype=bf16),
        "down_weights": np.zeros((INTERMEDIATE_SHARD, HIDDEN_SIZE), dtype=bf16),
        "tp_replica_group": tp8_replica_group(WORLD_RANKS),
        "eps": 1e-5,
    }
