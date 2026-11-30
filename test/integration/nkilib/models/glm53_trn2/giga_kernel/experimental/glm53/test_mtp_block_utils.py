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

"""Input builder for the GLM5.3 MTP draft prologue composition tests."""

from dataclasses import dataclass

import neuron_dtypes as dt
import nki.language as nl
import numpy as np
from nki.collectives import ReplicaGroup

RMS_NORM_EPS = 1e-5
"""GLM5.3's ``config.rms_norm_eps``, shared by ``enorm`` and ``hnorm``."""

_TABLE_SEED = 9100
"""Base seed for the embedding slice, offset per rank so no two shards hold the same rows."""

_SHARED_SEED = 31
"""Seed for every REPLICATED tensor: the query group's ranks work on the same rows, so a per-rank
``previous_hidden`` would make the gathered row meaningless."""

_WEIGHT_STD = 0.02
"""Small on purpose: a 12288-long bf16 dot product from N(0, 1) weights has a relative error
dominated by cancellation, which would measure the test data rather than the kernel."""

_GAMMA_STD = 0.02
"""Gammas as ``1 + N(0, std)``; a zero-mean gamma would scale both normed halves to noise."""

_BASE_POSITION = 65537
"""First slot's absolute position -- large and non-zero, as a decode replay is."""


@dataclass
class MtpDraftPrologueConfig:
    """One sharding + shape point for the draft prologue composition.

    Attributes:
        ranks: N and W together -- both groups are the gigakernel's 8-rank query group.
        rows: T, rows to embed and project: S at a later draft step, 8 S at MTP_0.
        sequences: rows in the replicated ``token_ids``.
        hidden: H, the real 6144 so that H_out is the production 768.
        vocab: V. Deliberately small: the gather at production V_s is covered by its own test, and a
            1.9 GB table per run would buy nothing but wall clock.
        id_case: which token ids to plant. See ``_token_ids``.
        zero_position: put slot 0 at position 0 so the prologue's embedding mask is taken.
    """

    ranks: int = 8
    rows: int = 1
    sequences: int = 16
    hidden: int = 6144
    vocab: int = 8192
    id_case: str = "spread"
    zero_position: bool = False

    @property
    def vocab_shard(self) -> int:
        """This rank's vocab rows, ``V / W``."""
        if self.vocab % self.ranks:
            raise ValueError(f"vocab {self.vocab} must divide by ranks {self.ranks}")
        return self.vocab // self.ranks

    @property
    def hidden_shard(self) -> int:
        """This rank's ``eh_proj`` output columns, ``H / N`` -- 768 at the production N of 8."""
        if self.hidden % self.ranks:
            raise ValueError(f"hidden {self.hidden} must divide by ranks {self.ranks}")
        return self.hidden // self.ranks

    @property
    def replica_group(self) -> ReplicaGroup:
        """One group naming every rank of the block. Serves as both the embed and hidden group."""
        return ReplicaGroup([list(range(self.ranks))])


def _token_ids(cfg: MtpDraftPrologueConfig) -> np.ndarray:
    """Build the replicated ``[sequences, 1]`` id column.

    * ``spread``: pseudo-random ids, so the owning rank varies by slot.
    * ``boundary``: first and last id of each shard, where an off-by-one in the ownership test and the
      out-of-bounds sentinel collide.
    * ``oob``: ids past ``V``, owned by nobody, so the embedding reduces to exact zeros and eh_proj
      runs on ``hnorm`` alone -- the same arithmetic the position mask gives, by a different route.
    """
    n = cfg.sequences
    v_s = cfg.vocab_shard

    if cfg.id_case == "spread":
        return np.random.default_rng(17).integers(0, cfg.vocab, size=(n, 1)).astype(np.int32)
    if cfg.id_case == "boundary":
        edges = []
        for shard in range(cfg.ranks):
            edges.extend([shard * v_s, shard * v_s + v_s - 1])
        return np.array(edges[:n], dtype=np.int32).reshape(n, 1)
    if cfg.id_case == "oob":
        return np.full((n, 1), cfg.vocab, dtype=np.int32)
    raise ValueError(f"unknown id_case {cfg.id_case!r}")


def build_mtp_draft_prologue_inputs(cfg: MtpDraftPrologueConfig, rank_id: int) -> dict:
    """Build one rank's kwargs for ``glm53_mtp_draft_prologue_trn2_kernel``.

    Replicated: ``token_ids``, ``previous_hidden``, ``positions``, both gammas -- the query group's
    ranks work on the same rows. Rank-local: the ``embed_table`` vocab slice, the
    ``eh_proj`` column slice, and the two int32 scalars naming them.
    """
    v_s, h_out, H = cfg.vocab_shard, cfg.hidden_shard, cfg.hidden

    # One generator, no rank offset, so every rank draws the same replicated numbers.
    shared = np.random.default_rng(_SHARED_SEED)
    previous_hidden = shared.normal(0, 1.0, size=(cfg.rows, H)).astype(np.float32)
    enorm_w = (1.0 + shared.normal(0, _GAMMA_STD, size=(1, H))).astype(np.float32)
    hnorm_w = (1.0 + shared.normal(0, _GAMMA_STD, size=(1, H))).astype(np.float32)
    # Full weight then this rank's columns, so the 8 slices are slices of ONE weight.
    eh_proj_full = shared.normal(0, _WEIGHT_STD, size=(2 * H, H)).astype(np.float32)
    eh_proj_w = eh_proj_full[:, rank_id * h_out : (rank_id + 1) * h_out]

    table = np.random.default_rng(_TABLE_SEED + rank_id).normal(0, 1.0, size=(v_s, H)).astype(np.float32)

    positions = (_BASE_POSITION + np.arange(cfg.rows)).astype(np.int32).reshape(cfg.rows, 1)
    if cfg.zero_position:
        positions[0, 0] = 0

    return {
        "token_ids": _token_ids(cfg),
        "embed_table": dt.static_cast(table, nl.bfloat16),
        # TENSORS, not Python ints: one NEFF serves every rank, so an int folds to rank 0's value.
        "vocab_base": np.array([[rank_id * v_s]], dtype=np.int32),
        "seq_base": np.array([[0]], dtype=np.int32),
        "previous_hidden": dt.static_cast(previous_hidden, nl.bfloat16),
        "positions": positions,
        "enorm_weights": dt.static_cast(enorm_w, nl.bfloat16),
        "hnorm_weights": dt.static_cast(hnorm_w, nl.bfloat16),
        "eh_proj_weights": dt.static_cast(eh_proj_w, nl.bfloat16),
        "embed_replica_group": cfg.replica_group,
        "hidden_replica_group": cfg.replica_group,
        "num_rows": cfg.rows,
        "eps": RMS_NORM_EPS,
    }
