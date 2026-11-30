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

"""Input builder for the GLM5.3 vocab-sharded embedding gather tests."""

from dataclasses import dataclass

import neuron_dtypes as dt
import nki.language as nl
import numpy as np
from nki.collectives import ReplicaGroup

_TABLE_SEED = 7000
_TABLE_CHUNK_ROWS = 2048
"""Base seed for the embedding slice. Offset by rank so no two shards hold the same rows -- with
identical shards a wrong ``vocab_base`` would still return plausible values."""


@dataclass
class MtpEmbedConfig:
    """One sharding + shape point for the embedding gather.

    Attributes:
        ranks: Vocab-parallel degree W, i.e. the collective's rank count. 8 is the gigakernel's
            query group; see the kernel's "W IS THE QUERY GROUP" note.
        rows: T, rows to embed: S at a later draft step, 8 S at MTP_0 and the verify entry.
        sequences: Rows in the replicated ``token_ids``, i.e. sequences the head emitted.
        hidden: Hidden dimension H.
        vocab: Global vocab V.
        id_case: Which adversarial id pattern to plant. See ``build_mtp_embed_inputs``.
    """

    ranks: int = 8
    rows: int = 1
    sequences: int = 16
    hidden: int = 6144
    vocab: int = 154880
    id_case: str = "spread"

    @property
    def vocab_shard(self) -> int:
        """This rank's vocab rows, ``V / W``."""
        if self.vocab % self.ranks:
            raise ValueError(f"vocab {self.vocab} must divide by ranks {self.ranks}")
        return self.vocab // self.ranks

    @property
    def replica_group(self) -> ReplicaGroup:
        """One group naming every rank that holds part of the vocab."""
        return ReplicaGroup([list(range(self.ranks))])


def _token_ids(cfg: MtpEmbedConfig) -> np.ndarray:
    """Build the replicated ``[sequences, 1]`` id column for one adversarial case.

    The cases exist because every bug in this kernel is an OFF-BY-A-SHARD, and a uniformly random
    id lands mid-shard where the ownership test has slack on both sides:

    - ``spread``:    pseudo-random ids across the whole vocab. The ordinary case.
    - ``boundary``:  the FIRST and LAST id of several shards. ``local == 0`` and
                     ``local == V_s - 1`` are exactly where a ``<=`` for a ``<`` shows up, and
                     ``local == V_s`` on the neighbour is the value the kernel uses as its
                     out-of-bounds sentinel -- so a shard that wrongly claims it would collide
                     with the skip path.
    - ``first_last``: every id owned by rank 0, then every id owned by the last rank. Rank 0 is the
                     only rank whose ``vocab_base`` is 0, so a dropped ``vocab_base`` is INVISIBLE
                     there and visible only on the last.
    - ``oob``:       ids at and beyond ``V``. No rank claims them, so every contribution is a skip
                     and the result must be exactly zero -- the only arm that proves the memset is
                     what the answer rests on.
    """
    v_s = cfg.vocab_shard
    n = cfg.sequences

    if cfg.id_case == "spread":
        return np.random.default_rng(11).integers(0, cfg.vocab, size=(n, 1)).astype(np.int32)

    if cfg.id_case == "boundary":
        edges = []
        for shard in range(cfg.ranks):
            edges.extend([shard * v_s, shard * v_s + v_s - 1])
        return np.array(edges[:n], dtype=np.int32).reshape(n, 1)

    if cfg.id_case == "first_last":
        rng = np.random.default_rng(12)
        half = n // 2
        low = rng.integers(0, v_s, size=half)
        high = rng.integers((cfg.ranks - 1) * v_s, cfg.vocab, size=n - half)
        return np.concatenate([low, high]).astype(np.int32).reshape(n, 1)

    if cfg.id_case == "oob":
        return np.full((n, 1), cfg.vocab, dtype=np.int32)

    raise ValueError(f"unknown id_case {cfg.id_case!r}")


def build_mtp_embed_inputs(cfg: MtpEmbedConfig, rank_id: int) -> dict:
    """Build one rank's kwargs for ``glm53_mtp_embed_gather``.

    ``token_ids`` is REPLICATED -- byte-identical on every rank -- because the head's
    ``all_reduce(max)`` leaves it that way. Only the table slice and the two int32 scalars are
    rank-dependent.

    The full ``[V, H]`` table is never materialized: each rank generates only its own
    ``[V_s, H]`` slice from a rank-offset seed, and the reference assembles the answer by gathering
    the per-rank CONTRIBUTIONS instead. At the production shape the whole table would be 1.9 GB.

    Args:
        cfg (MtpEmbedConfig): the shape point.
        rank_id (int): this rank.

    Returns:
        dict of kernel inputs, keyed by the kernel's parameter names.
    """
    v_s = cfg.vocab_shard

    # N(0, 1) is fine here: nothing is contracted or summed, so there is no cancellation to worry
    # about -- the kernel either moves a row verbatim or moves nothing.
    # Drawn in float32 row chunks straight into bf16, so no full-size float table is ever held: the
    # build's compile-only gate caps each test's memory, and eight production slices are 1.9 GB of bf16.
    rng = np.random.default_rng(_TABLE_SEED + rank_id)
    table = None
    for row0 in range(0, v_s, _TABLE_CHUNK_ROWS):
        rows = min(_TABLE_CHUNK_ROWS, v_s - row0)
        chunk = dt.static_cast(rng.standard_normal(size=(rows, cfg.hidden), dtype=np.float32), nl.bfloat16)
        if table is None:
            table = np.empty((v_s, cfg.hidden), dtype=chunk.dtype)
        table[row0 : row0 + rows] = chunk

    # Inside a single W-rank test group every rank embeds the same rows, so seq_base is 0 -- but it
    # stays a TENSOR so the kernel's contract is exercised, and a wrong sign or dtype still fails.
    return {
        "token_ids": _token_ids(cfg),
        "embed_table": table,
        # TENSORS, not Python ints: one NEFF serves every rank, so an int folds to rank 0's value.
        "vocab_base": np.array([[rank_id * v_s]], dtype=np.int32),
        "seq_base": np.array([[0]], dtype=np.int32),
        "embed_replica_group": cfg.replica_group,
        "num_rows": cfg.rows,
    }
