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

"""Input builder for the GLM5.3 MTP greedy sampling tail tests."""

from dataclasses import dataclass

import neuron_dtypes as dt
import nki.language as nl
import numpy as np
from nki.collectives import ReplicaGroup

RMS_NORM_EPS = 1e-5
"""GLM5.3's ``config.rms_norm_eps``."""

_HIDDEN_SEED = 42
_GAMMA_SEED = 43
_WEIGHT_SEED = 1000
"""Base seeds. The lm_head shard's seed is offset by rank so each rank holds DIFFERENT vocab
columns, which is what makes the cross-rank reduce decide something."""

_WEIGHT_STD = 0.02
"""Chosen so the logits land at O(1): a row's normed activations have RMS ~1, so a logit is about
``sqrt(H) * std`` = 1.6. That matters for the ARGMAX gate rather than for accuracy -- the expected
gap between the top two of ~155k Gaussian logits is ~0.35 at this scale, against a bf16 GEMM noise
floor near 1.6e-3, so the winning index is separated by two orders of magnitude and cannot flip on
a summation-order difference. Raising the std raises both together and would not help; lowering V
would widen the gap further, but then the test would not be the production shape."""


@dataclass
class MtpTailConfig:
    """One sharding + shape point for the MTP greedy tail.

    Attributes:
        ranks: Vocab-parallel degree VTP, i.e. the collective's rank count. 64 in the gigakernel.
        tokens: Rows needing a token: the vocab group's gathered rows (64 at CP8, 128 at the CP4
            pair). See the kernel's SHAPES note.
        hidden: Hidden dimension H.
        vocab: Global vocab V.
        tie: Give every rank the SAME lm_head shard, so every shard's max is bit-identical and the
            global winner is decided purely by the lowest-index rule. The only way to exercise the
            complement key's tie behaviour deliberately; random shards never collide.
        emit_logits: also return the rank's logit shard.
    """

    ranks: int
    tokens: int = 32
    hidden: int = 6144
    vocab: int = 154880
    tie: bool = False
    emit_logits: bool = False

    @property
    def vocab_shard(self) -> int:
        """This rank's vocab columns, ``V / VTP``."""
        if self.vocab % self.ranks:
            raise ValueError(f"vocab {self.vocab} must divide by ranks {self.ranks}")
        return self.vocab // self.ranks

    @property
    def replica_group(self) -> ReplicaGroup:
        """One group naming every rank that shares the vocab."""
        return ReplicaGroup([list(range(self.ranks))])


def build_mtp_tail_inputs(cfg: MtpTailConfig, rank_id: int) -> dict:
    """Build one rank's kwargs for ``glm53_mtp_greedy_tail``.

    ``hidden_states`` and ``gamma`` are REPLICATED -- byte-identical on every rank -- because this
    rank owns a slice of the vocab and therefore needs every row. Only the lm_head shard and
    ``vocab_base`` are rank-dependent.

    The full ``[H, V]`` weight is never materialized anywhere: each rank generates its own shard
    from a rank-offset seed, and the torch reference reconstructs the assembled row by all-gathering
    the LOGITS instead. At the production shape a full fp32 weight would be 3.8 GB.

    Args:
        cfg (MtpTailConfig): the shape point.
        rank_id (int): this rank.

    Returns:
        dict of kernel inputs, keyed by the kernel's parameter names.
    """
    v_s = cfg.vocab_shard

    hidden = np.random.default_rng(_HIDDEN_SEED).normal(0, 1.0, size=(cfg.tokens, cfg.hidden)).astype(np.float32)
    # A trained RMSNorm gamma sits near 1; a zero-mean one would scale the row down to noise.
    gamma = (1.0 + np.random.default_rng(_GAMMA_SEED).normal(0, 0.02, size=(1, cfg.hidden))).astype(np.float32)

    weight_seed = _WEIGHT_SEED if cfg.tie else _WEIGHT_SEED + rank_id
    weight = np.random.default_rng(weight_seed).normal(0, _WEIGHT_STD, size=(cfg.hidden, v_s)).astype(np.float32)

    return {
        "hidden_states": dt.static_cast(hidden, nl.bfloat16),
        "gamma": dt.static_cast(gamma, nl.bfloat16),
        # bf16 and ALREADY TRANSPOSED to [H, V_s]: the kernel's caller contract.
        "lm_head_weight_t": dt.static_cast(weight, nl.bfloat16),
        # A TENSOR, not a Python int: one NEFF serves every rank, so an int would fold to rank 0's.
        "vocab_base": np.array([[rank_id * v_s]], dtype=np.int32),
        "vocab_replica_group": cfg.replica_group,
        "vocab_size": cfg.vocab,
        "eps": RMS_NORM_EPS,
        "emit_logits": cfg.emit_logits,
    }
