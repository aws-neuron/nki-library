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

"""GLM5.3 MTP verify entry and verify head, the stages the decode gigakernel wraps around its trunk.

The entry embeds each sequence's committed token and its drafts and hands each rank its trunk rows; the
head gathers the vocab group's trunk rows, takes the greedy target token of every row, counts the drafts
each sequence keeps and norms the next round's carried hidden. Both run on one node: the entry over the
8-rank query group, the head over one 64-rank vocab group.
"""

from dataclasses import dataclass
from functools import lru_cache

import neuron_dtypes as dt
import nki
import nki.language as nl
import numpy as np
import pytest
import torch
from nki.collectives import ReplicaGroup
from nkilib.models.glm53_trn2.giga_kernel.core.mtp_embed.mtp_embed_gather_torch import (
    glm53_mtp_embed_gather_torch_ref,
)
from nkilib.models.glm53_trn2.giga_kernel.core.mtp_tail.mtp_greedy_tail_torch import (
    glm53_mtp_greedy_tail_torch_ref,
)
from nkilib.models.glm53_trn2.giga_kernel.experimental.collectives.distributed_adapter import get_pg
from nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.mtp_verify import (
    mtp_verify_entry,
    mtp_verify_head,
)

from test.utils.common_dataclasses import CompilerArgs, Platforms
from test.utils.pytest_parametrize import pytest_parametrize
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_collective_framework import CollectiveUnitTestFramework

_NON_TRN2 = list(set(Platforms) - {Platforms.TRN2})
_SPEC = 8
"""Rows per sequence: the committed token plus 7 drafts."""
_DRAFTS = _SPEC - 1
_HIDDEN = 6144
_VOCAB = 8192
"""Small on purpose: the head's numerics do not depend on the vocab width, and a host argmax over the
full table is what plants drafts that the device must accept."""
_QUERY_GROUP = 8
_HEAD_GROUP = 64
_EPS = 1e-5
_WEIGHT_STD = 0.02
_TARGET_BOOST = 30.0
"""Logit added to each row's planted target token, against random logits of about 1.6 RMS (a max of about
6 over the vocab): every row's argmax is its target by a wide margin."""
_MIN_TOP2_GAP = 0.05
"""Host-side margin required between each row's two largest logits, far above the bf16 GEMM noise (~2e-3),
so the device's argmax and the host's cannot disagree and the planted drafts are accepted as planned."""


# ═══════════════════════════════ test-only kernels ═══════════════════════════════


@nki.jit
def glm53_mtp_verify_entry_probe_trn2_kernel(
    token_ids: nl.NkiTensor,
    accepted: nl.NkiTensor,
    seq_base: nl.NkiTensor,
    slot_index: nl.NkiTensor,
    drafts: nl.NkiTensor,
    embed_table: nl.NkiTensor,
    embed_vocab_base: nl.NkiTensor,
    embed_replica_group: ReplicaGroup,
    forced_drafts: nl.NkiTensor | None = None,
    force_drafts: nl.NkiTensor | None = None,
) -> nl.NkiTensor:
    """``mtp_verify_entry`` as a top-level kernel: this rank's [T_shard, H] trunk rows."""
    return mtp_verify_entry(
        token_ids=token_ids,
        accepted=accepted,
        seq_base=seq_base,
        slot_index=slot_index,
        drafts=drafts,
        embed_table=embed_table,
        embed_vocab_base=embed_vocab_base,
        embed_replica_group=embed_replica_group,
        forced_drafts=forced_drafts,
        force_drafts=force_drafts,
    )


@nki.jit
def glm53_mtp_verify_head_probe_trn2_kernel(
    hidden: nl.NkiTensor,
    drafts: nl.NkiTensor,
    seq_base: nl.NkiTensor,
    model_norm_w: nl.NkiTensor,
    lm_head_weight_t: nl.NkiTensor,
    head_vocab_base: nl.NkiTensor,
    vocab_replica_group: ReplicaGroup,
    vocab_size: int,
    eps: float,
) -> tuple:
    """``mtp_verify_head`` as a top-level kernel: ``(tokens, accepted, next_hidden)``."""
    tokens, accepted, next_hidden, _ = mtp_verify_head(
        hidden=hidden,
        drafts=drafts,
        seq_base=seq_base,
        model_norm_w=model_norm_w,
        lm_head_weight_t=lm_head_weight_t,
        head_vocab_base=head_vocab_base,
        vocab_replica_group=vocab_replica_group,
        vocab_size=vocab_size,
        eps=eps,
        emit_logits=False,
    )
    return tokens, accepted, next_hidden


# ═══════════════════════════════ references ═══════════════════════════════


def glm53_mtp_verify_entry_probe_trn2_torch_ref(
    token_ids,
    accepted,
    seq_base,
    slot_index,
    drafts,
    embed_table,
    embed_vocab_base,
    embed_replica_group,
    forced_drafts=None,
    force_drafts=None,
) -> dict:
    """Reference matching ``glm53_mtp_verify_entry_probe_trn2_kernel``. Signature matches the kernel.

    Row ``spec * s`` of the group's verify rows is sequence ``s``'s committed token
    ``token_ids[seq_base + spec * s + accepted[s]]``; rows ``spec * s + 1 ..`` are its drafts, or the forced
    tokens when ``force_drafts`` is 1. The rows are embedded from the vocab-sharded table and this rank
    takes ``T_shard`` of them from ``slot_index``.
    """
    ids = np.asarray(token_ids).reshape(-1)
    acc = np.asarray(accepted).reshape(-1)
    base = int(np.asarray(seq_base).reshape(-1)[0])
    draft_ids = np.asarray(drafts).astype(np.int64)
    if forced_drafts is not None and int(np.asarray(force_drafts).reshape(-1)[0]) == 1:
        draft_ids = np.asarray(forced_drafts).astype(np.int64)
    num_seqs, num_drafts = draft_ids.shape
    spec = num_drafts + 1
    verify = np.zeros((num_seqs * spec, 1), dtype=np.int32)
    for seq in range(num_seqs):
        verify[seq * spec, 0] = ids[base + spec * seq + acc[seq]]
        verify[seq * spec + 1 : (seq + 1) * spec, 0] = draft_ids[seq]
    rows = num_seqs * spec
    embeds = glm53_mtp_embed_gather_torch_ref(
        token_ids=verify,
        embed_table=embed_table,
        vocab_base=embed_vocab_base,
        seq_base=np.zeros((1, 1), dtype=np.int32),
        embed_replica_group=embed_replica_group,
        num_rows=rows,
        output_dtype=np.float32,
    )["out"]
    t_shard = rows // len(embed_replica_group._value[0])
    slot = int(np.asarray(slot_index).reshape(-1)[0])
    return {"out": dt.static_cast(np.asarray(embeds, dtype=np.float32)[slot : slot + t_shard], nl.bfloat16)}


def glm53_mtp_verify_head_probe_trn2_torch_ref(
    hidden,
    drafts,
    seq_base,
    model_norm_w,
    lm_head_weight_t,
    head_vocab_base,
    vocab_replica_group,
    vocab_size,
    eps,
) -> dict:
    """Reference matching ``glm53_mtp_verify_head_probe_trn2_kernel``. Signature matches the kernel.

    Gathers the vocab group's trunk rows in group order, takes each row's greedy token over the
    vocab-sharded ``lm_head``, keeps each sequence's drafts up to its first mismatch with the target tokens,
    and RMSNorms the group's rows with ``model.norm`` for the next round's carry.
    """
    local = torch.from_numpy(np.asarray(hidden, dtype=np.float32))
    pg = get_pg(vocab_replica_group)
    world = torch.distributed.get_world_size(group=pg)
    gathered = [torch.zeros_like(local) for _ in range(world)]
    torch.distributed.all_gather(gathered, local.contiguous(), group=pg)
    rows = torch.cat(gathered, dim=0).numpy()

    tokens = glm53_mtp_greedy_tail_torch_ref(
        hidden_states=dt.static_cast(rows, nl.bfloat16),
        gamma=model_norm_w,
        lm_head_weight_t=lm_head_weight_t,
        vocab_base=head_vocab_base,
        vocab_replica_group=vocab_replica_group,
        vocab_size=vocab_size,
        eps=eps,
    )["tokens"].reshape(-1)

    draft_ids = np.asarray(drafts).astype(np.int64)
    num_seqs, num_drafts = draft_ids.shape
    spec = num_drafts + 1
    base = int(np.asarray(seq_base).reshape(-1)[0])
    accepted = np.zeros((num_seqs, 1), dtype=np.int32)
    for seq in range(num_seqs):
        targets = tokens[base + spec * seq : base + spec * seq + num_drafts].astype(np.int64)
        count = 0
        while count < num_drafts and draft_ids[seq, count] == targets[count]:
            count += 1
        accepted[seq, 0] = count

    group_rows = rows[base : base + num_seqs * spec].astype(np.float32)
    inv_rms = 1.0 / np.sqrt(np.mean(group_rows**2, axis=-1, keepdims=True) + eps)
    gamma = np.asarray(model_norm_w, dtype=np.float32).reshape(1, -1)
    next_hidden = dt.static_cast(group_rows * inv_rms * gamma, nl.bfloat16)
    return {"tokens": tokens.reshape(-1, 1).astype(np.uint32), "accepted": accepted, "next_hidden": next_hidden}


# ═══════════════════════════════ inputs ═══════════════════════════════


@dataclass(frozen=True)
class MtpVerifyConfig:
    """One verify point.

    Attributes:
        seqs: Sequences per query group, S: 1 at CP8, 2 at the CP4 pair. A rank holds S trunk rows.
        forced: For the entry, 0 runs the drafts, 1 the host's forced tokens, None traces neither.
    """

    seqs: int
    forced: int | None = None

    @property
    def t_shard(self) -> int:
        """Trunk rows per rank: a query group's ``S * spec`` rows over its 8 ranks."""
        return self.seqs * _SPEC // _QUERY_GROUP


def _bf16(x: np.ndarray) -> np.ndarray:
    return dt.static_cast(np.asarray(x, dtype=np.float32), nl.bfloat16)


@lru_cache(maxsize=None)
def _head_case(cfg: MtpVerifyConfig) -> tuple:
    """Every rank's trunk rows, the norm weight, the full ``lm_head`` and the planted drafts.

    Row ``r``'s target token gets ``_TARGET_BOOST`` added to its logit, by adding the row's own normed
    direction to that token's ``lm_head`` column, so every row's argmax is known and well separated.
    Sequence ``g`` of the vocab group keeps ``g % spec`` drafts: its first ``g % spec`` drafts are the target
    tokens and the next is not, which covers every accept count from 0 to 7.
    """
    rows = _HEAD_GROUP * cfg.t_shard
    gamma = _bf16(1.0 + np.random.default_rng(1999).normal(0, 0.02, size=(1, _HIDDEN))).astype(np.float32)
    hidden = _bf16(np.random.default_rng(1000).normal(0, 1.0, size=(rows, _HIDDEN))).astype(np.float32)
    weight = np.random.default_rng(2000).normal(0, _WEIGHT_STD, size=(_HIDDEN, _VOCAB)).astype(np.float32)
    inv_rms = 1.0 / np.sqrt(np.mean(hidden**2, axis=-1, keepdims=True) + _EPS)
    normed = hidden * gamma * inv_rms
    # Distinct targets: 61 is coprime with the vocab, so rows < vocab never share a column.
    targets_all = (np.arange(rows) * 61 + 7) % _VOCAB
    for row, token in enumerate(targets_all):
        weight[:, token] += _TARGET_BOOST * normed[row] / np.dot(normed[row], normed[row])
    weight = _bf16(weight).astype(np.float32)
    logits = (hidden * gamma) @ weight * inv_rms
    top2 = np.sort(logits, axis=-1)[:, -2:]
    tokens = np.argmax(logits, axis=-1)
    if (top2[:, 1] - top2[:, 0]).min() < _MIN_TOP2_GAP or (tokens != targets_all).any():
        raise RuntimeError("planted targets are not well-separated argmaxes")

    groups = _HEAD_GROUP // _QUERY_GROUP
    drafts = np.zeros((groups, cfg.seqs, _DRAFTS), dtype=np.uint32)
    for group in range(groups):
        base = group * cfg.seqs * _SPEC
        for seq in range(cfg.seqs):
            keep = (group * cfg.seqs + seq) % _SPEC
            targets = tokens[base + _SPEC * seq : base + _SPEC * seq + _DRAFTS]
            planted = (targets + 1 + np.arange(_DRAFTS)) % _VOCAB
            planted[:keep] = targets[:keep]
            drafts[group, seq] = planted
    return hidden, gamma, weight, drafts


def build_verify_head_inputs(cfg: MtpVerifyConfig, rank_id: int) -> dict:
    """One rank of the 64-rank vocab group: its trunk rows, its ``lm_head`` shard and its query group's drafts."""
    hidden, gamma, weight, drafts = _head_case(cfg)
    v_s = _VOCAB // _HEAD_GROUP
    group = rank_id // _QUERY_GROUP
    t = cfg.t_shard
    return {
        "hidden": _bf16(hidden[rank_id * t : (rank_id + 1) * t]),
        "drafts": drafts[group],
        "seq_base": np.array([[group * cfg.seqs * _SPEC]], dtype=np.int32),
        "model_norm_w": _bf16(gamma),
        "lm_head_weight_t": _bf16(weight[:, rank_id * v_s : (rank_id + 1) * v_s]),
        "head_vocab_base": np.array([[rank_id * v_s]], dtype=np.int32),
        "vocab_replica_group": ReplicaGroup([list(range(_HEAD_GROUP))]),
        "vocab_size": _VOCAB,
        "eps": _EPS,
    }


def build_verify_entry_inputs(cfg: MtpVerifyConfig, rank_id: int) -> dict:
    """One rank of the 8-rank query group: the previous round's tokens, the drafts and its table slice.

    ``token_ids`` spans a whole vocab group's rows, and the group's rows start past the first query group's,
    so a dropped ``seq_base`` reads another group's tokens.
    """
    rng = np.random.default_rng(3000)
    rows_all = _HEAD_GROUP * cfg.t_shard
    token_ids = rng.integers(0, _VOCAB, size=(rows_all, 1)).astype(np.int32)
    accepted = (np.arange(cfg.seqs) * 3 + 2).reshape(-1, 1).astype(np.int32) % _SPEC
    drafts = rng.integers(0, _VOCAB, size=(cfg.seqs, _DRAFTS)).astype(np.uint32)
    v_s = _VOCAB // _QUERY_GROUP
    table = np.random.default_rng(3100 + rank_id).normal(0, 1.0, size=(v_s, _HIDDEN)).astype(np.float32)
    inputs = {
        "token_ids": token_ids,
        "accepted": accepted,
        "seq_base": np.array([[2 * cfg.seqs * _SPEC]], dtype=np.int32),
        "slot_index": np.array([[rank_id * cfg.t_shard]], dtype=np.int32),
        "drafts": drafts,
        "embed_table": _bf16(table),
        "embed_vocab_base": np.array([[rank_id * v_s]], dtype=np.int32),
        "embed_replica_group": ReplicaGroup([list(range(_QUERY_GROUP))]),
    }
    if cfg.forced is not None:
        inputs["forced_drafts"] = rng.integers(0, _VOCAB, size=(cfg.seqs, _DRAFTS)).astype(np.int32)
        inputs["force_drafts"] = np.array([[cfg.forced]], dtype=np.int32)
    return inputs


# ═══════════════════════════════ tests ═══════════════════════════════

# fmt: off
_ENTRY_PARAMS = [
    # seqs: S = 1 at CP8, 2 at the CP4 pair. forced: None (a speculative round compiled without forced
    # drafts), 0 (compiled with them, flag off) and 1 (a prefill chunk: the host's tokens are verified).
    pytest.param(1, None, marks=pytest.mark.fast),
    pytest.param(1, 1),
    pytest.param(2, 0,    marks=pytest.mark.fast),
    pytest.param(2, 1),
]
_HEAD_PARAMS = [
    pytest.param(1, marks=pytest.mark.fast),
    pytest.param(2),
]
# fmt: on


@pytest_test_metadata(name="GLM53 MTP verify entry and head - collectives")
@pytest_marks(["collectives", "mtp", "tkg", "glm53"])
@pytest.mark.high_rank
@pytest.mark.platforms(exclude=_NON_TRN2)
class TestGlm53MtpVerify:
    """The verify entry over the 8-rank query group and the verify head over a 64-rank vocab group (LNC=2)."""

    @pytest_parametrize("seqs, forced", _ENTRY_PARAMS, abbrevs={"seqs": "s", "forced": "forced"})
    def test_mtp_verify_entry(self, test_manager: Orchestrator, platform_target: Platforms, seqs: int, forced):
        cfg = MtpVerifyConfig(seqs=seqs, forced=forced)
        CollectiveUnitTestFramework(
            test_manager=test_manager,
            kernel_entry=glm53_mtp_verify_entry_probe_trn2_kernel,
            torch_ref=glm53_mtp_verify_entry_probe_trn2_torch_ref,
            per_rank_input_generator=lambda rank_id: build_verify_entry_inputs(cfg, rank_id),
            collective_ranks=_QUERY_GROUP,
        ).run_test(
            test_config=None,
            compiler_args=CompilerArgs(logical_nc_config=2, platform_target=platform_target),
            output_keys=["out"],
            # EXACT: the rows are table rows moved verbatim.
            rtol=0.0,
            atol=0.0,
        )

    @pytest_parametrize("seqs", _HEAD_PARAMS, abbrevs={"seqs": "s"})
    def test_mtp_verify_head(self, test_manager: Orchestrator, platform_target: Platforms, seqs: int):
        cfg = MtpVerifyConfig(seqs=seqs)
        CollectiveUnitTestFramework(
            test_manager=test_manager,
            kernel_entry=glm53_mtp_verify_head_probe_trn2_kernel,
            torch_ref=glm53_mtp_verify_head_probe_trn2_torch_ref,
            per_rank_input_generator=lambda rank_id: build_verify_head_inputs(cfg, rank_id),
            collective_ranks=_HEAD_GROUP,
        ).run_test(
            test_config=None,
            compiler_args=CompilerArgs(logical_nc_config=2, platform_target=platform_target),
            # In the kernel's output order. Tokens and accept counts are integers, so they compare exactly
            # under any tolerance; the tolerance is the carried hidden's one bf16 rounding.
            output_keys=["tokens", "accepted", "next_hidden"],
            rtol=1e-2,
            atol=1e-2,
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s", "-x"])
