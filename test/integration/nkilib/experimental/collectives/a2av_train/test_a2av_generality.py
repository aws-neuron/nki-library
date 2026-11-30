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
"""Generality tests for the packed regroup builder and the A2A-v dispatch and combine.

The other tests are mostly at EP64 / H=4096 or H=128. These use the expert layouts and
hidden sizes of other MoE models:

    Qwen3-30B-A3B  H=2048, E=128: NLE 16 at EP8, 8 at EP16
    DeepSeek-V3    H=7168, E=256: NLE 8 at EP32, 4 at EP64, 2 at EP128
    GPT-OSS-120B   H=2880 (not a multiple of 128), E=128: NLE 4 at EP32, 8 at EP16
    Mixtral-8x7B   H=4096, E=8: NLE 2 at EP4, 1 at EP8

plus odd expert counts (3, 5), empty experts, all rows on one expert, and capacities with
a partial last tile. The dispatch and combine run at 8 and 16 ranks on one node.
"""

import ml_dtypes
import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np
import pytest
import torch
from nki.collectives import ReplicaGroup
from nkilib_src.nkilib.experimental.collectives.a2av_train import permute_a2av, unpermute_a2av
from nkilib_src.nkilib.experimental.collectives.a2av_train._packed_metadata import _build_packed_regroup_indices
from nkilib_src.nkilib.experimental.collectives.a2av_train._packed_metadata_torch import (
    _a2av_packed_regroup_indices_torch_ref,
)
from nkilib_src.nkilib.experimental.collectives.a2av_train.permute_a2av_torch import permute_a2av_torch_ref
from nkilib_src.nkilib.experimental.collectives.a2av_train.unpermute_a2av_torch import unpermute_a2av_torch_ref

from test.utils.common_dataclasses import CompilerArgs, InferenceArgs, Platforms
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_collective_framework import CollectiveUnitTestFramework
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

_BF16 = ml_dtypes.bfloat16


def _expert_weights(num_local_experts, routing):
    """Relative rows per local expert: balanced, skewed, with empty experts, or all on one."""
    weights = np.ones(num_local_experts)
    if routing == "skew":
        weights[0] = 3.0
    elif routing == "empty":
        weights[::2] = 0.0
        weights[-1] = 1.0
    elif routing == "one-hot":
        weights[:] = 0.0
        weights[num_local_experts // 2] = 1.0
    return weights / weights.sum()


def _recv_counts(num_sources, num_local_experts, routing, total_rows, seed):
    """Random [S, NLE] int32 receive counts summing to ``total_rows``."""
    probabilities = np.tile(_expert_weights(num_local_experts, routing), num_sources) / num_sources
    rng = np.random.default_rng(seed)
    return rng.multinomial(total_rows, probabilities).reshape(num_sources, num_local_experts).astype(np.int32)


@nki.jit
def _regroup_lnc1_kernel(recv_expert_counts: nl.NkiTensor, recv_capacity: int):
    return _build_packed_regroup_indices(recv_expert_counts, recv_capacity, 1, 0)


@nki.jit
def _regroup_lnc2_kernel(recv_expert_counts: nl.NkiTensor, recv_capacity: int):
    regroup_indices, bwmm_counts = _build_packed_regroup_indices(
        recv_expert_counts, recv_capacity, nl.num_programs(axes=0), nl.program_id(axis=0)
    )
    nisa.core_barrier(regroup_indices, (0, 1))
    nisa.core_barrier(bwmm_counts, (0, 1))
    return regroup_indices, bwmm_counts


def _run_regroup(test_manager, platform_target, expert_counts, recv_capacity, lnc):
    UnitTestFramework(
        test_manager=test_manager,
        kernel_entry=_regroup_lnc1_kernel if lnc == 1 else _regroup_lnc2_kernel,
        torch_ref=torch_ref_wrapper(_a2av_packed_regroup_indices_torch_ref),
        kernel_input_generator=lambda _: {"recv_expert_counts": expert_counts, "recv_capacity": recv_capacity},
        output_tensor_descriptor=lambda _: {
            "regroup_indices": np.empty(recv_capacity, dtype=np.int32),
            "bwmm_counts": np.empty(expert_counts.shape[1], dtype=np.int32),
        },
    ).run_test(
        test_config=None,
        compiler_args=CompilerArgs(platform_target=platform_target, logical_nc_config=lnc),
        rtol=0,
        atol=0,
    )


# (sources, local experts, routing, routed rows, capacity).
_REGROUP_CASES = (
    pytest.param(8, 16, "balanced", 4000, 4096 + 37, id="qwen3_30b-ep8-nle16"),
    pytest.param(16, 8, "skew", 5000, 5129, id="qwen3_30b-ep16-nle8-skew"),
    pytest.param(32, 8, "balanced", 6000, 6400, id="deepseek_v3-ep32-nle8"),
    pytest.param(64, 4, "empty", 7000, 7171, id="deepseek_v3-ep64-nle4-empty"),
    pytest.param(128, 2, "skew", 9000, 9216, id="deepseek_v3-ep128-nle2-skew"),
    pytest.param(32, 4, "one-hot", 3000, 3001, id="gpt_oss-ep32-nle4-one_hot"),
    pytest.param(16, 8, "empty", 2500, 2687, id="gpt_oss-ep16-nle8-empty"),
    pytest.param(4, 2, "balanced", 1500, 1536, id="mixtral-ep4-nle2"),
    pytest.param(8, 3, "skew", 1000, 1153, id="ep8-nle3-skew"),
    pytest.param(24, 5, "empty", 2000, 2047, id="ep24-nle5-empty"),
    pytest.param(8, 5, "balanced", 0, 129, id="ep8-nle5-no_rows"),
    pytest.param(8, 128, "skew", 3000, 3000, id="ep8-nle128-full"),
)
_REGROUP_REJECTED = (
    pytest.param(8, 1, 1024, "num_local_experts must be in [2, 128]", id="mixtral-ep8-nle1"),
    pytest.param(129, 2, 1024, "num_sources must be <= 128", id="ep129"),
    pytest.param(8, 129, 1024, "num_local_experts must be in [2, 128]", id="nle129"),
    pytest.param(8, 4, 2**23 + 1, "recv_capacity must be <= 8388608", id="c2p23_plus_1"),
    pytest.param(128, 33, 1024, "num_local_experts must be <= 4096, got 4224", id="ep128-nle33"),
)


@pytest_test_metadata(name="A2AV generality")
@pytest_marks(["packed_metadata", "collectives"])
class TestPackedRegroupGenerality:
    @pytest.mark.parametrize("num_sources, num_local_experts, routing, total_rows, recv_capacity", _REGROUP_CASES)
    @pytest.mark.parametrize("lnc", [1, 2], ids=["lnc1", "lnc2"])
    def test_regroup_generality(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        num_sources,
        num_local_experts,
        routing,
        total_rows,
        recv_capacity,
        lnc,
    ):
        expert_counts = _recv_counts(num_sources, num_local_experts, routing, total_rows, seed=num_sources)
        _run_regroup(test_manager, platform_target, expert_counts, recv_capacity, lnc)

    @pytest.mark.skip_simulation
    def test_regroup_generality_max_capacity(self, test_manager: Orchestrator, platform_target: Platforms):
        """C = 2**23, the largest capacity, at DeepSeek-V3 EP64 / NLE 4 with a skewed routing."""
        expert_counts = _recv_counts(64, 4, "skew", 2**23 - 1000, seed=7)
        _run_regroup(test_manager, platform_target, expert_counts, 2**23, 2)

    @pytest.mark.parametrize("num_sources, num_local_experts, recv_capacity, message", _REGROUP_REJECTED)
    def test_regroup_generality_rejects(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        num_sources,
        num_local_experts,
        recv_capacity,
        message,
    ):
        expert_counts = np.zeros((num_sources, num_local_experts), dtype=np.int32)
        with pytest.raises(Exception, match=message.replace("[", r"\[").replace("]", r"\]")):
            _run_regroup(test_manager, platform_target, expert_counts, recv_capacity, 2)


def _routing(rows, ep_size, seed):
    """Per rank: a permutation of its routed rows and skewed [1, EP] send counts."""
    all_indices, all_counts = [], []
    for rank in range(ep_size):
        rng = np.random.RandomState(seed + rank)
        probabilities = rng.dirichlet(np.linspace(1.0, 2.0, ep_size))
        all_counts.append(rng.multinomial(rows, probabilities).astype(np.int32).reshape(1, ep_size))
        all_indices.append(rng.permutation(rows).astype(np.int32))
    return all_indices, all_counts


def _split_by_expert(all_counts, num_local_experts, routing, seed):
    """Split each rank's per-destination counts across the destination's local experts."""
    weights = _expert_weights(num_local_experts, routing)
    result = []
    for rank, counts in enumerate(all_counts):
        rng = np.random.default_rng(seed + rank)
        result.append(np.stack([rng.multinomial(int(total), weights) for total in counts[0]]).astype(np.int32))
    return result


# (hidden, ranks, local experts, expert routing, routed rows per rank, capacity slack).
_DISPATCH_CASES = (
    pytest.param(2880, 8, 4, "skew", 300, 0, id="gpt_oss-h2880-ep8-nle4"),
    pytest.param(2880, 16, 8, "empty", 129, 37, id="gpt_oss-h2880-ep16-nle8-empty-fragment"),
    pytest.param(7168, 8, 8, "balanced", 129, 0, id="deepseek_v3-h7168-ep8-nle8"),
    pytest.param(2048, 8, 16, "skew", 257, 0, id="qwen3_30b-h2048-ep8-nle16"),
    pytest.param(4096, 8, 1, "balanced", 131, 0, id="mixtral-h4096-ep8-nle1"),
    pytest.param(4096, 8, 1, "balanced", 131, 5, id="mixtral-h4096-ep8-nle1-fragment"),
    pytest.param(1024, 16, 3, "one-hot", 200, 0, id="small-h1024-ep16-nle3-one_hot"),
    pytest.param(1024, 8, 5, "empty", 255, 3, id="small-h1024-ep8-nle5-empty-fragment"),
    pytest.param(1024, 16, 1, "balanced", 200, 0, id="small-h1024-ep16-nle1-partial"),
)
# Extra launches of the one-hot EP16 / NLE 3 dispatch, which catches a dispatch race only
# intermittently.
_ONE_HOT_REPEATS = 4
_GIVEN_REGROUP_CASES = (
    pytest.param(2880, 8, 5, "empty", 300, id="gpt_oss-h2880-ep8-nle5-empty"),
    pytest.param(7168, 16, 3, "skew", 129, id="deepseek_v3-h7168-ep16-nle3"),
)


def _dispatch_inputs(hidden, ep_size, num_local_experts, routing, rows, slack, seed):
    all_indices, all_counts = _routing(rows, ep_size, seed)
    all_expert_counts = _split_by_expert(all_counts, num_local_experts, routing, seed + 100)
    received = [sum(int(counts[0, rank]) for counts in all_counts) for rank in range(ep_size)]
    recv_capacity = max(received) + slack
    rank_inputs = [
        np.random.RandomState(seed + 200 + rank).randn(rows, hidden).astype(_BF16) for rank in range(ep_size)
    ]
    return all_indices, all_expert_counts, recv_capacity, rank_inputs


def _run_dispatch(test_manager, platform_target, ep_size, create_inputs):
    CollectiveUnitTestFramework(
        test_manager=test_manager,
        kernel_entry=permute_a2av,
        torch_ref=permute_a2av_torch_ref,
        per_rank_input_generator=create_inputs,
        collective_ranks=ep_size,
    ).run_test(
        test_config=None,
        compiler_args=CompilerArgs(logical_nc_config=2, platform_target=platform_target),
        output_keys=["recv_data", "metadata", "recv_counts", "regroup_indices", "bwmm_counts"],
        inference_args=InferenceArgs(collective_ranks=ep_size),
        rtol=0,
        atol=0,
    )


@pytest_marks(["collectives", "PermuteA2av", "UnpermuteA2av"])
@pytest.mark.platforms(exclude=[Platforms.TRN1, Platforms.TRN2])
@pytest.mark.high_rank
@pytest.mark.skip_simulation
class TestA2avGenerality:
    @pytest.mark.parametrize("hidden, ep_size, num_local_experts, routing, rows, slack", _DISPATCH_CASES)
    def test_permute_generality(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        hidden,
        ep_size,
        num_local_experts,
        routing,
        rows,
        slack,
    ):
        all_indices, all_expert_counts, recv_capacity, rank_inputs = _dispatch_inputs(
            hidden, ep_size, num_local_experts, routing, rows, slack, seed=hidden + ep_size
        )
        replica_group = ReplicaGroup([list(range(ep_size))])

        def create_inputs(rank_id):
            return {
                "hidden_states": rank_inputs[rank_id],
                "packed_source_indices": all_indices[rank_id],
                "send_counts": all_expert_counts[rank_id],
                "recv_capacity": recv_capacity,
                "replica_group": replica_group,
            }

        _run_dispatch(test_manager, platform_target, ep_size, create_inputs)

    @pytest.mark.parametrize("repeat", range(_ONE_HOT_REPEATS), ids=lambda repeat: f"r{repeat}")
    def test_permute_generality_one_hot_repeated(self, test_manager: Orchestrator, platform_target: Platforms, repeat):
        """The EP16 / NLE 3 one-hot dispatch again, each repeat in its own launch.

        Without the NLE > 1 readiness gate this case lost received rows in most launches, but
        not all, so one launch is not enough to catch it.
        """
        self.test_permute_generality(test_manager, platform_target, 1024, 16, 3, "one-hot", 200, 0)

    @pytest.mark.parametrize("hidden, ep_size, num_local_experts, routing, rows", _GIVEN_REGROUP_CASES)
    def test_permute_generality_given_regroup_indices(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        hidden,
        ep_size,
        num_local_experts,
        routing,
        rows,
    ):
        """A given permutation, with the first two rows of the first non-empty expert swapped."""
        all_indices, all_expert_counts, recv_capacity, rank_inputs = _dispatch_inputs(
            hidden, ep_size, num_local_experts, routing, rows, 0, seed=hidden + 3 * ep_size
        )
        replica_group = ReplicaGroup([list(range(ep_size))])

        def create_inputs(rank_id):
            recv_expert_counts = np.stack([all_expert_counts[src][rank_id] for src in range(ep_size)])
            regroup = _a2av_packed_regroup_indices_torch_ref(torch.from_numpy(recv_expert_counts), recv_capacity)
            regroup_indices = regroup["regroup_indices"].numpy().astype(np.int32)
            assert int(recv_expert_counts.sum()) >= 2, "two received rows are needed"
            regroup_indices[[0, 1]] = regroup_indices[[1, 0]]
            return {
                "hidden_states": rank_inputs[rank_id],
                "packed_source_indices": all_indices[rank_id],
                "send_counts": all_expert_counts[rank_id],
                "recv_capacity": recv_capacity,
                "replica_group": replica_group,
                "given_regroup_indices": regroup_indices,
            }

        _run_dispatch(test_manager, platform_target, ep_size, create_inputs)

    @pytest.mark.parametrize("repeat", range(_ONE_HOT_REPEATS), ids=lambda repeat: f"r{repeat}")
    def test_permute_generality_given_regroup_indices_one_hot_repeated(
        self, test_manager: Orchestrator, platform_target: Platforms, repeat
    ):
        """The one-hot EP16 / NLE 3 dispatch with a given permutation, each repeat in its own launch."""
        self.test_permute_generality_given_regroup_indices(test_manager, platform_target, 1024, 16, 3, "one-hot", 200)

    @pytest.mark.parametrize(
        "bad_shape, bad_dtype, message",
        [
            pytest.param(True, np.int32, "given_regroup_indices must be [", id="shape"),
            pytest.param(False, np.float32, "given_regroup_indices must be int32 or uint32", id="dtype"),
        ],
    )
    def test_permute_generality_given_regroup_indices_rejects(
        self, test_manager: Orchestrator, platform_target: Platforms, bad_shape, bad_dtype, message
    ):
        """A given permutation of the wrong shape or dtype is rejected at trace time."""
        all_indices, all_expert_counts, recv_capacity, rank_inputs = _dispatch_inputs(
            1024, 8, 3, "balanced", 129, 0, seed=11
        )
        replica_group = ReplicaGroup([list(range(8))])

        def create_inputs(rank_id):
            return {
                "hidden_states": rank_inputs[rank_id],
                "packed_source_indices": all_indices[rank_id],
                "send_counts": all_expert_counts[rank_id],
                "recv_capacity": recv_capacity,
                "replica_group": replica_group,
                "given_regroup_indices": np.arange(recv_capacity + int(bad_shape)).astype(bad_dtype),
            }

        with pytest.raises(Exception, match=message.replace("[", r"\[")):
            _run_dispatch(test_manager, platform_target, 8, create_inputs)

    @pytest.mark.parametrize("hidden, ep_size, num_local_experts, routing, rows, slack", _DISPATCH_CASES)
    def test_unpermute_generality(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        hidden,
        ep_size,
        num_local_experts,
        routing,
        rows,
        slack,
    ):
        """Expert-major packed rows back to routed-row order; padding past the received rows is NaN."""
        all_indices, all_counts = _routing(rows, ep_size, seed=hidden + 5 * ep_size)
        all_expert_counts = _split_by_expert(all_counts, num_local_experts, routing, seed=hidden + 7)
        recv_counts = [
            np.array([[all_counts[src][0, rank] for src in range(ep_size)]], dtype=np.int32) for rank in range(ep_size)
        ]
        capacity = max(int(counts.sum()) for counts in recv_counts) + slack + 1
        replica_group = ReplicaGroup([list(range(ep_size))])

        def create_inputs(rank_id):
            counts = np.stack([all_expert_counts[src][rank_id] for src in range(ep_size)])
            active = int(counts.sum())
            source_major = np.full((capacity, hidden), np.nan, dtype=_BF16)
            rng = np.random.RandomState(900 + rank_id)
            source_major[:active] = rng.standard_normal((active, hidden)).astype(_BF16)
            inputs = {
                "packed_source_indices": all_indices[rank_id],
                "send_counts": all_counts[rank_id],
                "recv_counts": recv_counts[rank_id],
                "replica_group": replica_group,
            }
            if num_local_experts == 1:
                inputs["output"] = source_major
                return inputs
            labels = np.repeat(np.tile(np.arange(num_local_experts), ep_size), counts.reshape(-1))
            inverse = np.concatenate([np.argsort(labels, kind="stable"), np.arange(active, capacity)]).astype(np.int32)
            inputs["output"] = source_major[inverse].copy()
            inputs["regroup_indices"] = inverse
            inputs["num_local_experts"] = num_local_experts
            return inputs

        CollectiveUnitTestFramework(
            test_manager=test_manager,
            kernel_entry=unpermute_a2av,
            torch_ref=unpermute_a2av_torch_ref,
            per_rank_input_generator=create_inputs,
            collective_ranks=ep_size,
        ).run_test(
            test_config=None,
            compiler_args=CompilerArgs(logical_nc_config=2, platform_target=platform_target),
            output_keys=["result"],
            inference_args=InferenceArgs(collective_ranks=ep_size),
            rtol=0,
            atol=0,
        )
