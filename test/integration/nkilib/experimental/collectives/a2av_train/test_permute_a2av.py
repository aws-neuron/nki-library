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
"""Integration tests for the capacity-bounded permute_a2av kernel."""

import ml_dtypes
import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np
import pytest
import torch
from nki.collectives import ReplicaGroup
from nkilib.experimental.collectives.a2av_train import permute_a2av
from nkilib.experimental.collectives.a2av_train._packed_metadata_torch import (
    _a2av_packed_regroup_indices_torch_ref,
)
from nkilib.experimental.collectives.a2av_train.permute_a2av_torch import (
    permute_a2av_torch_ref,
)

from test.utils.common_dataclasses import (
    CompilerArgs,
    CustomValidator,
    CustomValidatorWithOutputTensorData,
    InferenceArgs,
    Platforms,
)
from test.utils.coverage_parametrized_tests import FilterResult
from test.utils.exceptions import ValidationException
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_collective_framework import CollectiveUnitTestFramework


@nki.jit
def _permute_with_graph_consumer(
    hidden_states,
    packed_source_indices,
    send_counts,
    recv_capacity,
    replica_group,
    graph_owned_buffers,
    zero_tail=True,
    given_regroup_indices=None,
    *,
    name_prefix="",
    read_ready_gate=False,
):
    """Keep the graph-owned receive internal; copy only at the test graph boundary."""
    received, metadata, recv_counts, regroup_indices, bwmm_counts = permute_a2av(
        hidden_states,
        packed_source_indices,
        send_counts,
        recv_capacity,
        replica_group,
        graph_owned_buffers=graph_owned_buffers,
        zero_tail=zero_tail,
        given_regroup_indices=given_regroup_indices,
        name_prefix=name_prefix,
        read_ready_gate=read_ready_gate,
    )
    recv_data = nl.ndarray(received.shape, dtype=received.dtype, buffer=nl.shared_hbm)
    for tile_idx in nl.affine_range((recv_capacity + 127) // 128):
        start = tile_idx * 128
        end = min(start + 128, recv_capacity)
        nisa.dma_copy(dst=recv_data[start:end, :], src=received[start:end, :])
    nisa.core_barrier(recv_data, (0, 1))
    return recv_data, metadata, recv_counts, regroup_indices, bwmm_counts


def _generate_routing(
    rows: int,
    ep_size: int,
    *,
    seed: int,
    same_on_every_rank: bool = False,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Generate exact-sum routing permutations with skewed per-peer counts."""
    all_indices = []
    all_counts = []
    for rank in range(ep_size):
        rng = np.random.RandomState(seed if same_on_every_rank else seed + rank)
        probabilities = rng.dirichlet(np.linspace(1.0, 2.0, ep_size))
        counts = rng.multinomial(rows, probabilities).astype(np.int32).reshape(1, ep_size)
        indices = rng.permutation(rows).astype(np.int32)
        all_indices.append(indices)
        all_counts.append(counts)
    return all_indices, all_counts


def _split_counts_by_local_expert(
    all_counts: list[np.ndarray],
    num_local_experts: int,
) -> list[np.ndarray]:
    """Split each destination-rank count across its local experts."""
    all_expert_counts = []
    for rank, rank_counts in enumerate(all_counts):
        expert_counts = np.zeros(
            (rank_counts.shape[1], num_local_experts),
            dtype=np.int32,
        )
        for peer, total in enumerate(rank_counts[0]):
            quotient, remainder = divmod(int(total), num_local_experts)
            expert_counts[peer, :] = quotient
            expert_order = np.roll(
                np.arange(num_local_experts),
                rank + peer,
            )
            expert_counts[peer, expert_order[:remainder]] += 1
        all_expert_counts.append(expert_counts)
    return all_expert_counts


def _single_local_expert_counts(rank_counts: np.ndarray) -> np.ndarray:
    """Convert ``[1, EP]`` rank counts to ``[EP, 1]`` expert counts."""
    return rank_counts.reshape(-1, 1)


def _prior_variable_matrix(tokens: int, hidden: int, ep_size: int, dtype) -> FilterResult:
    """Retain every variable-count configuration covered before this CR."""
    if tokens != 256 or hidden != 128:
        return FilterResult.REDUNDANT
    if ep_size == 8 and dtype in (np.float32, ml_dtypes.bfloat16):
        return FilterResult.VALID
    if ep_size in (32, 64) and dtype == ml_dtypes.bfloat16:
        return FilterResult.VALID
    return FilterResult.REDUNDANT


# Known failures, the same with the kernels before this change (neuronx-cc 2.0.410046):
# - an aligned graph-owned NLE == 1 output with zero_tail: the collective stages the
#   receive in a compiler buffer, and the compiler places the dispatch's rank-count
#   scratch inside it, so those writes land on two zeroed rows past the receive count;
# - the NLE > 1 output kept internal to a larger kernel with a capacity fragment: the
#   compiler places other scratch over it while the gather writes it, which corrupts
#   received rows.
# Non-strict: neuronx-cc 2.0.410046 places the dispatch scratch over the receive output
# (also before this change); 2.0.414409 places it correctly and these cases pass. Any
# exception other than the validation failure still fails the test.
_COMPILER_PLACEMENT_FAILURE = pytest.mark.xfail(
    strict=False,
    raises=ValidationException,
    reason="neuronx-cc 2.0.410046 places dispatch scratch over the receive output (also before this change)",
)


def _received_rows_comparator(dtype):
    """Compare ``recv_data`` only below the receive count; the rows past it are undefined.

    The reference returns zeros past the receive count, so this comparator is for
    ``zero_tail=False``; with ``zero_tail=True`` the full output is compared exactly.
    """

    def comparator(rank_id: int, golden: dict) -> dict:
        del rank_id
        # The reference output may come back widened; compare in the kernel's dtype.
        expected = np.asarray(golden["recv_data"]).astype(dtype)
        received = int(np.asarray(golden["recv_counts"]).sum())

        class _ReceivedRowsValidator(CustomValidator):
            def validate(self, inference_output: np.ndarray) -> bool:
                actual = np.frombuffer(inference_output.tobytes(), dtype=dtype).reshape(expected.shape)
                passed = np.array_equal(actual[:received], expected[:received])
                if not passed:
                    self._print_with_log(f"recv_data mismatch in the first {received} received rows")
                return passed

        return {
            **golden,
            "recv_data": CustomValidatorWithOutputTensorData(validator=_ReceivedRowsValidator, output_ndarray=expected),
        }

    return comparator


@pytest_test_metadata(name="PermuteA2av")
@pytest_marks(["collectives", "PermuteA2av"])
@pytest.mark.platforms(exclude=[Platforms.TRN1, Platforms.TRN2])
@pytest.mark.high_rank
class TestPermuteA2av:
    """Validate packed dispatch across the prior and new coverage matrices."""

    @pytest.mark.coverage_parametrize(
        tokens=[256],
        hidden=[128],
        expert=[64],
        ep_size=[8],
        dtype=[ml_dtypes.bfloat16],
        coverage="full",
        enable_automatic_boundary_tests=False,
        enable_invalid_combination_tests=False,
    )
    def test_permute_a2av(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        tokens: int,
        hidden: int,
        expert: int,
        ep_size: int,
        dtype,
        is_negative_test_case: bool,
    ):
        """Preserve the prior symmetric-routing configuration."""
        assert expert % ep_size == 0
        np.random.seed(42)
        replica_group = ReplicaGroup([list(range(ep_size))])
        all_indices, all_counts = _generate_routing(
            tokens,
            ep_size,
            seed=42,
            same_on_every_rank=True,
        )
        rank_inputs = [np.random.randn(tokens, hidden).astype(dtype) for _ in range(ep_size)]

        def create_inputs(rank_id: int):
            return {
                "hidden_states": rank_inputs[rank_id],
                "packed_source_indices": all_indices[rank_id],
                "send_counts": _single_local_expert_counts(all_counts[rank_id]),
                "recv_capacity": ep_size * tokens,
                "replica_group": replica_group,
            }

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

    @pytest.mark.fast(cases=[{"num_local_experts": 2}])
    @pytest.mark.parametrize("num_local_experts", [2, 3, 8])
    def test_permute_a2av_reuses_given_regroup_indices(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        num_local_experts: int,
    ):
        """A given regroup permutation replaces building it.

        The given permutation swaps the first two rows of local expert 0, so a kernel that
        built its own permutation would not match the reference, which gathers with it.
        """
        rows = 256
        hidden = 128
        ep_size = 8
        recv_capacity = ep_size * rows
        replica_group = ReplicaGroup([list(range(ep_size))])
        all_indices, all_counts = _generate_routing(rows, ep_size, seed=510)
        all_expert_counts = _split_counts_by_local_expert(all_counts, num_local_experts)
        rank_inputs = [
            np.random.RandomState(610 + rank).randn(rows, hidden).astype(ml_dtypes.bfloat16) for rank in range(ep_size)
        ]

        def create_inputs(rank_id: int):
            # Rank r receives row r of every sender's [EP, NLE] send counts.
            recv_expert_counts = np.stack([all_expert_counts[src][rank_id] for src in range(ep_size)])
            regroup = _a2av_packed_regroup_indices_torch_ref(torch.from_numpy(recv_expert_counts), recv_capacity)
            regroup_indices = regroup["regroup_indices"].numpy().astype(np.int32)
            assert int(recv_expert_counts[:, 0].sum()) >= 2, "expert 0 needs two received rows"
            regroup_indices[[0, 1]] = regroup_indices[[1, 0]]
            return {
                "hidden_states": rank_inputs[rank_id],
                "packed_source_indices": all_indices[rank_id],
                "send_counts": all_expert_counts[rank_id],
                "recv_capacity": recv_capacity,
                "replica_group": replica_group,
                "given_regroup_indices": regroup_indices,
            }

        CollectiveUnitTestFramework(
            test_manager=test_manager,
            kernel_entry=permute_a2av,
            torch_ref=permute_a2av_torch_ref,
            per_rank_input_generator=create_inputs,
            collective_ranks=ep_size,
        ).run_test(
            test_config=None,
            compiler_args=CompilerArgs(logical_nc_config=2, platform_target=platform_target),
            # The returned regroup_indices and bwmm_counts are [1] placeholders on this path.
            output_keys=["recv_data", "metadata", "recv_counts", "regroup_indices", "bwmm_counts"],
            inference_args=InferenceArgs(collective_ranks=ep_size),
            rtol=0,
            atol=0,
        )

    @pytest.mark.parametrize(
        ("num_local_experts", "graph_owned_buffers"),
        [(1, False), (2, False), (4, False), (8, False), (2, True)],
    )
    def test_permute_a2av_multiple_local_experts(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        num_local_experts: int,
        graph_owned_buffers: bool,
    ):
        """Validate expert-count exchange and rank-total aggregation."""
        rows = 256
        hidden = 128
        ep_size = 8
        dtype = ml_dtypes.bfloat16
        replica_group = ReplicaGroup([list(range(ep_size))])
        all_indices, all_counts = _generate_routing(
            rows,
            ep_size,
            seed=500,
        )
        all_expert_counts = _split_counts_by_local_expert(
            all_counts,
            num_local_experts,
        )
        rank_inputs = [np.random.RandomState(600 + rank).randn(rows, hidden).astype(dtype) for rank in range(ep_size)]

        def create_inputs(rank_id: int):
            return {
                "hidden_states": rank_inputs[rank_id],
                "packed_source_indices": all_indices[rank_id],
                "send_counts": all_expert_counts[rank_id],
                "recv_capacity": ep_size * rows,
                "replica_group": replica_group,
                "graph_owned_buffers": graph_owned_buffers,
            }

        CollectiveUnitTestFramework(
            test_manager=test_manager,
            kernel_entry=permute_a2av,
            torch_ref=permute_a2av_torch_ref,
            per_rank_input_generator=create_inputs,
            collective_ranks=ep_size,
        ).run_test(
            test_config=None,
            compiler_args=CompilerArgs(
                logical_nc_config=2,
                platform_target=platform_target,
            ),
            output_keys=[
                "recv_data",
                "metadata",
                "recv_counts",
                "regroup_indices",
                "bwmm_counts",
            ],
            inference_args=InferenceArgs(collective_ranks=ep_size),
            rtol=0,
            atol=0,
        )

    @pytest.mark.coverage_parametrize(
        tokens=[256],
        hidden=[128],
        ep_size=[8, 32, 64],
        dtype=[np.float32, ml_dtypes.bfloat16],
        filter=_prior_variable_matrix,
        coverage="full",
        enable_automatic_boundary_tests=False,
        enable_invalid_combination_tests=False,
    )
    def test_permute_a2av_variable(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        tokens: int,
        hidden: int,
        ep_size: int,
        dtype,
        is_negative_test_case: bool,
    ):
        """Preserve prior EP8/EP32/EP64 variable-count coverage."""
        np.random.seed(42)
        replica_group = ReplicaGroup([list(range(ep_size))])
        all_indices, all_counts = _generate_routing(tokens, ep_size, seed=42)
        rank_inputs = [np.random.randn(tokens, hidden).astype(dtype) for _ in range(ep_size)]

        def create_inputs(rank_id: int):
            return {
                "hidden_states": rank_inputs[rank_id],
                "packed_source_indices": all_indices[rank_id],
                "send_counts": _single_local_expert_counts(all_counts[rank_id]),
                "recv_capacity": ep_size * tokens,
                "replica_group": replica_group,
            }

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

    @pytest.mark.coverage_parametrize(
        rows=[128, 131],
        hidden=[128, 256],
        ep_size=[8],
        dtype=[np.float32, ml_dtypes.bfloat16],
        coverage="pairs",
        enable_automatic_boundary_tests=False,
        enable_invalid_combination_tests=False,
    )
    def test_permute_a2av_skewed_counts(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        rows: int,
        hidden: int,
        ep_size: int,
        dtype,
        is_negative_test_case: bool,
    ):
        """Exercise packed placement with non-tile-aligned skewed counts."""
        np.random.seed(42)
        replica_group = ReplicaGroup([list(range(ep_size))])
        all_indices, all_counts = _generate_routing(rows, ep_size, seed=100)
        rank_inputs = [np.random.randn(rows, hidden).astype(dtype) for _ in range(ep_size)]

        def create_inputs(rank_id: int):
            return {
                "hidden_states": rank_inputs[rank_id],
                "packed_source_indices": all_indices[rank_id],
                "send_counts": _single_local_expert_counts(all_counts[rank_id]),
                "recv_capacity": ep_size * rows,
                "replica_group": replica_group,
            }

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

    def test_permute_handles_worst_case_unique_token_routing(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
    ):
        """One rank receives exactly the EP64/H4096 routed-token capacity."""
        tokens = 65
        top_k = 2
        rows = tokens * top_k
        hidden = 4096
        ep_size = 64
        recv_capacity = ep_size * tokens
        replica_group = ReplicaGroup([list(range(ep_size))])
        rank_inputs = [
            np.random.RandomState(200 + rank).randn(rows, hidden).astype(ml_dtypes.bfloat16) for rank in range(ep_size)
        ]

        def create_inputs(rank_id: int):
            counts = np.zeros((1, ep_size), dtype=np.int32)
            counts[0, 0] = tokens
            counts[0, 1 + rank_id % (ep_size - 1)] = tokens
            indices = np.arange(rows, dtype=np.int32)
            return {
                "hidden_states": rank_inputs[rank_id],
                "packed_source_indices": indices,
                "send_counts": _single_local_expert_counts(counts),
                "recv_capacity": recv_capacity,
                "replica_group": replica_group,
            }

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

    @pytest.mark.fast
    def test_permute_handles_zero_count_peers(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
    ):
        """Each rank communicates with one peer and leaves all other counts zero."""
        rows = 129
        hidden = 256
        ep_size = 8
        replica_group = ReplicaGroup([list(range(ep_size))])
        all_indices = []
        all_counts = []
        rank_inputs = []
        for rank in range(ep_size):
            destination = (rank + 1) % ep_size
            counts = np.zeros((1, ep_size), dtype=np.int32)
            counts[0, destination] = rows
            indices = np.arange(rows, dtype=np.int32)
            all_counts.append(counts)
            all_indices.append(indices)
            rank_inputs.append(np.random.RandomState(300 + rank).randn(rows, hidden).astype(ml_dtypes.bfloat16))

        def create_inputs(rank_id: int):
            return {
                "hidden_states": rank_inputs[rank_id],
                "packed_source_indices": all_indices[rank_id],
                "send_counts": _single_local_expert_counts(all_counts[rank_id]),
                "recv_capacity": rows,
                "replica_group": replica_group,
            }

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

    @pytest.mark.fast(
        cases=[
            {"rows": 128, "recv_capacity": 128, "graph_owned_buffers": True, "graph_boundary": True},
            {"rows": 129, "recv_capacity": 256, "graph_owned_buffers": True, "graph_boundary": False},
        ]
    )
    @pytest.mark.parametrize(("graph_owned_buffers", "graph_boundary"), [(False, False), (True, False), (True, True)])
    @pytest.mark.parametrize(
        ("rows", "recv_capacity", "concentrated"),
        [(1, 1, False), (128, 128, False), (129, 256, False), (129, 131, False), (16, 128, True)],
    )
    def test_permute_preserves_receive_output(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        graph_owned_buffers: bool,
        graph_boundary: bool,
        rows: int,
        recv_capacity: int,
        concentrated: bool,
    ):
        """Check exact rows and zero padding for eager, internal graph and graph I/O buffers."""
        hidden = 128
        ep_size = 8
        replica_group = ReplicaGroup([list(range(ep_size))])
        all_indices = []
        all_counts = []
        rank_inputs = []
        for rank in range(ep_size):
            destination = 0 if concentrated else (rank + 1) % ep_size
            counts = np.zeros((1, ep_size), dtype=np.int32)
            counts[0, destination] = rows
            indices = np.arange(rows, dtype=np.int32)
            rank_values = np.arange(rows * hidden, dtype=np.float32).reshape(rows, hidden)
            rank_inputs.append(rank_values + np.float32(rank * rows * hidden))
            all_counts.append(counts)
            all_indices.append(indices)

        def create_inputs(rank_id: int):
            return {
                "hidden_states": rank_inputs[rank_id],
                "packed_source_indices": all_indices[rank_id],
                "send_counts": _single_local_expert_counts(all_counts[rank_id]),
                "recv_capacity": recv_capacity,
                "replica_group": replica_group,
                "graph_owned_buffers": graph_owned_buffers,
            }

        CollectiveUnitTestFramework(
            test_manager=test_manager,
            kernel_entry=_permute_with_graph_consumer if graph_owned_buffers and not graph_boundary else permute_a2av,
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

    @pytest.mark.fast(
        cases=[
            {"num_local_experts": 1, "graph_owned_buffers": False},
            {"num_local_experts": 3, "graph_owned_buffers": True, "capacity_slack": 5, "zero_tail": True},
            {"num_local_experts": 3, "graph_owned_buffers": False, "capacity_slack": 5},
        ]
    )
    @pytest.mark.parametrize(
        ("num_local_experts", "graph_owned_buffers", "graph_boundary", "capacity_slack", "zero_tail"),
        [
            pytest.param(1, False, False, 300, False, id="nle1-eager-no_zero_tail"),
            pytest.param(1, True, False, 300, False, id="nle1-graph_internal-no_zero_tail"),
            pytest.param(1, True, True, 300, False, id="nle1-graph_io_aligned-no_zero_tail"),
            pytest.param(1, True, True, 5, False, id="nle1-graph_io_fragment-no_zero_tail"),
            pytest.param(
                1, True, True, 300, True, id="nle1-graph_io_aligned-zero_tail", marks=_COMPILER_PLACEMENT_FAILURE
            ),
            pytest.param(2, False, False, 300, False, id="nle2-eager-no_zero_tail"),
            pytest.param(
                3,
                True,
                False,
                5,
                False,
                id="nle3-graph_internal-fragment-no_zero_tail",
                marks=_COMPILER_PLACEMENT_FAILURE,
            ),
            pytest.param(
                3, True, False, 5, True, id="nle3-graph_internal-fragment-zero_tail", marks=_COMPILER_PLACEMENT_FAILURE
            ),
            pytest.param(3, False, False, 5, False, id="nle3-eager-fragment-no_zero_tail"),
            pytest.param(3, True, False, 300, False, id="nle3-graph_internal-no_zero_tail"),
            pytest.param(3, False, False, 300, True, id="nle3-eager-zero_tail"),
        ],
    )
    def test_permute_zero_tail(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        num_local_experts: int,
        graph_owned_buffers: bool,
        graph_boundary: bool,
        capacity_slack: int,
        zero_tail: bool,
    ):
        """Received rows are exact with and without zero_tail; with it the rows past them are zero.

        The capacity leaves several 128-row tiles past every rank's receive count (or a
        capacity fragment), which zero_tail=False leaves unwritten.
        """
        rows = 200
        hidden = 128
        ep_size = 8
        replica_group = ReplicaGroup([list(range(ep_size))])
        all_indices, all_counts = _generate_routing(rows, ep_size, seed=700)
        all_expert_counts = _split_counts_by_local_expert(all_counts, num_local_experts)
        received = [sum(int(counts[0, rank]) for counts in all_counts) for rank in range(ep_size)]
        recv_capacity = max(received) + capacity_slack
        if capacity_slack >= 128:
            recv_capacity = -(-recv_capacity // 128) * 128
        rank_inputs = [
            np.random.RandomState(800 + rank).randn(rows, hidden).astype(ml_dtypes.bfloat16) for rank in range(ep_size)
        ]

        def create_inputs(rank_id: int):
            return {
                "hidden_states": rank_inputs[rank_id],
                "packed_source_indices": all_indices[rank_id],
                "send_counts": all_expert_counts[rank_id],
                "recv_capacity": recv_capacity,
                "replica_group": replica_group,
                "graph_owned_buffers": graph_owned_buffers,
                "zero_tail": zero_tail,
            }

        CollectiveUnitTestFramework(
            test_manager=test_manager,
            kernel_entry=_permute_with_graph_consumer if graph_owned_buffers and not graph_boundary else permute_a2av,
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
            custom_comparator=None if zero_tail else _received_rows_comparator(ml_dtypes.bfloat16),
        )


@pytest.mark.collectives
@pytest.mark.PermuteA2av
@pytest.mark.platforms(exclude=[Platforms.TRN1, Platforms.TRN2])
@pytest.mark.high_rank
@pytest.mark.parametrize(
    "rows,ep_size,hidden,concentrated",
    [
        pytest.param(1, 8, 128, True),
        pytest.param(129, 8, 128, False),
        pytest.param(257, 8, 128, True),
        # All-rank reference inputs exceed the fast suite's host-memory budget.
        (8192, 64, 4096, False),
    ],
)
def test_packed_source_index_exact(test_manager, platform_target, rows, ep_size, hidden, concentrated):
    """Check packed routing against the reference, including zero peers."""
    all_indices, all_counts = _generate_routing(rows, ep_size, seed=42)
    if concentrated:
        for indices, counts in zip(all_indices, all_counts, strict=True):
            counts[:] = 0
            counts[0, 0] = rows
            indices[:] = np.arange(rows, dtype=np.int32)[::-1]
    capacity = (
        rows * ep_size
        if concentrated
        else max(sum(int(counts[0, dst]) for counts in all_counts) for dst in range(ep_size))
    )
    capacity = max(128, capacity)
    if rows == 8192:
        capacity = 65536
    replica_group = ReplicaGroup([list(range(ep_size))])

    def create_inputs(rank_id):
        indices, counts = all_indices[rank_id], all_counts[rank_id]
        inputs = {
            "hidden_states": np.random.RandomState(42 + rank_id).randn(rows, hidden).astype(ml_dtypes.bfloat16),
            "packed_source_indices": indices,
            "send_counts": _single_local_expert_counts(counts),
            "recv_capacity": capacity,
            "replica_group": replica_group,
        }
        return inputs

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
