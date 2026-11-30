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
"""Direct kernel checks for packed-row metadata, including empty segments and tails."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np
import pytest
from nkilib.experimental.collectives.a2av_train._packed_metadata import _build_packed_regroup_indices
from nkilib.experimental.collectives.a2av_train._packed_metadata_torch import (
    _a2av_packed_regroup_indices_torch_ref,
)

from test.utils.common_dataclasses import CompilerArgs, Platforms
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

# Production receive capacity at EP64: 131,072 routed rows plus a 512-row tail.
_EP64_CAPACITY = 131072 + 512


def _ep64_counts(num_local_experts: int, routing: str, total_rows: int) -> np.ndarray:
    """Random [64, NLE] uint32 receive counts summing to ``total_rows`` (fixed seed).

    ``skew`` gives local expert 0 about 1.2x the rows of the others; ``empty-ends``
    leaves the first and last local experts empty.
    """
    weights = np.ones(num_local_experts)
    if routing == "skew":
        weights[0] = 1.2
    elif routing == "empty-ends":
        weights[0] = weights[-1] = 0.0
    probabilities = np.tile(weights, 64) / (64 * weights.sum())
    rng = np.random.default_rng(1000 + num_local_experts)
    return rng.multinomial(total_rows, probabilities).reshape(64, num_local_experts).astype(np.uint32)


@nki.jit
def _packed_regroup_indices_kernel(
    recv_expert_counts: nl.NkiTensor,
    recv_capacity: int,
) -> tuple[nl.NkiTensor, nl.NkiTensor]:
    """Single-program entry for the internal packed-metadata builder."""
    return _build_packed_regroup_indices(recv_expert_counts, recv_capacity, 1, 0)


@nki.jit
def _packed_regroup_indices_lnc2_kernel(
    recv_expert_counts: nl.NkiTensor,
    recv_capacity: int,
) -> tuple[nl.NkiTensor, nl.NkiTensor]:
    """LNC=2 entry: the two programs split the rows, as in permute_a2av."""
    regroup_indices, bwmm_counts = _build_packed_regroup_indices(
        recv_expert_counts, recv_capacity, nl.num_programs(axes=0), nl.program_id(axis=0)
    )
    nisa.core_barrier(regroup_indices, (0, 1))
    nisa.core_barrier(bwmm_counts, (0, 1))
    return regroup_indices, bwmm_counts


@pytest_test_metadata(name="PackedMetadata")
@pytest_marks(["packed_metadata", "collectives"])
class TestPackedMetadata:
    @pytest.mark.parametrize(
        "recv_expert_counts,dtype,recv_capacity",
        [
            pytest.param([[0, 3], [2, 1]], np.int32, 6, id="zero-segment-no-tail"),
            pytest.param([[0, 0]] * 4, np.int32, 129, id="all-zero-counts"),
            pytest.param(
                [[0, 3, 0, 0], [0, 0, 0, 0], [0, 2, 0, 0], [0, 1, 0, 0]],
                np.uint32,
                17,
                id="empty-sources-and-experts",
            ),
            pytest.param([[30, 40], [20, 37]], np.int32, 127, id="partial-tile"),
            pytest.param([[31, 40], [20, 37]], np.uint32, 128, id="exact-tile"),
            pytest.param([[31, 40], [20, 37]], np.int32, 129, id="partial-second-tile"),
            pytest.param(
                ((np.arange(128).reshape(64, 2) * 7) % 11).tolist(),
                np.int32,
                4096,
                id="ep64-nle2",
            ),
            pytest.param(
                ((np.arange(64).reshape(8, 8) * 3) % 5).tolist(),
                np.uint32,
                257,
                id="nle8-multiple-tiles",
            ),
            pytest.param(
                [[1, 1]] * 128,
                np.int32,
                513,
                id="max-sources",
                marks=[
                    pytest.mark.fast,
                    pytest.mark.keep_fast(reason="only fast compile at 128 sources (partition/transpose limit)"),
                ],
            ),
            pytest.param(
                [[1] * 128] * 2,
                np.uint32,
                513,
                id="max-local-experts",
                marks=[
                    pytest.mark.fast,
                    pytest.mark.keep_fast(reason="only fast compile at 128 local experts (partition/transpose limit)"),
                ],
            ),
            pytest.param([[512, 512]] * 64, np.int32, 65536, id="ep64-full"),
            pytest.param([[512, 512]] * 64, np.uint32, 131072, id="ep64-tail"),
            pytest.param([[0, 2, 1], [3, 0, 0], [1, 0, 4], [0, 0, 0]], np.int32, 128, id="nle3"),
        ],
    )
    @pytest.mark.parametrize("logical_nc_config", [1, 2], ids=["lnc1", "lnc2"])
    def test_packed_metadata(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        recv_expert_counts: list[list[int]],
        dtype: type,
        recv_capacity: int,
        logical_nc_config: int,
    ) -> None:
        # Params stay plain lists so the metrics collector can hash them; build the array here.
        expert_counts = np.array(recv_expert_counts, dtype=dtype)

        def input_generator(_test_config):
            return {
                "recv_expert_counts": expert_counts,
                "recv_capacity": recv_capacity,
            }

        def output_tensors(_kernel_input):
            return {
                "regroup_indices": np.empty(recv_capacity, dtype=np.int32),
                "bwmm_counts": np.empty(expert_counts.shape[1], dtype=np.int32),
            }

        UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=_packed_regroup_indices_kernel
            if logical_nc_config == 1
            else _packed_regroup_indices_lnc2_kernel,
            torch_ref=torch_ref_wrapper(_a2av_packed_regroup_indices_torch_ref),
            kernel_input_generator=input_generator,
            output_tensor_descriptor=output_tensors,
        ).run_test(
            test_config=None,
            compiler_args=CompilerArgs(platform_target=platform_target, logical_nc_config=logical_nc_config),
            rtol=0,
            atol=0,
        )

    @pytest.mark.parametrize(
        "num_local_experts,routing,recv_capacity",
        [
            pytest.param(2, "skew", _EP64_CAPACITY, id="ep64-nle2-skew-prod"),
            pytest.param(4, "balanced", _EP64_CAPACITY, id="ep64-nle4-prod"),
            pytest.param(4, "skew", _EP64_CAPACITY, id="ep64-nle4-skew-prod"),
            pytest.param(5, "balanced", _EP64_CAPACITY, id="ep64-nle5-prod"),
            pytest.param(6, "empty-ends", _EP64_CAPACITY, id="ep64-nle6-empty-ends-prod"),
            pytest.param(7, "skew", _EP64_CAPACITY, id="ep64-nle7-skew-prod"),
            pytest.param(8, "balanced", _EP64_CAPACITY, id="ep64-nle8-prod"),
            pytest.param(8, "skew", _EP64_CAPACITY, id="ep64-nle8-skew-prod"),
            pytest.param(3, "skew", 6007, id="ep64-nle3-skew-small"),
            pytest.param(5, "empty-ends", 3001, id="ep64-nle5-empty-ends-small"),
            pytest.param(7, "balanced", 2963, id="ep64-nle7-small"),
        ],
    )
    @pytest.mark.parametrize("logical_nc_config", [1, 2], ids=["lnc1", "lnc2"])
    def test_packed_metadata_ep64_routing(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        num_local_experts: int,
        routing: str,
        recv_capacity: int,
        logical_nc_config: int,
    ) -> None:
        """EP64 routings: about 1.2x skew on expert 0, odd NLE, empty first and last experts.

        Counts are random (fixed seed) and not multiples of 128; the routed total leaves a
        capacity tail of 512 rows at the production capacity C = 131,584.
        """
        expert_counts = _ep64_counts(num_local_experts, routing, recv_capacity - 512)

        def input_generator(_test_config):
            return {
                "recv_expert_counts": expert_counts,
                "recv_capacity": recv_capacity,
            }

        def output_tensors(_kernel_input):
            return {
                "regroup_indices": np.empty(recv_capacity, dtype=np.int32),
                "bwmm_counts": np.empty(num_local_experts, dtype=np.int32),
            }

        UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=_packed_regroup_indices_kernel
            if logical_nc_config == 1
            else _packed_regroup_indices_lnc2_kernel,
            torch_ref=torch_ref_wrapper(_a2av_packed_regroup_indices_torch_ref),
            kernel_input_generator=input_generator,
            output_tensor_descriptor=output_tensors,
        ).run_test(
            test_config=None,
            compiler_args=CompilerArgs(platform_target=platform_target, logical_nc_config=logical_nc_config),
            rtol=0,
            atol=0,
        )

    @pytest.mark.compile_only
    @pytest.mark.parametrize(
        "num_local_experts,rows_per_segment,recv_capacity",
        [
            pytest.param(2, 512, 131584, id="ep128-nle2"),
            pytest.param(4, 512, 263168, id="ep128-nle4"),
            # The largest accepted S * E = 4096 (4097 boundaries).
            pytest.param(32, 16, 65664, id="ep128-nle32-max_segments"),
        ],
    )
    def test_packed_metadata_ep128_compiles(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        num_local_experts: int,
        rows_per_segment: int,
        recv_capacity: int,
    ) -> None:
        """EP128 at LNC=2: up to 4097 segment boundaries; 1028 columns per program at C = 263,168."""
        expert_counts = np.full((128, num_local_experts), rows_per_segment, dtype=np.int32)

        def input_generator(_test_config):
            return {
                "recv_expert_counts": expert_counts,
                "recv_capacity": recv_capacity,
            }

        def output_tensors(_kernel_input):
            return {
                "regroup_indices": np.empty(recv_capacity, dtype=np.int32),
                "bwmm_counts": np.empty(num_local_experts, dtype=np.int32),
            }

        UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=_packed_regroup_indices_lnc2_kernel,
            torch_ref=torch_ref_wrapper(_a2av_packed_regroup_indices_torch_ref),
            kernel_input_generator=input_generator,
            output_tensor_descriptor=output_tensors,
        ).run_test(
            test_config=None,
            compiler_args=CompilerArgs(platform_target=platform_target, logical_nc_config=2),
            rtol=0,
            atol=0,
        )
