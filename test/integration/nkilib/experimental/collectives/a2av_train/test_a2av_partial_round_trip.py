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
"""EP8 round trip ``permute_a2av -> unpermute_a2av`` with partial-prefix and zero sends.

Each rank sends only a prefix of its packed rows: the send counts sum to ``S <= N``, as in one
round of a chunked dispatch. Some ranks send nothing, one rank receives nothing, and some
(destination, local expert) pairs get no rows. The round trip must return every sent row bit
for bit at its routed position; only those rows are checked, since the others are undefined.
The rows that are not sent are NaN, so a leak into a sent row fails the check.
"""

import importlib

import ml_dtypes
import nki
import numpy as np
import pytest
from nki.collectives import ReplicaGroup
from nkilib.experimental.collectives.a2av_train.permute_a2av_torch import permute_a2av_torch_ref
from nkilib.experimental.collectives.a2av_train.unpermute_a2av_torch import unpermute_a2av_torch_ref

from test.integration.nkilib.experimental.collectives.a2av_train.neff_overlap_gate import (
    assert_no_write_only_buffers,
)
from test.utils.common_dataclasses import (
    CompilerArgs,
    CustomValidator,
    CustomValidatorWithOutputTensorData,
    InferenceArgs,
    Platforms,
)
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_collective_framework import CollectiveUnitTestFramework

# The package re-exports the kernels under their module names, so load the modules themselves.
_A2AV = "nkilib.experimental.collectives.a2av_train"
permute_a2av = importlib.import_module(f"{_A2AV}.permute_a2av").permute_a2av
unpermute_a2av = importlib.import_module(f"{_A2AV}.unpermute_a2av").unpermute_a2av
_keep_live = importlib.import_module(f"{_A2AV}.a2av_moe_chunked")._keep_live

_EP = 8
_ROWS = 256
_HIDDEN = 256
_BF16 = ml_dtypes.bfloat16
# Ranks that send nothing, and the rank that receives nothing.
_SILENT_SOURCES = (2, 5)
_EMPTY_DESTINATION = 3


def _routing(num_local_experts: int, kind: str) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Per-rank packed source indices [N] and send counts [EP, NLE] summing to at most N."""
    rng = np.random.RandomState(11 + num_local_experts)
    all_indices, all_counts = [], []
    for source in range(_EP):
        counts = np.zeros((_EP, num_local_experts), dtype=np.int32)
        if not (kind == "zero_sends" and source in _SILENT_SOURCES):
            sent = rng.randint(_ROWS // 4, 3 * _ROWS // 4)
            if kind == "partial" and source == 0:
                sent = _ROWS - 1
            destinations = [d for d in range(_EP) if d != _EMPTY_DESTINATION]
            pairs = [(d, e) for d in destinations for e in range(num_local_experts)]
            # Every third pair gets no rows.
            pairs = [pair for k, pair in enumerate(pairs) if k % 3 != 1]
            for pair, rows in zip(
                pairs, np.bincount(rng.randint(0, len(pairs), sent), minlength=len(pairs)), strict=True
            ):
                counts[pair] = rows
        all_counts.append(counts)
        all_indices.append(rng.permutation(_ROWS).astype(np.int32))
    return all_indices, all_counts


@nki.jit
def _round_trip(
    routed_input,
    packed_source_indices,
    send_counts,
    send_rank_counts,
    recv_rank_counts,
    replica_group,
    recv_capacity,
):
    """``unpermute_a2av(permute_a2av(x))`` with the same partial-prefix counts."""
    num_local_experts = send_counts.shape[1]
    recv, metadata, recv_counts, regroup, bwmm_counts = permute_a2av.func(
        routed_input, packed_source_indices, send_counts, recv_capacity, replica_group, read_ready_gate=True
    )
    # Read the unconsumed outputs, so no written-only buffer can be placed over a live one.
    _keep_live(metadata, recv_counts, bwmm_counts, *(() if num_local_experts > 1 else (regroup,)))
    return unpermute_a2av.func(
        recv,
        packed_source_indices,
        send_rank_counts,
        recv_rank_counts,
        replica_group,
        regroup_indices=regroup if num_local_experts > 1 else None,
        num_local_experts=num_local_experts,
    )


def _round_trip_torch_ref(
    routed_input,
    packed_source_indices,
    send_counts,
    send_rank_counts,
    recv_rank_counts,
    replica_group,
    recv_capacity,
):
    """The two kernels' torch references, chained."""
    num_local_experts = send_counts.shape[1]
    dispatched = permute_a2av_torch_ref(routed_input, packed_source_indices, send_counts, recv_capacity, replica_group)
    return unpermute_a2av_torch_ref(
        dispatched["recv_data"],
        packed_source_indices,
        send_rank_counts,
        recv_rank_counts,
        replica_group,
        regroup_indices=dispatched["regroup_indices"],
        num_local_experts=num_local_experts,
    )


class _SentRowsValidator(CustomValidator):
    """Pass when the sent rows equal ``expected`` bit for bit (the other rows are undefined)."""

    expected: np.ndarray
    rows: np.ndarray

    def validate(self, inference_output: np.ndarray) -> bool:
        actual = np.frombuffer(inference_output.tobytes(), dtype=self.expected.dtype).reshape(self.expected.shape)
        got = actual[self.rows].view(np.uint16)
        want = self.expected[self.rows].view(np.uint16)
        differing = int(np.any(got != want, axis=1).sum())
        if differing:
            self._print_with_log(f"{differing} of {len(self.rows)} sent rows differ")
        return differing == 0


@pytest_test_metadata(name="A2avPartialRoundTrip")
@pytest_marks(["collectives", "PermuteA2av", "UnpermuteA2av"])
@pytest.mark.platforms(exclude=[Platforms.TRN1, Platforms.TRN2])
@pytest.mark.high_rank
@pytest.mark.skip_simulation  # reads the compiled module.mlir, which simulation does not produce
class TestA2avPartialRoundTrip:
    """Partial-prefix dispatch and combine return exactly the sent rows."""

    @pytest.mark.fast
    @pytest.mark.parametrize("num_local_experts", [1, 2])
    @pytest.mark.parametrize("kind", ["partial", "zero_sends"])
    def test_a2av_partial_round_trip(
        self, test_manager: Orchestrator, platform_target: Platforms, num_local_experts: int, kind: str
    ):
        all_indices, all_counts = _routing(num_local_experts, kind)
        received = [sum(int(all_counts[source][rank].sum()) for source in range(_EP)) for rank in range(_EP)]
        assert received[_EMPTY_DESTINATION] == 0
        assert all(int(counts.sum()) < _ROWS for counts in all_counts)
        recv_capacity = -(-(max(received) + 1) // 128) * 128

        def create_inputs(rank_id: int) -> dict:
            rng = np.random.default_rng(300 + rank_id)
            indices, counts = all_indices[rank_id], all_counts[rank_id]
            sent = int(counts.sum())
            routed_input = np.full((_ROWS, _HIDDEN), np.nan, dtype=_BF16)
            routed_input[indices[:sent]] = rng.uniform(-1.0, 1.0, (sent, _HIDDEN)).astype(_BF16)
            return {
                "routed_input": routed_input,
                "packed_source_indices": indices,
                "send_counts": counts,
                "send_rank_counts": counts.sum(axis=1, dtype=np.int32).reshape(1, _EP),
                "recv_rank_counts": np.array(
                    [[int(all_counts[source][rank_id].sum()) for source in range(_EP)]], dtype=np.int32
                ),
                "replica_group": ReplicaGroup([list(range(_EP))]),
                "recv_capacity": recv_capacity,
            }

        def comparator(rank_id: int, golden: dict) -> dict:
            expected = golden["result"]
            rows = all_indices[rank_id][: int(all_counts[rank_id].sum())]
            # The chained references return each sent row unchanged.
            inputs = create_inputs(rank_id)
            assert np.array_equal(expected[rows].view(np.uint16), inputs["routed_input"][rows].view(np.uint16))
            attributes = {"expected": expected, "rows": rows}
            validator = type(f"sent_rows_rank{rank_id}", (_SentRowsValidator,), attributes)
            return {"result": CustomValidatorWithOutputTensorData(validator=validator, output_ndarray=expected)}

        CollectiveUnitTestFramework(
            test_manager=test_manager,
            kernel_entry=_round_trip,
            torch_ref=_round_trip_torch_ref,
            per_rank_input_generator=create_inputs,
            collective_ranks=_EP,
        ).run_test(
            test_config=None,
            compiler_args=CompilerArgs(logical_nc_config=2, platform_target=platform_target),
            output_keys=["result"],
            inference_args=InferenceArgs(collective_ranks=_EP),
            custom_comparator=comparator,
        )
        assert_no_write_only_buffers(test_manager.get_test_artifact_output_path())
