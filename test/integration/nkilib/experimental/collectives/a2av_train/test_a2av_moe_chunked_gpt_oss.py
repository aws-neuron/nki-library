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

"""EP8 hardware tests for the chunked MoE kernels with GPT-OSS-style experts.

The expert is ``(swish(clamp(x Wg + bg)) * clamp(x Wu + bu)) Wd + bd`` with
``swish(g) = g * sigmoid(1.702 g)``, the gate clamped above at the swiglu limit l and the up
projection to [1 - l, 1 + l], the clamps GPT-OSS's caller passes (its +1 on the up projection
comes in through the input, not the kernel). The backward also returns the bias gradients. As in
``test_a2av_moe_chunked``, each test kernel runs the chunked path and a single dropless round
(single-shot) in one NEFF: the chunked results are checked against the torch reference, and the
differences from single-shot must be exactly zero for the forward output, the row gradient and
the recomputed output, and for the weight and bias gradients when one round suffices.
"""

import nki
import numpy as np
import pytest
from nkilib.core.utils.common_types import ActFnType
from nkilib.experimental.collectives.a2av_train.a2av_moe_chunked import (
    a2av_moe_chunked_bwd,
    a2av_moe_chunked_fwd,
)
from nkilib.experimental.collectives.a2av_train.a2av_moe_chunked_torch import (
    a2av_moe_chunked_bwd_torch_ref,
    a2av_moe_chunked_fwd_torch_ref,
)

from test.integration.nkilib.experimental.collectives.a2av_train.test_a2av_moe_chunked import (
    _BF16,
    _EP,
    _MAX_REF_COLLECTIVES,
    _REFERENCE_TOLERANCE,
    _RUNTIME_ENV,
    _SMALL,
    _TABLES,
    _case_inputs,
    _check_placement,
    _difference,
    _validator,
)
from test.utils.common_dataclasses import CompilerArgs, InferenceArgs, Platforms
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_collective_framework import CollectiveUnitTestFramework, SimDistRunner

# GPT-OSS 120B with one whole expert per rank: hidden 2880 padded to whole 128-row partitions.
_GPT_OSS_120B = (2944, 2880, 512)


@pytest.fixture(autouse=True)
def _ref_collective_cap(monkeypatch):
    """Let SimDistRunner discover all of the round loop's reference collectives."""
    monkeypatch.setattr(SimDistRunner, "MAX_COLLECTIVE_PASSES", _MAX_REF_COLLECTIVES)


# GPT-OSS's swiglu limit: the gate clamps above 7 and the up projection, which carries the +1,
# to [-6, 8]. All exact in bf16.
_LIMIT = 7.0
# Gate/up projection std, as GPT-OSS's: wide enough that few values fall within a bf16 ulp of a
# clamp edge. The backward masks the bf16 checkpoint against the limits, so a projection
# concentrated near an edge would flip many masks.
_PROJECTION_STD = 4.0


def _gpt_oss_inputs(kind, num_local_experts, skew, backward, shape):
    """``_case_inputs`` with GPT-OSS-scale gate/up projections, biases and clamp limits."""
    create_base, rounds = _case_inputs(kind, num_local_experts, skew, backward, shape=shape)
    hidden, intermediate, _ = shape
    # _case_inputs' inputs are U(-0.25, 0.25) and weights U(-0.05, 0.05): std sqrt(H) * 0.144 * 0.0289.
    gate_up_scale = _PROJECTION_STD / (np.sqrt(hidden) * (0.5 / np.sqrt(3)) * (0.1 / np.sqrt(3)))

    def create_inputs(rank_id: int) -> dict:
        inputs = create_base(rank_id)
        inputs["gate_up_proj_weight"] = (inputs["gate_up_proj_weight"].astype(np.float32) * gate_up_scale).astype(_BF16)
        rng = np.random.default_rng(9000 + rank_id)
        inputs["gate_and_up_proj_bias"] = rng.uniform(-1.0, 1.0, (num_local_experts, 2, intermediate)).astype(_BF16)
        inputs["down_proj_bias"] = rng.uniform(-0.05, 0.05, (num_local_experts, hidden)).astype(_BF16)
        inputs["gate_limit"] = _LIMIT
        return inputs

    return create_inputs, rounds


def _expert_math(gate_and_up_proj_bias, down_proj_bias, gate_limit):
    return {
        "activation_function": ActFnType.Swish,
        "gate_and_up_proj_bias": gate_and_up_proj_bias,
        "down_proj_bias": down_proj_bias,
        "gate_clamp_upper_limit": gate_limit,
        "gate_clamp_lower_limit": None,
        "up_clamp_lower_limit": 1.0 - gate_limit,
        "up_clamp_upper_limit": 1.0 + gate_limit,
    }


def _split_tables(kwargs: dict) -> tuple[dict, dict]:
    """The chunked and the single-shot (``ss_``) round tables of the test inputs."""
    chunked = {name: kwargs[name] for name in _TABLES}
    single = {name: kwargs["ss_" + name] for name in _TABLES}
    return chunked, single


@nki.jit
def _fwd_chunked_and_single_shot(
    routed_input,
    gate_up_proj_weight,
    down_proj_weight,
    gate_and_up_proj_bias,
    down_proj_bias,
    num_rounds,
    ss_num_rounds,
    replica_group,
    recv_capacity,
    single_shot_capacity,
    block_size,
    gate_limit,
    round_send_counts,
    round_source_indices,
    round_send_lengths,
    round_send_rank_counts,
    round_recv_rank_counts,
    round_combine_rows,
    round_block_expert,
    round_block_row_start,
    round_block_valid_rows,
    round_active_blocks,
    ss_round_send_counts,
    ss_round_source_indices,
    ss_round_send_lengths,
    ss_round_send_rank_counts,
    ss_round_recv_rank_counts,
    ss_round_combine_rows,
    ss_round_block_expert,
    ss_round_block_row_start,
    ss_round_block_valid_rows,
    ss_round_active_blocks,
):
    """Chunked GPT-OSS forward, and its exact difference from the single-shot forward."""
    tables = {
        "round_send_counts": round_send_counts,
        "round_source_indices": round_source_indices,
        "round_send_lengths": round_send_lengths,
        "round_send_rank_counts": round_send_rank_counts,
        "round_recv_rank_counts": round_recv_rank_counts,
        "round_combine_rows": round_combine_rows,
        "round_block_expert": round_block_expert,
        "round_block_row_start": round_block_row_start,
        "round_block_valid_rows": round_block_valid_rows,
        "round_active_blocks": round_active_blocks,
        "ss_round_send_counts": ss_round_send_counts,
        "ss_round_source_indices": ss_round_source_indices,
        "ss_round_send_lengths": ss_round_send_lengths,
        "ss_round_send_rank_counts": ss_round_send_rank_counts,
        "ss_round_recv_rank_counts": ss_round_recv_rank_counts,
        "ss_round_combine_rows": ss_round_combine_rows,
        "ss_round_block_expert": ss_round_block_expert,
        "ss_round_block_row_start": ss_round_block_row_start,
        "ss_round_block_valid_rows": ss_round_block_valid_rows,
        "ss_round_active_blocks": ss_round_active_blocks,
    }
    chunked_tables, single_tables = _split_tables(tables)
    math = _expert_math(gate_and_up_proj_bias, down_proj_bias, gate_limit)
    weights = (routed_input, gate_up_proj_weight, down_proj_weight)
    chunked = a2av_moe_chunked_fwd.func(
        *weights,
        num_rounds,
        **chunked_tables,
        replica_group=replica_group,
        recv_capacity=recv_capacity,
        block_size=block_size,
        name_prefix="c_",
        **math,
    )
    single = a2av_moe_chunked_fwd.func(
        *weights,
        ss_num_rounds,
        **single_tables,
        replica_group=replica_group,
        recv_capacity=single_shot_capacity,
        block_size=block_size,
        name_prefix="s_",
        **math,
    )
    return chunked, _difference(single, chunked)


def _fwd_chunked_and_single_shot_torch_ref(
    routed_input,
    gate_up_proj_weight,
    down_proj_weight,
    gate_and_up_proj_bias,
    down_proj_bias,
    num_rounds,
    ss_num_rounds,
    replica_group,
    recv_capacity,
    single_shot_capacity,
    block_size,
    gate_limit,
    round_send_counts,
    round_source_indices,
    round_send_lengths,
    round_send_rank_counts,
    round_recv_rank_counts,
    round_combine_rows,
    round_block_expert,
    round_block_row_start,
    round_block_valid_rows,
    round_active_blocks,
    ss_round_send_counts,
    ss_round_source_indices,
    ss_round_send_lengths,
    ss_round_send_rank_counts,
    ss_round_recv_rank_counts,
    ss_round_combine_rows,
    ss_round_block_expert,
    ss_round_block_row_start,
    ss_round_block_valid_rows,
    ss_round_active_blocks,
):
    """Reference of the chunked GPT-OSS forward; the expected difference is zero."""
    tables = {
        "round_send_counts": round_send_counts,
        "round_source_indices": round_source_indices,
        "round_send_lengths": round_send_lengths,
        "round_send_rank_counts": round_send_rank_counts,
        "round_recv_rank_counts": round_recv_rank_counts,
        "round_combine_rows": round_combine_rows,
        "round_block_expert": round_block_expert,
        "round_block_row_start": round_block_row_start,
        "round_block_valid_rows": round_block_valid_rows,
        "round_active_blocks": round_active_blocks,
        "ss_round_send_counts": ss_round_send_counts,
        "ss_round_source_indices": ss_round_source_indices,
        "ss_round_send_lengths": ss_round_send_lengths,
        "ss_round_send_rank_counts": ss_round_send_rank_counts,
        "ss_round_recv_rank_counts": ss_round_recv_rank_counts,
        "ss_round_combine_rows": ss_round_combine_rows,
        "ss_round_block_expert": ss_round_block_expert,
        "ss_round_block_row_start": ss_round_block_row_start,
        "ss_round_block_valid_rows": ss_round_block_valid_rows,
        "ss_round_active_blocks": ss_round_active_blocks,
    }
    _ = ss_num_rounds, single_shot_capacity
    chunked_tables, _ = _split_tables(tables)
    output = a2av_moe_chunked_fwd_torch_ref(
        routed_input,
        gate_up_proj_weight,
        down_proj_weight,
        num_rounds,
        **chunked_tables,
        replica_group=replica_group,
        recv_capacity=recv_capacity,
        block_size=block_size,
        **_expert_math(gate_and_up_proj_bias, down_proj_bias, gate_limit),
    )["output"]
    return {"output": output, "single_minus_chunked": np.zeros_like(output)}


@nki.jit
def _bwd_chunked_and_single_shot(
    routed_input,
    grad_combined,
    gate_up_proj_weight,
    down_proj_weight,
    gate_and_up_proj_bias,
    down_proj_bias,
    num_rounds,
    ss_num_rounds,
    replica_group,
    recv_capacity,
    single_shot_capacity,
    block_size,
    gate_limit,
    round_send_counts,
    round_source_indices,
    round_send_lengths,
    round_send_rank_counts,
    round_recv_rank_counts,
    round_combine_rows,
    round_block_expert,
    round_block_row_start,
    round_block_valid_rows,
    round_active_blocks,
    ss_round_send_counts,
    ss_round_source_indices,
    ss_round_send_lengths,
    ss_round_send_rank_counts,
    ss_round_recv_rank_counts,
    ss_round_combine_rows,
    ss_round_block_expert,
    ss_round_block_row_start,
    ss_round_block_valid_rows,
    ss_round_active_blocks,
):
    """Chunked GPT-OSS backward with bias gradients, and its exact differences from single-shot."""
    tables = {
        "round_send_counts": round_send_counts,
        "round_source_indices": round_source_indices,
        "round_send_lengths": round_send_lengths,
        "round_send_rank_counts": round_send_rank_counts,
        "round_recv_rank_counts": round_recv_rank_counts,
        "round_combine_rows": round_combine_rows,
        "round_block_expert": round_block_expert,
        "round_block_row_start": round_block_row_start,
        "round_block_valid_rows": round_block_valid_rows,
        "round_active_blocks": round_active_blocks,
        "ss_round_send_counts": ss_round_send_counts,
        "ss_round_source_indices": ss_round_source_indices,
        "ss_round_send_lengths": ss_round_send_lengths,
        "ss_round_send_rank_counts": ss_round_send_rank_counts,
        "ss_round_recv_rank_counts": ss_round_recv_rank_counts,
        "ss_round_combine_rows": ss_round_combine_rows,
        "ss_round_block_expert": ss_round_block_expert,
        "ss_round_block_row_start": ss_round_block_row_start,
        "ss_round_block_valid_rows": ss_round_block_valid_rows,
        "ss_round_active_blocks": ss_round_active_blocks,
    }
    chunked_tables, single_tables = _split_tables(tables)
    math = _expert_math(gate_and_up_proj_bias, down_proj_bias, gate_limit)
    common = (routed_input, grad_combined, gate_up_proj_weight, down_proj_weight)
    chunked = a2av_moe_chunked_bwd.func(
        *common,
        num_rounds,
        **chunked_tables,
        replica_group=replica_group,
        recv_capacity=recv_capacity,
        block_size=block_size,
        name_prefix="c_",
        bias_grad=True,
        **math,
    )
    single = a2av_moe_chunked_bwd.func(
        *common,
        ss_num_rounds,
        **single_tables,
        replica_group=replica_group,
        recv_capacity=single_shot_capacity,
        block_size=block_size,
        name_prefix="s_",
        bias_grad=True,
        **math,
    )
    forward = a2av_moe_chunked_fwd.func(
        routed_input,
        gate_up_proj_weight,
        down_proj_weight,
        num_rounds,
        **chunked_tables,
        replica_group=replica_group,
        recv_capacity=recv_capacity,
        block_size=block_size,
        name_prefix="f_",
        **math,
    )
    nle, hidden, _, intermediate = gate_up_proj_weight.shape
    flat = {
        1: (nle * hidden, 2 * intermediate),
        2: (nle * intermediate, hidden),
        4: (nle, 2 * intermediate),
        5: (nle, hidden),
    }
    diffs = [_difference(single[0], chunked[0])]
    for k in (1, 2):
        diffs.append(_difference(single[k].reshape(flat[k]), chunked[k].reshape(flat[k])))
    diffs.append(_difference(single[3], chunked[3]))
    diffs.append(_difference(forward, chunked[3]))
    for k in (4, 5):
        diffs.append(_difference(single[k].reshape(flat[k]), chunked[k].reshape(flat[k])))
    return (*chunked, *diffs)


def _bwd_chunked_and_single_shot_torch_ref(
    routed_input,
    grad_combined,
    gate_up_proj_weight,
    down_proj_weight,
    gate_and_up_proj_bias,
    down_proj_bias,
    num_rounds,
    ss_num_rounds,
    replica_group,
    recv_capacity,
    single_shot_capacity,
    block_size,
    gate_limit,
    round_send_counts,
    round_source_indices,
    round_send_lengths,
    round_send_rank_counts,
    round_recv_rank_counts,
    round_combine_rows,
    round_block_expert,
    round_block_row_start,
    round_block_valid_rows,
    round_active_blocks,
    ss_round_send_counts,
    ss_round_source_indices,
    ss_round_send_lengths,
    ss_round_send_rank_counts,
    ss_round_recv_rank_counts,
    ss_round_combine_rows,
    ss_round_block_expert,
    ss_round_block_row_start,
    ss_round_block_valid_rows,
    ss_round_active_blocks,
):
    """Reference of the chunked GPT-OSS backward; the expected differences are zero."""
    tables = {
        "round_send_counts": round_send_counts,
        "round_source_indices": round_source_indices,
        "round_send_lengths": round_send_lengths,
        "round_send_rank_counts": round_send_rank_counts,
        "round_recv_rank_counts": round_recv_rank_counts,
        "round_combine_rows": round_combine_rows,
        "round_block_expert": round_block_expert,
        "round_block_row_start": round_block_row_start,
        "round_block_valid_rows": round_block_valid_rows,
        "round_active_blocks": round_active_blocks,
        "ss_round_send_counts": ss_round_send_counts,
        "ss_round_source_indices": ss_round_source_indices,
        "ss_round_send_lengths": ss_round_send_lengths,
        "ss_round_send_rank_counts": ss_round_send_rank_counts,
        "ss_round_recv_rank_counts": ss_round_recv_rank_counts,
        "ss_round_combine_rows": ss_round_combine_rows,
        "ss_round_block_expert": ss_round_block_expert,
        "ss_round_block_row_start": ss_round_block_row_start,
        "ss_round_block_valid_rows": ss_round_block_valid_rows,
        "ss_round_active_blocks": ss_round_active_blocks,
    }
    _ = ss_num_rounds, single_shot_capacity
    chunked_tables, _ = _split_tables(tables)
    grads = a2av_moe_chunked_bwd_torch_ref(
        routed_input,
        grad_combined,
        gate_up_proj_weight,
        down_proj_weight,
        num_rounds,
        **chunked_tables,
        replica_group=replica_group,
        recv_capacity=recv_capacity,
        block_size=block_size,
        bias_grad=True,
        **_expert_math(gate_and_up_proj_bias, down_proj_bias, gate_limit),
    )
    nle, hidden, _, intermediate = gate_up_proj_weight.shape
    return {
        "grad_routed": grads["grad_routed"],
        "gate_up_proj_weight_grad": grads["gate_up_proj_weight_grad"],
        "down_proj_weight_grad": grads["down_proj_weight_grad"],
        "output": grads["output"],
        "gate_and_up_proj_bias_grad": grads["gate_and_up_proj_bias_grad"],
        "down_proj_bias_grad": grads["down_proj_bias_grad"],
        "grad_routed_diff": np.zeros_like(grads["grad_routed"]),
        "gate_up_grad_diff": np.zeros((nle * hidden, 2 * intermediate), dtype=np.float32),
        "down_grad_diff": np.zeros((nle * intermediate, hidden), dtype=np.float32),
        "output_diff": np.zeros_like(grads["output"]),
        "forward_minus_output": np.zeros_like(grads["output"]),
        "gate_up_bias_grad_diff": np.zeros((nle, 2 * intermediate), dtype=np.float32),
        "down_bias_grad_diff": np.zeros((nle, hidden), dtype=np.float32),
    }


_FWD_KEYS = ["output", "single_minus_chunked"]
_BWD_KEYS = [
    "grad_routed",
    "gate_up_proj_weight_grad",
    "down_proj_weight_grad",
    "output",
    "gate_and_up_proj_bias_grad",
    "down_proj_bias_grad",
    "grad_routed_diff",
    "gate_up_grad_diff",
    "down_grad_diff",
    "output_diff",
    "forward_minus_output",
    "gate_up_bias_grad_diff",
    "down_bias_grad_diff",
]


def _fwd_comparator(rank_id: int, golden: dict) -> dict:
    del rank_id
    output = golden["output"]
    return {
        "output": _validator(output, output, _REFERENCE_TOLERANCE, "output"),
        "single_minus_chunked": _validator(golden["single_minus_chunked"], output, 0.0, "single_minus_chunked"),
    }


def _bwd_comparator(rounds: int):
    # One round adds the same fp32 per-expert gradients as single-shot; more rounds regroup them.
    sum_diff_tolerance = 0.0 if rounds == 1 else 1e-2

    def comparator(rank_id: int, golden: dict) -> dict:
        del rank_id
        checks = {}
        for name in _BWD_KEYS[:6]:
            checks[name] = _validator(golden[name], golden[name], _REFERENCE_TOLERANCE, name)
        for name, ref, tolerance in (
            ("grad_routed_diff", "grad_routed", 0.0),
            ("gate_up_grad_diff", "gate_up_proj_weight_grad", sum_diff_tolerance),
            ("down_grad_diff", "down_proj_weight_grad", sum_diff_tolerance),
            ("output_diff", "output", 0.0),
            ("forward_minus_output", "output", 0.0),
            ("gate_up_bias_grad_diff", "gate_and_up_proj_bias_grad", sum_diff_tolerance),
            ("down_bias_grad_diff", "down_proj_bias_grad", sum_diff_tolerance),
        ):
            checks[name] = _validator(golden[name], golden[ref], tolerance, name)
        return checks

    return comparator


def _run(test_manager, platform_target, create_inputs, backward: bool, rounds: int) -> None:
    CollectiveUnitTestFramework(
        test_manager=test_manager,
        kernel_entry=_bwd_chunked_and_single_shot if backward else _fwd_chunked_and_single_shot,
        torch_ref=_bwd_chunked_and_single_shot_torch_ref if backward else _fwd_chunked_and_single_shot_torch_ref,
        per_rank_input_generator=create_inputs,
        collective_ranks=_EP,
    ).run_test(
        test_config=None,
        compiler_args=CompilerArgs(logical_nc_config=2, platform_target=platform_target),
        output_keys=_BWD_KEYS if backward else _FWD_KEYS,
        inference_args=InferenceArgs(collective_ranks=_EP, env_vars=_RUNTIME_ENV),
        custom_comparator=_bwd_comparator(rounds) if backward else _fwd_comparator,
    )
    _check_placement(test_manager)


@pytest_test_metadata(name="ChunkedA2avMoeGptOss")
@pytest_marks(["collectives", "ChunkedA2avMoe"])
@pytest.mark.platforms(exclude=[Platforms.TRN1, Platforms.TRN2])
@pytest.mark.high_rank
@pytest.mark.skip_simulation  # reads the compiled module.mlir, which simulation does not produce
class TestA2avMoeChunkedGptOss:
    """Chunked dispatch -> packed GPT-OSS BWMM -> combine against single-shot and the reference."""

    @pytest.mark.parametrize("backward", [False, True], ids=["fwd", "bwd"])
    @pytest.mark.parametrize("num_local_experts", [1, 2])
    @pytest.mark.parametrize(
        "routing, skew, expected_rounds",
        [
            pytest.param("balanced", 1.0, 1, marks=pytest.mark.fast, id="balanced"),
            pytest.param("skew", 3.0, 2, marks=pytest.mark.fast, id="skew3"),
            pytest.param("zero_recv", 1.0, 1, id="zero_recv"),
        ],
    )
    def test_a2av_moe_chunked_gpt_oss(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        num_local_experts: int,
        routing: str,
        skew: float,
        expected_rounds: int,
        backward: bool,
    ):
        """Small shapes: reference within tolerance; single-shot bitwise (sums at R == 1)."""
        create_inputs, rounds = _gpt_oss_inputs(routing, num_local_experts, skew, backward, _SMALL)
        assert rounds == expected_rounds
        _run(test_manager, platform_target, create_inputs, backward, rounds)

    @pytest.mark.parametrize("num_local_experts", [1, 2])
    @pytest.mark.parametrize("backward", [False, True], ids=["fwd", "bwd"])
    @pytest.mark.parametrize(
        "routing, skew, expected_rounds",
        [pytest.param("balanced", 1.0, 1, id="balanced"), pytest.param("skew", 3.0, 2, id="skew3")],
    )
    def test_a2av_moe_chunked_gpt_oss_120b_shapes(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        routing: str,
        skew: float,
        expected_rounds: int,
        backward: bool,
        num_local_experts: int,
    ):
        """GPT-OSS 120B expert shapes (H=2944 padded, I=2880, B=512), one or two local experts."""
        create_inputs, rounds = _gpt_oss_inputs(routing, num_local_experts, skew, backward, _GPT_OSS_120B)
        assert rounds == expected_rounds
        _run(test_manager, platform_target, create_inputs, backward, rounds)
