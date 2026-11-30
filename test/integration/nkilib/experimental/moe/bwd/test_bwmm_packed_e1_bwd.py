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

"""Numerical tests for packed one-expert-per-rank BWMM backward."""

import ml_dtypes
import nki.language as nl
import numpy as np
import pytest
from nkilib_src.nkilib.core.utils.common_types import ActFnType
from nkilib_src.nkilib.experimental.moe.bwd.bwmm_bwd_packed import blockwise_mm_bwd_packed
from nkilib_src.nkilib.experimental.moe.bwd.bwmm_bwd_packed_torch import (
    blockwise_mm_bwd_packed_torch_ref,
)
from nkilib_src.nkilib.experimental.moe.forward.bwmm_shard_on_I_packed_torch import (
    blockwise_mm_shard_on_I_packed_torch_ref,
)

from test.utils.common_dataclasses import (
    CompilerArgs,
    CustomValidator,
    CustomValidatorWithOutputTensorData,
    Platforms,
)
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

_BF16 = ml_dtypes.bfloat16
_BLOCK_SIZE = 256
_CAPACITY = 512
_HIDDEN = 512
_INTERMEDIATE = 256
_VALID_TOKEN_COUNTS = (
    0,
    1,
    _BLOCK_SIZE - 1,
    _BLOCK_SIZE,
    pytest.param(_BLOCK_SIZE + 1, marks=pytest.mark.fast),
    _CAPACITY,
)
# (activation_type, skip_gate_proj) pairs that the packed kernels support, and the pairs they reject.
_EXPERT_MLPS = (
    pytest.param(ActFnType.SquaredReLU, True, id="squared_relu"),
    pytest.param(ActFnType.SiLU, False, id="gated_silu"),
)
# (block size, valid rows) at B=512: partial last blocks of 1, 127, 128, 129 and B - 1 rows,
# and one full block.
# The backward at B=1024 does not compile with neuronx-cc 2.0.404344 (NCC_ISCH715).
_LARGE_BLOCK_CASES = tuple(
    pytest.param(block_size, rows, id=f"b{block_size}_v{rows}")
    for block_size in (512,)
    for rows in (1, 127, 128, block_size + 129, 2 * block_size - 1, block_size)
)
_UNSUPPORTED_EXPERT_MLPS = (
    pytest.param(ActFnType.SquaredReLU, False, id="gated_squared_relu"),
    pytest.param(ActFnType.SiLU, True, id="silu"),
)
_TRN3_ONLY = pytest.mark.platforms(exclude=list(set(Platforms) - {Platforms.TRN3, Platforms.TRN3_A0}))


def _capacity(block_size: int) -> int:
    return 2 * block_size


def _active_block_count(valid_token_count: int, block_size: int = _BLOCK_SIZE) -> int:
    return (valid_token_count + block_size - 1) // block_size


def _forward_checkpoints_torch_ref(
    hidden_states,
    expert_affinities_masked,
    gate_up_proj_weight,
    down_proj_weight,
    packed_valid_token_count,
    packed_active_block_count,
    activation_type=ActFnType.SquaredReLU,
    skip_gate_proj=True,
    block_size=_BLOCK_SIZE,
):
    """Generate capacity-sized checkpoints without using the packed forward kernel."""
    result = blockwise_mm_shard_on_I_packed_torch_ref(
        hidden_states=hidden_states,
        expert_affinities=expert_affinities_masked,
        gate_up_proj_weight=gate_up_proj_weight,
        down_proj_weight=down_proj_weight,
        packed_valid_token_count=packed_valid_token_count,
        packed_active_block_count=packed_active_block_count,
        block_size=block_size,
        activation_function=activation_type,
        skip_gate_proj=skip_gate_proj,
        checkpoint_activation=True,
    )
    if skip_gate_proj:
        # The packed forward leaves the gate slot unwritten; keep it at zero here.
        result["gate_up_activations_T"][:, 0] = 0
    return {
        "gate_up_activations_T": result["gate_up_activations_T"],
        "down_activations": result["down_activations"],
    }


def _packed_bwmm_bwd(
    hidden_states,
    expert_affinities_masked,
    gate_up_proj_weight,
    down_proj_weight,
    gate_up_proj_act_checkpoint_T,
    down_proj_act_checkpoint,
    output_hidden_states_grad,
    packed_valid_token_count,
    packed_active_block_count,
    activation_type=ActFnType.SquaredReLU,
    skip_gate_proj=True,
    block_size=_BLOCK_SIZE,
):
    """Call packed backward without token-position or expert-index tensors."""
    return blockwise_mm_bwd_packed(
        hidden_states=hidden_states,
        expert_affinities=expert_affinities_masked,
        gate_up_proj_weight=gate_up_proj_weight,
        down_proj_weight=down_proj_weight,
        gate_up_proj_act_checkpoint_T=gate_up_proj_act_checkpoint_T,
        down_proj_act_checkpoint=down_proj_act_checkpoint,
        output_hidden_states_grad=output_hidden_states_grad,
        packed_valid_token_count=packed_valid_token_count,
        packed_active_block_count=packed_active_block_count,
        block_size=block_size,
        activation_type=activation_type,
        skip_gate_proj=skip_gate_proj,
        compute_dtype=nl.bfloat16,
        accumulation_dtype=nl.float32,
    )


def _packed_bwmm_bwd_torch_ref(
    hidden_states,
    expert_affinities_masked,
    gate_up_proj_weight,
    down_proj_weight,
    gate_up_proj_act_checkpoint_T,
    down_proj_act_checkpoint,
    output_hidden_states_grad,
    packed_valid_token_count,
    packed_active_block_count,
    activation_type=ActFnType.SquaredReLU,
    skip_gate_proj=True,
    block_size=_BLOCK_SIZE,
):
    """Map the test inputs onto the packed backward reference."""
    return blockwise_mm_bwd_packed_torch_ref(
        hidden_states=hidden_states,
        expert_affinities=expert_affinities_masked,
        gate_up_proj_weight=gate_up_proj_weight,
        down_proj_weight=down_proj_weight,
        gate_up_proj_act_checkpoint_T=gate_up_proj_act_checkpoint_T,
        down_proj_act_checkpoint=down_proj_act_checkpoint,
        output_hidden_states_grad=output_hidden_states_grad,
        packed_valid_token_count=packed_valid_token_count,
        packed_active_block_count=packed_active_block_count,
        block_size=block_size,
        activation_type=activation_type,
        skip_gate_proj=skip_gate_proj,
        compute_dtype=nl.bfloat16,
        accumulation_dtype=nl.float32,
    )


class _SelectedTensorValidator(CustomValidator):
    """Compare a selected computed region while ignoring untouched capacity."""

    def __init__(self, logfile=None, *, expected, selection, rtol, atol):
        super().__init__(logfile)
        self.expected = expected
        self.selection = selection
        self.rtol = rtol
        self.atol = atol

    def validate(self, inference_output: np.ndarray) -> bool:
        actual = np.frombuffer(inference_output.tobytes(), dtype=self.expected.dtype).reshape(self.expected.shape)
        actual_selected = actual[self.selection].astype(np.float32)
        expected_selected = self.expected[self.selection].astype(np.float32)
        passed = np.allclose(
            actual_selected,
            expected_selected,
            rtol=self.rtol,
            atol=self.atol,
            equal_nan=False,
        )
        if not passed:
            max_error = float(np.max(np.abs(actual_selected - expected_selected)))
            self._print_with_log(f"packed BWMM selected region mismatch; max_abs_error={max_error}")
        return passed


def _selected_tensor_validator(*, expected, selection, rtol, atol) -> type[CustomValidator]:
    class SelectedTensorValidator(_SelectedTensorValidator):
        def __init__(self, logfile=None):
            super().__init__(
                logfile,
                expected=expected,
                selection=selection,
                rtol=rtol,
                atol=atol,
            )

    return SelectedTensorValidator


def _custom_comparator(valid_token_count: int, block_size: int = _BLOCK_SIZE):
    active_rows = _active_block_count(valid_token_count, block_size) * block_size

    def comparator(golden, output_tensors):
        validators = {}
        for name, output_tensor in output_tensors.items():
            expected = np.asarray(golden[name]).astype(output_tensor.dtype)
            if name in ("hidden_states_grad", "expert_affinities_masked_grad"):
                selection = (slice(0, active_rows), slice(None))
            else:
                selection = (...,)
            validators[name] = CustomValidatorWithOutputTensorData(
                validator=_selected_tensor_validator(
                    expected=expected,
                    selection=selection,
                    rtol=4e-2,
                    atol=2e-3,
                ),
                output_ndarray=output_tensor,
            )
        return validators

    return comparator


def _base_inputs(
    valid_token_count: int,
    poison_invalid_tail: bool,
    activation_type: ActFnType,
    skip_gate_proj: bool,
    block_size: int = _BLOCK_SIZE,
) -> dict:
    rng = np.random.default_rng(42)
    hidden_states = rng.uniform(-0.25, 0.25, (_capacity(block_size), _HIDDEN)).astype(_BF16)
    expert_affinities = rng.uniform(0.0, 1.0, (_capacity(block_size), 1)).astype(_BF16)
    invalid_value = np.nan if poison_invalid_tail else 0
    hidden_states[valid_token_count:] = invalid_value
    expert_affinities[valid_token_count:] = invalid_value

    inputs = {
        "hidden_states": hidden_states,
        "expert_affinities_masked": expert_affinities,
        "gate_up_proj_weight": rng.uniform(-0.05, 0.05, (1, _HIDDEN, 2, _INTERMEDIATE)).astype(_BF16),
        "down_proj_weight": rng.uniform(-0.05, 0.05, (1, _INTERMEDIATE, _HIDDEN)).astype(_BF16),
        "packed_valid_token_count": np.clip(
            valid_token_count - np.arange(_capacity(block_size) // block_size) * block_size,
            0,
            block_size,
        )
        .astype(np.int32)
        .reshape(-1, 1),
        "packed_active_block_count": np.array(
            [[_active_block_count(valid_token_count, block_size)]],
            dtype=np.int32,
        ),
    }
    inputs["activation_type"] = activation_type
    inputs["skip_gate_proj"] = skip_gate_proj
    inputs["block_size"] = block_size
    return inputs


def _backward_outputs(block_size: int = _BLOCK_SIZE):
    def outputs(kernel_input):
        del kernel_input
        result = {
            "hidden_states_grad": np.zeros((_capacity(block_size), _HIDDEN), dtype=_BF16),
            "expert_affinities_masked_grad": np.zeros((_capacity(block_size), 1), dtype=_BF16),
            "gate_up_proj_weight_grad": np.zeros(
                (1, _HIDDEN, 2, _INTERMEDIATE),
                dtype=_BF16,
            ),
            "down_proj_weight_grad": np.zeros(
                (1, _INTERMEDIATE, _HIDDEN),
                dtype=_BF16,
            ),
        }
        return result

    return outputs


def _backward_inputs(
    valid_token_count: int,
    poison_invalid_tail: bool,
    activation_type: ActFnType,
    skip_gate_proj: bool,
    block_size: int = _BLOCK_SIZE,
) -> dict:
    inputs = _base_inputs(
        valid_token_count,
        poison_invalid_tail,
        activation_type,
        skip_gate_proj,
        block_size,
    )
    checkpoints = torch_ref_wrapper(_forward_checkpoints_torch_ref)(**inputs)
    inputs["gate_up_proj_act_checkpoint_T"] = checkpoints["gate_up_activations_T"].astype(_BF16)
    inputs["down_proj_act_checkpoint"] = checkpoints["down_activations"].astype(_BF16)
    rng = np.random.default_rng(43)
    output_grad = rng.uniform(-0.25, 0.25, (_capacity(block_size), _HIDDEN)).astype(_BF16)
    invalid_value = np.nan if poison_invalid_tail else 0
    output_grad[valid_token_count:] = invalid_value
    inputs["output_hidden_states_grad"] = output_grad
    if poison_invalid_tail:
        inputs["down_proj_act_checkpoint"].reshape(-1, _HIDDEN)[valid_token_count:] = np.nan
        gate_up_checkpoint = inputs["gate_up_proj_act_checkpoint_T"]
        for block_idx in range(gate_up_checkpoint.shape[0]):
            block_valid_count = min(
                block_size,
                max(0, valid_token_count - block_idx * block_size),
            )
            gate_up_checkpoint[block_idx, :, :, block_valid_count:] = np.nan
    return inputs


def _run_backward_case(
    test_manager: Orchestrator,
    platform_target: Platforms,
    *,
    valid_token_count: int,
    poison_invalid_tail: bool,
    activation_type: ActFnType,
    skip_gate_proj: bool,
    is_negative_test: bool = False,
    block_size: int = _BLOCK_SIZE,
) -> None:
    framework = UnitTestFramework(
        test_manager=test_manager,
        kernel_entry=_packed_bwmm_bwd,
        torch_ref=torch_ref_wrapper(_packed_bwmm_bwd_torch_ref),
        kernel_input_generator=lambda test_config: _backward_inputs(
            valid_token_count,
            poison_invalid_tail,
            activation_type,
            skip_gate_proj,
            block_size,
        ),
        output_tensor_descriptor=_backward_outputs(block_size),
    )
    framework.run_test(
        test_config=None,
        compiler_args=CompilerArgs(
            logical_nc_config=2,
            platform_target=platform_target,
        ),
        is_negative_test=is_negative_test,
        custom_comparator=_custom_comparator(valid_token_count, block_size),
    )


@pytest_test_metadata(name="Packed one-expert BWMM backward")
@pytest_marks(["moe", "blockwise_mm", "packed_e1", "lnc2"])
@_TRN3_ONLY
class TestPackedOneExpertBwmmBackward:
    """Validate direct packed backward over all boundary counts."""

    @pytest.mark.parametrize("activation_type, skip_gate_proj", _EXPERT_MLPS)
    @pytest.mark.parametrize("valid_token_count", _VALID_TOKEN_COUNTS)
    def test_bwmm_packed_backward(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        valid_token_count: int,
        activation_type: ActFnType,
        skip_gate_proj: bool,
    ):
        _run_backward_case(
            test_manager,
            platform_target,
            valid_token_count=valid_token_count,
            poison_invalid_tail=False,
            activation_type=activation_type,
            skip_gate_proj=skip_gate_proj,
        )

    @pytest.mark.fast
    @pytest.mark.parametrize("activation_type, skip_gate_proj", _EXPERT_MLPS)
    def test_bwmm_packed_backward_nan_tail_accuracy(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        activation_type: ActFnType,
        skip_gate_proj: bool,
    ):
        _run_backward_case(
            test_manager,
            platform_target,
            valid_token_count=_BLOCK_SIZE + 1,
            poison_invalid_tail=True,
            activation_type=activation_type,
            skip_gate_proj=skip_gate_proj,
        )

    @pytest.mark.parametrize("activation_type, skip_gate_proj", _EXPERT_MLPS)
    @pytest.mark.parametrize("block_size, valid_token_count", _LARGE_BLOCK_CASES)
    def test_bwmm_packed_backward_large_block(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        block_size: int,
        valid_token_count: int,
        activation_type: ActFnType,
        skip_gate_proj: bool,
    ):
        _run_backward_case(
            test_manager,
            platform_target,
            valid_token_count=valid_token_count,
            poison_invalid_tail=True,
            activation_type=activation_type,
            skip_gate_proj=skip_gate_proj,
            block_size=block_size,
        )

    @pytest.mark.parametrize("activation_type, skip_gate_proj", _UNSUPPORTED_EXPERT_MLPS)
    def test_bwmm_packed_backward_rejects_unsupported_mlp(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        activation_type: ActFnType,
        skip_gate_proj: bool,
    ):
        _run_backward_case(
            test_manager,
            platform_target,
            valid_token_count=_BLOCK_SIZE + 1,
            poison_invalid_tail=False,
            activation_type=activation_type,
            skip_gate_proj=skip_gate_proj,
            is_negative_test=True,
        )
