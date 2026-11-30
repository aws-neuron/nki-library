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

"""Numerical tests for packed one-expert-per-rank BWMM forward."""

import ml_dtypes
import nki.language as nl
import numpy as np
import pytest
from nkilib_src.nkilib.core.utils.common_types import ActFnType
from nkilib_src.nkilib.experimental.moe.forward.bwmm_shard_on_I_packed import (
    blockwise_mm_shard_on_I_packed,
)
from nkilib_src.nkilib.experimental.moe.forward.bwmm_shard_on_I_packed_torch import (
    blockwise_mm_shard_on_I_packed_torch_ref,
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
_UNSUPPORTED_EXPERT_MLPS = (
    pytest.param(ActFnType.SquaredReLU, False, id="gated_squared_relu"),
    pytest.param(ActFnType.SiLU, True, id="silu"),
)
_TRN3_ONLY = pytest.mark.platforms(exclude=list(set(Platforms) - {Platforms.TRN3, Platforms.TRN3_A0}))


def _active_block_count(valid_token_count: int) -> int:
    return (valid_token_count + _BLOCK_SIZE - 1) // _BLOCK_SIZE


def _packed_counts(valid_token_count: int, capacity: int, block_size: int):
    """Return the per-block valid-token counts and the active-block count of a packed buffer."""
    per_block = np.clip(valid_token_count - np.arange(capacity // block_size) * block_size, 0, block_size)
    active = (valid_token_count + block_size - 1) // block_size
    return per_block.astype(np.int32).reshape(-1, 1), np.array([[active]], dtype=np.int32)


def _packed_bwmm_fwd(
    hidden_states,
    expert_affinities_masked,
    gate_up_proj_weight,
    down_proj_weight,
    packed_valid_token_count,
    packed_active_block_count,
    activation_type=ActFnType.SquaredReLU,
    skip_gate_proj=True,
    block_size=_BLOCK_SIZE,
    caller_buffers=False,
):
    """Call packed forward without token-position or expert-index tensors."""
    buffers = {}
    if caller_buffers:
        num_blocks = hidden_states.shape[0] // block_size
        buffers = {
            "output_out": nl.ndarray(hidden_states.shape, dtype=hidden_states.dtype, buffer=nl.shared_hbm),
            "gate_up_activations_T_out": nl.ndarray(
                (num_blocks, 2, down_proj_weight.shape[1], block_size),
                dtype=gate_up_proj_weight.dtype,
                buffer=nl.shared_hbm,
            ),
            "down_activations_out": nl.ndarray(
                (num_blocks, block_size, hidden_states.shape[1]),
                dtype=down_proj_weight.dtype,
                buffer=nl.shared_hbm,
            ),
        }
    return blockwise_mm_shard_on_I_packed(
        hidden_states=hidden_states,
        expert_affinities=expert_affinities_masked,
        gate_up_proj_weight=gate_up_proj_weight,
        down_proj_weight=down_proj_weight,
        packed_valid_token_count=packed_valid_token_count,
        packed_active_block_count=packed_active_block_count,
        block_size=block_size,
        activation_function=activation_type,
        skip_gate_proj=skip_gate_proj,
        compute_dtype=nl.bfloat16,
        accumulation_dtype=nl.float32,
        checkpoint_activation=True,
        **buffers,
    )


def _packed_bwmm_fwd_torch_ref(
    hidden_states,
    expert_affinities_masked,
    gate_up_proj_weight,
    down_proj_weight,
    packed_valid_token_count,
    packed_active_block_count,
    activation_type=ActFnType.SquaredReLU,
    skip_gate_proj=True,
    block_size=_BLOCK_SIZE,
    caller_buffers=False,
):
    """Map the test inputs onto the packed forward reference."""
    del caller_buffers
    return blockwise_mm_shard_on_I_packed_torch_ref(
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


def _custom_comparator(valid_token_count: int, *, skip_gate_proj: bool):
    active_blocks = _active_block_count(valid_token_count)
    active_rows = active_blocks * _BLOCK_SIZE

    def comparator(golden, output_tensors):
        validators = {}
        for name, output_tensor in output_tensors.items():
            expected = np.asarray(golden[name]).astype(output_tensor.dtype)
            if name == "output":
                selection = (slice(0, active_rows), slice(None))
            elif name == "gate_up_activations_T":
                # skip_gate_proj leaves gate slot 0 untouched.
                gate_up_slots = slice(1, 2) if skip_gate_proj else slice(None)
                selection = (slice(0, active_blocks), gate_up_slots, slice(None), slice(None))
            elif name == "down_activations":
                selection = (slice(0, active_blocks), slice(None), slice(None))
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
) -> dict:
    rng = np.random.default_rng(42)
    packed_valid_token_count, packed_active_block_count = _packed_counts(valid_token_count, _CAPACITY, _BLOCK_SIZE)
    hidden_states = rng.uniform(-0.25, 0.25, (_CAPACITY, _HIDDEN)).astype(_BF16)
    expert_affinities = rng.uniform(0.0, 1.0, (_CAPACITY, 1)).astype(_BF16)
    invalid_value = np.nan if poison_invalid_tail else 0
    hidden_states[valid_token_count:] = invalid_value
    expert_affinities[valid_token_count:] = invalid_value

    inputs = {
        "hidden_states": hidden_states,
        "expert_affinities_masked": expert_affinities,
        "gate_up_proj_weight": rng.uniform(-0.05, 0.05, (1, _HIDDEN, 2, _INTERMEDIATE)).astype(_BF16),
        "down_proj_weight": rng.uniform(-0.05, 0.05, (1, _INTERMEDIATE, _HIDDEN)).astype(_BF16),
        "packed_valid_token_count": packed_valid_token_count,
        "packed_active_block_count": packed_active_block_count,
        "activation_type": activation_type,
        "skip_gate_proj": skip_gate_proj,
    }
    return inputs


def _forward_outputs(kernel_input):
    del kernel_input
    capacity_blocks = _CAPACITY // _BLOCK_SIZE
    return {
        "output": np.zeros((_CAPACITY, _HIDDEN), dtype=_BF16),
        "gate_up_activations_T": np.zeros(
            (capacity_blocks, 2, _INTERMEDIATE, _BLOCK_SIZE),
            dtype=_BF16,
        ),
        "down_activations": np.zeros(
            (capacity_blocks, _BLOCK_SIZE, _HIDDEN),
            dtype=_BF16,
        ),
    }


def _run_forward_case(
    test_manager: Orchestrator,
    platform_target: Platforms,
    *,
    valid_token_count: int,
    poison_invalid_tail: bool,
    activation_type: ActFnType,
    skip_gate_proj: bool,
    is_negative_test: bool = False,
    check_determinism: bool = False,
    caller_buffers: bool = False,
) -> None:
    framework = UnitTestFramework(
        test_manager=test_manager,
        kernel_entry=_packed_bwmm_fwd,
        torch_ref=torch_ref_wrapper(_packed_bwmm_fwd_torch_ref),
        kernel_input_generator=lambda test_config: {
            **_base_inputs(
                valid_token_count,
                poison_invalid_tail,
                activation_type,
                skip_gate_proj,
            ),
            "caller_buffers": caller_buffers,
        },
        output_tensor_descriptor=_forward_outputs,
    )
    framework.run_test(
        test_config=None,
        compiler_args=CompilerArgs(
            logical_nc_config=2,
            platform_target=platform_target,
        ),
        is_negative_test=is_negative_test,
        inference_args=InferenceArgs(enable_determinism_check=True) if check_determinism else None,
        custom_comparator=_custom_comparator(
            valid_token_count,
            skip_gate_proj=skip_gate_proj,
        ),
    )


@pytest_test_metadata(name="Packed one-expert BWMM forward")
@pytest_marks(["moe", "blockwise_mm", "packed_e1", "lnc2"])
@_TRN3_ONLY
class TestPackedOneExpertBwmmForward:
    """Validate direct packed forward over all boundary counts."""

    @pytest.mark.parametrize("activation_type, skip_gate_proj", _EXPERT_MLPS)
    @pytest.mark.parametrize("valid_token_count", _VALID_TOKEN_COUNTS)
    def test_bwmm_packed_forward(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        valid_token_count: int,
        activation_type: ActFnType,
        skip_gate_proj: bool,
    ):
        _run_forward_case(
            test_manager,
            platform_target,
            valid_token_count=valid_token_count,
            poison_invalid_tail=False,
            activation_type=activation_type,
            skip_gate_proj=skip_gate_proj,
        )

    @pytest.mark.fast
    @pytest.mark.parametrize("activation_type, skip_gate_proj", _EXPERT_MLPS)
    def test_bwmm_packed_forward_nan_tail_accuracy(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        activation_type: ActFnType,
        skip_gate_proj: bool,
    ):
        _run_forward_case(
            test_manager,
            platform_target,
            valid_token_count=_BLOCK_SIZE + 1,
            poison_invalid_tail=True,
            activation_type=activation_type,
            skip_gate_proj=skip_gate_proj,
            check_determinism=True,
        )

    @pytest.mark.parametrize("activation_type, skip_gate_proj", _EXPERT_MLPS)
    def test_bwmm_packed_forward_caller_buffers(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        activation_type: ActFnType,
        skip_gate_proj: bool,
    ):
        """Caller-owned output and checkpoint buffers: argument checks and values only."""
        _run_forward_case(
            test_manager,
            platform_target,
            valid_token_count=_BLOCK_SIZE + 1,
            poison_invalid_tail=True,
            activation_type=activation_type,
            skip_gate_proj=skip_gate_proj,
            caller_buffers=True,
        )

    @pytest.mark.parametrize("activation_type, skip_gate_proj", _UNSUPPORTED_EXPERT_MLPS)
    def test_bwmm_packed_forward_rejects_unsupported_mlp(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        activation_type: ActFnType,
        skip_gate_proj: bool,
    ):
        _run_forward_case(
            test_manager,
            platform_target,
            valid_token_count=_BLOCK_SIZE + 1,
            poison_invalid_tail=False,
            activation_type=activation_type,
            skip_gate_proj=skip_gate_proj,
            is_negative_test=True,
        )

    @pytest.mark.compile_only
    @pytest.mark.parametrize("block_size", [256, 512])
    def test_bwmm_packed_forward_qwen3_235b_ep64_compiles(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        block_size: int,
    ):
        """Qwen3-235B EP64 with one local expert: gated SiLU, H=4096, I=1536, capacity 65536."""
        capacity, hidden, intermediate, received = 65536, 4096, 1536, 8192

        packed_valid_token_count, packed_active_block_count = _packed_counts(received, capacity, block_size)

        def placeholder(shape):
            return np.broadcast_to(np.zeros((), dtype=_BF16), shape)

        def inputs(test_config):
            del test_config
            return {
                "hidden_states": placeholder((capacity, hidden)),
                "expert_affinities_masked": placeholder((capacity, 1)),
                "gate_up_proj_weight": placeholder((1, hidden, 2, intermediate)),
                "down_proj_weight": placeholder((1, intermediate, hidden)),
                "packed_valid_token_count": packed_valid_token_count,
                "packed_active_block_count": packed_active_block_count,
                "activation_type": ActFnType.SiLU,
                "skip_gate_proj": False,
                "block_size": block_size,
            }

        def outputs(kernel_input):
            del kernel_input
            return {
                "output": np.zeros((capacity, hidden), dtype=_BF16),
                "gate_up_activations_T": np.zeros((capacity // block_size, 2, intermediate, block_size), dtype=_BF16),
                "down_activations": np.zeros((capacity // block_size, block_size, hidden), dtype=_BF16),
            }

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=_packed_bwmm_fwd,
            torch_ref=torch_ref_wrapper(_packed_bwmm_fwd_torch_ref),
            kernel_input_generator=inputs,
            output_tensor_descriptor=outputs,
        )
        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(logical_nc_config=2, platform_target=platform_target),
        )
