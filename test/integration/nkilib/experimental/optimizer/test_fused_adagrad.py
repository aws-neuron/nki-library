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

"""Integration tests for the fused Adagrad kernel."""

import ml_dtypes
import numpy as np
import pytest
from nkilib.experimental.optimizer.fused_adagrad import adagrad_kernel
from nkilib.experimental.optimizer.fused_adagrad_torch import adagrad_torch_ref

from test.utils.common_dataclasses import CompilerArgs, Platforms
from test.utils.negative_test_helpers import assert_negative_test_case
from test.utils.pytest_parametrize import pytest_parametrize
from test.utils.pytest_test_metadata import pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

P_SIZE = 128
LR = 0.01
LR_DECAY = 0.01
STEP = 5
EPS = 1e-10
WEIGHT_DECAY = 0.01

_adagrad_torch_ref = torch_ref_wrapper(adagrad_torch_ref)

# Tolerances against the FP32 PyTorch update, by storage dtype
_TOLERANCES = {np.float32: (1e-5, 1e-6), ml_dtypes.bfloat16: (1e-2, 1e-2), np.float16: (1e-3, 1e-3)}


def _generate_inputs(numel, dtype, weight_decay=0.0, maximize=False, eps=EPS, shape=None, zero_sum=False):
    """Generate kernel inputs: random parameter and gradient, a positive running sum, the step learning rate."""
    np.random.seed(42)
    shape = (numel,) if shape is None else shape
    param = np.random.randn(*shape).astype(dtype)
    grad = np.random.randn(*shape).astype(dtype)
    state_sum = np.zeros(shape, dtype=dtype) if zero_sum else np.random.uniform(0.1, 4.0, shape).astype(dtype)
    clr = LR / (1.0 + (STEP - 1) * LR_DECAY)
    return {
        "param_ptr": param,
        "grad_ptr": grad,
        "state_sum_ptr": state_sum,
        "clr_ptr": np.full((P_SIZE, 1), clr, dtype=np.float32),
        "numel": numel,
        "eps": eps,
        "weight_decay": weight_decay,
        "maximize": maximize,
    }


def _output_tensors(kernel_input):
    """Generate output tensor descriptors."""
    return {
        "param_out": np.zeros_like(kernel_input["param_ptr"]),
        "state_sum_out": np.zeros_like(kernel_input["state_sum_ptr"]),
    }


def _run(test_manager, platform_target, inputs, dtype):
    rtol, atol = _TOLERANCES[dtype]
    framework = UnitTestFramework(
        test_manager=test_manager,
        kernel_entry=adagrad_kernel,
        torch_ref=_adagrad_torch_ref,
        kernel_input_generator=lambda _: inputs,
        output_tensor_descriptor=_output_tensors,
    )
    framework.run_test(
        test_config=None,
        compiler_args=CompilerArgs(platform_target=platform_target, logical_nc_config=1),
        rtol=rtol,
        atol=atol,
    )


# Input changes the kernel must reject (on top of a valid step on 128 FP32 elements)
_INVALID_INPUTS = {
    "negative_eps": lambda: {"eps": -1e-10},
    "negative_weight_decay": lambda: {"weight_decay": -0.1},
    "state_sum_dtype": lambda: {"state_sum_ptr": np.zeros(128, dtype=ml_dtypes.bfloat16)},
    "grad_shape": lambda: {"grad_ptr": np.zeros(64, dtype=np.float32)},
    "clr_dtype": lambda: {"clr_ptr": np.full((P_SIZE, 1), LR, dtype=ml_dtypes.bfloat16)},
    "numel": lambda: {"numel": 64},
}

# The fast tests: each one reaches kernel code that the other fast tests do not (the others run in the full suite)
_FAST_INVALID = [{"case": name} for name in ("negative_eps", "state_sum_dtype", "grad_shape", "clr_dtype", "numel")]
SIZE_PARAMS = [
    (128, ml_dtypes.bfloat16),
    (1000, ml_dtypes.bfloat16),
    (4096, ml_dtypes.bfloat16),
    (128, np.float16),
    (1000, np.float16),
    (4096, np.float16),
    (128, np.float32),
    (1000, np.float32),
    (4096, np.float32),
]


@pytest_test_metadata(
    name="FusedAdagrad",
    pytest_marks=["fused_adagrad"],
)
class TestFusedAdagrad:
    """Integration tests for the fused Adagrad NKI kernel."""

    @pytest_parametrize("weight_decay", [0.0, WEIGHT_DECAY])
    @pytest_parametrize("maximize", [False, True])
    @pytest_parametrize("dtype", [ml_dtypes.bfloat16, np.float32])
    def test_adagrad_variants(
        self, test_manager: Orchestrator, platform_target: Platforms, weight_decay, maximize, dtype
    ):
        """Option combinations of torch.optim.Adagrad, on a size with a tail (1000 = 7 * 128 + 104 per tensor)."""
        _run(test_manager, platform_target, _generate_inputs(1000, dtype, weight_decay, maximize), dtype)

    @pytest_parametrize("dtype", [ml_dtypes.bfloat16, np.float32])
    def test_adagrad_first_step(self, test_manager: Orchestrator, platform_target: Platforms, dtype):
        """Zero initial sum (torch.optim.Adagrad's default initial_accumulator_value) and the default epsilon."""
        _run(test_manager, platform_target, _generate_inputs(1000, dtype, zero_sum=True), dtype)

    @pytest.mark.coverage_parametrize(case=SIZE_PARAMS, coverage="full", enable_automatic_boundary_tests=False)
    def test_adagrad_sizes(self, test_manager: Orchestrator, platform_target: Platforms, case, is_negative_test_case):
        """Size and dtype sweep with weight decay."""
        numel, dtype = case
        rtol, atol = _TOLERANCES[dtype]
        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=adagrad_kernel,
            torch_ref=_adagrad_torch_ref,
            kernel_input_generator=lambda _: _generate_inputs(numel, dtype, weight_decay=WEIGHT_DECAY),
            output_tensor_descriptor=_output_tensors,
        )
        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(platform_target=platform_target, logical_nc_config=1),
            rtol=rtol,
            atol=atol,
            is_negative_test=is_negative_test_case,
        )

    @pytest.mark.fast(cases=[{"numel": 129, "dtype": ml_dtypes.bfloat16}])
    @pytest_parametrize(
        "numel, dtype",
        [(127, ml_dtypes.bfloat16), (129, ml_dtypes.bfloat16), (257, np.float32), (2 * 128 * 2048 + 7, np.float32)],
    )
    def test_adagrad_boundary_sizes(self, test_manager: Orchestrator, platform_target: Platforms, numel, dtype):
        """Tails shorter than a partition column and partial last tiles."""
        _run(test_manager, platform_target, _generate_inputs(numel, dtype, weight_decay=WEIGHT_DECAY), dtype)

    @pytest_parametrize(
        "numel, dtype",
        [
            (262144, ml_dtypes.bfloat16),
            (1048576, ml_dtypes.bfloat16),
            (4 * 128 * 4096 + 128 * 1000 + 5, ml_dtypes.bfloat16),
            (4 * 128 * 2048 + 128 * 300 + 3, np.float32),
        ],
    )
    def test_adagrad_large(self, test_manager: Orchestrator, platform_target: Platforms, numel, dtype):
        """Several tiles; the last two sizes take full-width tiles, with a partial last tile and a tail."""
        _run(test_manager, platform_target, _generate_inputs(numel, dtype), dtype)

    @pytest.mark.fast(cases=[{"shape": (4, 128, 128)}])
    @pytest_parametrize("shape", [(2, 8), (3, 5, 17), (4, 128, 128)])
    def test_adagrad_multidimensional(self, test_manager: Orchestrator, platform_target: Platforms, shape):
        """Flat access preserves multidimensional buffer shapes, including sizes with tails."""
        inputs = _generate_inputs(int(np.prod(shape)), np.float32, shape=shape)
        _run(test_manager, platform_target, inputs, np.float32)

    @pytest.mark.fast(cases=_FAST_INVALID)
    @pytest_parametrize(
        "case, error",
        [
            ("negative_eps", "eps must be nonnegative"),
            ("negative_weight_decay", "weight_decay must be nonnegative"),
            ("state_sum_dtype", "state_sum_ptr dtype"),
            ("grad_shape", "grad_ptr shape"),
            ("clr_dtype", "clr_ptr dtype must be float32"),
            ("numel", "param_ptr size 128 must equal numel 64"),
        ],
    )
    def test_adagrad_invalid_inputs(self, test_manager: Orchestrator, platform_target: Platforms, case, error):
        """Reject mismatched inputs and invalid hyperparameters at trace time."""
        inputs = _generate_inputs(128, np.float32)
        inputs.update(_INVALID_INPUTS[case]())
        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=adagrad_kernel,
            kernel_input_generator=lambda _: inputs,
            trace_only=True,
        )
        with assert_negative_test_case(True, error):
            framework.run_test(
                test_config=None, compiler_args=CompilerArgs(platform_target=platform_target, logical_nc_config=1)
            )
