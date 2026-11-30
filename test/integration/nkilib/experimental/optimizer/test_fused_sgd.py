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

"""Integration tests for the fused SGD kernel."""

import ml_dtypes
import numpy as np
import pytest
from nkilib.experimental.optimizer.fused_sgd import sgd_kernel
from nkilib.experimental.optimizer.fused_sgd_torch import sgd_torch_ref

from test.utils.common_dataclasses import CompilerArgs, Platforms
from test.utils.negative_test_helpers import assert_negative_test_case
from test.utils.pytest_parametrize import pytest_parametrize
from test.utils.pytest_test_metadata import pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

P_SIZE = 128
LR = 0.01
MOMENTUM = 0.9
WEIGHT_DECAY = 0.01
DAMPENING = 0.1

_sgd_torch_ref = torch_ref_wrapper(sgd_torch_ref)

# Tolerances against the FP32 PyTorch update, by storage dtype
_TOLERANCES = {np.float32: (1e-5, 1e-6), ml_dtypes.bfloat16: (1e-2, 1e-2), np.float16: (1e-3, 1e-3)}


def _generate_inputs(
    numel,
    dtype,
    weight_decay=0.0,
    momentum=0.0,
    dampening=0.0,
    nesterov=False,
    maximize=False,
    is_first_step=False,
    shape=None,
):
    """Generate kernel inputs: random parameter, gradient and momentum buffer, learning rate in every partition."""
    np.random.seed(42)
    shape = (numel,) if shape is None else shape
    param = np.random.randn(*shape).astype(dtype)
    grad = np.random.randn(*shape).astype(dtype)
    has_buffer = momentum != 0.0 and not is_first_step
    momentum_buffer = (0.5 * np.random.randn(*shape)).astype(dtype) if has_buffer else None
    return {
        "param_ptr": param,
        "grad_ptr": grad,
        "momentum_buffer_ptr": momentum_buffer,
        "lr_ptr": np.full((P_SIZE, 1), LR, dtype=np.float32),
        "numel": numel,
        "weight_decay": weight_decay,
        "momentum": momentum,
        "dampening": dampening,
        "nesterov": nesterov,
        "maximize": maximize,
        "is_first_step": is_first_step,
    }


def _output_tensors(kernel_input):
    """Generate output tensor descriptors."""
    out = {"param_out": np.zeros_like(kernel_input["param_ptr"])}
    if kernel_input["momentum"] != 0.0:
        out["momentum_buffer_out"] = np.zeros_like(kernel_input["param_ptr"])
    return out


def _run(test_manager, platform_target, inputs, dtype):
    rtol, atol = _TOLERANCES[dtype]
    framework = UnitTestFramework(
        test_manager=test_manager,
        kernel_entry=sgd_kernel,
        torch_ref=_sgd_torch_ref,
        kernel_input_generator=lambda _: inputs,
        output_tensor_descriptor=_output_tensors,
    )
    framework.run_test(
        test_config=None,
        compiler_args=CompilerArgs(platform_target=platform_target, logical_nc_config=1),
        rtol=rtol,
        atol=atol,
    )


# weight_decay, momentum, dampening, nesterov, maximize, is_first_step
VARIANTS = [
    (0.0, 0.0, 0.0, False, False, False),
    (WEIGHT_DECAY, 0.0, 0.0, False, False, False),
    (0.0, 0.0, 0.0, False, True, False),
    (WEIGHT_DECAY, 0.0, 0.0, False, True, False),
    (0.0, MOMENTUM, 0.0, False, False, False),
    (0.0, MOMENTUM, 0.0, False, False, True),
    (0.0, MOMENTUM, 0.0, False, True, True),
    (WEIGHT_DECAY, MOMENTUM, 0.0, False, False, True),
    (0.0, MOMENTUM, 0.0, False, True, False),
    (WEIGHT_DECAY, MOMENTUM, 0.0, False, False, False),
    (0.0, MOMENTUM, DAMPENING, False, False, False),
    (0.0, MOMENTUM, DAMPENING, False, True, False),
    (WEIGHT_DECAY, MOMENTUM, DAMPENING, False, False, False),
    (0.0, MOMENTUM, 0.0, True, False, False),
    (0.0, MOMENTUM, 0.0, True, False, True),
    (0.0, MOMENTUM, 0.0, True, True, False),
    (WEIGHT_DECAY, MOMENTUM, 0.0, True, True, False),
]
VARIANT_IDS = [
    "_".join(
        name
        for name, on in (
            ("wd", wd != 0.0),
            ("mom", m != 0.0),
            ("damp", d != 0.0),
            ("nesterov", n),
            ("max", mx),
            ("first", fs),
        )
        if on
    )
    or "plain"
    for wd, m, d, n, mx, fs in VARIANTS
]

# Input changes the kernel must reject (on top of a valid momentum step on 128 FP32 elements)
_INVALID_INPUTS = {
    "nesterov_without_momentum": lambda: {"nesterov": True, "momentum": 0.0},
    "nesterov_with_dampening": lambda: {"nesterov": True, "dampening": DAMPENING},
    "negative_momentum": lambda: {"momentum": -0.5},
    "negative_weight_decay": lambda: {"weight_decay": -0.1},
    "missing_momentum_buffer": lambda: {"momentum_buffer_ptr": None},
    "grad_dtype": lambda: {"grad_ptr": np.zeros(128, dtype=ml_dtypes.bfloat16)},
    "lr_dtype": lambda: {"lr_ptr": np.full((P_SIZE, 1), LR, dtype=ml_dtypes.bfloat16)},
    "lr_shape": lambda: {"lr_ptr": np.full((1, 1), LR, dtype=np.float32)},
    "numel": lambda: {"numel": 64},
}

# The fast tests: each one reaches kernel code that the other fast tests do not (the others run in the full suite)
_FAST_VARIANTS = [
    {"dtype": ml_dtypes.bfloat16, "weight_decay": 0.0, "momentum": 0.0, "maximize": True},
    {"dtype": np.float32, "weight_decay": 0.0, "momentum": 0.0, "maximize": True},
    {"dtype": ml_dtypes.bfloat16, "nesterov": True, "is_first_step": True},
    {"dtype": ml_dtypes.bfloat16, "weight_decay": WEIGHT_DECAY, "dampening": DAMPENING},
    {"dtype": np.float32, "momentum": MOMENTUM, "maximize": True, "is_first_step": True, "nesterov": False},
]
_FAST_INVALID = [
    {"case": name}
    for name in (
        "negative_momentum",
        "negative_weight_decay",
        "missing_momentum_buffer",
        "grad_dtype",
        "lr_dtype",
        "lr_shape",
        "numel",
    )
]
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
    name="FusedSGD",
    pytest_marks=["fused_sgd"],
)
class TestFusedSGD:
    """Integration tests for the fused SGD NKI kernel."""

    @pytest.mark.fast(cases=_FAST_VARIANTS)
    @pytest.mark.parametrize(
        "weight_decay, momentum, dampening, nesterov, maximize, is_first_step", VARIANTS, ids=VARIANT_IDS
    )
    @pytest_parametrize("dtype", [ml_dtypes.bfloat16, np.float32])
    def test_sgd_variants(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        weight_decay,
        momentum,
        dampening,
        nesterov,
        maximize,
        is_first_step,
        dtype,
    ):
        """Every option combination of torch.optim.SGD, on a size with a tail (1000 = 7 * 128 + 104 per tensor)."""
        inputs = _generate_inputs(1000, dtype, weight_decay, momentum, dampening, nesterov, maximize, is_first_step)
        _run(test_manager, platform_target, inputs, dtype)

    @pytest.mark.coverage_parametrize(case=SIZE_PARAMS, coverage="full", enable_automatic_boundary_tests=False)
    def test_sgd_sizes(self, test_manager: Orchestrator, platform_target: Platforms, case, is_negative_test_case):
        """Size and dtype sweep with momentum and weight decay."""
        numel, dtype = case
        inputs = _generate_inputs(numel, dtype, weight_decay=WEIGHT_DECAY, momentum=MOMENTUM)
        rtol, atol = _TOLERANCES[dtype]
        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=sgd_kernel,
            torch_ref=_sgd_torch_ref,
            kernel_input_generator=lambda _: inputs,
            output_tensor_descriptor=_output_tensors,
        )
        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(platform_target=platform_target, logical_nc_config=1),
            rtol=rtol,
            atol=atol,
            is_negative_test=is_negative_test_case,
        )

    @pytest_parametrize(
        "numel, dtype",
        [(127, ml_dtypes.bfloat16), (129, ml_dtypes.bfloat16), (257, np.float32), (2 * 128 * 2048 + 7, np.float32)],
    )
    def test_sgd_boundary_sizes(self, test_manager: Orchestrator, platform_target: Platforms, numel, dtype):
        """Tails shorter than a partition column and partial last tiles."""
        inputs = _generate_inputs(numel, dtype, weight_decay=WEIGHT_DECAY, momentum=MOMENTUM, nesterov=True)
        _run(test_manager, platform_target, inputs, dtype)

    @pytest_parametrize("numel, dtype", [(262144, ml_dtypes.bfloat16), (1048576, ml_dtypes.bfloat16)])
    def test_sgd_large(self, test_manager: Orchestrator, platform_target: Platforms, numel, dtype):
        """Several tiles."""
        inputs = _generate_inputs(numel, dtype, weight_decay=WEIGHT_DECAY, momentum=MOMENTUM)
        _run(test_manager, platform_target, inputs, dtype)

    @pytest_parametrize(
        "numel, dtype",
        [(128 * 4096 + 128 * 7 + 3, ml_dtypes.bfloat16), (2 * 128 * 2048 + 128 * 100 + 5, np.float32)],
    )
    def test_sgd_plain_tiles(self, test_manager: Orchestrator, platform_target: Platforms, numel, dtype):
        """Without momentum or weight decay the tiles are twice as wide: full tiles, a partial one and a tail."""
        _run(test_manager, platform_target, _generate_inputs(numel, dtype), dtype)

    @pytest.mark.fast(cases=[{"shape": (4, 128, 128)}])
    @pytest_parametrize("shape", [(2, 8), (3, 5, 17), (4, 128, 128)])
    def test_sgd_multidimensional(self, test_manager: Orchestrator, platform_target: Platforms, shape):
        """Flat access preserves multidimensional buffer shapes, including sizes with tails."""
        inputs = _generate_inputs(int(np.prod(shape)), np.float32, momentum=MOMENTUM, shape=shape)
        _run(test_manager, platform_target, inputs, np.float32)

    @pytest.mark.fast(cases=_FAST_INVALID)
    @pytest_parametrize(
        "case, error",
        [
            ("nesterov_without_momentum", "nesterov requires momentum > 0 and dampening 0"),
            ("nesterov_with_dampening", "nesterov requires momentum > 0 and dampening 0"),
            ("negative_momentum", "momentum must be nonnegative"),
            ("negative_weight_decay", "weight_decay must be nonnegative"),
            ("missing_momentum_buffer", "momentum_buffer_ptr is required"),
            ("grad_dtype", "grad_ptr dtype"),
            ("lr_dtype", "lr_ptr dtype must be float32"),
            ("lr_shape", "lr_ptr shape"),
            ("numel", "param_ptr size 128 must equal numel 64"),
        ],
    )
    def test_sgd_invalid_inputs(self, test_manager: Orchestrator, platform_target: Platforms, case, error):
        """Reject unsupported option combinations and mismatched inputs at trace time."""
        inputs = _generate_inputs(128, np.float32, momentum=MOMENTUM)
        inputs.update(_INVALID_INPUTS[case]())
        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=sgd_kernel,
            kernel_input_generator=lambda _: inputs,
            trace_only=True,
        )
        with assert_negative_test_case(True, error):
            framework.run_test(
                test_config=None, compiler_args=CompilerArgs(platform_target=platform_target, logical_nc_config=1)
            )
