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

"""Integration tests for fused Adam/AdamW kernel."""

from functools import wraps
from typing import Any

import ml_dtypes
import numpy as np
import numpy.typing as npt
import pytest
import torch
from nkilib_src.nkilib.experimental.optimizer.adam_kernel_torch import adam_kernel_torch_ref
from nkilib_src.nkilib.experimental.optimizer.adamw_kernel_torch import adamw_kernel_torch_ref
from nkilib_src.nkilib.experimental.optimizer.fused_adam import adam_kernel, adamw_kernel
from typing_extensions import override

from test.utils.common_dataclasses import (
    CompilerArgs,
    CustomValidator,
    CustomValidatorWithOutputTensorData,
    Platforms,
    TraceMode,
)
from test.utils.negative_test_helpers import assert_negative_test_case
from test.utils.pytest_parametrize import pytest_parametrize
from test.utils.pytest_test_metadata import pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

P_SIZE = 128
LR = 0.001
BETA1 = 0.9
BETA2 = 0.999
EPS = 1e-8
WEIGHT_DECAY = 0.01

_adamw_torch_ref = torch_ref_wrapper(adamw_kernel_torch_ref)
_adam_torch_ref = torch_ref_wrapper(adam_kernel_torch_ref)
_adamw_fp16_torch_ref = torch_ref_wrapper(adamw_kernel_torch_ref, preserve_lower_precision=True)
_adam_fp16_torch_ref = torch_ref_wrapper(adam_kernel_torch_ref, preserve_lower_precision=True)


def _generate_inputs(numel, dtype, decoupled_wd, amsgrad=True, shape=None):
    """Generate kernel inputs."""
    np.random.seed(42)
    shape = (numel,) if shape is None else shape
    param = np.random.randn(*shape).astype(dtype)
    grad = np.random.randn(*shape).astype(dtype)
    exp_avg = np.zeros(shape, dtype=dtype)
    exp_avg_sq = np.zeros(shape, dtype=dtype)
    max_exp_avg_sq = np.zeros(shape, dtype=dtype)

    bc1 = 1.0 - BETA1
    bc2_sqrt = np.sqrt(1.0 - BETA2)
    step_size = np.full((P_SIZE, 1), LR / bc1, dtype=np.float32)
    inv_bc2_sqrt = np.full((P_SIZE, 1), 1.0 / bc2_sqrt, dtype=np.float32)
    wd_factor = np.full((P_SIZE, 1), (1.0 - LR * WEIGHT_DECAY) if decoupled_wd else WEIGHT_DECAY, dtype=np.float32)

    return {
        "param_ptr": param,
        "grad_ptr": grad,
        "exp_avg_ptr": exp_avg,
        "exp_avg_sq_ptr": exp_avg_sq,
        "max_exp_avg_sq_ptr": max_exp_avg_sq,
        "step_size_ptr": step_size,
        "inv_bc2_sqrt_ptr": inv_bc2_sqrt,
        "wd_factor_ptr": wd_factor,
        "numel": numel,
        "beta1": BETA1,
        "beta2": BETA2,
        "eps": EPS,
        "amsgrad": amsgrad,
    }


def _generate_fp16_small_gradient_inputs(numel, decoupled_wd, amsgrad):
    """Exercise zero and tiny gradients with Adam's default epsilon."""
    inputs = _generate_inputs(numel, np.float16, decoupled_wd, amsgrad=amsgrad)
    inputs["param_ptr"].fill(1.0)
    inputs["grad_ptr"].fill(0.0)
    inputs["grad_ptr"][1] = 1e-5
    return inputs


# Mid-training state for the moment-precision test. The first moment has the gradient's sign, so
# the lerp has no cancellation and its fp32 error stays within a few ulp of the exact value.
STATEFUL_STEP = 5
STATEFUL_NUMEL = 65536
# Max error vs a float64 reference, in ulp of the state dtype. With an fp32 ALU and one rounding
# per instruction the kernel is within 2 ulp; the lerp started from exp_avg at weight >= 0.5 is
# up to 3.8 ulp off at beta1 = 0.3 and loses the gradient at beta1 = 0.
_MOMENT_ULP_BOUND = {np.dtype(np.float32): 2.5, np.dtype(ml_dtypes.bfloat16): 1.5}
_EXP_AVG_SQ_ULP_BOUND = {np.dtype(np.float32): 3.0, np.dtype(ml_dtypes.bfloat16): 1.5}
_MANTISSA_BITS = {np.dtype(np.float32): 23, np.dtype(ml_dtypes.bfloat16): 7}


def _generate_stateful_inputs(dtype, beta1):
    """AdamW inputs at step STATEFUL_STEP with non-zero moments spanning many binades."""
    rng = np.random.default_rng(42)
    numel = STATEFUL_NUMEL
    param = rng.standard_normal(numel).astype(dtype)
    sign = rng.choice([-1.0, 1.0], numel)
    grad = (sign * 10.0 ** rng.uniform(-6, 1, numel)).astype(dtype)
    exp_avg = (sign * 10.0 ** rng.uniform(-6, 1, numel)).astype(dtype)
    exp_avg_sq = (exp_avg.astype(np.float64) ** 2 * 10.0 ** rng.uniform(0, 2, numel)).astype(dtype)

    step_size = np.full((P_SIZE, 1), LR / (1.0 - beta1**STATEFUL_STEP), dtype=np.float32)
    inv_bc2_sqrt = np.full((P_SIZE, 1), 1.0 / np.sqrt(1.0 - BETA2**STATEFUL_STEP), dtype=np.float32)
    wd_factor = np.full((P_SIZE, 1), 1.0 - LR * WEIGHT_DECAY, dtype=np.float32)
    return {
        "param_ptr": param,
        "grad_ptr": grad,
        "exp_avg_ptr": exp_avg,
        "exp_avg_sq_ptr": exp_avg_sq,
        "max_exp_avg_sq_ptr": np.zeros(numel, dtype=dtype),
        "step_size_ptr": step_size,
        "inv_bc2_sqrt_ptr": inv_bc2_sqrt,
        "wd_factor_ptr": wd_factor,
        "numel": numel,
        "beta1": beta1,
        "beta2": BETA2,
        "eps": EPS,
        "amsgrad": False,
    }


def _to_float64_tensor(value: np.ndarray) -> torch.Tensor:
    """Run the reference in float64 so the golden carries no fp32 rounding."""
    return torch.from_numpy(value.astype(np.float64))


_adamw_fp64_torch_ref = torch_ref_wrapper(
    adamw_kernel_torch_ref,
    input_dtype_converter=_to_float64_tensor,
    output_dtype_converter=lambda tensor: tensor.numpy(),
)


def _ulp_error(got: np.ndarray, golden: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """Per-element |got - golden| in ulp of `dtype` at the golden value."""
    exponent = np.frexp(np.maximum(np.abs(golden), np.finfo(np.float32).tiny))[1]
    return np.abs(got - golden) / np.ldexp(1.0, exponent - 1 - _MANTISSA_BITS[dtype])


def _moment_precision_comparator(dtype):
    """Check the moments in ulp against the float64 golden, and the parameter with a loose tolerance."""
    dtype = np.dtype(dtype)
    loose_tol = (1e-4, 1e-5) if dtype == np.float32 else (1e-2, 1e-2)

    def comparator(golden_dict, output_tensors):
        validators = {}
        for name, golden in golden_dict.items():
            golden64 = np.asarray(golden, dtype=np.float64)
            bound = {"exp_avg_out": _MOMENT_ULP_BOUND, "exp_avg_sq_out": _EXP_AVG_SQ_ULP_BOUND}.get(name)

            class _Validator(CustomValidator):
                _name, _golden, _bound = name, golden64, None if bound is None else bound[dtype]

                @override
                def validate(self, inference_output: npt.NDArray[Any]) -> bool:
                    got = inference_output.view(dtype=dtype).astype(np.float64).reshape(self._golden.shape)
                    if self._bound is None:
                        ok = bool(np.allclose(got, self._golden, rtol=loose_tol[0], atol=loose_tol[1]))
                        if not ok:
                            self._print_with_log(f"[{self._name}] max abs error {np.abs(got - self._golden).max():.3g}")
                        return ok
                    err = _ulp_error(got, self._golden, dtype)
                    ok = bool(err.max() <= self._bound)
                    if not ok:
                        worst = int(err.argmax())
                        self._print_with_log(
                            f"[{self._name}] max {err.max():.4g} ulp > {self._bound}, "
                            f"{int(np.sum(err > self._bound))} elements over; "
                            f"worst: got {got[worst]!r} golden {self._golden[worst]!r}"
                        )
                    return ok

            validators[name] = CustomValidatorWithOutputTensorData(
                validator=_Validator, output_ndarray=output_tensors[name]
            )
        return validators

    return comparator


# exp_avg_sq ranges for the denominator test; 1e10 and above are outside training but must stay finite.
_DENOM_CASES = {"zero": None, "tiny": (-30, -30), "train": (-24, 4), "large": (10, 30)}
# Max update error in ulp of the state dtype vs float64. CPU fp32 is within 4.8 ulp on the same inputs; the
# kernel adds no error beyond one rounding per instruction when the sqrt is correctly rounded (fp32 on
# NeuronCore-v4 and later, and bf16 everywhere).
_UPDATE_ULP_BOUND = {np.dtype(np.float32): 5.0, np.dtype(ml_dtypes.bfloat16): 5.0}
# Without a correctly rounded fp32 sqrt (before NeuronCore-v4) the activation-table sqrt is up to a few
# 1e-3 off at large v: check only that the update is finite and close.
_UPDATE_RTOL_TABLE_SQRT = 1e-2


def _generate_denominator_inputs(dtype, case, amsgrad):
    """AdamW inputs at step STATEFUL_STEP with zero parameters, so param_out is -update."""
    rng = np.random.default_rng(42)
    numel = STATEFUL_NUMEL
    sign = rng.choice([-1.0, 1.0], numel)
    exponent_range = _DENOM_CASES[case]
    if exponent_range is None:
        v = np.zeros(numel)
        grad = np.zeros(numel)
        exp_avg = sign * 10.0 ** rng.uniform(-12, -6, numel)
    else:
        low, high = exponent_range
        v = 10.0 ** rng.uniform(low, high, numel)
        grad = sign * np.sqrt(v) * rng.uniform(0.5, 1.5, numel)
        exp_avg = sign * np.sqrt(v) * rng.uniform(0.0, 1.0, numel)
    exp_avg_sq = v * rng.uniform(0.5, 2.0, numel)
    inputs = _generate_stateful_inputs(dtype, BETA1)
    inputs.update(
        param_ptr=np.zeros(numel, dtype=dtype),
        grad_ptr=grad.astype(dtype),
        exp_avg_ptr=exp_avg.astype(dtype),
        exp_avg_sq_ptr=exp_avg_sq.astype(dtype),
        max_exp_avg_sq_ptr=(exp_avg_sq * rng.uniform(0.5, 2.0, numel)).astype(dtype),
        amsgrad=amsgrad,
    )
    return inputs


def _denominator_comparator(dtype, platform_target):
    """Check the update (param_out with zero parameters) in ulp against the float64 golden."""
    dtype = np.dtype(dtype)
    exact_sqrt = dtype != np.float32 or platform_target not in (Platforms.TRN1, Platforms.TRN2)

    def comparator(golden_dict, output_tensors):
        validators = {}
        for name, golden in golden_dict.items():
            golden64 = np.asarray(golden, dtype=np.float64)

            class _Validator(CustomValidator):
                _name, _golden = name, golden64

                @override
                def validate(self, inference_output: npt.NDArray[Any]) -> bool:
                    got = inference_output.view(dtype=dtype).astype(np.float64).reshape(self._golden.shape)
                    if not np.all(np.isfinite(got)):
                        self._print_with_log(f"[{self._name}] {int(np.sum(~np.isfinite(got)))} non-finite elements")
                        return False
                    if self._name == "exp_avg_out":
                        return True  # covered by test_moment_precision
                    if self._name == "param_out" and not exact_sqrt:
                        err = np.abs(got - self._golden) / np.maximum(np.abs(self._golden), np.finfo(np.float32).tiny)
                        ok = bool(err.max() <= _UPDATE_RTOL_TABLE_SQRT)
                        if not ok:
                            self._print_with_log(f"[{self._name}] max rel error {err.max():.3g}")
                        return ok
                    bound = (_UPDATE_ULP_BOUND if self._name == "param_out" else _EXP_AVG_SQ_ULP_BOUND)[dtype]
                    err = _ulp_error(got, self._golden, dtype)
                    ok = bool(err.max() <= bound)
                    if not ok:
                        worst = int(err.argmax())
                        self._print_with_log(
                            f"[{self._name}] max {err.max():.4g} ulp > {bound}, {int(np.sum(err > bound))} elements over; "
                            f"worst: got {got[worst]!r} golden {self._golden[worst]!r}"
                        )
                    return ok

            validators[name] = CustomValidatorWithOutputTensorData(
                validator=_Validator, output_ndarray=output_tensors[name]
            )
        return validators

    return comparator


def _output_tensors(kernel_input):
    """Generate output tensor descriptors."""
    out = {
        "param_out": np.zeros_like(kernel_input["param_ptr"]),
        "exp_avg_out": np.zeros_like(kernel_input["exp_avg_ptr"]),
        "exp_avg_sq_out": np.zeros_like(kernel_input["exp_avg_sq_ptr"]),
    }
    if kernel_input["amsgrad"]:
        out["max_exp_avg_sq_out"] = np.zeros_like(kernel_input["max_exp_avg_sq_ptr"])
    return out


def _mixed_state_reference(torch_ref):
    """Run the FP32 Torch update, then round each output to its own storage dtype."""

    @wraps(torch_ref)
    def reference(**inputs):
        # Torch's CPU optimizer mutates its inputs. Keep the kernel inputs intact.
        copied = {key: value.copy() if isinstance(value, np.ndarray) else value for key, value in inputs.items()}
        outputs = torch_ref(**copied)
        return {key: value.astype(inputs[key.replace("_out", "_ptr")].dtype) for key, value in outputs.items()}

    # Include the storage conversion in the golden cache's source dependency hash.
    reference.__module__ = __name__
    return reference


def _adam_output_validator(name, expected, next_outputs):
    """Check stored values and retain the actual outputs for the next optimizer step."""

    class AdamOutputValidator(CustomValidator):
        def validate(self, inference_output):
            # Custom validators receive raw bytes. Check storage size before decoding.
            assert inference_output.nbytes == expected.nbytes
            actual = inference_output.view(expected.dtype).reshape(expected.shape)
            assert np.isfinite(actual.astype(np.float32)).all()
            np.testing.assert_allclose(
                actual.astype(np.float32),
                expected.astype(np.float32),
                rtol=1e-4 if name == "param_out" else 8e-3,
                atol=1e-6,
            )
            next_outputs[name] = actual.copy()
            return True

    return AdamOutputValidator


PARAM_NAMES = "numel, dtype"
BF16_PARAMS = [
    (128, ml_dtypes.bfloat16),
    (256, ml_dtypes.bfloat16),
    (512, ml_dtypes.bfloat16),
    (1024, ml_dtypes.bfloat16),
    (4096, ml_dtypes.bfloat16),
    (16384, ml_dtypes.bfloat16),
]
F32_PARAMS = [
    (128, np.float32),
    (256, np.float32),
    (512, np.float32),
    (1024, np.float32),
    (4096, np.float32),
]
FP16_PARAMS = [
    (128, np.float16),
    (256, np.float16),
    (512, np.float16),
    (1024, np.float16),
    (4096, np.float16),
]
# This branch has no fast(cases=...): that marker takes its cases only where the plugin applies them,
# which this branch's test/utils/pytest_plugin.py does not do. Where a fast entry is crossed with another
# parametrize axis, the mark can only go on the whole entry, so combinations that a cased mark would
# leave out stay fast. They are kept deliberately rather than dropped, because the entries carry the
# cases this change fixes, so keep_fast records the reason instead of reporting them removable.
_NO_CASES_REASON = (
    "no fast(cases=...) on this branch, so mainline's narrowing of this entry cannot be expressed; "
    "the whole entry is kept fast"
)
BOUNDARY_PARAMS = [
    (127, ml_dtypes.bfloat16),
    (129, ml_dtypes.bfloat16),
    pytest.param(255, ml_dtypes.bfloat16, marks=[pytest.mark.fast, pytest.mark.keep_fast(reason=_NO_CASES_REASON)]),
    (257, ml_dtypes.bfloat16),
]


@pytest_test_metadata(
    name="FusedAdam",
    pytest_marks=["fused_adam"],
)
class TestFusedAdam:
    """Integration tests for the fused Adam/AdamW NKI kernel."""

    @pytest.mark.parametrize(
        "kernel_func,torch_ref,decoupled_wd",
        [(adamw_kernel, _adamw_torch_ref, True), (adam_kernel, _adam_torch_ref, False)],
    )
    @pytest_parametrize("amsgrad", [False, True])
    @pytest_parametrize(
        "shape,steps,lnc",
        [
            pytest.param((2, 8), 1, 1, marks=pytest.mark.fast),
            ((3, 5, 17), 3, 2),
            pytest.param(
                (2, 262273),
                1,
                2,
                marks=[
                    pytest.mark.fast,
                    pytest.mark.keep_fast(
                        reason="only fast shape with two tiles per core and a full-width FP32 tile, "
                        "the largest SBUF footprint with AMSGrad"
                    ),
                ],
            ),
        ],
    )
    def test_bf16_states(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        kernel_func,
        torch_ref,
        decoupled_wd,
        amsgrad,
        shape,
        steps,
        lnc,
    ):
        """FP32 parameters retain BF16 states across updates, tails, and multiple tiles per core."""
        inputs = _generate_inputs(int(np.prod(shape)), np.float32, decoupled_wd, amsgrad, shape)
        rng = np.random.default_rng(42)
        inputs["exp_avg_ptr"] = rng.uniform(-0.1, 0.1, shape).astype(ml_dtypes.bfloat16)
        inputs["exp_avg_sq_ptr"] = rng.uniform(0.01, 0.1, shape).astype(ml_dtypes.bfloat16)
        inputs["max_exp_avg_sq_ptr"] = rng.uniform(0.01, 0.2, shape).astype(ml_dtypes.bfloat16) if amsgrad else None
        reference = _mixed_state_reference(torch_ref)

        for step in range(17, 17 + steps):
            inputs["step_size_ptr"].fill(LR / (1.0 - BETA1**step))
            inputs["inv_bc2_sqrt_ptr"].fill(1.0 / np.sqrt(1.0 - BETA2**step))
            inputs["grad_ptr"] = rng.standard_normal(shape).astype(np.float32)
            next_outputs = {}

            def comparator(golden, descriptors, next_outputs=next_outputs):
                return {
                    name: CustomValidatorWithOutputTensorData(
                        validator=_adam_output_validator(name, expected, next_outputs),
                        output_ndarray=descriptors[name],
                    )
                    for name, expected in golden.items()
                }

            framework = UnitTestFramework(
                test_manager=test_manager,
                kernel_entry=kernel_func,
                torch_ref=reference,
                kernel_input_generator=lambda _: inputs,
                output_tensor_descriptor=_output_tensors,
            )
            framework.run_test(
                test_config=None,
                compiler_args=CompilerArgs(platform_target=platform_target, logical_nc_config=lnc),
                custom_comparator=comparator,
            )
            # Compile-only runs do not produce values to feed into the next step.
            if test_manager.trace_mode == TraceMode.CompileOnly:
                break
            assert set(next_outputs) == set(_output_tensors(inputs))
            for name, value in next_outputs.items():
                inputs[name.replace("_out", "_ptr")] = value

    @pytest.mark.fast
    @pytest.mark.parametrize("kernel_func", [adam_kernel, adamw_kernel])
    @pytest_parametrize(
        "param_dtype,state_dtype,changed_input,changed_dtype,error",
        [
            (np.float16, ml_dtypes.bfloat16, None, None, "exp_avg_ptr dtype"),
            (np.float32, np.float16, None, None, "exp_avg_ptr dtype"),
            (ml_dtypes.bfloat16, np.float32, None, None, "exp_avg_ptr dtype"),
            (np.float32, ml_dtypes.bfloat16, "grad_ptr", ml_dtypes.bfloat16, "grad_ptr dtype"),
            (np.float32, ml_dtypes.bfloat16, "exp_avg_sq_ptr", np.float32, "exp_avg_sq_ptr dtype"),
            (np.float32, ml_dtypes.bfloat16, "max_exp_avg_sq_ptr", np.float32, "max_exp_avg_sq_ptr dtype"),
        ],
    )
    def test_invalid_state_dtypes(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        kernel_func,
        param_dtype,
        state_dtype,
        changed_input,
        changed_dtype,
        error,
    ):
        """Only matching dtypes or FP32 parameters with consistently BF16 states are supported."""
        inputs = _generate_inputs(128, param_dtype, False)
        for name in ("exp_avg_ptr", "exp_avg_sq_ptr", "max_exp_avg_sq_ptr"):
            inputs[name] = inputs[name].astype(state_dtype)
        if changed_input is not None:
            inputs[changed_input] = inputs[changed_input].astype(changed_dtype)
        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=kernel_func,
            kernel_input_generator=lambda _: inputs,
            trace_only=True,
        )
        with assert_negative_test_case(True, error):
            framework.run_test(test_config=None, compiler_args=CompilerArgs(platform_target=platform_target))

    @pytest.mark.parametrize(
        "kernel_func,torch_ref,decoupled_wd",
        [
            (adamw_kernel, _adamw_torch_ref, True),
            (adam_kernel, _adam_torch_ref, False),
        ],
    )
    @pytest.mark.coverage_parametrize(case=BF16_PARAMS, coverage="full", enable_automatic_boundary_tests=False)
    def test_bf16(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        kernel_func,
        torch_ref,
        decoupled_wd,
        case,
        is_negative_test_case,
    ):
        """Correctness sweep over tensor sizes (bf16)."""
        numel, dtype = case
        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=kernel_func,
            torch_ref=torch_ref,
            kernel_input_generator=lambda _: _generate_inputs(numel, dtype, decoupled_wd),
            output_tensor_descriptor=_output_tensors,
        )
        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(platform_target=platform_target),
            rtol=1e-2,
            atol=1e-2,
            is_negative_test=is_negative_test_case,
        )

    @pytest.mark.parametrize(
        "kernel_func,torch_ref,decoupled_wd",
        [
            (adamw_kernel, _adamw_torch_ref, True),
            (adam_kernel, _adam_torch_ref, False),
        ],
    )
    @pytest.mark.coverage_parametrize(case=F32_PARAMS, coverage="full", enable_automatic_boundary_tests=False)
    def test_f32(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        kernel_func,
        torch_ref,
        decoupled_wd,
        case,
        is_negative_test_case,
    ):
        """Correctness sweep over tensor sizes (f32)."""
        numel, dtype = case
        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=kernel_func,
            torch_ref=torch_ref,
            kernel_input_generator=lambda _: _generate_inputs(numel, dtype, decoupled_wd),
            output_tensor_descriptor=_output_tensors,
        )
        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(platform_target=platform_target),
            rtol=1e-4,
            atol=1e-5,
            is_negative_test=is_negative_test_case,
        )

    @pytest.mark.parametrize(
        "kernel_func,torch_ref,decoupled_wd",
        [
            (adamw_kernel, _adamw_fp16_torch_ref, True),
            (adam_kernel, _adam_fp16_torch_ref, False),
        ],
    )
    @pytest_parametrize("numel,amsgrad", [(128, False), (257, False), pytest.param(128, True, marks=pytest.mark.fast)])
    def test_fp16_zero_and_small_gradients(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        kernel_func,
        torch_ref,
        decoupled_wd,
        numel,
        amsgrad,
    ):
        """The fp16 update must follow PyTorch's fp32 opmath and stay finite."""
        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=kernel_func,
            torch_ref=torch_ref,
            kernel_input_generator=lambda _: _generate_fp16_small_gradient_inputs(numel, decoupled_wd, amsgrad),
            output_tensor_descriptor=_output_tensors,
        )
        framework.run_test(
            test_config=None, compiler_args=CompilerArgs(platform_target=platform_target), rtol=1e-3, atol=1e-5
        )

    @pytest.mark.parametrize(
        "kernel_func,torch_ref,decoupled_wd",
        [
            (adamw_kernel, _adamw_fp16_torch_ref, True),
            (adam_kernel, _adam_fp16_torch_ref, False),
        ],
    )
    @pytest.mark.coverage_parametrize(case=FP16_PARAMS, coverage="full", enable_automatic_boundary_tests=False)
    def test_fp16_size_sweep(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        kernel_func,
        torch_ref,
        decoupled_wd,
        case,
        is_negative_test_case,
    ):
        """FP16 Adam variants match the rounded PyTorch reference across sizes."""
        numel, dtype = case
        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=kernel_func,
            torch_ref=torch_ref,
            kernel_input_generator=lambda _: _generate_inputs(numel, dtype, decoupled_wd),
            output_tensor_descriptor=_output_tensors,
        )
        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(platform_target=platform_target),
            rtol=1e-3,
            atol=3e-4,
            is_negative_test=is_negative_test_case,
        )

    @pytest.mark.fast
    @pytest.mark.parametrize(
        "kernel_func,torch_ref,decoupled_wd",
        [
            (adamw_kernel, _adamw_fp16_torch_ref, True),
            (adam_kernel, _adam_fp16_torch_ref, False),
        ],
    )
    def test_fp16_random_small_gradients(
        self, test_manager: Orchestrator, platform_target: Platforms, kernel_func, torch_ref, decoupled_wd
    ):
        """Step-one gradients around 1e-6 must keep the update finite."""

        def inputs(_):
            kernel_input = _generate_inputs(4096, np.float16, decoupled_wd, amsgrad=False)
            kernel_input["grad_ptr"] = np.random.default_rng(42).uniform(-1e-6, 1e-6, 4096).astype(np.float16)
            return kernel_input

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=kernel_func,
            torch_ref=torch_ref,
            kernel_input_generator=inputs,
            output_tensor_descriptor=_output_tensors,
        )
        framework.run_test(
            test_config=None, compiler_args=CompilerArgs(platform_target=platform_target), rtol=1e-3, atol=3e-4
        )

    @pytest.mark.parametrize(
        "kernel_func,torch_ref,decoupled_wd",
        [
            (adamw_kernel, _adamw_torch_ref, True),
            (adam_kernel, _adam_torch_ref, False),
        ],
    )
    @pytest_parametrize(PARAM_NAMES, BOUNDARY_PARAMS)
    def test_boundary_sizes(
        self, test_manager: Orchestrator, platform_target: Platforms, kernel_func, torch_ref, decoupled_wd, numel, dtype
    ):
        """Boundary sizes: non-multiples of P_SIZE to exercise tail path."""
        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=kernel_func,
            torch_ref=torch_ref,
            kernel_input_generator=lambda _: _generate_inputs(numel, dtype, decoupled_wd),
            output_tensor_descriptor=_output_tensors,
        )
        framework.run_test(
            test_config=None, compiler_args=CompilerArgs(platform_target=platform_target), rtol=1e-2, atol=1e-2
        )

    @pytest.mark.parametrize(
        "kernel_func,torch_ref,decoupled_wd",
        [
            (adamw_kernel, _adamw_torch_ref, True),
            (adam_kernel, _adam_torch_ref, False),
        ],
    )
    @pytest_parametrize(
        PARAM_NAMES,
        [
            pytest.param(
                128,
                ml_dtypes.bfloat16,
                marks=[
                    pytest.mark.fast,
                    pytest.mark.keep_fast(reason=_NO_CASES_REASON),
                ],
            ),
            (1024, ml_dtypes.bfloat16),
            pytest.param(4096, ml_dtypes.bfloat16, marks=pytest.mark.fast),
        ],
    )
    def test_no_amsgrad(
        self, test_manager: Orchestrator, platform_target: Platforms, kernel_func, torch_ref, decoupled_wd, numel, dtype
    ):
        """amsgrad=False path: 3 outputs, no max_exp_avg_sq tracking."""
        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=kernel_func,
            torch_ref=torch_ref,
            kernel_input_generator=lambda _: _generate_inputs(numel, dtype, decoupled_wd, amsgrad=False),
            output_tensor_descriptor=_output_tensors,
        )
        framework.run_test(
            test_config=None, compiler_args=CompilerArgs(platform_target=platform_target), rtol=1e-2, atol=1e-2
        )

    @pytest.mark.parametrize(
        "kernel_func,torch_ref,decoupled_wd",
        [
            (adamw_kernel, _adamw_torch_ref, True),
            (adam_kernel, _adam_torch_ref, False),
        ],
    )
    @pytest_parametrize(PARAM_NAMES, [(262144, ml_dtypes.bfloat16), (1048576, ml_dtypes.bfloat16)])
    def test_large(
        self, test_manager: Orchestrator, platform_target: Platforms, kernel_func, torch_ref, decoupled_wd, numel, dtype
    ):
        """Large tensors to exercise multi-tile and SPMD."""
        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=kernel_func,
            torch_ref=torch_ref,
            kernel_input_generator=lambda _: _generate_inputs(numel, dtype, decoupled_wd),
            output_tensor_descriptor=_output_tensors,
        )
        framework.run_test(
            test_config=None, compiler_args=CompilerArgs(platform_target=platform_target), rtol=1e-2, atol=1e-2
        )

    @pytest.mark.parametrize(
        "kernel_func,torch_ref,decoupled_wd",
        [
            (adamw_kernel, _adamw_torch_ref, True),
            (adam_kernel, _adam_torch_ref, False),
        ],
    )
    @pytest_parametrize(
        "shape",
        [
            (2, 8),
            pytest.param(
                (3, 5, 17),
                marks=[pytest.mark.fast, pytest.mark.keep_fast(reason=_NO_CASES_REASON)],
            ),
            (4, 128, 128),
        ],
    )
    @pytest_parametrize("amsgrad", [False, True])
    def test_multidimensional(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        kernel_func,
        torch_ref,
        decoupled_wd,
        shape,
        amsgrad,
    ):
        """Flat access preserves multidimensional buffer shapes, including sizes with tails."""
        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=kernel_func,
            torch_ref=torch_ref,
            kernel_input_generator=lambda _: _generate_inputs(
                int(np.prod(shape)), np.float32, decoupled_wd, amsgrad=amsgrad, shape=shape
            ),
            output_tensor_descriptor=_output_tensors,
        )
        framework.run_test(
            test_config=None, compiler_args=CompilerArgs(platform_target=platform_target), rtol=1e-4, atol=1e-5
        )

    @pytest_parametrize("dtype", [np.float32, ml_dtypes.bfloat16])
    @pytest_parametrize(
        "beta1",
        [
            0.9,
            0.3,
            pytest.param(0.0, marks=[pytest.mark.fast, pytest.mark.keep_fast(reason=_NO_CASES_REASON)]),
        ],
    )
    def test_moment_precision(self, test_manager: Orchestrator, platform_target: Platforms, dtype, beta1):
        """Moments at step > 1 with non-zero state match a float64 reference to a few ulp.

        beta1 < 0.5 exercises the lerp started from grad, which keeps the gradient when
        |grad| << |exp_avg|.
        """
        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=adamw_kernel,
            torch_ref=_adamw_fp64_torch_ref,
            kernel_input_generator=lambda _: _generate_stateful_inputs(dtype, beta1),
            output_tensor_descriptor=_output_tensors,
        )
        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(platform_target=platform_target),
            custom_comparator=_moment_precision_comparator(dtype),
        )

    @pytest_parametrize("dtype", [np.float32, ml_dtypes.bfloat16])
    @pytest_parametrize(
        "case",
        [
            pytest.param(case, marks=[pytest.mark.fast, pytest.mark.keep_fast(reason=_NO_CASES_REASON)])
            if case == "large"
            else case
            for case in _DENOM_CASES
        ],
    )
    @pytest_parametrize("amsgrad", [False, True])
    def test_denominator_precision(self, test_manager: Orchestrator, platform_target: Platforms, dtype, case, amsgrad):
        """The update matches a float64 reference for exp_avg_sq = 0, tiny (1e-30), training and large
        (1e10 to 1e30) second moments, with and without AMSGrad, and stays finite.
        """
        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=adamw_kernel,
            torch_ref=_adamw_fp64_torch_ref,
            kernel_input_generator=lambda _: _generate_denominator_inputs(dtype, case, amsgrad),
            output_tensor_descriptor=_output_tensors,
        )
        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(platform_target=platform_target),
            custom_comparator=_denominator_comparator(dtype, platform_target),
        )

    @pytest.mark.parametrize("kernel_func", [adam_kernel, adamw_kernel])
    @pytest_parametrize(
        "numel",
        [
            pytest.param(
                2,
                marks=[
                    pytest.mark.fast,
                    pytest.mark.keep_fast(
                        reason="only fast check that a numel smaller than the buffer (a partial update) is rejected"
                    ),
                ],
            ),
            15,
            pytest.param(
                17,
                marks=[
                    pytest.mark.fast,
                    pytest.mark.keep_fast(reason="only fast check that a numel larger than the buffer is rejected"),
                ],
            ),
        ],
    )
    def test_invalid_numel(self, test_manager: Orchestrator, platform_target: Platforms, kernel_func, numel):
        """Reject partial updates and out-of-bounds access, including the old shape[0] check."""
        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=kernel_func,
            kernel_input_generator=lambda _: _generate_inputs(numel, np.float32, False, shape=(2, 8)),
            trace_only=True,
        )
        with assert_negative_test_case(True, f"param_ptr size 16 must equal numel {numel}"):
            framework.run_test(test_config=None, compiler_args=CompilerArgs(platform_target=platform_target))

    # --- Performance: roofline comparison ---

    @pytest.mark.parametrize(
        "numel,dtype,label",
        [
            (823_186_880, ml_dtypes.bfloat16, "gpt_oss_bf16"),
            (165_117_392, np.float32, "qwen_f32"),
        ],
    )
    def test_perf_roofline(self, test_manager: Orchestrator, platform_target: Platforms, numel, dtype, label):
        """Performance test: compare against roofline. Requires --target-host for hardware execution.

        AdamW, no AMSGrad: 7 VectorE + 4 ScalarE ops/element; for fp32 on trn3 the sqrt runs on
        GpSimd (7 VectorE + 3 ScalarE + 1 GpSimd).
        Memory-bound on Trn2 LNC2 (7 accesses per element).

        The printed memory roofline uses Trn2 HBM bandwidth. Measured latency on Trn3 (one run):
          GPT-OSS bf16 (823M elems): 33.7ms
          QWen f32 (165M elems): 14.6ms (8.2ms with the Scalar Engine sqrt)
        """
        bytes_per_elem = 4 if dtype == np.float32 else 2
        hbm_bw = 640e9
        accesses = 7
        t_memory_ms = numel * bytes_per_elem * accesses / hbm_bw * 1000
        print(f"\n[{label}] Memory roofline: {t_memory_ms:.2f}ms")

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=adamw_kernel,
            torch_ref=_adamw_torch_ref,
            kernel_input_generator=lambda _: _generate_inputs(numel, dtype, decoupled_wd=True, amsgrad=False),
            output_tensor_descriptor=_output_tensors,
        )
        framework.run_test(
            test_config=None, compiler_args=CompilerArgs(platform_target=platform_target), rtol=1e-2, atol=1e-2
        )
