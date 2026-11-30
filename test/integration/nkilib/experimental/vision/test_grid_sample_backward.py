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

"""Tests for the grid sample backward kernel and the bilinear splat using UnitTestFramework."""

from typing import Any, final

import nki.language as nl
import numpy as np
import numpy.typing as npt
import pytest
import torch
from nkilib.experimental.vision.grid_sample import _GRID_SAMPLE_NKI_SUPPORTED
from nkilib.experimental.vision.grid_sample_backward import bilinear_splat, grid_sample_backward
from nkilib.experimental.vision.grid_sample_backward_torch import (
    bilinear_splat_reference,
    bilinear_splat_torch_ref,
    grid_sample_backward_reference,
    grid_sample_backward_torch_ref,
)

from test.integration.nkilib.experimental.vision.test_grid_sample import generate_grid_sample_inputs
from test.utils.common_dataclasses import CompilerArgs, CustomValidator, CustomValidatorWithOutputTensorData, Platforms
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

# Error allowed on top of torch's own fp32 error, relative to max(1, max |reference|): fp32 accumulation, and the
# rounding of a 16-bit output (half an ulp is 2^-8 of the value for bfloat16, 2^-11 for float16).
_TOL = {np.dtype(np.float32): 1e-5, np.dtype(nl.bfloat16): 2.0**-7, np.dtype(nl.float16): 2.0**-10}
_MODES = {"bilinear": 0, "nearest": 1}
_PADDING_MODES = {"zeros": 0, "border": 1, "reflection": 2}

_SKIP_REASON = (
    "grid_sample_backward needs nki 0.7.0 or later (Neuron SDK 2.33): earlier releases reject its batched indirect "
    "DMA gathers"
)


def generate_grid_sample_backward_inputs(N, C, H, W, Ho, Wo, kind, mode, align_corners, dtype, seed):
    """
    Input [N, C, H, W], grid [N, Ho, Wo, 2] (test_grid_sample's kinds, nearest grids clear of rounding ties) and
    grad_output [N, C, Ho, Wo] (normal) in dtype. kind same: every output pixel of a batch samples one random point,
    so every key of a deduplication group repeats.
    """
    grid_kind = "random" if kind == "same" else kind
    x, g = generate_grid_sample_inputs(N, C, H, W, Ho, Wo, grid_kind, mode, align_corners, dtype, seed)
    rng = np.random.default_rng(seed + 1)
    if kind == "same":
        p = rng.uniform(-1.0, 1.0, (N, 1, 1, 2)).astype(np.float32).astype(dtype)
        g = np.ascontiguousarray(np.broadcast_to(p, (N, Ho, Wo, 2)))
    go = rng.standard_normal((N, C, Ho, Wo)).astype(np.float32).astype(dtype)
    return x, g, np.ascontiguousarray(go)


def _as_array(raw, dtype, shape):
    """A kernel output handed to a custom validator (raw bytes) as an array."""
    return np.frombuffer(np.asarray(raw).tobytes(), dtype=dtype).reshape(shape)


def _validator(name, ref, bar, err32, dtype):
    """A validator of output name against ref (float64) within bar."""

    class _Out(CustomValidator):
        def validate(self, inference_output: npt.NDArray[Any]) -> bool:
            out = _as_array(inference_output, dtype, ref.shape).astype(np.float64)
            finite = bool(np.isfinite(out).all())
            err = float(np.abs(out - ref).max())
            self._print_with_log(
                f"{name}: max |out - ref| = {err:.3e} (bar {bar:.3e}, torch fp32 {err32:.3e}), finite = {finite}"
            )
            return finite and err <= bar

    return _Out


def _grid_sample_backward_comparator(inputs, mode, padding_mode, align_corners, input_grad, grid_grad):
    """
    Each requested gradient against grid_sample_backward_reference on the same (16-bit rounded) values, which
    computes the source coordinates in fp32 as ATen does and the rest in float64 (the grid gradient jumps at pixel
    and clip edges, where fp32 and fp64 coordinates may fall on different sides). The error may not exceed twice
    torch's own float32 error against it, nor the dtype's tolerance relative to max(1, max |reference|).
    """

    def comparator(golden, output_tensors):
        go = torch.from_numpy(inputs["grad_output"])
        x = torch.from_numpy(inputs["input"])
        g = torch.from_numpy(inputs["grid"])
        dtype = inputs["dtype"]
        refs = grid_sample_backward_reference(go, x, g, mode, padding_mode, align_corners)
        r32 = torch.ops.aten.grid_sampler_2d_backward(
            go, x, g, _MODES[mode], _PADDING_MODES[padding_mode], align_corners, [True, True]
        )
        out = {}
        for i, (name, want) in enumerate((("grad_input", input_grad), ("grad_grid", grid_grad))):
            if not want:
                continue
            ref = refs[i].numpy()
            err32 = float(np.abs(r32[i].double().numpy() - ref).max())
            bar = max(2.0 * err32, _TOL[np.dtype(dtype)] * max(1.0, float(np.abs(ref).max())))
            out[name] = CustomValidatorWithOutputTensorData(
                validator=_validator(name, ref, bar, err32, dtype), output_ndarray=output_tensors[name]
            )
        return out

    return comparator


# The kernels reject every target but trn2 while tracing.
# The kernels compile for trn2 and trn3 (NeuronCore-v3 and v4) and reject every other target while tracing.
_UNSUPPORTED_PLATFORMS = [Platforms.TRN1]
_SUPPORTED_PLATFORMS = [platform for platform in Platforms if platform not in _UNSUPPORTED_PLATFORMS]

_F32 = nl.float32
_BF16 = nl.bfloat16
_F16 = nl.float16

# fmt: off
GRID_SAMPLE_BACKWARD_PARAM_NAMES = "batch, channels, height, width, out_height, out_width, kind, mode, padding_mode, align_corners, dtype, lnc, input_grad, grid_grad"
GRID_SAMPLE_BACKWARD_PARAMS = [
    # a frame warp (quads, one batch, the sample layout's gather): both gradients, each alone, LNC 1 and 2
    pytest.param(1, 3, 64, 96, 64, 96, "flow8", "bilinear", "border", True, _F32, 1, True, True, marks=pytest.mark.fast),
    (1, 3, 64, 96, 64, 96, "flow8", "bilinear", "border", True, _F32, 2, True, True),
    (1, 3, 64, 96, 64, 96, "flow8", "bilinear", "border", True, _F32, 1, True, False),
    (1, 3, 64, 96, 64, 96, "flow8", "bilinear", "border", True, _F32, 2, False, True),
    pytest.param(1, 3, 64, 96, 64, 96, "flow8", "bilinear", "border", True, _F32, 1, False, True, id="grid_grad_only"),
    # every padding mode and corner convention with samples outside the input; unbounded and far grids
    pytest.param(2, 5, 40, 50, 30, 70, "random", "bilinear", "zeros", False, _F32, 1, True, True, marks=pytest.mark.fast(cases=[{"platform_target": Platforms.TRN3_A0}])),
    (2, 5, 40, 50, 30, 70, "random", "bilinear", "zeros", True, _F32, 2, True, True),
    (1, 3, 64, 96, 64, 96, "random", "bilinear", "reflection", True, _F32, 1, True, True),
    (1, 3, 64, 96, 64, 96, "flow8", "bilinear", "reflection", False, _F32, 2, True, True),
    (1, 4, 33, 47, 40, 40, "randn", "bilinear", "border", False, _F32, 1, True, True),
    (2, 3, 20, 30, 16, 16, "far", "bilinear", "zeros", False, _F32, 1, True, True),
    (2, 3, 20, 30, 16, 16, "far", "bilinear", "border", True, _F32, 2, True, True),
    (2, 3, 20, 30, 16, 16, "far", "bilinear", "reflection", False, _F32, 1, True, True),
    # nearest: the input gradient in the plain layout, a zero grid gradient
    pytest.param(2, 5, 40, 50, 30, 70, "random", "nearest", "zeros", False, _F32, 1, True, True, marks=pytest.mark.fast),
    (1, 4, 33, 47, 20, 20, "random", "nearest", "border", True, _F32, 2, True, True),
    pytest.param(1, 4, 33, 47, 20, 20, "random", "nearest", "border", True, _F32, 1, True, True, id="nearest_border"),
    (2, 3, 5, 5, 3, 4, "random", "nearest", "reflection", True, _F32, 1, True, False),
    pytest.param(2, 3, 5, 5, 3, 4, "random", "nearest", "reflection", True, _F32, 1, False, True, id="grid_grad_only_nearest"),
    (1, 3, 64, 64, 64, 64, "random", "nearest", "zeros", False, _F32, 2, False, True),
    # repeated keys: an upsampling grid (16 samples per input pixel), and every output pixel on one point (all 128
    # keys of a group equal)
    (1, 4, 16, 16, 64, 64, "identity", "bilinear", "border", False, _F32, 1, True, True),
    (1, 4, 16, 16, 64, 64, "identity", "bilinear", "border", False, _F32, 2, True, True),
    (2, 3, 8, 8, 32, 32, "same", "bilinear", "zeros", True, _F32, 1, True, True),
    (2, 3, 8, 8, 32, 32, "same", "nearest", "zeros", True, _F32, 2, True, False),
    # 16-bit inputs
    pytest.param(1, 8, 48, 64, 48, 64, "flow8", "bilinear", "border", True, _BF16, 1, True, True, marks=pytest.mark.fast),
    (64, 4, 16, 16, 16, 16, "random", "bilinear", "reflection", False, _BF16, 2, True, True),
    (2, 64, 32, 32, 32, 32, "random", "bilinear", "zeros", False, _F16, 1, True, True),
    (4, 256, 16, 16, 16, 16, "random", "nearest", "zeros", False, _BF16, 1, True, False),
    # batches: spatial transformers and PyTorch's GridSampler benchmark shapes (segments of many batches, whose
    # chunks span batches and whose grad_output goes through a channel-major staging buffer), and output sizes
    # without a fitting divisor
    pytest.param(8, 4, 28, 28, 28, 28, "affine", "bilinear", "zeros", False, _F32, 1, True, True, marks=pytest.mark.fast(cases=[{"platform_target": Platforms.TRN2}])),
    (32, 3, 224, 224, 224, 224, "affine", "bilinear", "zeros", False, _F32, 2, True, True),
    (500, 5, 20, 20, 15, 15, "randn", "bilinear", "zeros", False, _F32, 1, True, True),
    (70, 2, 10, 10, 97, 97, "random", "bilinear", "zeros", True, _F32, 2, True, True),
    (3, 4, 50, 60, 97, 97, "random", "bilinear", "border", False, _F32, 1, True, True),
    (200, 2, 12, 12, 7, 7, "random", "nearest", "zeros", False, _F32, 1, True, False),
    pytest.param(72, 2, 8, 8, 64, 128, "random", "bilinear", "zeros", False, _F32, 1, True, True, id="staging_no_remainder"),
    # the plain layout (inputs large against the samples): point sampling; many channels, which load channel-major
    # and fold pixel-major
    (2, 64, 100, 168, 4900, 1, "random", "bilinear", "zeros", False, _F32, 1, True, True),
    (2, 256, 20, 34, 1960, 1, "random", "bilinear", "zeros", False, _F32, 2, True, True),
    (3, 160, 20, 20, 30, 30, "random", "bilinear", "border", True, _F16, 1, True, True),
    pytest.param(2, 64, 100, 168, 4900, 1, "random", "bilinear", "zeros", False, _F32, 1, False, True, id="grid_grad_only_plain"),
    (1, 300, 9, 9, 9, 9, "random", "nearest", "reflection", False, _F32, 2, True, False),
    # channel counts whose chunks take fewer pixels per partition, so that two tile sets fit SBUF
    (1, 28, 40, 50, 30, 30, "random", "bilinear", "zeros", False, _F32, 1, True, True),
    (1, 130, 20, 20, 16, 16, "random", "nearest", "border", True, _F32, 2, True, False),
    # one channel (a scratch, not grid_sample's direct read); RAFT's correlation lookup at level 3
    (3, 1, 100, 130, 9, 9, "random", "bilinear", "zeros", False, _F32, 1, True, True),
    (7040, 1, 6, 16, 9, 9, "window", "bilinear", "zeros", True, _F32, 1, True, True),
    # past the unroll budget: the steady state in a device loop
    (1, 3, 2048, 2304, 2048, 2304, "flow30", "bilinear", "border", True, _F32, 1, True, True),
    # model shapes: RIFE 720p, PointRend, deformable DETR level 0, a 4K flow warp
    (1, 3, 720, 1280, 720, 1280, "flow30", "bilinear", "border", True, _F32, 2, True, True),
    pytest.param(1, 3, 720, 1280, 720, 1280, "flow30", "bilinear", "border", True, _F32, 1, True, True, id="rife_720p"),
    (2, 256, 200, 336, 19600, 1, "random", "bilinear", "zeros", False, _F32, 1, True, True),
    (8, 32, 100, 134, 17821, 4, "random", "bilinear", "zeros", False, _F32, 2, True, True),
    pytest.param(8, 32, 100, 134, 17821, 4, "random", "bilinear", "zeros", False, _F32, 1, True, True, id="deformable_detr_level0"),
    (1, 3, 2160, 3840, 2160, 3840, "flow30", "bilinear", "border", True, _F32, 2, True, True),
    pytest.param(1, 3, 2160, 3840, 2160, 3840, "flow30", "bilinear", "border", True, _F32, 1, True, True, id="flow_warp_4k"),
    # edges of the shape range: a 1 x 1 input, single rows and columns
    (1, 1, 1, 1, 1, 1, "random", "bilinear", "zeros", False, _F32, 1, True, True),
    pytest.param(1, 3, 96, 40, 48, 48, "random", "bilinear", "zeros", False, _F32, 1, True, True, id="tall_input"),
    pytest.param(1, 2, 1, 1, 3, 3, "random", "bilinear", "reflection", True, _F32, 1, True, True, marks=pytest.mark.fast),
    (5, 7, 1, 300, 1, 129, "random", "bilinear", "border", False, _F32, 2, True, True),
]

# Calls the kernel rejects while tracing: (..., overrides of kernel arguments, expected error message fragment).
GRID_SAMPLE_BACKWARD_VALIDATION_ERROR_PARAMS = [
    pytest.param(1, 3, 8, 8, 8, 8, "random", "bilinear", "zeros", False, _F32, 1, False, False, {}, "at least one of", marks=pytest.mark.fast),
    pytest.param(1, 3, 8, 8, 8, 8, "random", "bilinear", "zeros", False, _F32, 1, True, True, {"mode": "bicubic"}, "mode must be one of", marks=pytest.mark.fast),
    (1, 3, 8, 8, 8, 8, "random", "bilinear", "zeros", False, _F32, 1, True, True, {"padding_mode": "circular"}, "padding_mode must be one of"),
    (1, 1, 4096, 4100, 8, 8, "random", "bilinear", "zeros", False, _F32, 1, True, True, {}, "past fp32 index arithmetic"),
    (1, 16384, 4, 4, 4, 4, "random", "nearest", "zeros", False, _F32, 1, True, False, {}, "do not fit in SBUF"),
]

# A small valid call, for the target check (the arguments of _run after the platform).
_TARGET_CHECK_CALL = (1, 3, 8, 8, 8, 8, "random", "bilinear", "zeros", False, _F32, 1, True, True)

BILINEAR_SPLAT_PARAM_NAMES = "batch, channels, height, width, bound, dtype, flow_dtype, lnc"
BILINEAR_SPLAT_PARAMS = [
    # a small warp; batches sharing chunks (staged flow); wide channels (pixel-major fold); bf16 values with an fp32
    # flow and with a bf16 one; flows far past the image; a 720p frame and deep features (EBME's softmax splatting)
    pytest.param(1, 3, 32, 48, 4.0, _F32, _F32, 1, marks=pytest.mark.fast),
    (3, 5, 40, 50, 10.0, _F32, _F32, 2),
    (1, 32, 60, 80, 6.0, _F32, _F32, 1),
    pytest.param(1, 8, 48, 64, 8.0, _BF16, _F32, 1, marks=pytest.mark.fast),
    (1, 8, 48, 64, 8.0, _BF16, _BF16, 2),
    (2, 3, 30, 40, 200.0, _F32, _F32, 1),
    (1, 3, 720, 1280, 40.0, _F32, _F32, 2),
    (1, 64, 180, 320, 10.0, _F32, _F32, 1),
]
# fmt: on


@pytest_test_metadata(name="GridSampleBackward")
@pytest_marks(["vision", "grid_sample"])
@pytest.mark.platforms(exclude=_UNSUPPORTED_PLATFORMS)
@pytest.mark.skipif(not _GRID_SAMPLE_NKI_SUPPORTED, reason=_SKIP_REASON)
@final
class TestGridSampleBackwardKernel:
    """Test class for the grid sample backward kernel using UnitTestFramework."""

    def _run(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        N: int,
        C: int,
        H: int,
        W: int,
        Ho: int,
        Wo: int,
        kind: str,
        mode: str,
        padding_mode: str,
        align_corners: bool,
        dtype,
        lnc: int,
        input_grad: bool,
        grid_grad: bool,
        overrides: dict | None = None,
    ) -> None:
        """Run a grid_sample_backward test against the reference (overrides replace kernel arguments)."""
        inputs = {}

        def input_generator(test_config):
            x, g, go = generate_grid_sample_backward_inputs(
                N, C, H, W, Ho, Wo, kind, mode, align_corners, dtype, seed=N * 131 + H * 7 + Wo
            )
            inputs.update(
                input=x.astype(np.float32),
                grid=g.astype(np.float32),
                grad_output=go.astype(np.float32),
                dtype=np.dtype(dtype),
            )
            args = {
                "grad_output": go,
                "input": x,
                "grid": g,
                "mode": mode,
                "padding_mode": padding_mode,
                "align_corners": align_corners,
                "input_grad": input_grad,
                "grid_grad": grid_grad,
            }
            args.update(overrides or {})
            return args

        def output_tensors(kernel_input):
            out = {}
            if input_grad:
                out["grad_input"] = np.zeros((N, C, H, W), dtype=dtype)
            if grid_grad:
                out["grad_grid"] = np.zeros((N, Ho, Wo, 2), dtype=dtype)
            return out

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=grid_sample_backward,
            torch_ref=torch_ref_wrapper(grid_sample_backward_torch_ref),
            kernel_input_generator=input_generator,
            output_tensor_descriptor=output_tensors,
        )
        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(logical_nc_config=lnc, platform_target=platform_target),
            custom_comparator=_grid_sample_backward_comparator(
                inputs, mode, padding_mode, align_corners, input_grad, grid_grad
            ),
        )

    @pytest.mark.parametrize(GRID_SAMPLE_BACKWARD_PARAM_NAMES, GRID_SAMPLE_BACKWARD_PARAMS)
    def test_grid_sample_backward(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        batch: int,
        channels: int,
        height: int,
        width: int,
        out_height: int,
        out_width: int,
        kind: str,
        mode: str,
        padding_mode: str,
        align_corners: bool,
        dtype,
        lnc: int,
        input_grad: bool,
        grid_grad: bool,
    ) -> None:
        """grid_sample_backward of warps, transformers, point samples and resizes against the reference."""
        self._run(
            test_manager,
            platform_target,
            batch,
            channels,
            height,
            width,
            out_height,
            out_width,
            kind,
            mode,
            padding_mode,
            align_corners,
            dtype,
            lnc,
            input_grad,
            grid_grad,
        )

    @pytest.mark.parametrize(
        GRID_SAMPLE_BACKWARD_PARAM_NAMES + ", overrides, error_match", GRID_SAMPLE_BACKWARD_VALIDATION_ERROR_PARAMS
    )
    def test_grid_sample_backward_validation_errors(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        batch: int,
        channels: int,
        height: int,
        width: int,
        out_height: int,
        out_width: int,
        kind: str,
        mode: str,
        padding_mode: str,
        align_corners: bool,
        dtype,
        lnc: int,
        input_grad: bool,
        grid_grad: bool,
        overrides: dict,
        error_match: str,
    ) -> None:
        """
        Unsupported calls are rejected by input validation. The kernel_assert fires during tracing, which the test
        framework re-raises wrapped in a CompilationException, so this matches on the message.
        """
        with pytest.raises(Exception, match=error_match):
            self._run(
                test_manager,
                platform_target,
                batch,
                channels,
                height,
                width,
                out_height,
                out_width,
                kind,
                mode,
                padding_mode,
                align_corners,
                dtype,
                lnc,
                input_grad,
                grid_grad,
                overrides,
            )

    @pytest.mark.fast
    @pytest.mark.platforms(exclude=_SUPPORTED_PLATFORMS)
    def test_grid_sample_backward_rejects_other_targets(
        self, test_manager: Orchestrator, platform_target: Platforms
    ) -> None:
        """Targets other than trn2 and trn3 are rejected while tracing."""
        with pytest.raises(Exception, match="supports trn2 and trn3"):
            self._run(test_manager, platform_target, *_TARGET_CHECK_CALL)


def _splat_flow(rng, N, H, W, bound):
    """A smooth random pixel flow [N, 2, H, W] of up to bound pixels per axis (bilinearly upsampled noise)."""
    gh, gw = max(2, H // 16), max(2, W // 16)
    coarse = torch.from_numpy(rng.uniform(-1.0, 1.0, (N, 2, gh, gw)))
    f = torch.nn.functional.interpolate(coarse, size=(H, W), mode="bilinear", align_corners=True).numpy()
    return f * bound


@pytest_marks(["vision", "grid_sample"])
@pytest.mark.platforms(exclude=_UNSUPPORTED_PLATFORMS)
@pytest.mark.skipif(not _GRID_SAMPLE_NKI_SUPPORTED, reason=_SKIP_REASON)
@final
class TestBilinearSplatKernel:
    """Test class for the bilinear (summation) splat using UnitTestFramework."""

    @pytest.mark.parametrize(BILINEAR_SPLAT_PARAM_NAMES, BILINEAR_SPLAT_PARAMS)
    def test_bilinear_splat(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        batch: int,
        channels: int,
        height: int,
        width: int,
        bound: float,
        dtype,
        flow_dtype,
        lnc: int,
    ) -> None:
        """
        bilinear_splat against bilinear_splat_reference on the same (16-bit rounded) values: the error may not exceed
        the dtype's tolerance relative to max(1, max |reference|).
        """
        N, C, H, W = batch, channels, height, width
        inputs = {}

        def input_generator(test_config):
            rng = np.random.default_rng(N * 131 + H * 7 + W)
            x = rng.standard_normal((N, C, H, W)).astype(np.float32).astype(dtype)
            f = _splat_flow(rng, N, H, W, bound).astype(np.float32).astype(flow_dtype)
            inputs.update(input=x.astype(np.float32), flow=f.astype(np.float32))
            return {"input": np.ascontiguousarray(x), "flow": np.ascontiguousarray(f)}

        def output_tensors(kernel_input):
            return {"output": np.zeros((N, C, H, W), dtype=dtype)}

        def comparator(golden, output_tensors):
            ref = bilinear_splat_reference(torch.from_numpy(inputs["input"]), torch.from_numpy(inputs["flow"])).numpy()
            bar = _TOL[np.dtype(dtype)] * max(1.0, float(np.abs(ref).max()))
            return {
                "output": CustomValidatorWithOutputTensorData(
                    validator=_validator("output", ref, bar, 0.0, dtype), output_ndarray=output_tensors["output"]
                )
            }

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=bilinear_splat,
            torch_ref=torch_ref_wrapper(bilinear_splat_torch_ref),
            kernel_input_generator=input_generator,
            output_tensor_descriptor=output_tensors,
        )
        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(logical_nc_config=lnc, platform_target=platform_target),
            custom_comparator=comparator,
        )
