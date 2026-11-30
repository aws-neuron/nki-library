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

"""Tests for the deformable convolution kernel using UnitTestFramework."""

from typing import Any, final

import nki.language as nl
import numpy as np
import numpy.typing as npt
import pytest
import torch
from nkilib.experimental.vision.deform_conv2d import deform_conv2d
from nkilib.experimental.vision.deform_conv2d_torch import deform_conv2d_torch_math, deform_conv2d_torch_ref
from nkilib.experimental.vision.grid_sample import _GRID_SAMPLE_NKI_SUPPORTED

from test.utils.common_dataclasses import CompilerArgs, CustomValidator, CustomValidatorWithOutputTensorData, Platforms
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

# Error allowed on top of twice torch's own fp32 error, relative to max(1, max |reference|): fp32 accumulation in a
# different order, and the rounding of 16-bit columns and outputs.
_TOL = {np.dtype(np.float32): 1e-5, np.dtype(nl.bfloat16): 2.0**-6, np.dtype(nl.float16): 2.0**-9}


def _hw(value: int | tuple[int, int]) -> tuple[int, int]:
    """A stride, padding or dilation given as one value for both axes or as (h, w)."""
    return (value, value) if isinstance(value, int) else tuple(value)


def _out_hw(
    H: int,
    W: int,
    kh: int,
    kw: int,
    stride: int | tuple[int, int],
    pad: int | tuple[int, int],
    dil: int | tuple[int, int],
) -> tuple[int, int]:
    """Output (Ho, Wo) of the convolution."""
    (sh, sw), (ph, pw), (dh, dw) = _hw(stride), _hw(pad), _hw(dil)
    return (H + 2 * ph - dh * (kh - 1) - 1) // sh + 1, (W + 2 * pw - dw * (kw - 1) - 1) // sw + 1


def generate_deform_conv2d_inputs(N, C, H, W, Cout, kh, kw, stride, pad, dil, use_mask, use_bias, scale, dt, seed):
    """Input, offsets (normal, times scale pixels: 0 is a plain convolution), weights (He-scaled), bias and mask
    (uniform in [0, 1]) in dtype, for an output of the convolution's size."""
    rng = np.random.default_rng(seed)
    Ho, Wo = _out_hw(H, W, kh, kw, stride, pad, dil)
    x = rng.standard_normal((N, C, H, W)).astype(np.float32).astype(dt)
    off = (rng.standard_normal((N, 2 * kh * kw, Ho, Wo)) * scale).astype(np.float32).astype(dt)
    w = (rng.standard_normal((Cout, C, kh, kw)) * np.sqrt(2.0 / (C * kh * kw))).astype(np.float32).astype(dt)
    b = rng.standard_normal(Cout).astype(np.float32).astype(dt) if use_bias else None
    m = rng.uniform(0.0, 1.0, (N, kh * kw, Ho, Wo)).astype(np.float32).astype(dt) if use_mask else None
    return x, off, w, b, m


def _as_array(raw, dtype, shape):
    """A kernel output handed to a custom validator (raw bytes) as an array."""
    return np.frombuffer(np.asarray(raw).tobytes(), dtype=dtype).reshape(shape)


def _reference(tensors: list, conv) -> torch.Tensor:
    """deform_conv2d_torch_math on (input, offset, weight, bias or None, mask or None) and the conv options."""
    x, off, w, b, m = tensors
    assert x is not None and off is not None and w is not None
    return deform_conv2d_torch_math(x, off, w, b, m, *conv)


def _deform_conv2d_comparator(inputs, conv):
    """
    The output against torchvision's deform_conv2d arithmetic in float64 on the same (16-bit rounded) values: the
    error may not exceed twice that of the same arithmetic in float32, nor the dtype's tolerance relative to
    max(1, max |reference|).
    """

    def comparator(golden, output_tensors):
        dtype = inputs["dtype"]
        t64 = [None if a is None else torch.from_numpy(a.astype(np.float64)) for a in inputs["tensors"]]
        ref = _reference(t64, conv).numpy()
        t32 = [None if a is None else a.float() for a in t64]
        err32 = float(np.abs(_reference(t32, conv).double().numpy() - ref).max())
        bar = max(2.0 * err32, _TOL[np.dtype(dtype)] * max(1.0, float(np.abs(ref).max())))

        class _Out(CustomValidator):
            def validate(self, inference_output: npt.NDArray[Any]) -> bool:
                out = _as_array(inference_output, dtype, ref.shape).astype(np.float64)
                finite = bool(np.isfinite(out).all())
                err = float(np.abs(out - ref).max())
                self._print_with_log(
                    f"output: max |out - ref| = {err:.3e} (bar {bar:.3e}, torch fp32 {err32:.3e}), finite = {finite}"
                )
                return finite and err <= bar

        return {"output": CustomValidatorWithOutputTensorData(validator=_Out, output_ndarray=output_tensors["output"])}

    return comparator


# The kernels compile for trn2 and trn3 (NeuronCore-v3 and v4) and reject every other target while tracing.
_UNSUPPORTED_PLATFORMS = [Platforms.TRN1]
_SUPPORTED_PLATFORMS = [platform for platform in Platforms if platform not in _UNSUPPORTED_PLATFORMS]
_F32 = nl.float32
_BF16 = nl.bfloat16
_F16 = nl.float16

# fmt: off
DEFORM_CONV2D_PARAM_NAMES = "batch, channels, height, width, out_channels, kernel_h, kernel_w, stride, padding, dilation, use_mask, use_bias, offset_scale, dtype, lnc"
DEFORM_CONV2D_PARAMS = [
    # DCNv2 3 x 3 in a detection backbone or a video restoration network (64 channels), LNC 1 and 2
    (1, 64, 24, 30, 64, 3, 3, 1, 1, 1, True, True, 2.0, _F32, 1),
    (2, 64, 20, 24, 64, 3, 3, 1, 1, 1, True, True, 2.0, _F32, 2),
    # DCNv1 (no mask, no bias); a zero offset: the plain convolution
    (1, 32, 16, 18, 48, 3, 3, 1, 1, 1, False, False, 3.0, _F32, 1),
    (1, 16, 12, 12, 16, 3, 3, 1, 1, 1, True, True, 0.0, _F32, 1),
    # offsets far outside the input
    (1, 8, 10, 12, 8, 3, 3, 1, 1, 1, True, False, 20.0, _F32, 2),
    pytest.param(1, 8, 10, 12, 8, 3, 3, 1, 1, 1, True, False, 20.0, _F32, 1, id="far_offsets"),
    # wide channels: two blocks of input and output channels, partial blocks
    (1, 256, 10, 12, 256, 3, 3, 1, 1, 1, True, True, 1.5, _F32, 1),
    (1, 160, 9, 13, 200, 3, 3, 2, 1, 2, True, True, 1.5, _F32, 2),
    pytest.param(1, 160, 9, 13, 200, 3, 3, 2, 1, 2, True, True, 1.5, _F32, 1, id="dilation2_partial_blocks"),
    # other kernels: 1 x 1, 5 x 5, 3 x 1, stride 2 without padding
    (1, 24, 14, 15, 20, 1, 1, 1, 0, 1, True, True, 1.0, _F32, 1),
    (1, 12, 16, 16, 10, 5, 5, 1, 2, 1, True, True, 1.0, _F32, 1),
    (2, 6, 11, 9, 7, 3, 1, 2, 0, 1, False, True, 1.0, _F32, 1),
    # more units than are unrolled: a device loop over pairs of them (odd and even unit counts, a last unit that
    # starts before its place, two batches split between two programs); fewer pixels than a unit
    (1, 16, 96, 100, 16, 3, 3, 1, 1, 1, True, True, 2.0, _F32, 1),
    (2, 8, 130, 130, 8, 3, 3, 1, 1, 1, True, False, 2.0, _F32, 2),
    (1, 8, 128, 128, 8, 3, 3, 1, 1, 1, True, True, 1.0, _BF16, 1),
    (1, 8, 6, 5, 4, 3, 3, 1, 1, 1, True, True, 1.0, _F32, 1),
    # 16-bit inputs
    pytest.param(1, 64, 24, 30, 64, 3, 3, 1, 1, 1, True, True, 2.0, _BF16, 1, marks=pytest.mark.fast),
    (1, 32, 16, 20, 32, 3, 3, 1, 1, 1, True, False, 2.0, _F16, 2),
    # edges of the shape range: one channel, a 1 x 1 output
    pytest.param(1, 1, 7, 8, 1, 3, 3, 1, 1, 1, True, True, 1.0, _F32, 1, marks=pytest.mark.fast),
    (2, 3, 3, 3, 5, 3, 3, 1, 0, 1, True, True, 1.0, _F32, 1),
    pytest.param(1, 16, 14, 17, 12, 3, 3, (1, 2), (2, 1), (2, 1), True, True, 1.5, _F32, 1, id="asymmetric_hw"),
]

# Calls the kernel rejects while tracing: (..., expected error message fragment).
DEFORM_CONV2D_VALIDATION_ERROR_PARAMS = [
    pytest.param(1, 600, 4, 4, 8, 3, 3, 1, 1, 1, True, True, 1.0, _F32, 1, "at most 512 input and output channels", marks=pytest.mark.fast),
    (1, 8, 12, 12, 8, 9, 9, 1, 4, 1, True, True, 1.0, _F32, 1, "at most 64 kernel taps"),
]

# A small valid call, for the target and option checks (the arguments of _run after the platform).
_TARGET_CHECK_CALL = (1, 8, 8, 8, 8, 3, 3, 1, 1, 1, True, True, 1.0, _F32, 1)
# fmt: on


@pytest_test_metadata(name="DeformConv2d")
@pytest_marks(["vision", "deform_conv2d"])
@pytest.mark.platforms(exclude=_UNSUPPORTED_PLATFORMS)
@pytest.mark.skipif(
    not _GRID_SAMPLE_NKI_SUPPORTED,
    reason="deform_conv2d needs nki 0.7.0 or later (Neuron SDK 2.33): earlier releases reject its batched indirect "
    "DMA gathers",
)
@final
class TestDeformConv2dKernel:
    """Test class for the deformable convolution kernel using UnitTestFramework."""

    def _run(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        N: int,
        C: int,
        H: int,
        W: int,
        Cout: int,
        kh: int,
        kw: int,
        stride: int | tuple[int, int],
        pad: int | tuple[int, int],
        dil: int | tuple[int, int],
        use_mask: bool,
        use_bias: bool,
        scale: float,
        dtype,
        lnc: int,
        overrides: dict | None = None,
    ) -> None:
        """Run a deform_conv2d test against the fp64 reference (overrides replace kernel arguments)."""
        inputs = {}
        (stride_h, stride_w), (pad_h, pad_w), (dil_h, dil_w) = _hw(stride), _hw(pad), _hw(dil)
        conv = (stride_h, stride_w, pad_h, pad_w, dil_h, dil_w)

        def input_generator(test_config):
            x, off, w, b, m = generate_deform_conv2d_inputs(
                N, C, H, W, Cout, kh, kw, stride, pad, dil, use_mask, use_bias, scale, dtype, N * 131 + C * 17 + H
            )
            f32 = [None if a is None else a.astype(np.float32) for a in (x, off, w, b, m)]
            inputs.update(tensors=f32, dtype=np.dtype(dtype))
            args = {
                "input": x,
                "offset": off,
                "weight": w,
                "bias": b,
                "mask": m,
                "stride_h": stride_h,
                "stride_w": stride_w,
                "pad_h": pad_h,
                "pad_w": pad_w,
                "dilation_h": dil_h,
                "dilation_w": dil_w,
            }
            args.update(overrides or {})
            return args

        def output_tensors(kernel_input):
            Ho, Wo = _out_hw(H, W, kh, kw, stride, pad, dil)
            return {"output": np.zeros((N, Cout, Ho, Wo), dtype=dtype)}

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=deform_conv2d,
            torch_ref=torch_ref_wrapper(deform_conv2d_torch_ref),
            kernel_input_generator=input_generator,
            output_tensor_descriptor=output_tensors,
        )
        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(logical_nc_config=lnc, platform_target=platform_target),
            custom_comparator=_deform_conv2d_comparator(inputs, conv),
        )

    @pytest.mark.parametrize(DEFORM_CONV2D_PARAM_NAMES, DEFORM_CONV2D_PARAMS)
    def test_deform_conv2d(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        batch: int,
        channels: int,
        height: int,
        width: int,
        out_channels: int,
        kernel_h: int,
        kernel_w: int,
        stride: int | tuple[int, int],
        padding: int | tuple[int, int],
        dilation: int | tuple[int, int],
        use_mask: bool,
        use_bias: bool,
        offset_scale: float,
        dtype,
        lnc: int,
    ) -> None:
        """deform_conv2d (DCNv1 and DCNv2) of backbone and restoration layers against the fp64 reference."""
        self._run(
            test_manager,
            platform_target,
            batch,
            channels,
            height,
            width,
            out_channels,
            kernel_h,
            kernel_w,
            stride,
            padding,
            dilation,
            use_mask,
            use_bias,
            offset_scale,
            dtype,
            lnc,
        )

    @pytest.mark.parametrize(DEFORM_CONV2D_PARAM_NAMES + ", error_match", DEFORM_CONV2D_VALIDATION_ERROR_PARAMS)
    def test_deform_conv2d_validation_errors(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        batch: int,
        channels: int,
        height: int,
        width: int,
        out_channels: int,
        kernel_h: int,
        kernel_w: int,
        stride: int | tuple[int, int],
        padding: int | tuple[int, int],
        dilation: int | tuple[int, int],
        use_mask: bool,
        use_bias: bool,
        offset_scale: float,
        dtype,
        lnc: int,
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
                out_channels,
                kernel_h,
                kernel_w,
                stride,
                padding,
                dilation,
                use_mask,
                use_bias,
                offset_scale,
                dtype,
                lnc,
            )

    @pytest.mark.fast
    def test_deform_conv2d_rejects_offset_groups(self, test_manager: Orchestrator, platform_target: Platforms) -> None:
        """Offsets of more than one offset group (4 kh kw channels) are rejected while tracing."""
        offset = np.zeros((1, 36, 8, 8), dtype=np.float32)
        with pytest.raises(Exception, match="one offset group"):
            self._run(test_manager, platform_target, *_TARGET_CHECK_CALL, overrides={"offset": offset})

    @pytest.mark.fast
    @pytest.mark.platforms(exclude=_SUPPORTED_PLATFORMS)
    def test_deform_conv2d_rejects_other_targets(self, test_manager: Orchestrator, platform_target: Platforms) -> None:
        """Targets other than trn2 and trn3 are rejected while tracing."""
        with pytest.raises(Exception, match="supports trn2 and trn3"):
            self._run(test_manager, platform_target, *_TARGET_CHECK_CALL)
