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

"""Tests for the upsample_conv2d kernel using UnitTestFramework."""

from typing import Any, final

import nki.language as nl
import numpy as np
import numpy.typing as npt
import pytest
import torch
from nkilib.experimental.vision.upsample_conv2d import upsample_conv2d, upsample_conv2d_supported
from nkilib.experimental.vision.upsample_conv2d_torch import upsample_conv2d_torch_ref

from test.utils.common_dataclasses import CompilerArgs, CustomValidator, CustomValidatorWithOutputTensorData, Platforms
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

_DTYPE_NAMES = {np.dtype(np.float32): "float32", np.dtype(nl.bfloat16): "bfloat16", np.dtype(nl.float16): "float16"}
# The kernel rejects every target but trn2 while tracing.
_UNSUPPORTED_PLATFORMS = [platform for platform in Platforms if platform != Platforms.TRN2]
# Error allowed on top of twice torch's own fp32 error, relative to max(1, max |reference|): fp32 accumulation in a
# different order, and the rounding of the 16-bit folded weights (each a sum of up to 4 weights) and outputs.
_TOL = {np.dtype(np.float32): 1e-5, np.dtype(nl.bfloat16): 2.0**-6, np.dtype(nl.float16): 2.0**-9}
_F32 = nl.float32
_BF16 = nl.bfloat16
_F16 = nl.float16


def _as_array(raw, dtype, shape):
    """A kernel output handed to a custom validator (raw bytes) as an array."""
    return np.frombuffer(np.asarray(raw).tobytes(), dtype=dtype).reshape(shape)


def _comparator(inputs: dict):
    """
    The output against F.conv2d(F.interpolate(x)) in float64 on the same (16-bit rounded) values: the error may not
    exceed twice that of the same ops in float32, nor the dtype's tolerance relative to max(1, max |reference|).
    """

    def comparator(golden, output_tensors):
        dtype = inputs["dtype"]
        x, w, b = inputs["tensors"]
        x64 = torch.from_numpy(x.astype(np.float64))
        w64 = torch.from_numpy(w.astype(np.float64))
        b64 = None if b is None else torch.from_numpy(b.astype(np.float64))
        ref = upsample_conv2d_torch_ref(x64, w64, b64)["output"].numpy()
        b32 = None if b64 is None else b64.float()
        err32 = float(
            np.abs(upsample_conv2d_torch_ref(x64.float(), w64.float(), b32)["output"].double().numpy() - ref).max()
        )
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


# fmt: off
UPSAMPLE_CONV2D_PARAM_NAMES = "batch, in_channels, height, width, out_channels, bias_dtype, dtype"
UPSAMPLE_CONV2D_PARAMS = [
    # one band of whole-row PSUM groups; partial input and output channel tiles over several bands
    pytest.param(1, 32, 9, 13, 48, _F32, _F32, marks=pytest.mark.fast),
    (1, 160, 20, 36, 200, _BF16, _BF16),
    # decoder upsamplers: a video VAE (4 frames, two stages) and an image VAE (64 -> 128, 128 -> 256, 256 -> 512)
    (4, 192, 60, 96, 96, _BF16, _BF16),
    (4, 384, 30, 48, 192, _BF16, _BF16),
    (1, 512, 64, 64, 512, _BF16, _BF16),
    (1, 512, 128, 128, 512, _BF16, _BF16),
    (1, 256, 256, 256, 256, _BF16, _BF16),
    # fp32 and fp16, no bias, an fp32 bias on 16-bit input
    (3, 128, 16, 16, 128, _F32, _F32),
    (2, 64, 45, 80, 64, None, _F16),
    (1, 64, 12, 20, 32, _F32, _BF16),
    # one padded row per PSUM group (W = 510), rows wider than a bank in column segments, edges of the range
    (1, 3, 17, 510, 7, _F32, _F32),
    pytest.param(1, 16, 5, 1100, 16, _BF16, _BF16, marks=pytest.mark.fast),
    (1, 4, 1, 1, 5, _F32, _F32),
    (1, 1, 6, 7, 1, None, _BF16),
]

# Calls the kernel rejects while tracing: (input shape, weight shape, bias shape, dtype, expected message fragment).
UPSAMPLE_CONV2D_REJECT_PARAMS = [
    pytest.param((1, 8, 8, 8), (8, 8, 5, 5), (8,), _F32, "3 x 3 kernel", marks=pytest.mark.fast),
    ((1, 8, 8, 8), (8, 4, 3, 3), (8,), _F32, "input channels"),
    ((1, 8, 8, 8), (8, 8, 3, 3), (7,), _F32, "bias must be"),
    ((1, 256, 1, 4000), (8, 256, 3, 3), None, _F32, "bytes of SBUF"),
]
# fmt: on


@pytest_test_metadata(name="UpsampleConv2d")
@pytest_marks(["vision", "upsample_conv2d"])
@pytest.mark.platforms(exclude=_UNSUPPORTED_PLATFORMS)
@final
class TestUpsampleConv2dKernel:
    """Test class for the upsample_conv2d kernel using UnitTestFramework."""

    def _run(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        input_shape: tuple,
        weight_shape: tuple,
        bias_shape,
        bias_dtype,
        dtype,
    ) -> None:
        """Run the kernel against the float64 reference."""
        inputs = {}
        N, C_in, H, W = input_shape
        C_out = weight_shape[0]

        def input_generator(test_config):
            # input normal, weights He-scaled, bias normal
            rng = np.random.default_rng(N * 131 + C_in * 17 + H * 7 + W)
            x = rng.standard_normal(input_shape).astype(np.float32).astype(dtype)
            scale = np.sqrt(2.0 / (9 * C_in))
            w = (rng.standard_normal(weight_shape) * scale).astype(np.float32).astype(dtype)
            b = None
            if bias_shape is not None:
                b = rng.standard_normal(bias_shape).astype(np.float32).astype(bias_dtype)
            f32 = [None if a is None else a.astype(np.float32) for a in (x, w, b)]
            inputs.update(tensors=f32, dtype=np.dtype(dtype))
            return {"input": x, "weight": w, "bias": b}

        def output_tensors(kernel_input):
            return {"output": np.zeros((N, C_out, 2 * H, 2 * W), dtype=dtype)}

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=upsample_conv2d,
            torch_ref=torch_ref_wrapper(upsample_conv2d_torch_ref),
            kernel_input_generator=input_generator,
            output_tensor_descriptor=output_tensors,
        )
        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(logical_nc_config=1, platform_target=platform_target),
            custom_comparator=_comparator(inputs),
        )

    @pytest.mark.parametrize(UPSAMPLE_CONV2D_PARAM_NAMES, UPSAMPLE_CONV2D_PARAMS)
    def test_upsample_conv2d(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        batch: int,
        in_channels: int,
        height: int,
        width: int,
        out_channels: int,
        bias_dtype,
        dtype,
    ) -> None:
        """The kernel against the float64 reference; the call must be supported."""
        input_shape = (batch, in_channels, height, width)
        weight_shape = (out_channels, in_channels, 3, 3)
        bias_shape = None if bias_dtype is None else (out_channels,)
        ok, reason = upsample_conv2d_supported(input_shape, weight_shape, bias_shape, _DTYPE_NAMES[np.dtype(dtype)])
        assert ok, reason
        self._run(test_manager, platform_target, input_shape, weight_shape, bias_shape, bias_dtype, dtype)

    @pytest.mark.parametrize("input_shape, weight_shape, bias_shape, dtype, error_match", UPSAMPLE_CONV2D_REJECT_PARAMS)
    def test_upsample_conv2d_rejects(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        input_shape,
        weight_shape,
        bias_shape,
        dtype,
        error_match,
    ) -> None:
        """Unsupported calls are rejected while tracing, with the reason the support check gives."""
        ok, reason = upsample_conv2d_supported(input_shape, weight_shape, bias_shape, _DTYPE_NAMES[np.dtype(dtype)])
        assert not ok and error_match in reason, reason
        with pytest.raises(Exception, match=error_match):
            self._run(test_manager, platform_target, input_shape, weight_shape, bias_shape, dtype, dtype)

    @pytest.mark.fast
    @pytest.mark.platforms(exclude=[Platforms.TRN2])
    def test_upsample_conv2d_rejects_other_targets(
        self, test_manager: Orchestrator, platform_target: Platforms
    ) -> None:
        """The kernel is validated on trn2 only; any other target is rejected while tracing."""
        with pytest.raises(Exception, match="supports trn2"):
            self._run(test_manager, platform_target, (1, 4, 8, 8), (4, 4, 3, 3), (4,), _F32, _F32)
