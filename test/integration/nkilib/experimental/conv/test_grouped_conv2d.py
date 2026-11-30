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

"""Tests for the grouped_conv2d kernel (grouped and depthwise 2D convolutions) using UnitTestFramework."""

from typing import Any, Optional, final

import nki.language as nl
import numpy as np
import pytest
from nkilib.core.utils.common_types import ActFnType
from nkilib.experimental.conv.grouped_conv2d import grouped_conv2d
from nkilib.experimental.conv.grouped_conv2d_torch import grouped_conv2d_torch_ref

from test.integration.nkilib.utils.tensor_generators import gaussian_tensor_generator
from test.utils.common_dataclasses import CompilerArgs, Platforms
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

# The kernel targets trn2 and rejects every other target while tracing.
_UNSUPPORTED_PLATFORMS = [platform for platform in Platforms if platform != Platforms.TRN2]

GROUPED_CONV2D_PARAM_NAMES = (
    "batch, in_channels, out_channels, height, width, filter_h, filter_w, stride_h, stride_w, "
    "pad_h_top, pad_h_bottom, pad_w_left, pad_w_right, dilation_h, dilation_w, use_bias, activation_fn, dtype, groups"
)
# Grouped and depthwise layers: MobileNet / EfficientNet depthwise 3 x 3 and 5 x 5 at stride 1 and 2, ConvNeXt 7 x 7
# with GELU, RepLKNet 31 x 31, ResNeXt groups of 8 channels, channel multipliers, small planes with many channels
# (the whole-plane diagonal path, as in YOLO26 / SANA heads), 1-D sequence convolutions as H = 1 images (the one-row
# diagonal path: Mamba, Hyena, Conformer), dilation, asymmetric padding and K_h != K_w with stride_h != stride_w.
# test_grouped_conv2d_plan.py pins the path of every stride-1 depthwise layer below (_GROUPED_PATHS).
# fmt: off
GROUPED_CONV2D_PARAMS = [
    # banded path: depthwise, grouped and channel-multiplier layers, stride 2, dilation, tall and wide images, no
    # padding, K_h != K_w, and 8 channels per group
    pytest.param(2, 8, 8, 30, 30, 7, 7, 1, 1, 3, 3, 3, 3, 1, 1, False, None, nl.bfloat16, 8, marks=pytest.mark.fast),
    pytest.param(2, 32, 32, 20, 20, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, True, None, nl.float32, 4, marks=pytest.mark.fast),
    pytest.param(1, 64, 64, 16, 16, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, False, ActFnType.ReLU, nl.bfloat16, 8, marks=pytest.mark.fast),
    (1, 64, 64, 14, 14, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, True, ActFnType.GELU_Tanh_Approx, nl.bfloat16, 8),
    (2, 48, 48, 21, 21, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1, True, None, nl.float32, 48),
    (2, 16, 16, 21, 21, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1, True, None, nl.float32, 16),
    (2, 6, 6, 17, 19, 3, 3, 2, 2, 0, 0, 0, 0, 1, 1, False, None, nl.float32, 6),
    (2, 8, 8, 24, 24, 3, 3, 1, 1, 2, 2, 2, 2, 2, 2, False, None, nl.float32, 8),
    (2, 8, 16, 18, 18, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, True, None, nl.float32, 8),
    (1, 16, 32, 12, 12, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, True, None, nl.bfloat16, 16),
    (1, 4, 4, 300, 40, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, False, None, nl.float32, 4),
    (1, 4, 4, 12, 700, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, True, None, nl.float32, 4),
    (1, 4, 4, 40, 40, 31, 31, 1, 1, 15, 15, 15, 15, 1, 1, False, None, nl.float32, 4),
    (2, 64, 64, 12, 30, 3, 5, 1, 1, 1, 1, 2, 2, 1, 1, True, ActFnType.SiLU, nl.bfloat16, 8),
    (1, 256, 256, 56, 56, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, False, None, nl.bfloat16, 32),
    # 31 x 31 with several images per pass and many packs, in fp32 (gathered stationaries read early without the
    # copy that works around NCC-10375)
    (4, 128, 128, 56, 56, 31, 31, 1, 1, 15, 15, 15, 15, 1, 1, False, None, nl.float32, 128),
    (4, 128, 128, 56, 56, 31, 31, 1, 1, 15, 15, 15, 15, 1, 1, False, None, nl.bfloat16, 128),
    # stride 2 on one axis, K_h != K_w
    (2, 12, 12, 19, 22, 3, 3, 2, 1, 1, 1, 1, 1, 1, 1, True, None, nl.float32, 12),
    (1, 32, 32, 17, 40, 5, 3, 2, 1, 2, 2, 1, 1, 1, 1, True, ActFnType.SiLU, nl.bfloat16, 4),
    # 3 x 1 filters without padding: the input tile has no filter-column reach past its image segments
    pytest.param(2, 32, 32, 16, 16, 3, 1, 1, 1, 0, 0, 0, 0, 1, 1, True, None, nl.float32, 8, id="filter_3x1"),
    # one output row per block (128 output channels per group) and 3 rows of padding above and below: the first
    # and last blocks lie wholly in the padding
    pytest.param(1, 128, 512, 8, 8, 3, 3, 1, 1, 3, 3, 1, 1, 1, 1, False, None, nl.float32, 4, id="block_in_padding"),
    # whole-plane diagonal path (stride-1 depthwise layers with small planes): every dtype, GELU, Swish and ReLU,
    # asymmetric padding and none, dilation, channel runs that wrap to the next image, a partial last pass, odd and
    # rectangular shapes
    (3, 24, 24, 28, 28, 5, 5, 1, 1, 2, 2, 2, 2, 1, 1, True, ActFnType.ReLU, nl.bfloat16, 24),
    (2, 6, 6, 17, 19, 3, 3, 1, 1, 0, 0, 0, 0, 1, 1, False, None, nl.float32, 6),
    (2, 32, 32, 20, 20, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, True, None, nl.bfloat16, 32),
    pytest.param(2, 16, 16, 20, 20, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, True, None, nl.float32, 16, marks=pytest.mark.fast),
    (2, 64, 64, 14, 14, 7, 7, 1, 1, 3, 3, 3, 3, 1, 1, True, ActFnType.GELU, nl.bfloat16, 64),
    (2, 32, 32, 16, 24, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, True, ActFnType.GELU, nl.float16, 32),
    # Swish is x * sigmoid(1.702 * x); float16's tolerance is tight enough to tell it from SiLU
    (2, 32, 32, 16, 24, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, True, ActFnType.Swish, nl.float16, 32),
    (2, 256, 256, 16, 16, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, True, None, nl.bfloat16, 256),
    (1, 16, 16, 20, 24, 3, 3, 1, 1, 2, 0, 0, 1, 1, 1, True, None, nl.float32, 16),
    (1, 16, 16, 24, 30, 3, 3, 1, 1, 2, 1, 0, 2, 2, 2, True, None, nl.bfloat16, 16),
    (2, 300, 300, 32, 32, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, True, None, nl.bfloat16, 300),
    (3, 40, 40, 17, 19, 5, 5, 1, 1, 2, 2, 2, 2, 1, 1, True, ActFnType.ReLU, nl.float32, 40),
    (1, 64, 64, 12, 30, 3, 5, 1, 1, 1, 1, 2, 2, 1, 1, True, None, nl.float32, 64),
    (4, 96, 96, 20, 20, 3, 3, 1, 1, 2, 2, 2, 2, 2, 2, False, None, nl.float32, 96),
    (16, 256, 256, 20, 20, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, True, None, nl.bfloat16, 256),
    # 1-D sequence convolutions (H = 1, K_h = 1): the one-row diagonal path
    pytest.param(1, 256, 256, 1, 1000, 1, 3, 1, 1, 0, 0, 2, 0, 1, 1, False, None, nl.float32, 256, marks=pytest.mark.fast),
    (2, 384, 384, 1, 2000, 1, 7, 1, 1, 0, 0, 6, 6, 1, 1, True, None, nl.bfloat16, 384),
    (1, 200, 200, 1, 700, 1, 128, 1, 1, 0, 0, 127, 127, 1, 1, False, None, nl.float32, 200),
    (2, 130, 130, 1, 600, 1, 4, 1, 2, 0, 0, 3, 0, 1, 1, True, ActFnType.SiLU, nl.bfloat16, 130),
    # dilation with stride, both different between H and W
    (2, 16, 16, 21, 23, 3, 3, 2, 1, 2, 2, 1, 1, 2, 1, True, None, nl.float32, 16),
]
# Calls the kernel rejects while tracing: (changes to a depthwise 16-channel 8 x 8 layer, message fragment).
GROUPED_CONV2D_REJECTED_PARAMS = [
    pytest.param({"groups": 3}, "must divide", id="groups_not_dividing"),
    pytest.param({"in_channels": 258, "out_channels": 258, "groups": 2}, "at most 128 channels per group", id="wide_groups"),
    pytest.param({"dilation_h": 0}, "dilation must be >= 1", id="dilation"),
    pytest.param({"activation_fn": ActFnType.SquaredReLU}, "SquaredReLU", id="squared_relu"),
    pytest.param({"bias_shape": (16, 1)}, "bias must be", id="bias_shape"),
]
# fmt: on

# The depthwise layer the rejection tests change one option of (keyword arguments of _run_grouped_conv2d_test).
_BASE_LAYER: dict[str, Any] = {
    "batch": 1,
    "in_channels": 16,
    "out_channels": 16,
    "height": 8,
    "width": 8,
    "filter_h": 3,
    "filter_w": 3,
    "stride_h": 1,
    "stride_w": 1,
    "pad_h_top": 1,
    "pad_h_bottom": 1,
    "pad_w_left": 1,
    "pad_w_right": 1,
    "dilation_h": 1,
    "dilation_w": 1,
    "use_bias": True,
    "activation_fn": None,
    "dtype": nl.bfloat16,
    "groups": 16,
}


@pytest_test_metadata(name="GroupedConv2D")
@pytest_marks(["conv", "grouped_conv2d"])
@final
class TestGroupedConv2DKernel:
    @pytest.mark.platforms(exclude=_UNSUPPORTED_PLATFORMS)
    @pytest.mark.parametrize(GROUPED_CONV2D_PARAM_NAMES, GROUPED_CONV2D_PARAMS)
    def test_grouped_conv2d(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        batch: int,
        in_channels: int,
        out_channels: int,
        height: int,
        width: int,
        filter_h: int,
        filter_w: int,
        stride_h: int,
        stride_w: int,
        pad_h_top: int,
        pad_h_bottom: int,
        pad_w_left: int,
        pad_w_right: int,
        dilation_h: int,
        dilation_w: int,
        use_bias: bool,
        activation_fn: Optional[ActFnType],
        dtype,
        groups: int,
    ) -> None:
        """Grouped and depthwise layers on the banded, whole-plane and one-row paths against torch conv2d(groups)."""
        self._run_grouped_conv2d_test(
            test_manager=test_manager,
            platform_target=platform_target,
            batch=batch,
            in_channels=in_channels,
            out_channels=out_channels,
            height=height,
            width=width,
            filter_h=filter_h,
            filter_w=filter_w,
            stride_h=stride_h,
            stride_w=stride_w,
            pad_h_top=pad_h_top,
            pad_h_bottom=pad_h_bottom,
            pad_w_left=pad_w_left,
            pad_w_right=pad_w_right,
            dilation_h=dilation_h,
            dilation_w=dilation_w,
            use_bias=use_bias,
            activation_fn=activation_fn,
            dtype=dtype,
            groups=groups,
        )

    @pytest.mark.fast
    @pytest.mark.platforms(exclude=_UNSUPPORTED_PLATFORMS)
    @pytest.mark.parametrize("changes, error_match", GROUPED_CONV2D_REJECTED_PARAMS)
    def test_grouped_conv2d_rejects(
        self, test_manager: Orchestrator, platform_target: Platforms, changes: dict, error_match: str
    ) -> None:
        """
        Calls the kernel does not support (groups that do not divide the channels, more than 128 channels per group,
        zero dilation, SquaredReLU, a bias other than [C_out]) are rejected while tracing, which the test framework
        re-raises wrapped in a CompilationException, so this matches on the message.
        """
        with pytest.raises(Exception, match=error_match):
            self._run_grouped_conv2d_test(
                test_manager=test_manager, platform_target=platform_target, **{**_BASE_LAYER, **changes}
            )

    @pytest.mark.fast
    @pytest.mark.platforms(exclude=[Platforms.TRN2])
    def test_grouped_conv2d_rejects_other_targets(self, test_manager: Orchestrator, platform_target: Platforms) -> None:
        """The kernel targets trn2; any other target is rejected while tracing."""
        with pytest.raises(Exception, match="supports trn2"):
            self._run_grouped_conv2d_test(test_manager=test_manager, platform_target=platform_target, **_BASE_LAYER)

    def _run_grouped_conv2d_test(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        batch: int,
        in_channels: int,
        out_channels: int,
        height: int,
        width: int,
        filter_h: int,
        filter_w: int,
        stride_h: int,
        stride_w: int,
        pad_h_top: int,
        pad_h_bottom: int,
        pad_w_left: int,
        pad_w_right: int,
        dilation_h: int,
        dilation_w: int,
        use_bias: bool,
        activation_fn: Optional[ActFnType],
        dtype,
        groups: int,
        bias_shape: Optional[tuple[int, ...]] = None,
    ) -> None:
        """
        Run one grouped_conv2d call against grouped_conv2d_torch_ref with UnitTestFramework.

        Args:
            test_manager: Test orchestrator for kernel execution
            platform_target: Target to compile and run for
            batch, in_channels, out_channels, height, width: B, C_in, C_out, H, W
            filter_h, filter_w: K_h, K_w
            stride_h, stride_w, pad_h_top, pad_h_bottom, pad_w_left, pad_w_right, dilation_h, dilation_w: the
                convolution's stride, zero padding and dilation
            use_bias: Whether to pass a bias
            activation_fn: Activation function to apply (or None)
            dtype: Data type of the input, filters, bias and output
            groups: Number of channel groups
            bias_shape: Shape of the generated bias (default [C_out])
        """
        H_out = (height + pad_h_top + pad_h_bottom - dilation_h * (filter_h - 1) - 1) // stride_h + 1
        W_out = (width + pad_w_left + pad_w_right - dilation_w * (filter_w - 1) - 1) // stride_w + 1

        def input_generator(test_config):
            generate_tensor = gaussian_tensor_generator()
            x_in = generate_tensor(name="x_in", shape=(batch, in_channels, height, width), dtype=dtype)
            filters = generate_tensor(
                name="filters", shape=(filter_h, filter_w, in_channels // groups, out_channels), dtype=dtype
            )
            bias = generate_tensor(name="bias", shape=bias_shape or (out_channels,), dtype=dtype) if use_bias else None
            return {
                "x_in": x_in,
                "filters": filters,
                "groups": groups,
                "bias": bias,
                "stride": (stride_h, stride_w),
                "padding": (pad_h_top, pad_h_bottom, pad_w_left, pad_w_right),
                "dilation": (dilation_h, dilation_w),
                "activation_fn": activation_fn,
            }

        def output_tensors(kernel_input):
            return {"out": np.zeros((batch, out_channels, H_out, W_out), dtype=dtype)}

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=grouped_conv2d,
            torch_ref=torch_ref_wrapper(grouped_conv2d_torch_ref),
            kernel_input_generator=input_generator,
            output_tensor_descriptor=output_tensors,
        )
        # bfloat16 / float16 results are rounded once from fp32 PSUM sums.
        tol = 1e-5
        if dtype == nl.bfloat16:
            tol = 1e-2
        elif dtype == nl.float16:
            tol = 2e-3
        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(platform_target=platform_target),
            rtol=tol,
            atol=tol,
        )
