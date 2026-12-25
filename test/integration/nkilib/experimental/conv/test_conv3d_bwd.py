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

"""Tests for the Conv3D backward kernel (dx, dw, db) using UnitTestFramework."""

from typing import final

import nki.language as nl
import numpy as np
import pytest
import torch
from nkilib.experimental.conv.conv3d_bwd import conv3d_bwd
from nkilib.experimental.conv.conv3d_bwd_torch import conv3d_bwd_torch_ref

from test.integration.nkilib.utils.tensor_generators import gaussian_tensor_generator
from test.utils.common_dataclasses import CompilerArgs, Platforms
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper


def conv3d_bwd_torch_ref_fp64(
    dy: torch.Tensor,
    x_in: torch.Tensor,
    filters: torch.Tensor,
    stride: tuple[int, int, int] = (1, 1, 1),
    padding: tuple[int, int, int, int, int, int] = (0, 0, 0, 0, 0, 0),
    dilation: tuple[int, int, int] = (1, 1, 1),
    compute_dx: bool = True,
    compute_dw: bool = True,
    compute_db: bool = True,
) -> dict[str, torch.Tensor]:
    """conv3d_bwd_torch_ref computed in fp64 and returned as fp32.

    dw sums over every output position of every image (millions of terms at the large shapes). An fp32 golden
    accumulated that way is less accurate than the fp32 tolerance, so compute the reference in fp64.
    """
    out = conv3d_bwd_torch_ref(
        dy.double(), x_in.double(), filters.double(), stride, padding, dilation, compute_dx, compute_dw, compute_db
    )
    return {k: v.float() for k, v in out.items()}


def _out_dim(in_size, k, stride, pad_lo, pad_hi, dil):
    return (in_size + pad_lo + pad_hi - dil * (k - 1) - 1) // stride + 1


def generate_conv3d_bwd_inputs(
    batch: int,
    in_channels: int,
    out_channels: int,
    depth: int,
    height: int,
    width: int,
    filter_d: int,
    filter_h: int,
    filter_w: int,
    stride_d: int,
    stride_h: int,
    stride_w: int,
    pad_d_left: int,
    pad_d_right: int,
    pad_h_top: int,
    pad_h_bottom: int,
    pad_w_left: int,
    pad_w_right: int,
    dilation_d: int,
    dilation_h: int,
    dilation_w: int,
    compute_dx: bool,
    compute_dw: bool,
    compute_db: bool,
    dtype,
):
    """
    Generate kernel inputs for a conv3d_bwd call.

    Produces a forward input x_in [B, C_in, D, H, W], forward filters
    [K_d, K_h, K_w, C_in, C_out], and an output gradient dy
    [B, C_out, D_out, H_out, W_out] with 6-value asymmetric padding.
    """
    np.random.seed(42)
    generate_tensor = gaussian_tensor_generator()

    D_out = _out_dim(depth, filter_d, stride_d, pad_d_left, pad_d_right, dilation_d)
    H_out = _out_dim(height, filter_h, stride_h, pad_h_top, pad_h_bottom, dilation_h)
    W_out = _out_dim(width, filter_w, stride_w, pad_w_left, pad_w_right, dilation_w)

    x_in = generate_tensor(name="x_in", shape=(batch, in_channels, depth, height, width), dtype=dtype)
    filters = generate_tensor(
        name="filters",
        shape=(filter_d, filter_h, filter_w, in_channels, out_channels),
        dtype=dtype,
    )
    dy = generate_tensor(name="dy", shape=(batch, out_channels, D_out, H_out, W_out), dtype=dtype)

    return {
        "dy": dy,
        "x_in": x_in,
        "filters": filters,
        "stride": (stride_d, stride_h, stride_w),
        "padding": (pad_d_left, pad_d_right, pad_h_top, pad_h_bottom, pad_w_left, pad_w_right),
        "dilation": (dilation_d, dilation_h, dilation_w),
        "compute_dx": compute_dx,
        "compute_dw": compute_dw,
        "compute_db": compute_db,
    }


# fmt: off
CONV3D_BWD_PARAM_NAMES = (
    "batch, in_channels, out_channels, depth, height, width, "
    "filter_d, filter_h, filter_w, stride_d, stride_h, stride_w, "
    "pad_d_left, pad_d_right, pad_h_top, pad_h_bottom, pad_w_left, pad_w_right, "
    "dilation_d, dilation_h, dilation_w, compute_dx, compute_dw, compute_db, dtype"
)

# Basic test parameters
CONV3D_BWD_BASIC_PARAMS = [
    # Small
    (1, 16, 32, 4, 8, 8, 3, 3, 3, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, True, True, True, nl.bfloat16),
    (2, 32, 64, 4, 8, 8, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, True, True, True, nl.bfloat16),
    pytest.param(1, 96, 32, 3, 8, 8, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, True, False, False, nl.bfloat16, marks=pytest.mark.fast, id="low_chan_dx_only_32"),
    pytest.param(1, 128, 64, 1, 12, 12, 1, 3, 3, 1, 1, 1, 0, 0, 0, 2, 0, 2, 1, 1, 1, True, True, True, nl.bfloat16, marks=pytest.mark.fast, id="low_chan_dx_combined_64"),
    pytest.param(2, 16, 32, 1, 8, 8, 1, 3, 3, 1, 1, 1, 0, 0, 2, 2, 2, 2, 1, 2, 2, False, True, False, nl.bfloat16, marks=pytest.mark.fast, id="gather_single_tile_batch_shard"),
    pytest.param(7, 16, 32, 1, 7, 7, 1, 3, 3, 1, 1, 1, 0, 0, 2, 2, 2, 2, 1, 2, 2, False, True, False, nl.bfloat16, marks=pytest.mark.slow, id="gather_batch_repl_tail"),
    pytest.param(8, 64, 32, 1, 8, 8, 1, 3, 3, 1, 1, 1, 0, 0, 2, 2, 2, 2, 1, 2, 2, False, True, False, nl.bfloat16, marks=pytest.mark.fast, id="gather_mixed_ci2_co4_repl"),

    # Last input row read by no output, alone in its band: its dx is zero
    pytest.param(1, 2, 2, 1, 17, 2560, 1, 16, 16, 1, 16, 16, 0, 0, 0, 0, 0, 0, 1, 1, 1, True, False, False, nl.bfloat16, marks=pytest.mark.fast, id="dx_only_unused_last_row"),

    # Medium
    (1, 48, 96, 4, 16, 16, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, True, True, True, nl.bfloat16),
    (1, 64, 128, 4, 16, 16, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, True, True, True, nl.bfloat16),
    pytest.param(2, 96, 192, 4, 12, 12, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, True, True, True, nl.bfloat16, marks=pytest.mark.fast),

    # Large
    (1, 128, 256, 4, 16, 32, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, True, True, True, nl.bfloat16),
    (1, 128, 256, 4, 16, 64, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, True, True, True, nl.bfloat16),
    (1, 32, 1024, 21, 7, 3, 3, 3, 3, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, True, True, True, nl.bfloat16),

    # Kernel size
    pytest.param(1, 32, 64, 4, 8, 8, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, True, True, True, nl.bfloat16, marks=pytest.mark.fast),
    (1, 32, 64, 4, 8, 16, 3, 2, 5, 1, 1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 1, True, True, True, nl.bfloat16),
    (1, 32, 64, 8, 8, 16, 5, 3, 3, 1, 1, 1, 2, 2, 1, 1, 1, 1, 1, 1, 1, True, True, True, nl.bfloat16),

    # Stride
    (1, 64, 128, 4, 16, 16, 3, 3, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, True, True, True, nl.bfloat16),
    (1, 64, 128, 4, 16, 16, 3, 3, 3, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, True, True, True, nl.bfloat16),
    pytest.param(1, 64, 128, 8, 16, 16, 3, 3, 3, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, True, True, True, nl.bfloat16, marks=pytest.mark.fast),

    # Dilation
    (1, 32, 64, 8, 16, 16, 3, 3, 3, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, True, True, True, nl.bfloat16),
    (1, 32, 64, 8, 16, 16, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, True, True, True, nl.bfloat16),
    (1, 64, 128, 8, 16, 16, 3, 3, 3, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 1, 1, True, True, True, nl.bfloat16),

    # Padding (asymmetric)
    (1, 32, 64, 4, 8, 8, 3, 3, 3, 1, 1, 1, 0, 2, 0, 2, 0, 2, 1, 1, 1, True, True, True, nl.bfloat16),
    (1, 64, 128, 4, 12, 12, 3, 3, 3, 1, 1, 1, 2, 0, 1, 1, 1, 1, 1, 1, 1, True, True, True, nl.bfloat16),
    (1, 128, 128, 4, 8, 8, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, True, True, True, nl.bfloat16),

    # Batch size
    (1, 64, 128, 4, 8, 8, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, True, True, True, nl.bfloat16),
    (2, 64, 128, 4, 8, 8, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, True, True, True, nl.bfloat16),
    (4, 32, 64, 4, 8, 8, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, True, True, True, nl.bfloat16),

    # LNC sharding
    (1, 16, 32, 4, 8, 8, 3, 3, 3, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, True, True, True, nl.bfloat16),
    (1, 128, 256, 4, 16, 32, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, True, True, True, nl.bfloat16),
    (2, 96, 192, 4, 12, 12, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, True, True, True, nl.bfloat16),

    # float32
    pytest.param(1, 16, 32, 4, 8, 8, 3, 3, 3, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, True, True, True, nl.float32, marks=pytest.mark.fast),
    pytest.param(1, 128, 256, 4, 16, 128, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, True, True, True, nl.float32),

    # Stride and dilation on all 3 dimensions
    (1, 128, 128, 16, 32, 64, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, True, True, True, nl.bfloat16),

    # Large spatial with DH group crossing depth boundary
    (1, 128, 128, 8, 42, 10, 3, 3, 3, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, True, True, True, nl.bfloat16),
    (1, 256, 256, 8, 80, 10, 3, 3, 3, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, True, True, True, nl.bfloat16),

    # Subset selection (gradient masking)
    pytest.param(1, 16, 32, 4, 8, 8, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, False, True, False, nl.bfloat16, marks=pytest.mark.fast),
    pytest.param(2, 16, 32, 4, 8, 8, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, False, False, True, nl.bfloat16, marks=pytest.mark.fast),

    # One output depth plane, but depth still matters (col2im path)
    pytest.param(1, 2, 130, 1, 4, 4, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, True, False, False, nl.float32, marks=pytest.mark.fast, id="col2im_one_frame_depth_pad"),
    pytest.param(1, 2, 130, 2, 4, 4, 2, 2, 2, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, True, False, False, nl.float32, marks=pytest.mark.fast, id="col2im_two_frames_one_out_plane"),
    pytest.param(1, 2, 3, 1, 5, 5, 3, 3, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, True, False, False, nl.float32, marks=pytest.mark.fast, id="col2im_one_frame_depth_pad_stride2"),

    pytest.param(64, 128, 64, 1, 64, 64, 1, 3, 3, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, True, True, False, nl.bfloat16, marks=pytest.mark.slow),

    # dx through the 2D GEMM path with dilation and asymmetric padding
    (1, 32, 128, 1, 16, 16, 1, 3, 3, 1, 1, 1, 0, 0, 1, 3, 2, 1, 1, 2, 3, True, False, False, nl.bfloat16),
]

# Large vision benchmark workloads
CONV3D_LARGE_VISION_PARAMS = [
    pytest.param(6, 32, 32, 1, 432, 768, 1, 3, 3, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, True, True, False, nl.bfloat16, marks=pytest.mark.slow, id="gather_large_vision_432x768"),
    pytest.param(6, 64, 64, 1, 216, 384, 1, 3, 3, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, True, True, False, nl.bfloat16, marks=pytest.mark.slow),
    pytest.param(6, 128, 128, 1, 108, 192, 1, 3, 3, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, True, True, False, nl.bfloat16, marks=pytest.mark.slow),
    pytest.param(6, 256, 256, 1, 54, 96, 1, 3, 3, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, True, True, False, nl.bfloat16, marks=pytest.mark.slow),

    # Same four shapes at batch 8. B=6 over two LNC programs gives 3 batch rows each, which does not
    # fill the batch replication factor of 4 that C_in <= 32 uses; B=8 gives 4 and does. Cost should
    # therefore scale no worse than 8/6, so any config exceeding that is doing something extra.
    pytest.param(8, 32, 32, 1, 432, 768, 1, 3, 3, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, True, True, False, nl.bfloat16, marks=pytest.mark.slow, id="gather_large_vision_b8_432x768"),
    pytest.param(8, 64, 64, 1, 216, 384, 1, 3, 3, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, True, True, False, nl.bfloat16, marks=pytest.mark.slow, id="gather_large_vision_b8_216x384"),
    pytest.param(8, 128, 128, 1, 108, 192, 1, 3, 3, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, True, True, False, nl.bfloat16, marks=pytest.mark.slow, id="gather_large_vision_b8_108x192"),
    pytest.param(8, 256, 256, 1, 54, 96, 1, 3, 3, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, True, True, False, nl.bfloat16, marks=pytest.mark.slow, id="gather_large_vision_b8_54x96"),
]

# ResNet-50 backward configs
CONV3D_BWD_RESNET50_PARAMS = [
    # B, C_in, C_out, D,   H,   W, K_d, K_h, K_w, s_d, s_h, s_w, pd_lo, pd_hi, ph_lo, ph_hi, pw_lo, pw_hi, dil_d, dil_h, dil_w, dx, dw, db, dtype
    (2, 3, 64, 1, 224, 224, 1, 7, 7, 1, 2, 2, 0, 0, 3, 3, 3, 3, 1, 1, 1, True, True, True, nl.bfloat16),  # [ 0] 1x conv1 (stem 7x7) — B=4, target 267us
    (2, 64, 64, 1, 56, 56, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, True, True, True, nl.bfloat16),  # [ 1] 1x layer1.0.conv1
    (2, 64, 64, 1, 56, 56, 1, 3, 3, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, True, True, True, nl.bfloat16),  # [ 2] 3x layer1.*.conv2
    (2, 64, 256, 1, 56, 56, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, True, True, True, nl.bfloat16),  # [ 3] 4x layer1.*.conv3
    (2, 256, 64, 1, 56, 56, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, True, True, True, nl.bfloat16),  # [ 4] 2x layer1.1+.conv1
    (2, 256, 128, 1, 56, 56, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, True, True, True, nl.bfloat16),  # [ 5] 1x layer2.0    .conv1
    (2, 128, 128, 1, 56, 56, 1, 3, 3, 1, 2, 2, 0, 0, 1, 1, 1, 1, 1, 1, 1, True, True, True, nl.bfloat16),  # [ 6] 1x layer2.0.conv2 (stride2)
    (2, 128, 512, 1, 28, 28, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, True, True, True, nl.bfloat16),  # [ 7] 4x layer2.*.conv3
    (2, 256, 512, 1, 56, 56, 1, 1, 1, 1, 2, 2, 0, 0, 0, 0, 0, 0, 1, 1, 1, True, True, True, nl.bfloat16),  # [ 8] 1x layer2.0.downsample.0
    (2, 512, 128, 1, 28, 28, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, True, True, True, nl.bfloat16),  # [ 9] 3x layer2.1+.conv1
    (2, 128, 128, 1, 28, 28, 1, 3, 3, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, True, True, True, nl.bfloat16),  # [10] 3x layer2.1+.conv2
    (2, 512, 256, 1, 28, 28, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, True, True, True, nl.bfloat16),  # [11] 1x layer3.0.conv1
    (2, 256, 256, 1, 28, 28, 1, 3, 3, 1, 2, 2, 0, 0, 1, 1, 1, 1, 1, 1, 1, True, True, True, nl.bfloat16),  # [12] 1x layer3.0.conv2 (stride2)
    (2, 256, 1024, 1, 14, 14, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, True, True, True, nl.bfloat16),  # [13] 6x layer3.*.conv3
    (2, 512, 1024, 1, 28, 28, 1, 1, 1, 1, 2, 2, 0, 0, 0, 0, 0, 0, 1, 1, 1, True, True, True, nl.bfloat16),  # [14] 1x layer3.0.downsample.0
    (2, 1024, 256, 1, 14, 14, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, True, True, True, nl.bfloat16),  # [15] 5x layer3.1+.conv1
    (2, 256, 256, 1, 14, 14, 1, 3, 3, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, True, True, True, nl.bfloat16),  # [16] 5x layer3.1+.conv2
    (2, 1024, 512, 1, 14, 14, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, True, True, True, nl.bfloat16),  # [17] 1x layer4.0.conv1
    (2, 512, 512, 1, 14, 14, 1, 3, 3, 1, 2, 2, 0, 0, 1, 1, 1, 1, 1, 1, 1, True, True, True, nl.bfloat16),  # [18] 1x layer4.0.conv2 (stride2)
    (2, 512, 2048, 1, 7, 7, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, True, True, True, nl.bfloat16),  # [19] 3x layer4.*.conv3
    (2, 1024, 2048, 1, 14, 14, 1, 1, 1, 1, 2, 2, 0, 0, 0, 0, 0, 0, 1, 1, 1, True, True, True, nl.bfloat16),  # [20] 1x layer4.0.downsample.0
    (2, 2048, 512, 1, 7, 7, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, True, True, True, nl.bfloat16),  # [21] 2x layer4.1+.conv1
    (2, 512, 512, 1, 7, 7, 1, 3, 3, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, True, True, True, nl.bfloat16),  # [22] 2x layer4.1+.conv2
]


# Coverage beyond bf16: float32 at ResNet-50 and large-plane shapes, the strided 1x1 shapes in both
# dtypes, and cases that each exercise one path of the strided 1x1 planners. The kernel takes
# different code paths for 4-byte dtypes and its SBUF tiling scales with dtype size, so bf16
# coverage does not imply fp32 compiles or fits. The extra trailing field is logical_nc_config
# (None = platform default). Ids are given only where a case exercises a specific edge.
CONV3D_BWD_FP32_PARAM_NAMES = CONV3D_BWD_PARAM_NAMES + ", logical_nc_config"

_F32, _BF16 = nl.float32, nl.bfloat16
_DXDW, _DX, _DW, _DXDB = (True, True, False), (True, False, False), (False, True, False), (True, False, True)


def _shape(b, c_in, c_out, dhw, k=(1, 1, 1), s=(1, 1, 1), p=(0, 0, 0, 0, 0, 0), grads=_DXDW):
    """Positional test values (dtype excluded) for one conv3d_bwd configuration."""
    return (b, c_in, c_out, *dhw, *k, *s, *p, 1, 1, 1, *grads)


def _param(values, dtype, logical_nc_config=None, marks=(), test_id=None):
    return pytest.param(*values, dtype, logical_nc_config, marks=list(marks), id=test_id)


def _pw_s2(b, c_in, c_out, h, w, grads=_DXDW):
    """1x1 stride-2 (ResNet downsample shortcut) shape."""
    return _shape(b, c_in, c_out, (1, h, w), s=(1, 2, 2), grads=grads)


_K3, _P1 = (1, 3, 3), (0, 0, 1, 1, 1, 1)
_SLOW = (pytest.mark.slow,)
_FAST = (pytest.mark.fast,)

# Strided 1x1 shapes, each run in float32 and as a bfloat16 control so dtype-size failures can be
# told apart from geometry failures. B=2 at the 224 resolution comes from the ResNet-50 list.
_PW_STRIDED_SHAPES = [
    (_pw_s2(1, 256, 512, 56, 56), ()),
    (_pw_s2(1, 512, 1024, 28, 28), ()),
    (_pw_s2(1, 1024, 2048, 14, 14), ()),
    (_pw_s2(6, 256, 512, 56, 56), ()),
    (_pw_s2(6, 512, 1024, 28, 28), ()),
    (_pw_s2(6, 1024, 2048, 14, 14), ()),
    (_pw_s2(6, 512, 1024, 54, 96), _SLOW),
    (_pw_s2(1, 256, 512, 108, 192), ()),
    (_pw_s2(6, 256, 512, 108, 192), _SLOW),
    # dx and dw on their own (only dx+dw can share dy, so these take the per-gradient paths).
    (_pw_s2(6, 256, 512, 56, 56, _DX), ()),
    (_pw_s2(6, 1024, 2048, 14, 14, _DX), ()),
    (_pw_s2(6, 256, 512, 108, 192, _DX), ()),
    (_pw_s2(6, 512, 1024, 54, 96, _DX), ()),
    (_pw_s2(6, 1024, 2048, 27, 48, _DX), ()),
    (_pw_s2(1, 256, 512, 108, 192, _DX), ()),
    (_pw_s2(6, 256, 512, 56, 56, _DW), ()),
    (_pw_s2(6, 1024, 2048, 14, 14, _DW), ()),
    (_pw_s2(6, 256, 512, 108, 192, _DW), ()),
    (_pw_s2(6, 512, 1024, 54, 96, _DW), ()),
    (_pw_s2(6, 1024, 2048, 27, 48, _DW), ()),
    (_pw_s2(1, 256, 512, 108, 192, _DW), ()),
]

CONV3D_BWD_FP32_PARAMS = (
    [_param(values[:-1], _F32) for values in CONV3D_BWD_RESNET50_PARAMS]
    + [
        _param(_shape(6, 32, 32, (1, 432, 768), _K3, p=_P1), _F32, marks=_SLOW, test_id="fp32_large_vision_432x768"),
        _param(_pw_s2(6, 1024, 2048, 27, 48), _F32, marks=_SLOW, test_id="fp32_pointwise_strided_multi_batch_stage_index"),
        _param(_shape(4, 3, 64, (1, 432, 768), (1, 7, 7), (1, 2, 2), (0, 0, 3, 3, 3, 3)), _F32, marks=_SLOW, test_id="fp32_col2im_k7_stride2_band_halo"),
        _param(_shape(4, 64, 64, (1, 108, 192), _K3, p=_P1), _F32, marks=_SLOW, test_id="fp32_fast_packed_large_plane_sbuf"),
        _param(_shape(4, 64, 128, (1, 108, 192), _K3, (1, 2, 2), _P1), _F32, marks=_SLOW, test_id="fp32_dx_gemm_expand_over_fmax"),
    ]
    # ResNet-50 trunk at B=6 with a 3x432x768 input (dx+dw, no db; the stem is dw only).
    + [
        _param(values, _F32, marks=_SLOW)
        for values in [
            _shape(6, 3, 64, (1, 432, 768), (1, 7, 7), (1, 2, 2), (0, 0, 3, 3, 3, 3), grads=_DW),
            _shape(6, 64, 64, (1, 108, 192)),
            _shape(6, 64, 64, (1, 108, 192), _K3, p=_P1),
            _shape(6, 64, 256, (1, 108, 192)),
            _shape(6, 128, 128, (1, 54, 96), _K3, p=_P1),
            _shape(6, 512, 128, (1, 54, 96)),
            _shape(6, 256, 256, (1, 27, 48), _K3, p=_P1),
            _shape(6, 1024, 256, (1, 27, 48)),
            _shape(6, 512, 512, (1, 27, 48), _K3, (1, 2, 2), _P1),
            _shape(6, 512, 512, (1, 14, 24), _K3, p=_P1),
            _shape(6, 2048, 512, (1, 14, 24)),
            _shape(6, 512, 2048, (1, 14, 24)),
        ]
    ]
    + [_param(values, dtype, marks=marks) for values, marks in _PW_STRIDED_SHAPES for dtype in (_F32, _BF16)]
    # Each case drives one path of the strided 1x1 dx/dw planners that the shapes above do not reach
    # (C_in > 64 keeps 2D stride-2 dx off the GEMM path).
    + [
        _param(_pw_s2(1, 128, 256, 56, 56, _DX), _F32, marks=_FAST, test_id="dx_row_bands"),
        _param(_pw_s2(1, 512, 128, 108, 192, _DW), _F32, marks=_FAST, test_id="dw_row_bands"),
        _param(_pw_s2(48, 512, 512, 14, 14, _DW), _F32, marks=_FAST, test_id="dw_packed_batch_groups"),
        _param(_pw_s2(1, 2048, 4096, 4, 4, _DX), _F32, test_id="dx_weight_groups"),
        _param(_pw_s2(1, 32, 64, 4, 1040), _F32, marks=_FAST, test_id="dx_column_chunks_w_out_gt_512"),
        _param(_shape(1, 32, 64, (4, 34, 34), s=(2, 2, 2)), _F32, marks=_FAST, test_id="dx_depth_gap_zeros"),
        _param(_pw_s2(1, 128, 256, 56, 56, _DXDB), _F32, logical_nc_config=1, marks=_FAST, test_id="dx_folded_db_lnc1"),
        # C_out <= 128: db accumulates across units in the Scalar reduce registers, read out once.
        _param(_pw_s2(2, 256, 128, 56, 56, _DXDB), _F32, marks=_FAST, test_id="dx_folded_db_one_co_tile"),
        _param(_pw_s2(1, 256, 128, 14, 14, _DXDB), _F32, test_id="dx_folded_db_one_co_tile_idle_core"),
        _param(_pw_s2(4, 128, 256, 14, 14, _DX), _F32, marks=_FAST, test_id="dx_whole_image_units"),
        _param(_pw_s2(2, 128, 128, 14, 14, _DW), _F32, marks=_FAST, test_id="dw_packed_one_batch_group"),
        # BASELINE's all-batches-resident dy does not fit, so the pointwise dw falls back to FUSED.
        _param(_shape(8, 128, 128, (1, 160, 192), grads=(True, True, True)), _BF16, test_id="dw_fused_fallback"),
    ]
    # PHASE_SPLIT dw with W_out = 136 > 128, so the xcol build runs in two width tiles.
    + [_param(_shape(1, 32, 64, (1, 8, 272), _K3, (1, 2, 2), _P1), _F32, marks=_FAST, test_id="dw_phase_split_width_tiles")]
    # B=1 pointwise: a 3D 1x1, and a [1, 128, 1, 100, 100] 1x1 at LNC1 (dx+dw, and db only).
    + [
        _param(_shape(1, 32, 64, (4, 8, 8), grads=(True, True, True)), _F32, marks=_FAST),
        _param(_shape(1, 128, 128, (1, 100, 100)), _F32, logical_nc_config=1),
        _param(_shape(1, 128, 128, (1, 100, 100), grads=(False, False, True)), _F32, logical_nc_config=1),
    ]
)

# fmt: on


@pytest_test_metadata(name="Conv3DBwd")
@pytest_marks(["conv", "conv3d", "conv3d_bwd"])
@final
class TestConv3DBwdKernel:
    """Test class for the Conv3D backward kernel validation using UnitTestFramework."""

    def _run_conv3d_bwd(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        batch: int,
        in_channels: int,
        out_channels: int,
        depth: int,
        height: int,
        width: int,
        filter_d: int,
        filter_h: int,
        filter_w: int,
        stride_d: int,
        stride_h: int,
        stride_w: int,
        pad_d_left: int,
        pad_d_right: int,
        pad_h_top: int,
        pad_h_bottom: int,
        pad_w_left: int,
        pad_w_right: int,
        dilation_d: int,
        dilation_h: int,
        dilation_w: int,
        compute_dx: bool,
        compute_dw: bool,
        compute_db: bool,
        dtype,
        logical_nc_config: int | None = None,
    ) -> None:
        """Run a conv3d_bwd kernel test against a torch.autograd reference."""

        def input_generator(test_config):
            return generate_conv3d_bwd_inputs(
                batch=batch,
                in_channels=in_channels,
                out_channels=out_channels,
                depth=depth,
                height=height,
                width=width,
                filter_d=filter_d,
                filter_h=filter_h,
                filter_w=filter_w,
                stride_d=stride_d,
                stride_h=stride_h,
                stride_w=stride_w,
                pad_d_left=pad_d_left,
                pad_d_right=pad_d_right,
                pad_h_top=pad_h_top,
                pad_h_bottom=pad_h_bottom,
                pad_w_left=pad_w_left,
                pad_w_right=pad_w_right,
                dilation_d=dilation_d,
                dilation_h=dilation_h,
                dilation_w=dilation_w,
                compute_dx=compute_dx,
                compute_dw=compute_dw,
                compute_db=compute_db,
                dtype=dtype,
            )

        def output_tensors(kernel_input):
            outputs = {}
            if compute_dx:
                outputs["dx"] = np.zeros((batch, in_channels, depth, height, width), dtype=dtype)
            if compute_dw:
                outputs["dw"] = np.zeros((filter_d, filter_h, filter_w, in_channels, out_channels), dtype=dtype)
            if compute_db:
                outputs["db"] = np.zeros((out_channels,), dtype=dtype)
            return outputs

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=conv3d_bwd,
            torch_ref=torch_ref_wrapper(conv3d_bwd_torch_ref_fp64),
            kernel_input_generator=input_generator,
            output_tensor_descriptor=output_tensors,
        )

        rtol = 1e-2 if dtype == nl.bfloat16 else 1e-5
        atol = 1e-2 if dtype == nl.bfloat16 else 1e-5

        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(platform_target=platform_target, logical_nc_config=logical_nc_config),
            rtol=rtol,
            atol=atol,
        )

    @pytest.mark.parametrize(CONV3D_BWD_PARAM_NAMES, CONV3D_BWD_BASIC_PARAMS)
    def test_conv3d_bwd_basic(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        batch: int,
        in_channels: int,
        out_channels: int,
        depth: int,
        height: int,
        width: int,
        filter_d: int,
        filter_h: int,
        filter_w: int,
        stride_d: int,
        stride_h: int,
        stride_w: int,
        pad_d_left: int,
        pad_d_right: int,
        pad_h_top: int,
        pad_h_bottom: int,
        pad_w_left: int,
        pad_w_right: int,
        dilation_d: int,
        dilation_h: int,
        dilation_w: int,
        compute_dx: bool,
        compute_dw: bool,
        compute_db: bool,
        dtype,
    ) -> None:
        """Run conv3d_bwd over the basic tests."""
        self._run_conv3d_bwd(
            test_manager,
            platform_target,
            batch,
            in_channels,
            out_channels,
            depth,
            height,
            width,
            filter_d,
            filter_h,
            filter_w,
            stride_d,
            stride_h,
            stride_w,
            pad_d_left,
            pad_d_right,
            pad_h_top,
            pad_h_bottom,
            pad_w_left,
            pad_w_right,
            dilation_d,
            dilation_h,
            dilation_w,
            compute_dx,
            compute_dw,
            compute_db,
            dtype,
        )

    @pytest.mark.parametrize(CONV3D_BWD_PARAM_NAMES, CONV3D_LARGE_VISION_PARAMS)
    def test_conv3d_bwd_large_vision(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        batch: int,
        in_channels: int,
        out_channels: int,
        depth: int,
        height: int,
        width: int,
        filter_d: int,
        filter_h: int,
        filter_w: int,
        stride_d: int,
        stride_h: int,
        stride_w: int,
        pad_d_left: int,
        pad_d_right: int,
        pad_h_top: int,
        pad_h_bottom: int,
        pad_w_left: int,
        pad_w_right: int,
        dilation_d: int,
        dilation_h: int,
        dilation_w: int,
        compute_dx: bool,
        compute_dw: bool,
        compute_db: bool,
        dtype,
    ) -> None:
        """Run conv3d_bwd over the large vision benchmark workloads."""
        self._run_conv3d_bwd(
            test_manager,
            platform_target,
            batch,
            in_channels,
            out_channels,
            depth,
            height,
            width,
            filter_d,
            filter_h,
            filter_w,
            stride_d,
            stride_h,
            stride_w,
            pad_d_left,
            pad_d_right,
            pad_h_top,
            pad_h_bottom,
            pad_w_left,
            pad_w_right,
            dilation_d,
            dilation_h,
            dilation_w,
            compute_dx,
            compute_dw,
            compute_db,
            dtype,
        )

    @pytest.mark.parametrize(CONV3D_BWD_PARAM_NAMES, CONV3D_BWD_RESNET50_PARAMS)
    def test_conv3d_bwd_resnet50(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        batch: int,
        in_channels: int,
        out_channels: int,
        depth: int,
        height: int,
        width: int,
        filter_d: int,
        filter_h: int,
        filter_w: int,
        stride_d: int,
        stride_h: int,
        stride_w: int,
        pad_d_left: int,
        pad_d_right: int,
        pad_h_top: int,
        pad_h_bottom: int,
        pad_w_left: int,
        pad_w_right: int,
        dilation_d: int,
        dilation_h: int,
        dilation_w: int,
        compute_dx: bool,
        compute_dw: bool,
        compute_db: bool,
        dtype,
    ) -> None:
        """Run conv3d_bwd over every distinct ResNet-50 conv config."""
        self._run_conv3d_bwd(
            test_manager,
            platform_target,
            batch,
            in_channels,
            out_channels,
            depth,
            height,
            width,
            filter_d,
            filter_h,
            filter_w,
            stride_d,
            stride_h,
            stride_w,
            pad_d_left,
            pad_d_right,
            pad_h_top,
            pad_h_bottom,
            pad_w_left,
            pad_w_right,
            dilation_d,
            dilation_h,
            dilation_w,
            compute_dx,
            compute_dw,
            compute_db,
            dtype,
        )

    @pytest.mark.parametrize(CONV3D_BWD_FP32_PARAM_NAMES, CONV3D_BWD_FP32_PARAMS)
    def test_conv3d_bwd_fp32(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        batch: int,
        in_channels: int,
        out_channels: int,
        depth: int,
        height: int,
        width: int,
        filter_d: int,
        filter_h: int,
        filter_w: int,
        stride_d: int,
        stride_h: int,
        stride_w: int,
        pad_d_left: int,
        pad_d_right: int,
        pad_h_top: int,
        pad_h_bottom: int,
        pad_w_left: int,
        pad_w_right: int,
        dilation_d: int,
        dilation_h: int,
        dilation_w: int,
        compute_dx: bool,
        compute_dw: bool,
        compute_db: bool,
        dtype,
        logical_nc_config: int | None,
    ) -> None:
        """Run conv3d_bwd in float32 at ResNet-50 and large-vision shapes."""
        self._run_conv3d_bwd(
            test_manager,
            platform_target,
            batch,
            in_channels,
            out_channels,
            depth,
            height,
            width,
            filter_d,
            filter_h,
            filter_w,
            stride_d,
            stride_h,
            stride_w,
            pad_d_left,
            pad_d_right,
            pad_h_top,
            pad_h_bottom,
            pad_w_left,
            pad_w_right,
            dilation_d,
            dilation_h,
            dilation_w,
            compute_dx,
            compute_dw,
            compute_db,
            dtype,
            logical_nc_config=logical_nc_config,
        )
