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

"""Grouped and depthwise 2D convolution, torch.nn.functional.conv2d with groups, on the tensor engine."""

from typing import Optional

import nki
import nki.isa as nisa
import nki.language as nl

from ...core.utils.common_types import ActFnType
from ...core.utils.kernel_assert import kernel_assert
from .grouped_conv2d_kernels import _FILTERS_HWIO, _conv2d_grouped_banded_into


@nki.jit
def grouped_conv2d(
    x_in: nl.NkiTensor,
    filters: nl.NkiTensor,
    groups: int,
    bias: Optional[nl.NkiTensor] = None,
    stride: tuple[int, int] = (1, 1),
    padding: tuple[int, int, int, int] = (0, 0, 0, 0),
    dilation: tuple[int, int] = (1, 1),
    activation_fn: Optional[ActFnType] = None,
) -> nl.NkiTensor:
    """
    Grouped and depthwise 2D convolution, y = activation_fn(conv2d(x_in, filters, groups=groups) + bias).

    A grouped layer splits its channels into groups that do not mix, so a mapping that contracts over all of C_in (as
    conv3d does) has almost nothing to contract over: one input channel per output channel for depthwise layers.
    Here every input channel contributes a block of image rows to the contraction rows and every output channel a
    block of output rows to the stationary columns. For each filter column the stationary holds, for every (input,
    output) channel pair of a group, the banded Toeplitz matrix of that filter column (output row r reads input rows
    stride_h * r + dilation_h * k_h), and zeros between groups. Several groups share one pass, and several images sit
    side by side on the free axis, so a pass streams up to 512 output columns. The Toeplitz blocks are built on chip:
    a matmul by a 0/1 block-expansion matrix gives every contraction row the zero-padded filter columns of its input
    channel, and one GpSimd local gather (nc_n_gather) with a fixed index pattern places them on the band, so the
    setup of a pass costs three instructions whatever the filter size. A filter column's horizontal shift is an
    offset into the rows already in SBUF. Stride-1 depthwise layers with small planes and many channels run instead
    with one whole plane per partition and diagonal stationaries when a cost model (_grouped_planes_cheaper) expects
    that to be faster, and one-row depthwise layers (H = 1, K_h = 1) use diagonal stationaries directly.

    Intended Usage Range:
        B: 1-64
        C_in / groups, C_out / groups: 1-128 (fastest below 16; 1 for depthwise layers)
        H, W: 1-4096
        K_h, K_w: 1-31 (K_w up to 512 for one-row inputs, H = 1 and K_h = 1)
        Stride: 1-4 per dimension
        Dilation: 1-8 per dimension

    Dimensions:
        B: Batch size
        C_in, C_out: Input and output channels, both multiples of groups
        H, W: Input height and width
        K_h, K_w: Filter height and width
        H_out: Output height = (H + pad_h_top + pad_h_bottom - dilation_h * (K_h - 1) - 1) // stride_h + 1
        W_out: Output width = (W + pad_w_left + pad_w_right - dilation_w * (K_w - 1) - 1) // stride_w + 1

    Args:
        x_in (nl.NkiTensor): [B, C_in, H, W], input on HBM, float32, bfloat16 or float16.
        filters (nl.NkiTensor): [K_h, K_w, C_in / groups, C_out], filters on HBM in x_in's dtype: the
            torch.nn.Conv2d(groups=groups) weight [C_out, C_in / groups, K_h, K_w] permuted with (2, 3, 1, 0).
            Output channel o belongs to group o // (C_out / groups) and reads its input channels
            (o // (C_out / groups)) * (C_in / groups) + i.
        groups (int): Number of channel groups (C_in for a depthwise layer).
        bias (Optional[nl.NkiTensor]): [C_out], optional bias on HBM in x_in's dtype.
        stride (tuple[int, int]): (stride_h, stride_w).
        padding (tuple[int, int, int, int]): (pad_h_top, pad_h_bottom, pad_w_left, pad_w_right), zeros.
        dilation (tuple[int, int]): (dilation_h, dilation_w).
        activation_fn (Optional[ActFnType]): Optional activation function, applied after the bias.

    Returns:
        y_out (nl.NkiTensor): [B, C_out, H_out, W_out], output on HBM in x_in's dtype.

    Notes:
        - _validate_grouped_conv2d_inputs holds the supported calls; anything else is rejected while tracing.
        - The kernel targets trn2 (NeuronCore-v3): its mapping choices are tuned on trn2, and it has run on trn2
          hardware only.
        - The matmuls run in x_in's dtype and accumulate in fp32 PSUM; the result is rounded once.
        - LNC=2: the (pack, image group, row block) work items are split into two contiguous ranges.

    Pseudocode:
        plan = _plan_grouped_band(...)                   # groups per pass, rows per block, images per pass
        band_idx = fixed gather pattern                   # (channel, row) x (k_w, out channel, out row)
        for pack of groups_per_pass groups:
            V[i, (o, k_w, :)] = zero-padded filter columns of input channel i     # memset + one DMA per group
            rows = expand^T @ V                           # TensorE: every contraction row gets its channel's V
            stat = gather(rows, band_idx)                 # GpSimd: the block-diagonal Toeplitz blocks
            for image group, row block:
                tile[(c, j), image * seg + col] = x_in[image, c, row(j), col - pad_w_left]   (zero outside)
                for chunk of <= 512 output columns:
                    psum = sum over k_w of stat[k_w]^T @ tile[:, chunk * stride_w + k_w * dilation_w]
                    result[:, chunk] = act(psum + bias)
                y_out[image, o, rows, :] = result[(o, r), image * seg_out : + W_out]
    """
    _validate_grouped_conv2d_inputs(x_in, filters, groups, bias, stride, padding, dilation, activation_fn)
    B, _, H, W = x_in.shape
    K_h, K_w, _, C_out = filters.shape
    pad_h_top, pad_h_bottom, pad_w_left, pad_w_right = padding
    H_out = (H + pad_h_top + pad_h_bottom - dilation[0] * (K_h - 1) - 1) // stride[0] + 1
    W_out = (W + pad_w_left + pad_w_right - dilation[1] * (K_w - 1) - 1) // stride[1] + 1
    y_out = nl.ndarray(shape=(B, C_out, H_out, W_out), dtype=x_in.dtype, buffer=nl.shared_hbm)
    _conv2d_grouped_banded_into(
        y_out=y_out,
        x_in=x_in,
        filters=filters,
        bias=bias,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups,
        activation_fn=activation_fn,
        filter_layout=_FILTERS_HWIO,
    )
    return y_out


def _validate_grouped_conv2d_inputs(
    x_in: nl.NkiTensor,
    filters: nl.NkiTensor,
    groups: int,
    bias: Optional[nl.NkiTensor],
    stride: tuple[int, int],
    padding: tuple[int, int, int, int],
    dilation: tuple[int, int],
    activation_fn: Optional[ActFnType],
) -> None:
    """Check a grouped_conv2d call; the kernel supports exactly the calls that pass."""
    kernel_assert(
        nisa.get_nc_version() == nisa.nc_version.gen3,
        f"grouped_conv2d supports trn2 (NeuronCore-v3) only, got {nisa.get_nc_version()}",
    )
    kernel_assert(len(x_in.shape) == 4, f"x_in must be [B, C_in, H, W], got shape {x_in.shape}")
    kernel_assert(
        len(filters.shape) == 4, f"filters must be [K_h, K_w, C_in / groups, C_out], got shape {filters.shape}"
    )
    _, C_in, H, W = x_in.shape
    K_h, K_w, C_in_per_group, C_out = filters.shape
    kernel_assert(
        groups >= 1 and C_in % groups == 0 and C_out % groups == 0,
        f"groups {groups} must divide C_in {C_in} and C_out {C_out}",
    )
    kernel_assert(
        C_in_per_group == C_in // groups,
        f"filters.shape[2] must be C_in / groups = {C_in // groups}, got {C_in_per_group}",
    )
    kernel_assert(
        C_in_per_group <= nl.tile_size.pmax and C_out // groups <= nl.tile_size.pmax,
        f"at most {nl.tile_size.pmax} channels per group, got C_in / groups = {C_in_per_group}, C_out / groups = "
        f"{C_out // groups}",
    )
    kernel_assert(len(stride) == 2 and stride[0] >= 1 and stride[1] >= 1, f"stride must be >= 1, got {stride}")
    kernel_assert(
        len(dilation) == 2 and dilation[0] >= 1 and dilation[1] >= 1, f"dilation must be >= 1, got {dilation}"
    )
    kernel_assert(
        len(padding) == 4 and padding[0] >= 0 and padding[1] >= 0 and padding[2] >= 0 and padding[3] >= 0,
        f"padding must be (top, bottom, left, right) >= 0, got {padding}",
    )
    kernel_assert(
        x_in.dtype == nl.float32 or x_in.dtype == nl.bfloat16 or x_in.dtype == nl.float16,
        f"x_in dtype must be float32, bfloat16 or float16, got {x_in.dtype}",
    )
    kernel_assert(x_in.dtype == filters.dtype, f"dtype mismatch: {x_in.dtype} vs {filters.dtype}")
    if bias != None:
        kernel_assert(bias.dtype == x_in.dtype, f"bias dtype mismatch: {bias.dtype} vs {x_in.dtype}")
        kernel_assert(tuple(bias.shape) == (C_out,), f"bias must be [C_out] = [{C_out}], got shape {bias.shape}")
    if activation_fn != None:
        kernel_assert(isinstance(activation_fn, ActFnType), f"Unsupported activation function type: {activation_fn}")
        kernel_assert(activation_fn != ActFnType.SquaredReLU, "grouped_conv2d does not support SquaredReLU")
    H_out = (H + padding[0] + padding[1] - dilation[0] * (K_h - 1) - 1) // stride[0] + 1
    W_out = (W + padding[2] + padding[3] - dilation[1] * (K_w - 1) - 1) // stride[1] + 1
    kernel_assert(H_out >= 1 and W_out >= 1, f"output must not be empty, got {H_out} x {W_out}")
