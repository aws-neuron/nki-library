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


"""The plans of grouped_conv2d (the passes fit and are the fewest, the whole-plane choice) and the depthwise_conv1d
route to its one-row diagonal path, asserted on the host-side planners without allocating tensors."""

import itertools
from typing import cast

import nki
import nki.language as nl
import pytest
from nkilib_src.nkilib.core.utils.kernel_helpers import div_ceil
from nkilib_src.nkilib.experimental.conv.grouped_conv2d_kernels import (
    _GROUPED_1D_MAX_TAPS,
    _GROUPED_1D_MIN_CHANNELS,
    _GROUPED_1D_MIN_OUTPUTS,
    _grouped_1d_wins,
    _grouped_one_row_sbuf_bytes,
    _grouped_planes_cheaper,
    _plan_grouped_band,
)


class _ShapeOnlyTensor:
    """
    Stand-in for an nl.NkiTensor: the planners read only .shape and .dtype.

    Declaring real nl.ndarray handles instead would cost host memory at the shapes under test here
    (measured 4.2 GB for one B=512 128x128 pair), which is the whole reason these limits are checked
    on the builders rather than through the integration harness.
    """

    def __init__(self, shape: tuple[int, ...], dtype):
        self.shape = shape
        self.dtype = dtype

    def reshape(self, shape: tuple[int, ...]) -> "_ShapeOnlyTensor":
        return _ShapeOnlyTensor(shape, self.dtype)


def _as_tensor(stand_in: _ShapeOnlyTensor) -> nl.NkiTensor:
    """Present a shape-only stand-in as the NkiTensor the builders' annotations ask for."""
    return cast(nl.NkiTensor, stand_in)


def _on_host(decide):
    """Run decide() under a simulator backend (nl.tile_size needs one) and return its result."""
    result = {}

    def traced():
        result["value"] = decide()
        return nl.ndarray(shape=(1, 1), dtype=nl.float32, buffer=nl.shared_hbm)

    nki.simulate(traced)()
    return result["value"]


_PMAX = 128
_PSUM_COLS = 512


def _grouped_out_size(n, pad_lo, pad_hi, k, stride, dilation):
    return (n + pad_lo + pad_hi - dilation * (k - 1) - 1) // stride + 1


def _grouped_plan(B, C_in, C_out, groups, H, W, K_h, K_w, stride, pads, dilation):
    """_plan_grouped_band for one layer (pads = (top, bottom, left, right)), as the grouped path calls it."""
    H_out = _grouped_out_size(H, pads[0], pads[1], K_h, stride[0], dilation[0])
    return _on_host(
        lambda: _plan_grouped_band(
            B,
            C_in // groups,
            C_out // groups,
            groups,
            H_out,
            W,
            K_h,
            stride[0],
            stride[1],
            pads[2] + pads[3],
            dilation[0],
            dilation[1] * (K_w - 1),
        )
    )


def _grouped_span(rows, stride_h, K_h, dilation_h):
    return (rows - 1) * stride_h + dilation_h * (K_h - 1) + 1


# (B, C_in, C_out, groups, H, W, K_h, K_w, stride, pads, dilation): the layers of the integration test and of the
# grouped-conv benchmarks (MobileNetV2/V3, EfficientNet, ConvNeXt, RepLKNet, ResNeXt, YOLO26, SANA, Evo 2).
_GROUPED_LAYERS = [
    (2, 16, 16, 16, 20, 20, 3, 3, (1, 1), (1, 1, 1, 1), (1, 1)),
    (2, 32, 32, 4, 20, 20, 3, 3, (1, 1), (1, 1, 1, 1), (1, 1)),
    (2, 8, 16, 8, 18, 18, 3, 3, (1, 1), (1, 1, 1, 1), (1, 1)),
    (1, 4, 4, 4, 300, 40, 3, 3, (1, 1), (1, 1, 1, 1), (1, 1)),
    (2, 16, 16, 16, 21, 21, 3, 3, (2, 2), (1, 1, 1, 1), (1, 1)),
    (2, 8, 8, 8, 24, 24, 3, 3, (1, 1), (2, 2, 2, 2), (2, 2)),
    (16, 96, 96, 96, 56, 56, 7, 7, (1, 1), (3, 3, 3, 3), (1, 1)),
    (32, 144, 144, 144, 56, 56, 3, 3, (1, 1), (1, 1, 1, 1), (1, 1)),
    (16, 256, 256, 32, 56, 56, 3, 3, (1, 1), (1, 1, 1, 1), (1, 1)),
    (4, 128, 128, 128, 56, 56, 31, 31, (1, 1), (15, 15, 15, 15), (1, 1)),
    (32, 96, 96, 96, 112, 112, 3, 3, (2, 2), (1, 1, 1, 1), (1, 1)),
    (16, 384, 384, 384, 14, 14, 7, 7, (1, 1), (3, 3, 3, 3), (1, 1)),
    (2, 11200, 11200, 11200, 32, 32, 3, 3, (1, 1), (1, 1, 1, 1), (1, 1)),
    (16, 256, 256, 256, 20, 20, 3, 3, (1, 1), (1, 1, 1, 1), (1, 1)),
    (1, 4096, 4096, 4096, 1, 8192, 1, 7, (1, 1), (0, 0, 6, 6), (1, 1)),
    (1, 4096, 4096, 4096, 1, 8192, 1, 128, (1, 1), (0, 0, 127, 127), (1, 1)),
    (2, 130, 130, 130, 1, 600, 1, 4, (1, 2), (0, 0, 3, 0), (1, 1)),
    (2, 16, 16, 16, 21, 23, 3, 3, (2, 1), (2, 2, 1, 1), (2, 1)),
]


@pytest.mark.parametrize("B, C_in, C_out, groups, H, W, K_h, K_w, stride, pads, dilation", _GROUPED_LAYERS)
def test_grouped_plan_fits_and_covers(B, C_in, C_out, groups, H, W, K_h, K_w, stride, pads, dilation):
    """Every pass fits the 128 contraction rows and 128 stationary columns, and the blocks cover every output row."""
    plan = _grouped_plan(B, C_in, C_out, groups, H, W, K_h, K_w, stride, pads, dilation)
    C_in_per_group, C_out_per_group = C_in // groups, C_out // groups
    H_out = _grouped_out_size(H, pads[0], pads[1], K_h, stride[0], dilation[0])
    assert plan.in_parts == plan.groups_per_pass * C_in_per_group * plan.span <= _PMAX
    assert plan.out_parts == plan.groups_per_pass * C_out_per_group * plan.rows_out <= _PMAX
    assert plan.span == _grouped_span(plan.rows_out, stride[0], K_h, dilation[0])
    assert plan.n_blocks * plan.rows_out >= H_out
    assert (plan.n_blocks - 1) * plan.rows_out < H_out
    assert plan.n_packs == div_ceil(groups, plan.groups_per_pass)
    assert plan.n_img_groups * plan.n_img >= B
    if plan.seg_out <= _PSUM_COLS:
        assert plan.n_img * plan.seg_out <= _PSUM_COLS
    assert plan.seg_in % stride[1] == 0 and plan.seg_in >= W + pads[2] + pads[3]
    assert plan.tile_cols == plan.n_img * plan.seg_in + dilation[1] * (K_w - 1)


@pytest.mark.parametrize("B, C_in, C_out, groups, H, W, K_h, K_w, stride, pads, dilation", _GROUPED_LAYERS)
def test_grouped_plan_takes_the_fewest_passes(B, C_in, C_out, groups, H, W, K_h, K_w, stride, pads, dilation):
    """No (groups per pass, rows per block) choice that fits needs fewer passes than the plan's."""
    plan = _grouped_plan(B, C_in, C_out, groups, H, W, K_h, K_w, stride, pads, dilation)
    C_in_per_group, C_out_per_group = C_in // groups, C_out // groups
    H_out = _grouped_out_size(H, pads[0], pads[1], K_h, stride[0], dilation[0])
    best = None
    for groups_per_pass, rows in itertools.product(range(1, min(groups, _PMAX) + 1), range(1, H_out + 1)):
        span = _grouped_span(rows, stride[0], K_h, dilation[0])
        if groups_per_pass * C_in_per_group * span <= _PMAX and groups_per_pass * C_out_per_group * rows <= _PMAX:
            passes = div_ceil(groups, groups_per_pass) * div_ceil(H_out, rows)
            best = passes if best is None else min(best, passes)
    assert plan.n_packs * plan.n_blocks == best


def _grouped_planes_chosen(layer, dtype, bias, n_programs=2):
    """
    _grouped_planes_cheaper for one layer, as the grouped path calls it, with n_programs NeuronCores (LNC=2, as the
    integration tests and the measurements below run).
    """
    B, C_in, C_out, groups, H, W, K_h, K_w, stride, pads, dilation = layer
    H_out = _grouped_out_size(H, pads[0], pads[1], K_h, stride[0], dilation[0])
    W_out = _grouped_out_size(W, pads[2], pads[3], K_w, stride[1], dilation[1])
    C_in_per_group, C_out_per_group = C_in // groups, C_out // groups

    def decide():
        plan = _plan_grouped_band(
            B,
            C_in_per_group,
            C_out_per_group,
            groups,
            H_out,
            W,
            K_h,
            stride[0],
            stride[1],
            pads[2] + pads[3],
            dilation[0],
            dilation[1] * (K_w - 1),
        )
        return _grouped_planes_cheaper(
            plan,
            B,
            C_in,
            H,
            W,
            H_out,
            W_out,
            K_h,
            K_w,
            C_in_per_group,
            C_out_per_group,
            stride,
            pads,
            dtype,
            bias,
            n_programs,
        )

    return _on_host(decide)


# (layer, dtype, bias, expected path: True for whole planes): layers the eligibility rules keep banded, and every
# stride-1 depthwise layer of test_grouped_conv2d.py in its dtype, so that a change to a cost cannot move one of them
# off the path its section of that file tests without failing here.
# fmt: off
_GROUPED_PATHS = [
    ((4, 128, 128, 128, 56, 56, 31, 31, (1, 1), (15, 15, 15, 15), (1, 1)), nl.bfloat16, True, False),  # too many taps
    ((32, 96, 96, 96, 112, 112, 3, 3, (2, 2), (1, 1, 1, 1), (1, 1)), nl.bfloat16, True, False),  # stride 2
    ((16, 256, 256, 32, 56, 56, 3, 3, (1, 1), (1, 1, 1, 1), (1, 1)), nl.bfloat16, True, False),  # 8 per group
    ((1, 4096, 4096, 4096, 1, 8192, 1, 7, (1, 1), (0, 0, 6, 6), (1, 1)), nl.bfloat16, False, False),  # 1-D: one row
    ((1, 4, 4, 4, 300, 40, 3, 3, (1, 1), (1, 1, 1, 1), (1, 1)), nl.float32, False, False),  # 12000 pixels per plane
    ((1, 4, 4, 4, 12, 700, 3, 3, (1, 1), (1, 1, 1, 1), (1, 1)), nl.float32, True, False),  # padded row of 702
    ((2, 32, 32, 4, 20, 20, 3, 3, (1, 1), (1, 1, 1, 1), (1, 1)), nl.float32, True, False),  # fast banded test layers
    ((1, 64, 64, 8, 16, 16, 3, 3, (1, 1), (1, 1, 1, 1), (1, 1)), nl.bfloat16, False, False),
    # banded section of test_grouped_conv2d.py
    ((2, 8, 8, 8, 30, 30, 7, 7, (1, 1), (3, 3, 3, 3), (1, 1)), nl.bfloat16, False, False),
    ((2, 8, 8, 8, 24, 24, 3, 3, (1, 1), (2, 2, 2, 2), (2, 2)), nl.float32, False, False),
    # whole-plane section of test_grouped_conv2d.py
    ((3, 24, 24, 24, 28, 28, 5, 5, (1, 1), (2, 2, 2, 2), (1, 1)), nl.bfloat16, True, True),
    ((2, 6, 6, 6, 17, 19, 3, 3, (1, 1), (0, 0, 0, 0), (1, 1)), nl.float32, False, True),
    ((2, 32, 32, 32, 20, 20, 3, 3, (1, 1), (1, 1, 1, 1), (1, 1)), nl.bfloat16, True, True),
    ((2, 16, 16, 16, 20, 20, 3, 3, (1, 1), (1, 1, 1, 1), (1, 1)), nl.float32, True, True),
    ((2, 64, 64, 64, 14, 14, 7, 7, (1, 1), (3, 3, 3, 3), (1, 1)), nl.bfloat16, True, True),
    ((2, 32, 32, 32, 16, 24, 3, 3, (1, 1), (1, 1, 1, 1), (1, 1)), nl.float16, True, True),
    ((2, 256, 256, 256, 16, 16, 3, 3, (1, 1), (1, 1, 1, 1), (1, 1)), nl.bfloat16, True, True),
    ((1, 16, 16, 16, 20, 24, 3, 3, (1, 1), (2, 0, 0, 1), (1, 1)), nl.float32, True, True),
    ((1, 16, 16, 16, 24, 30, 3, 3, (1, 1), (2, 1, 0, 2), (2, 2)), nl.bfloat16, True, True),
    ((2, 300, 300, 300, 32, 32, 3, 3, (1, 1), (1, 1, 1, 1), (1, 1)), nl.bfloat16, True, True),
    ((3, 40, 40, 40, 17, 19, 5, 5, (1, 1), (2, 2, 2, 2), (1, 1)), nl.float32, True, True),
    ((1, 64, 64, 64, 12, 30, 3, 5, (1, 1), (1, 1, 2, 2), (1, 1)), nl.float32, True, True),
    ((4, 96, 96, 96, 20, 20, 3, 3, (1, 1), (2, 2, 2, 2), (2, 2)), nl.float32, False, True),
    ((16, 256, 256, 256, 20, 20, 3, 3, (1, 1), (1, 1, 1, 1), (1, 1)), nl.bfloat16, True, True),
]
# fmt: on


@pytest.mark.parametrize("layer, dtype, bias, planes", _GROUPED_PATHS)
def test_grouped_planes_choice(layer, dtype, bias, planes):
    """Layers take the path their section of test_grouped_conv2d.py says, and the ineligible ones stay banded."""
    assert _grouped_planes_chosen(layer, dtype, bias) == planes


# (B, C, H, W, K_h, K_w, padding, dilation, dtype, bias, planes_us, banded_us): stride-1 depthwise layers and the
# device time of one call with each mapping forced, on trn2 at LNC=2 (nki 0.7.0, neuronx-cc 2.28.7631; median of 100
# calls after 10 warm-up calls, with neuron-bench). The costs in grouped_conv2d_kernels.py come from profiles of the
# first 28 layers; the other 54 checked them afterwards.
# fmt: off
_GROUPED_PLANES_MEASURED = [
    # the stride-1 depthwise layers of test_grouped_conv2d.py
    (2, 8, 30, 30, 7, 7, (3, 3, 3, 3), (1, 1), nl.bfloat16, False, 65, 54),
    (2, 8, 24, 24, 3, 3, (2, 2, 2, 2), (2, 2), nl.float32, False, 38, 30),
    (3, 24, 28, 28, 5, 5, (2, 2, 2, 2), (1, 1), nl.bfloat16, True, 42, 74),
    (2, 6, 17, 19, 3, 3, (0, 0, 0, 0), (1, 1), nl.float32, False, 23, 35),
    (2, 32, 20, 20, 3, 3, (1, 1, 1, 1), (1, 1), nl.bfloat16, True, 23, 75),
    (2, 16, 20, 20, 3, 3, (1, 1, 1, 1), (1, 1), nl.float32, True, 34, 44),
    (2, 64, 14, 14, 7, 7, (3, 3, 3, 3), (1, 1), nl.bfloat16, True, 40, 219),
    (2, 32, 16, 24, 3, 3, (1, 1, 1, 1), (1, 1), nl.float16, True, 25, 75),
    (2, 256, 16, 16, 3, 3, (1, 1, 1, 1), (1, 1), nl.bfloat16, True, 28, 380),
    (1, 16, 20, 24, 3, 3, (2, 0, 0, 1), (1, 1), nl.float32, True, 34, 42),
    (1, 16, 24, 30, 3, 3, (2, 1, 0, 2), (2, 2), nl.bfloat16, True, 25, 45),
    (2, 300, 32, 32, 3, 3, (1, 1, 1, 1), (1, 1), nl.bfloat16, True, 41, 441),
    (3, 40, 17, 19, 5, 5, (2, 2, 2, 2), (1, 1), nl.float32, True, 44, 123),
    (1, 64, 12, 30, 3, 5, (1, 1, 2, 2), (1, 1), nl.float32, True, 42, 112),
    (4, 96, 20, 20, 3, 3, (2, 2, 2, 2), (2, 2), nl.float32, False, 39, 134),
    (16, 256, 20, 20, 3, 3, (1, 1, 1, 1), (1, 1), nl.bfloat16, True, 66, 405.5),  # YOLO26 P5 head
    # model layers
    (2, 11200, 32, 32, 3, 3, (1, 1, 1, 1), (1, 1), nl.bfloat16, True, 556, 23625),  # SANA-1.6B Mix-FFN 1K
    (32, 144, 56, 56, 3, 3, (1, 1, 1, 1), (1, 1), nl.bfloat16, True, 325, 689),  # MobileNetV2 56 x 56
    (16, 96, 56, 56, 7, 7, (3, 3, 3, 3), (1, 1), nl.bfloat16, True, 508, 428),  # ConvNeXt stage 1
    (32, 768, 7, 7, 7, 7, (3, 3, 3, 3), (1, 1), nl.bfloat16, True, 681, 2083),  # ConvNeXt stage 4
    (16, 192, 28, 28, 7, 7, (3, 3, 3, 3), (1, 1), nl.bfloat16, True, 306, 623),  # ConvNeXt stage 2
    (16, 384, 14, 14, 7, 7, (3, 3, 3, 3), (1, 1), nl.bfloat16, True, 210, 1100),  # ConvNeXt stage 3
    (1, 96, 56, 56, 7, 7, (3, 3, 3, 3), (1, 1), nl.bfloat16, True, 112, 400),  # ConvNeXt stage 1, B = 1
    (4, 96, 56, 56, 7, 7, (3, 3, 3, 3), (1, 1), nl.bfloat16, True, 184, 402),  # ConvNeXt stage 1, B = 4
    (32, 192, 28, 28, 3, 3, (1, 1, 1, 1), (1, 1), nl.bfloat16, True, 147, 592),  # MobileNetV2 28 x 28
    (32, 384, 14, 14, 3, 3, (1, 1, 1, 1), (1, 1), nl.bfloat16, True, 107, 724),  # MobileNetV2 14 x 14
    (32, 960, 7, 7, 3, 3, (1, 1, 1, 1), (1, 1), nl.bfloat16, True, 196, 1401),  # MobileNetV2 7 x 7
    (1, 144, 56, 56, 3, 3, (1, 1, 1, 1), (1, 1), nl.bfloat16, True, 56, 263),  # MobileNetV2 56 x 56, B = 1
    (8, 240, 28, 28, 5, 5, (2, 2, 2, 2), (1, 1), nl.bfloat16, True, 110, 561),  # EfficientNet 28 x 28
    (8, 672, 14, 14, 5, 5, (2, 2, 2, 2), (1, 1), nl.bfloat16, True, 131, 1422),  # EfficientNet 14 x 14
    (8, 1152, 7, 7, 5, 5, (2, 2, 2, 2), (1, 1), nl.bfloat16, True, 153, 2230),  # EfficientNet 7 x 7
    (4, 728, 19, 19, 3, 3, (1, 1, 1, 1), (1, 1), nl.bfloat16, False, 60, 841),  # Xception middle flow
    # other shapes, many of them chosen near the boundary between the two mappings
    (8, 128, 17, 17, 1, 7, (0, 0, 3, 3), (1, 1), nl.bfloat16, True, 31, 509),
    (1, 16, 64, 64, 3, 3, (1, 1, 1, 1), (1, 1), nl.bfloat16, True, 65, 54),
    (1, 32, 64, 64, 3, 3, (1, 1, 1, 1), (1, 1), nl.bfloat16, True, 66, 80),
    (1, 256, 90, 90, 3, 3, (1, 1, 1, 1), (1, 1), nl.bfloat16, True, 94, 408),
    (1, 1024, 10, 10, 3, 3, (1, 1, 1, 1), (1, 1), nl.bfloat16, True, 31, 1434),
    (2, 16, 56, 56, 3, 3, (1, 1, 1, 1), (1, 1), nl.bfloat16, True, 55, 49),
    (2, 64, 64, 128, 3, 3, (1, 1, 1, 1), (1, 1), nl.bfloat16, True, 92, 131),
    (3, 200, 15, 15, 3, 3, (1, 1, 1, 1), (1, 1), nl.bfloat16, True, 29, 313),
    (4, 16, 40, 40, 3, 3, (1, 1, 1, 1), (1, 1), nl.bfloat16, True, 39, 51),
    (4, 64, 24, 80, 3, 3, (1, 1, 1, 1), (1, 1), nl.bfloat16, True, 39, 115),
    (4, 128, 28, 28, 3, 3, (2, 2, 2, 2), (2, 2), nl.bfloat16, True, 35, 211),
    (8, 48, 80, 80, 3, 3, (1, 1, 1, 1), (1, 1), nl.bfloat16, True, 109, 113),
    (8, 768, 7, 7, 3, 3, (1, 1, 1, 1), (1, 1), nl.bfloat16, True, 56, 948),
    (16, 64, 28, 28, 3, 3, (1, 1, 1, 1), (1, 1), nl.bfloat16, False, 48, 135),
    (16, 256, 32, 32, 3, 3, (1, 1, 1, 1), (1, 1), nl.bfloat16, True, 115, 447),
    (32, 192, 40, 40, 3, 3, (1, 1, 1, 1), (1, 1), nl.bfloat16, True, 214, 675),
    (1, 8, 48, 48, 5, 5, (2, 2, 2, 2), (1, 1), nl.bfloat16, True, 78, 41),
    (2, 8, 32, 32, 5, 5, (2, 2, 2, 2), (1, 1), nl.bfloat16, True, 44, 45),
    (2, 96, 48, 64, 5, 5, (2, 2, 2, 2), (1, 1), nl.bfloat16, True, 102, 254),
    (2, 256, 56, 56, 5, 5, (2, 2, 2, 2), (1, 1), nl.bfloat16, True, 109, 781),
    (2, 512, 40, 40, 5, 5, (2, 2, 2, 2), (1, 1), nl.bfloat16, True, 122, 1135),
    (32, 32, 56, 56, 5, 5, (2, 2, 2, 2), (1, 1), nl.bfloat16, True, 194, 175),
    (32, 32, 80, 80, 5, 5, (2, 2, 2, 2), (1, 1), nl.bfloat16, True, 384, 198),
    (32, 64, 32, 32, 5, 5, (2, 2, 2, 2), (1, 1), nl.bfloat16, True, 142, 174),
    (32, 256, 64, 64, 5, 5, (2, 2, 2, 2), (1, 1), nl.bfloat16, True, 1552, 795),
    (1, 64, 64, 64, 7, 7, (3, 3, 3, 3), (1, 1), nl.bfloat16, True, 225, 220),
    (2, 48, 36, 36, 7, 7, (3, 3, 3, 3), (1, 1), nl.bfloat16, False, 63, 171),
    (2, 48, 64, 64, 7, 7, (3, 3, 3, 3), (1, 1), nl.bfloat16, True, 141, 168),
    (2, 256, 56, 56, 7, 7, (3, 3, 3, 3), (1, 1), nl.bfloat16, True, 197, 1035),
    (4, 512, 20, 20, 7, 7, (3, 3, 3, 3), (1, 1), nl.bfloat16, True, 136, 1488),
    (4, 768, 7, 7, 7, 7, (3, 3, 3, 3), (1, 1), nl.bfloat16, True, 118, 2050),
    (8, 128, 17, 17, 7, 1, (3, 3, 0, 0), (1, 1), nl.bfloat16, True, 30, 129),
    (8, 128, 80, 80, 7, 7, (3, 3, 3, 3), (1, 1), nl.bfloat16, True, 683, 825),
    (16, 96, 48, 48, 7, 7, (3, 3, 3, 3), (1, 1), nl.bfloat16, True, 390, 403),
    (16, 384, 56, 56, 7, 7, (3, 3, 3, 3), (1, 1), nl.bfloat16, True, 1880, 1642),
    (4, 128, 20, 20, 9, 9, (4, 4, 4, 4), (1, 1), nl.bfloat16, True, 92, 479),
    (8, 128, 40, 40, 3, 3, (1, 1, 1, 1), (1, 1), nl.float16, True, 56, 236),
    (2, 4, 64, 64, 3, 3, (1, 1, 1, 1), (1, 1), nl.float32, False, 158, 34),
    (4, 64, 32, 32, 3, 3, (1, 1, 1, 1), (1, 1), nl.float32, True, 43, 119),
    (4, 384, 64, 64, 3, 3, (1, 1, 1, 1), (1, 1), nl.float32, True, 455, 659),
    (8, 32, 56, 56, 3, 3, (1, 1, 1, 1), (1, 1), nl.float32, True, 94, 86),
    (16, 48, 64, 64, 3, 3, (1, 1, 1, 1), (1, 1), nl.float32, True, 261, 195.5),
    (32, 32, 40, 40, 3, 3, (1, 1, 1, 1), (1, 1), nl.float32, True, 142, 103),
    (2, 128, 28, 28, 5, 5, (2, 2, 2, 2), (1, 1), nl.float32, True, 67, 305),
    (4, 48, 56, 56, 5, 5, (2, 2, 2, 2), (1, 1), nl.float32, True, 317, 170),
    (4, 64, 56, 56, 5, 5, (2, 2, 2, 2), (1, 1), nl.float32, True, 186, 212),
    (4, 128, 64, 64, 5, 5, (2, 2, 2, 2), (1, 1), nl.float32, True, 428, 322),
    (1, 128, 64, 64, 7, 7, (3, 3, 3, 3), (1, 1), nl.float32, True, 426, 421),
    (4, 96, 48, 48, 7, 7, (3, 3, 3, 3), (1, 1), nl.float32, True, 487, 388),
    (8, 96, 28, 28, 7, 7, (3, 3, 3, 3), (1, 1), nl.float32, True, 273, 318),
]
# fmt: on
# the picks that are not the faster mapping: three near ties, 1 % to 4 % slower than the other mapping
_GROUPED_PLANES_KNOWN_MISSES = 3


@pytest.mark.parametrize(
    "B, C, H, W, K_h, K_w, pads, dilation, dtype, bias, planes_us, banded_us", _GROUPED_PLANES_MEASURED
)
def test_grouped_planes_choice_is_close_to_the_faster_measured_mapping(
    B, C, H, W, K_h, K_w, pads, dilation, dtype, bias, planes_us, banded_us
):
    """The mapping the cost model picks measured at most 5 % slower than the other one."""
    planes = _grouped_planes_chosen((B, C, C, C, H, W, K_h, K_w, (1, 1), pads, dilation), dtype, bias)
    chosen = planes_us if planes else banded_us
    assert chosen <= 1.05 * min(planes_us, banded_us), (planes, planes_us, banded_us)


def test_grouped_planes_choice_picks_the_faster_mapping_on_all_but_three_measurements():
    """A better cost model may remove the near-tie misses, but must not add any."""
    misses = []
    for B, C, H, W, K_h, K_w, pads, dilation, dtype, bias, planes_us, banded_us in _GROUPED_PLANES_MEASURED:
        planes = _grouped_planes_chosen((B, C, C, C, H, W, K_h, K_w, (1, 1), pads, dilation), dtype, bias)
        if planes != (planes_us < banded_us):
            misses.append((B, C, H, W, K_h, K_w, dtype, planes_us, banded_us))
    assert len(misses) <= _GROUPED_PLANES_KNOWN_MISSES, misses


def _grouped_1d_routes(N, C, W, S, stride_w, pad_l, pad_r, dtype=nl.bfloat16, pad_h=(0, 0), filter_dtype=None):
    img = _ShapeOnlyTensor((N, C, 1, W), dtype)
    filt = _ShapeOnlyTensor((C, 1, 1, S), dtype if filter_dtype is None else filter_dtype)
    return _on_host(lambda: _grouped_1d_wins(_as_tensor(img), _as_tensor(filt), (pad_h, (pad_l, pad_r)), (1, stride_w)))


# (N, C, W, S, stride_w, pad_l, pad_r, dtype, measured speedup of the one-row diagonal path over
# depthwise_conv1d_implicit_gemm's own kernel), trn2, LNC=2, back-to-back calls. The suite's small layers run at the
# launch floor (about 0.09 ms) on both kernels.
_GROUPED_1D_MEASURED = [
    (1, 1536, 2048, 4, 1, 3, 0, nl.bfloat16, 40.8),  # Mamba causal conv1d (d_inner 1536, d_conv 4)
    (8, 1536, 2048, 4, 1, 3, 0, nl.bfloat16, 189.8),
    (8, 512, 1000, 31, 1, 15, 15, nl.bfloat16, 54.9),  # Conformer convolution module
    (1, 12288, 8192, 3, 1, 2, 0, nl.bfloat16, 191.9),  # Evo 2 7B featurizer
    (1, 4096, 8192, 7, 1, 6, 0, nl.bfloat16, 119.2),  # Evo 2 Hyena-SE
    (1, 4096, 8192, 128, 1, 127, 0, nl.bfloat16, 38.9),  # Evo 2 Hyena-MR
    (1, 512, 5000, 8, 1, 0, 0, nl.bfloat16, 21.7),  # the suite's FS-ASR layer
    (1, 256, 4096, 64, 2, 0, 0, nl.bfloat16, 5.1),
    (1, 256, 4096, 64, 1, 0, 0, nl.float32, 3.6),
    # long sequences; past the SBUF fit the diagonal path still compiled and won here, but is not routed
    (1, 256, 32768, 4, 1, 3, 0, nl.bfloat16, 61.0),
    (1, 256, 49152, 4, 1, 3, 0, nl.bfloat16, 97.9),
    (1, 256, 65536, 4, 1, 3, 0, nl.bfloat16, 46.5),  # past the SBUF fit
    (1, 256, 16384, 4, 1, 3, 0, nl.float32, 43.6),
    (1, 256, 24576, 4, 1, 3, 0, nl.float32, 46.7),
    (1, 256, 32768, 4, 1, 3, 0, nl.float32, 37.2),  # past the SBUF fit
    (1, 256, 16384, 128, 1, 127, 0, nl.bfloat16, 16.5),
    (1, 256, 24576, 128, 1, 127, 0, nl.bfloat16, 11.2),
    (1, 256, 32768, 128, 1, 127, 0, nl.bfloat16, 12.5),
    (1, 256, 65536, 128, 1, 127, 0, nl.bfloat16, 11.0),  # past the SBUF fit
    (1, 256, 8192, 128, 1, 127, 0, nl.float32, 7.44),
    (1, 256, 12288, 128, 1, 127, 0, nl.float32, 4.42),
    (1, 256, 16384, 128, 1, 127, 0, nl.float32, 5.20),
    (1, 256, 32768, 128, 1, 127, 0, nl.float32, 4.25),  # past the SBUF fit
    (1, 256, 4096, 256, 1, 0, 0, nl.bfloat16, 2.13),
    (1, 4096, 8192, 256, 1, 255, 0, nl.bfloat16, 35.2),
    (1, 256, 1024, 512, 1, 0, 0, nl.bfloat16, 2.07),
    (1, 16, 512, 200, 1, 0, 0, nl.bfloat16, 0.96),
    (1, 16, 512, 3, 1, 0, 0, nl.bfloat16, 0.92),
    (1, 16, 512, 64, 1, 0, 0, nl.bfloat16, 1.02),
    (1, 2, 512, 64, 1, 0, 0, nl.bfloat16, 0.97),
    (1, 256, 512, 64, 1, 0, 0, nl.bfloat16, 2.01),
    (1, 256, 512, 64, 2, 5, 5, nl.bfloat16, 59.1),
    (1, 256, 256, 128, 1, 0, 0, nl.bfloat16, 1.11),
    (1, 1024, 1024, 128, 1, 0, 0, nl.bfloat16, 2.83),
    (4, 256, 512, 128, 1, 0, 0, nl.bfloat16, 3.56),
    (1, 256, 2048, 128, 1, 10, 10, nl.bfloat16, 14.1),
    (1, 256, 512, 64, 1, 0, 0, nl.float32, 2.35),
    (1, 256, 512, 128, 1, 0, 0, nl.float16, 1.63),
]
# Routed layers must have measured at least this much faster; a layer measured slower must not be routed.
_GROUPED_1D_MIN_ROUTED_SPEEDUP = 1.1
# Layers that failed to compile on the one-row diagonal path (a tile past the SBUF partition size).
_GROUPED_1D_FAILS_ON_DIAGONAL = [
    (1, 256, 131072, 4, 1, 3, 0, nl.bfloat16),
    (1, 256, 262144, 4, 1, 3, 0, nl.bfloat16),
    (1, 256, 65536, 4, 1, 3, 0, nl.float32),
    (1, 256, 4096, 1024, 1, 0, 0, nl.bfloat16),
]


def test_grouped_1d_route_on_measured_points():
    """Every measured layer: routed implies the diagonal path won, and a layer it lost on is not routed."""
    routed = 0
    for N, C, W, S, stride_w, pad_l, pad_r, dtype, speedup in _GROUPED_1D_MEASURED:
        layer = f"N={N} C={C} W={W} S={S} s={stride_w} pad=({pad_l}, {pad_r}) {dtype}"
        is_routed = _grouped_1d_routes(N, C, W, S, stride_w, pad_l, pad_r, dtype)
        if is_routed:
            routed += 1
            assert speedup >= _GROUPED_1D_MIN_ROUTED_SPEEDUP, (
                f"{layer} routed to the diagonal path but measured {speedup}x"
            )
        if speedup < 1.0:
            assert not is_routed, f"{layer} routed to the diagonal path but measured {speedup}x"
    assert routed >= 28, "the sequence-model layers should stay routed"


@pytest.mark.parametrize("N, C, W, S, stride_w, pad_l, pad_r, dtype", _GROUPED_1D_FAILS_ON_DIAGONAL)
def test_grouped_1d_route_skips_layers_that_do_not_fit(N, C, W, S, stride_w, pad_l, pad_r, dtype):
    """Layers whose tiles do not fit SBUF stay on the original kernel."""
    assert not _grouped_1d_routes(N, C, W, S, stride_w, pad_l, pad_r, dtype)


@pytest.mark.parametrize(
    "N, C, W, S, stride_w, pad_l, pad_r, kwargs",
    [
        (1, 256, 512, _GROUPED_1D_MAX_TAPS + 1, 1, 0, 0, {}),  # longer than any filter measured
        (1, 8192, 4096, 4093, 1, 0, 0, {}),  # the suite's Qwen3 layer: 4 outputs of a 4093-tap filter
        (1, 256, 129, 128, 1, 0, 0, {}),  # 2 outputs
        (1, 256, 20, 8, 1, 0, 0, {}),  # 13 outputs, under _GROUPED_1D_MIN_OUTPUTS
        (1, _GROUPED_1D_MIN_CHANNELS - 1, 4096, 8, 1, 0, 0, {}),  # too few channels
        (1, 256, 4096, 512, 1, 0, 0, {"dtype": nl.float32}),  # fp32 stationaries of 512 taps: past SBUF
        (1, 256, 512, 8, 1, 0, 0, {"pad_h": (1, 0)}),  # padding of the unit height axis
        (1, 256, 512, 8, 1, 0, 0, {"filter_dtype": nl.float32}),  # mixed dtypes
    ],
)
def test_grouped_1d_route_keeps_the_rest(N, C, W, S, stride_w, pad_l, pad_r, kwargs):
    """Long filters, short outputs, few channels and options the diagonal path does not take stay put."""
    assert not _grouped_1d_routes(N, C, W, S, stride_w, pad_l, pad_r, **kwargs)


def test_every_routed_grouped_1d_call_has_a_one_row_plan():
    """
    Over a grid of batch, channel, width, tap, stride and padding choices, every routed call plans one row per pass
    (the diagonal path) and its tiles fit the SBUF budget, so routing never turns a call the original kernel takes
    into a failure.
    """
    grid = itertools.product(
        (1, 3),
        (128, 300, 4096),
        (64, 1000, 8192, 40000),
        (1, 4, 31, 128, 300, 512),
        (1, 2, 5),
        ((0, 0), (3, 0), (15, 15)),
        (nl.bfloat16, nl.float32),
    )

    def decide():
        routed = 0
        bad = []
        budget = nl.tile_size.total_available_sbuf_size
        for N, C, W, S, stride_w, (pad_l, pad_r), dtype in grid:
            if (W + pad_l + pad_r - S) // stride_w + 1 < 1:
                continue
            img = _as_tensor(_ShapeOnlyTensor((N, C, 1, W), dtype))
            filt = _as_tensor(_ShapeOnlyTensor((C, 1, 1, S), dtype))
            if not _grouped_1d_wins(img, filt, ((0, 0), (pad_l, pad_r)), (1, stride_w)):
                continue
            routed += 1
            plan = _plan_grouped_band(N, 1, 1, C, 1, W, 1, 1, stride_w, pad_l + pad_r, 1, S - 1)
            dsize = 4 if dtype == nl.float32 else 2
            if not (plan.span == 1 and plan.rows_out == 1 and plan.n_packs == div_ceil(C, _PMAX)):
                bad.append(f"N={N} C={C} W={W} S={S} s={stride_w}: not a one-row plan")
            if _grouped_one_row_sbuf_bytes(plan, S, dsize) > budget:
                bad.append(f"N={N} C={C} W={W} S={S} s={stride_w}: tiles past the SBUF budget")
        return routed, bad

    routed, bad = _on_host(decide)
    assert routed >= 200, "the grid should route a good share of its layers"
    assert not bad, f"{len(bad)} routed layers without a one-row plan that fits, first: {bad[:3]}"


def test_grouped_1d_route_constants():
    """The routing limits the docstrings promise."""
    assert _GROUPED_1D_MAX_TAPS == 512
    assert _GROUPED_1D_MIN_CHANNELS == 128
    assert _GROUPED_1D_MIN_OUTPUTS == 16
