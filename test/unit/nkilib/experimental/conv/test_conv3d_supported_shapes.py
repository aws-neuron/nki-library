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

"""Conv3D supported-shape limits and the routing to the row-banded path, asserted on the pure config builders
without allocating tensors."""

import itertools
from typing import cast

import nki
import nki.language as nl
import pytest
from nkilib_src.nkilib.core.utils.allocator import sizeinbytes
from nkilib_src.nkilib.core.utils.common_types import ActFnType
from nkilib_src.nkilib.experimental.conv.conv3d import (
    BatchNormMode,
    Conv3dConfig,
    ResidualAddLoc,
)
from nkilib_src.nkilib.experimental.conv.conv3d_helpers import (
    _build_conv3d_config,
    _build_memory_config,
    _build_tile_config,
)
from nkilib_src.nkilib.experimental.conv.conv3d_kernels import _banded_wins, _build_conv2d_band_tile_config
from nkilib_src.nkilib.experimental.conv.conv3d_transpose import (
    _banded_transpose_wins,
    _build_conv2d_transpose_banded_config,
    _build_transpose_band_tile_config,
    _conv3d_transpose_banded,
    _transpose_phase_taps,
)


class _ShapeOnlyTensor:
    """
    Stand-in for an nl.NkiTensor: the config builders read only .shape and .dtype (and the banded transposed path
    reshapes its inputs before its checks).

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


def _build_configs(batch, in_channels, out_channels, depth, height, width, batch_norm_mode):
    """
    Run the host-side config builders for one shape, returning (cfg, tile_cfg, mem_cfg).

    Wrapped in nki.simulate by the callers below: nl.tile_size needs an active backend to resolve the
    target's SBUF size, and nki.simulate is the public way to get one.
    """
    dtype = nl.bfloat16
    x_in = _ShapeOnlyTensor((batch, in_channels, depth, height, width), dtype)
    filters = _ShapeOnlyTensor((1, 3, 3, in_channels, out_channels), dtype)
    cfg = _build_conv3d_config(
        _as_tensor(x_in),
        _as_tensor(filters),
        None,
        (1, 1, 1),
        (0, 0, 1, 1, 1, 1),
        (1, 1, 1),
        ActFnType.ReLU,
        batch_norm_mode,
        False,
        ResidualAddLoc.NONE,
    )
    dtype_size = sizeinbytes(dtype)
    tile_cfg = _build_tile_config(cfg, dtype_size)
    mem_cfg = _build_memory_config(cfg, tile_cfg, dtype_size)
    return cfg, tile_cfg, mem_cfg


def _build_in_backend(batch, in_channels, out_channels, depth, height, width, batch_norm_mode):
    """Build the configs under a simulator backend, returning a dummy output nki.simulate can accept."""

    def traced():
        _build_configs(batch, in_channels, out_channels, depth, height, width, batch_norm_mode)
        return nl.ndarray(shape=(1, 1), dtype=nl.float32, buffer=nl.shared_hbm)

    return nki.simulate(traced)()


# (batch, C_in, C_out, D, H, W) TRAINING shapes whose nisa.bn_stats buffer leaves too little SBUF for
# the convolution's own tiles. The buffer holds ceil(C_out/128) * B * (D-H groups) * (W tiles)
# six-element fp32 groups live for the whole kernel, so it grows with batch AND output spatial size.
# Both of these reserve several times the whole SBUF, so they are refused on every target.
_OVERSIZED_TRAINING_SHAPES = [
    (512, 128, 1024, 1, 64, 64),
    (512, 128, 256, 1, 128, 128),
]


@pytest.mark.parametrize("shape", _OVERSIZED_TRAINING_SHAPES)
@pytest.mark.fast
def test_oversized_training_stats_buffer_is_rejected(shape):
    """
    A TRAINING shape whose statistics buffer crowds out the convolution's tiles must be rejected, with
    that buffer named as the cause rather than only an interleave-cost dump.
    """
    with pytest.raises(AssertionError, match="BatchNormMode.TRAINING is not supported for this shape"):
        _build_in_backend(*shape, BatchNormMode.TRAINING)


@pytest.mark.parametrize("shape", _OVERSIZED_TRAINING_SHAPES)
@pytest.mark.fast
def test_oversized_shapes_are_supported_without_statistics(shape):
    """
    The same shapes build in EVAL and NONE, which accumulate no statistics.

    This is what attributes the TRAINING rejection to the statistics buffer specifically rather than
    to the shape being unbuildable for an unrelated reason.
    """
    for batch_norm_mode in (BatchNormMode.NONE, BatchNormMode.EVAL):
        _build_in_backend(*shape, batch_norm_mode)


@pytest.mark.fast
def test_training_batch_bound_is_exact():
    """
    The supported batch bound is a real boundary: B just under it builds, B just over it is rejected.

    Pins the limit itself rather than the wording of the message. The bound depends on the target's
    SBUF and the rest of the shape, so it is discovered here by bisection instead of hard-coded.
    """
    shape_without_batch = (128, 256, 1, 128, 128)

    def builds(batch):
        try:
            _build_in_backend(batch, *shape_without_batch, BatchNormMode.TRAINING)
            return True
        except AssertionError:
            return False

    assert builds(1), "B=1 must be supported at this shape, else the bisection below is meaningless"
    lo, hi = 1, 512
    assert not builds(hi), "B=512 is expected to exceed the statistics budget at this shape"
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if builds(mid):
            lo = mid
        else:
            hi = mid
    assert builds(lo) and not builds(lo + 1), f"bound is not a clean boundary at B={lo}"


def _on_host(decide):
    """Run decide() under a simulator backend (nl.tile_size needs one) and return its result."""
    result = {}

    def traced():
        result["value"] = decide()
        return nl.ndarray(shape=(1, 1), dtype=nl.float32, buffer=nl.shared_hbm)

    nki.simulate(traced)()
    return result["value"]


# (C_in, C_out, K, stride, H, W, measured speedup of the banded path over conv3d), 3 x 3 stride 1 unless noted,
# bf16, one trn2 core, filter K x K with padding K // 2 (bench_conv.py: grid h<C>_<W>, u_*, g_*, k_*, sh*_<H>).
_BANDED_MEASURED = [
    (16, 16, 3, 1, 368, 120, 0.50),
    (16, 16, 3, 1, 368, 240, 0.89),
    (16, 16, 3, 1, 368, 480, 1.69),
    (16, 16, 3, 1, 368, 640, 2.31),
    (16, 16, 3, 1, 368, 960, 3.34),
    (16, 16, 3, 1, 368, 1920, 6.17),
    (32, 32, 3, 1, 368, 120, 0.39),
    (32, 32, 3, 1, 368, 240, 0.71),
    (32, 32, 3, 1, 368, 480, 1.36),
    (32, 32, 3, 1, 368, 640, 1.93),
    (32, 32, 3, 1, 368, 960, 2.65),
    (32, 32, 3, 1, 368, 1920, 4.10),
    (64, 64, 3, 1, 368, 120, 0.41),
    (64, 64, 3, 1, 368, 240, 0.78),
    (64, 64, 3, 1, 368, 480, 1.50),
    (64, 64, 3, 1, 368, 640, 2.06),
    (64, 64, 3, 1, 368, 960, 2.57),
    (64, 64, 3, 1, 368, 1920, 3.25),
    (128, 128, 3, 1, 368, 120, 0.23),
    (128, 128, 3, 1, 368, 480, 0.69),
    (128, 128, 3, 1, 368, 640, 1.50),
    (128, 128, 3, 1, 368, 960, 1.04),
    (128, 128, 3, 1, 368, 1920, 1.05),
    (16, 16, 3, 1, 736, 960, 3.34),
    (3, 16, 3, 2, 1472, 1920, 9.4),
    (16, 32, 3, 2, 736, 960, 1.62),
    (32, 64, 3, 2, 368, 480, 0.77),
    (64, 128, 3, 2, 184, 240, 0.45),
    (64, 64, 3, 1, 184, 240, 0.79),
    (128, 128, 3, 1, 92, 120, 0.33),
    (16, 3, 3, 1, 1472, 1920, 12.5),
    (3, 64, 7, 2, 1088, 1920, 12.1),
    (16, 16, 5, 1, 540, 960, 8.0),
    (32, 16, 1, 1, 540, 960, 1.89),
    (8, 32, 3, 1, 1152, 1104, 3.5),
    (64, 64, 3, 1, 92, 480, 1.48),
    (16, 16, 3, 1, 8, 512, 1.02),
    (16, 16, 3, 1, 16, 512, 0.96),
    (16, 16, 3, 1, 32, 512, 1.28),
    (16, 16, 3, 1, 64, 512, 1.74),
    (64, 64, 3, 1, 8, 640, 0.96),
    (64, 64, 3, 1, 16, 640, 1.08),
    (64, 64, 3, 1, 32, 640, 1.77),
]
# The cost model may send a layer to the banded path only when that path won by at least this much.
_BANDED_MIN_ROUTED_SPEEDUP = 1.2
# Layers within this much of the break-even must stay on conv3d.
_BANDED_NO_GAIN = 1.05


def _banded_conv3d_config(
    C_in=16,
    C_out=16,
    K=3,
    stride=1,
    H=128,
    W=640,
    B=1,
    activation_fn=None,
    batch_norm_mode=BatchNormMode.NONE,
    residual_add_loc=ResidualAddLoc.NONE,
    D=1,
    K_d=1,
    dilation=1,
    pad_d=0,
    K_w=None,
    pads=None,
    stride_w=None,
) -> Conv3dConfig:
    """
    A Conv3dConfig for a K x K_w filter (K_w defaults to K) with padding (top, bottom, left, right), by default
    K // 2 on every side, as bench_conv.py builds its layers. stride_w defaults to stride.
    """
    K_w = K if K_w is None else K_w
    stride_w = stride if stride_w is None else stride_w
    pad_top, pad_bottom, pad_left, pad_right = (K // 2, K // 2, K_w // 2, K_w // 2) if pads is None else pads
    H_out = (H + pad_top + pad_bottom - dilation * (K - 1) - 1) // stride + 1
    W_out = (W + pad_left + pad_right - dilation * (K_w - 1) - 1) // stride_w + 1
    D_out = (D + 2 * pad_d - (K_d - 1) - 1) + 1
    return Conv3dConfig(
        stride_d=1,
        stride_h=stride,
        stride_w=stride_w,
        pad_d_left=pad_d,
        pad_d_right=pad_d,
        pad_h_top=pad_top,
        pad_h_bottom=pad_bottom,
        pad_w_left=pad_left,
        pad_w_right=pad_right,
        dilation_d=1,
        dilation_h=dilation,
        dilation_w=dilation,
        has_bias=True,
        has_activation=activation_fn is not None,
        activation_fn=activation_fn,
        batch_norm_mode=batch_norm_mode,
        output_pre_norm=False,
        residual_add_loc=residual_add_loc,
        B=B,
        C_in=C_in,
        C_out=C_out,
        D=D,
        H=H,
        W=W,
        K_d=K_d,
        K_h=K,
        K_w=K_w,
        D_out=D_out,
        H_out=H_out,
        W_out=W_out,
    )


@pytest.mark.fast
def test_routed_layers_are_never_slower_on_measured_points():
    """Every measured layer: routed implies the banded path won clearly, and a layer without a gain is not routed."""

    def decide():
        return [
            _banded_wins(
                _banded_conv3d_config(C_in=c_in, C_out=c_out, K=k, stride=stride, H=h, W=w), nl.bfloat16, False
            )
            for c_in, c_out, k, stride, h, w, _ in _BANDED_MEASURED
        ]

    routed = _on_host(decide)
    for (c_in, c_out, k, stride, h, w, speedup), is_routed in zip(_BANDED_MEASURED, routed, strict=True):
        layer = f"{c_in}->{c_out} k{k} s{stride} {h}x{w}"
        if is_routed:
            assert speedup >= _BANDED_MIN_ROUTED_SPEEDUP, f"{layer} routed to the banded path but measured {speedup}x"
        if speedup < _BANDED_NO_GAIN:
            assert not is_routed, f"{layer} routed to the banded path but measured {speedup}x"
    assert sum(routed) >= 15, "the cost model should still route the wide thin layers"


@pytest.mark.fast
def test_thin_wide_layer_is_routed_and_the_rest_are_not():
    def decide():
        return {
            "thin_wide": _banded_wins(_banded_conv3d_config(), nl.bfloat16, False),
            "fp16": _banded_wins(_banded_conv3d_config(), nl.float16, False),
            "fp32": _banded_wins(_banded_conv3d_config(), nl.float32, False),
            "narrow": _banded_wins(_banded_conv3d_config(W=128), nl.bfloat16, False),
            "few_rows": _banded_wins(_banded_conv3d_config(H=8), nl.bfloat16, False),
            "channels_128": _banded_wins(_banded_conv3d_config(C_in=128, C_out=128, W=960), nl.bfloat16, False),
            "caller_sbm": _banded_wins(_banded_conv3d_config(), nl.bfloat16, True),
            "batch_norm": _banded_wins(_banded_conv3d_config(batch_norm_mode=BatchNormMode.EVAL), nl.bfloat16, False),
            "residual": _banded_wins(
                _banded_conv3d_config(residual_add_loc=ResidualAddLoc.POST_ACT), nl.bfloat16, False
            ),
            "squared_relu": _banded_wins(
                _banded_conv3d_config(activation_fn=ActFnType.SquaredReLU), nl.bfloat16, False
            ),
            "relu": _banded_wins(_banded_conv3d_config(activation_fn=ActFnType.ReLU), nl.bfloat16, False),
            "unequal_strides": _banded_wins(
                _banded_conv3d_config(
                    C_in=16, C_out=16, K=5, K_w=3, stride=2, stride_w=1, H=128, W=640, pads=(2, 1, 0, 2)
                ),
                nl.bfloat16,
                False,
            ),
            "depth": _banded_wins(_banded_conv3d_config(D=4, K_d=3), nl.bfloat16, False),
            "depth_padding": _banded_wins(_banded_conv3d_config(pad_d=1), nl.bfloat16, False),
            "dilated": _banded_wins(_banded_conv3d_config(dilation=2), nl.bfloat16, False),
            "stride_3": _banded_wins(_banded_conv3d_config(stride=3, W=1920), nl.bfloat16, False),
            "filter_9": _banded_wins(_banded_conv3d_config(K=9), nl.bfloat16, False),
            "batch_17": _banded_wins(_banded_conv3d_config(B=17), nl.bfloat16, False),
        }

    decision = _on_host(decide)
    assert decision["thin_wide"] and decision["fp16"] and decision["relu"] and decision["unequal_strides"]
    assert not decision["fp32"]
    for name in (
        "narrow",
        "few_rows",
        "channels_128",
        "caller_sbm",
        "batch_norm",
        "residual",
        "squared_relu",
        "depth",
        "depth_padding",
        "dilated",
        "stride_3",
        "filter_9",
        "batch_17",
    ):
        assert not decision[name], name


@pytest.mark.fast
def test_every_routed_layer_has_a_banded_plan():
    """
    The router must never turn a call conv3d accepts into a failure: every layer it routes, over a grid of channel
    counts, filters, strides, paddings and image sizes up to the routing limits, has a band plan.
    """
    channels = (1, 3, 16, 33, 64)
    filters = ((1, 1), (2, 2), (3, 3), (5, 5), (7, 7), (8, 8), (1, 7), (7, 1), (3, 8))
    layers = list(
        itertools.product(channels, channels, filters, (1, 2), (False, True), (64, 4096), (300, 1024, 4096), (1, 16))
    )

    def decide():
        routed = 0
        unplanned = []
        for c_in, c_out, (k_h, k_w), stride, unpadded, h, w, batch in layers:
            pads = (0, 0, 0, 0) if unpadded else None
            conv3d_cfg = _banded_conv3d_config(
                C_in=c_in, C_out=c_out, K=k_h, K_w=k_w, stride=stride, H=h, W=w, B=batch, pads=pads
            )
            if conv3d_cfg.H_out < 1 or conv3d_cfg.W_out < 1 or not _banded_wins(conv3d_cfg, nl.bfloat16, False):
                continue
            routed += 1
            layer = f"{c_in}->{c_out} k{k_h}x{k_w} s{stride} unpadded={unpadded} {h}x{w} B={batch}"
            # One program (LNC=1, tap fold allowed) and two (LNC=2, no tap fold): both plans must exist.
            for n_prgs in (1, 2):
                try:
                    _build_conv2d_band_tile_config(conv3d_cfg, sizeinbytes(nl.bfloat16), n_prgs)
                except Exception as error:  # noqa: BLE001 - any failure of the plan is a routing bug
                    unplanned.append(f"{layer} n_prgs={n_prgs}: {error}")
        return routed, unplanned

    routed, unplanned = _on_host(decide)
    assert routed >= 100, "the grid should route a good share of its layers"
    assert not unplanned, f"{len(unplanned)} routed layers have no banded plan, first: {unplanned[:3]}"


# (C_in, C_out, K, stride, H, W, B, programs, measured speedup of the banded path over conv3d's low-channel path):
# padding K // 2, bf16, trn2, profiled device time of the fifth of five back-to-back calls, one program = LNC=1 and two =
# LNC=2. The low-channel path packs a program's images into separate tensor-engine row tiles, the banded path does not.
_BANDED_BATCH_MEASURED = [
    (16, 16, 3, 1, 368, 960, 1, 1, 6.83),
    (16, 16, 3, 1, 368, 960, 2, 1, 3.95),
    (16, 16, 3, 1, 368, 960, 4, 1, 3.58),
    (16, 16, 3, 1, 368, 960, 8, 1, 3.99),
    (16, 16, 3, 1, 368, 960, 1, 2, 5.88),
    (16, 16, 3, 1, 368, 960, 2, 2, 3.38),
    (16, 16, 3, 1, 368, 960, 4, 2, 1.87),
    (16, 16, 3, 1, 368, 960, 8, 2, 1.87),
    (32, 32, 3, 1, 368, 960, 1, 1, 2.78),
    (32, 32, 3, 1, 368, 960, 2, 1, 1.59),
    (32, 32, 3, 1, 368, 960, 4, 1, 1.47),
    (32, 32, 3, 1, 368, 960, 8, 1, 1.44),
    (32, 32, 3, 1, 368, 960, 1, 2, 4.90),
    (32, 32, 3, 1, 368, 960, 2, 2, 2.71),
    (32, 32, 3, 1, 368, 960, 4, 2, 1.58),
    (32, 32, 3, 1, 368, 960, 8, 2, 1.42),
    (64, 64, 3, 1, 368, 960, 1, 1, 2.88),
    (64, 64, 3, 1, 368, 960, 2, 1, 0.79),
    (64, 64, 3, 1, 368, 960, 4, 1, 0.80),
    (64, 64, 3, 1, 368, 960, 8, 1, 0.79),
    (64, 64, 3, 1, 368, 960, 1, 2, 5.22),
    (64, 64, 3, 1, 368, 960, 2, 2, 2.79),
    (64, 64, 3, 1, 368, 960, 4, 2, 0.85),
    (64, 64, 3, 1, 368, 960, 8, 2, 0.89),
    (16, 16, 3, 1, 368, 480, 1, 1, 5.49),
    (16, 16, 3, 1, 368, 480, 2, 1, 3.96),
    (16, 16, 3, 1, 368, 480, 4, 1, 4.49),
    (16, 16, 3, 1, 368, 480, 8, 1, 4.32),
    (16, 16, 3, 1, 368, 480, 1, 2, 3.17),
    (16, 16, 3, 1, 368, 480, 2, 2, 1.79),
    (16, 16, 3, 1, 368, 480, 4, 2, 1.12),
    (16, 16, 3, 1, 368, 480, 8, 2, 1.13),
    (32, 32, 3, 1, 368, 480, 1, 1, 2.56),
    (32, 32, 3, 1, 368, 480, 2, 1, 1.81),
    (32, 32, 3, 1, 368, 480, 4, 1, 1.69),
    (32, 32, 3, 1, 368, 480, 8, 1, 1.84),
    (32, 32, 3, 1, 368, 480, 1, 2, 2.76),
    (32, 32, 3, 1, 368, 480, 2, 2, 1.61),
    (32, 32, 3, 1, 368, 480, 4, 2, 1.08),
    (32, 32, 3, 1, 368, 480, 8, 2, 1.06),
    (16, 3, 3, 1, 368, 960, 1, 1, 6.15),
    (16, 3, 3, 1, 368, 960, 2, 1, 4.21),
    (16, 3, 3, 1, 368, 960, 4, 1, 4.35),
    (16, 3, 3, 1, 368, 960, 8, 1, 4.30),
    (16, 3, 3, 1, 368, 960, 1, 2, 5.23),
    (16, 3, 3, 1, 368, 960, 2, 2, 3.27),
    (16, 3, 3, 1, 368, 960, 4, 2, 1.96),
    (16, 3, 3, 1, 368, 960, 8, 2, 2.00),
    (32, 64, 3, 1, 368, 960, 1, 1, 5.36),
    (32, 64, 3, 1, 368, 960, 2, 1, 2.82),
    (32, 64, 3, 1, 368, 960, 4, 1, 1.52),
    (32, 64, 3, 1, 368, 960, 1, 2, 6.79),
    (32, 64, 3, 1, 368, 960, 2, 2, 3.63),
    (32, 64, 3, 1, 368, 960, 4, 2, 1.94),
    (16, 64, 3, 1, 368, 960, 1, 1, 5.61),
    (16, 64, 3, 1, 368, 960, 2, 1, 2.92),
    (16, 64, 3, 1, 368, 960, 4, 1, 1.41),
    (16, 64, 3, 1, 368, 960, 1, 2, 5.32),
    (16, 64, 3, 1, 368, 960, 2, 2, 3.11),
    (16, 64, 3, 1, 368, 960, 4, 2, 1.57),
    (64, 32, 3, 1, 368, 960, 1, 1, 1.99),
    (64, 32, 3, 1, 368, 960, 2, 1, 1.04),
    (64, 32, 3, 1, 368, 960, 4, 1, 1.01),
    (64, 32, 3, 1, 368, 960, 1, 2, 3.53),
    (64, 32, 3, 1, 368, 960, 2, 2, 1.86),
    (64, 32, 3, 1, 368, 960, 4, 2, 1.05),
    (64, 16, 3, 1, 368, 960, 1, 1, 2.33),
    (64, 16, 3, 1, 368, 960, 2, 1, 1.19),
    (64, 16, 3, 1, 368, 960, 4, 1, 1.16),
    (64, 16, 3, 1, 368, 960, 1, 2, 4.04),
    (64, 16, 3, 1, 368, 960, 2, 2, 2.17),
    (64, 16, 3, 1, 368, 960, 4, 2, 1.25),
    (48, 48, 3, 1, 368, 960, 1, 1, 2.92),
    (48, 48, 3, 1, 368, 960, 2, 1, 0.82),
    (48, 48, 3, 1, 368, 960, 4, 1, 0.82),
    (48, 48, 3, 1, 368, 960, 1, 2, 5.45),
    (48, 48, 3, 1, 368, 960, 2, 2, 2.90),
    (48, 48, 3, 1, 368, 960, 4, 2, 0.88),
    (16, 32, 3, 2, 736, 960, 1, 1, 4.66),
    (16, 32, 3, 2, 736, 960, 2, 1, 3.06),
    (16, 32, 3, 2, 736, 960, 4, 1, 3.01),
    (16, 32, 3, 2, 736, 960, 1, 2, 4.27),
    (16, 32, 3, 2, 736, 960, 2, 2, 2.31),
    (16, 32, 3, 2, 736, 960, 4, 2, 1.45),
    (3, 16, 3, 2, 736, 960, 1, 1, 6.71),
    (3, 16, 3, 2, 736, 960, 2, 1, 4.70),
    (3, 16, 3, 2, 736, 960, 4, 1, 4.63),
    (3, 16, 3, 2, 736, 960, 8, 1, 4.91),
    # RGB stems on two programs, without the tap fold there (_tap_fold): with it they measured 1.82x, 0.98x, 0.59x and
    # 0.55x (3 -> 16) and 4.91x, 2.53x, 1.34x (3 -> 64, 7 x 7).
    (3, 16, 3, 2, 736, 960, 1, 2, 4.07),
    (3, 16, 3, 2, 736, 960, 2, 2, 2.24),
    (3, 16, 3, 2, 736, 960, 4, 2, 1.39),
    (3, 16, 3, 2, 736, 960, 8, 2, 1.31),
    (3, 64, 7, 2, 544, 960, 1, 1, 17.43),
    (3, 64, 7, 2, 544, 960, 2, 1, 9.87),
    (3, 64, 7, 2, 544, 960, 4, 1, 5.99),
    (3, 64, 7, 2, 544, 960, 1, 2, 13.51),
    (3, 64, 7, 2, 544, 960, 2, 2, 7.27),
    (3, 64, 7, 2, 544, 960, 4, 2, 3.93),
]
# A routed layer must have measured at least this much faster; one measured slower must not be routed.
_BANDED_BATCH_MIN_ROUTED_SPEEDUP = 1.1


def test_routed_layers_win_at_every_measured_batch():
    """
    Every measured (layer, batch, programs) point: routed implies the banded path won, and a point it lost on is not
    routed. Covers the 33 to 64 input-channel layers the low-channel path's image packing wins once a program holds
    two or more images.
    """
    points = []
    for C_in, C_out, K, stride, H, W, B, n_prgs, speedup in _BANDED_BATCH_MEASURED:
        cfg = _banded_conv3d_config(C_in=C_in, C_out=C_out, K=K, stride=stride, H=H, W=W, B=B)
        points.append((f"{C_in}->{C_out} k{K} s{stride} {H}x{W} B={B} programs={n_prgs}", cfg, n_prgs, speedup))
    decisions = _on_host(lambda: [_banded_wins(cfg, nl.bfloat16, False, n_prgs) for _, cfg, n_prgs, _ in points])
    routed_batched = 0
    for (layer, cfg, n_prgs, speedup), routed in zip(points, decisions, strict=True):
        if routed:
            assert speedup >= _BANDED_BATCH_MIN_ROUTED_SPEEDUP, f"{layer} routed but measured {speedup}x"
            routed_batched += cfg.B > n_prgs
        if speedup < 1.0:
            assert not routed, f"{layer} measured {speedup}x but routed"
    assert routed_batched >= 25, "the thin layers should stay routed with several images per program"


@pytest.mark.parametrize(
    "C_in, B, n_prgs, routed",
    [
        (64, 1, 1, True),
        (64, 2, 1, False),
        (64, 2, 2, True),
        (64, 3, 2, False),
        (48, 2, 1, False),
        (33, 2, 1, False),
        (32, 2, 1, True),
        (32, 16, 2, True),
        (16, 8, 1, True),
    ],
)
def test_two_packed_images_keep_wide_layers_off_the_banded_path(C_in, B, n_prgs, routed):
    """33 to 64 input channels are routed only while each program holds one image; up to 32 at any batch."""
    cfg = _banded_conv3d_config(C_in=C_in, C_out=C_in, K=3, H=368, W=960, B=B)
    assert _on_host(lambda: _banded_wins(cfg, nl.bfloat16, False, n_prgs)) == routed


# (C_in, C_out, K, stride, H, W, tap fold on one program): RGB stems fold filter columns onto the empty contraction
# rows on one program; thin layers with more input channels have no rows to spare.
_TAP_FOLD_LAYERS = [
    (3, 16, 3, 2, 736, 960, 3),
    (3, 64, 7, 2, 544, 960, 4),
    (3, 16, 3, 2, 1472, 1920, 3),
    (16, 16, 3, 1, 368, 960, 1),
    (16, 3, 3, 1, 368, 960, 1),
    (64, 64, 3, 1, 368, 960, 1),
]


@pytest.mark.parametrize("C_in, C_out, K, stride, H, W, fold_one_program", _TAP_FOLD_LAYERS)
def test_tap_fold_on_one_program_only(C_in, C_out, K, stride, H, W, fold_one_program):
    """
    The tap fold is chosen on one program (LNC=1) and is always 1 on two (LNC=2), where the row DMAs, which the fold
    multiplies, set the time; the plans carry the fold they were built with.
    """
    cfg = _banded_conv3d_config(C_in=C_in, C_out=C_out, K=K, stride=stride, H=H, W=W)
    folds = _on_host(
        lambda: [_build_conv2d_band_tile_config(cfg, sizeinbytes(nl.bfloat16), n_prgs).taps_folded for n_prgs in (1, 2)]
    )
    assert folds == [fold_one_program, 1]


# (C_in, C_out, K, H, W, measured speedup of the banded path over conv3d_transpose): stride 2, filter K x K, torch
# padding and output_padding of bench_conv.py (K = 2: 0 / 0, K = 3: 1 / 1, K = 4: 1 / 0), input H x W, bf16, one trn2 core.
_TRANSPOSE_MEASURED = [
    (64, 16, 4, 736, 960, 15.25),
    (64, 16, 4, 368, 576, 10.30),
    (32, 16, 2, 540, 960, 8.96),
    (16, 3, 4, 184, 240, 8.44),
    (64, 16, 4, 184, 480, 7.47),
    (32, 16, 2, 184, 480, 4.43),
    (64, 16, 4, 184, 240, 3.69),
    (8, 8, 4, 92, 240, 3.40),
    (32, 16, 4, 92, 240, 3.36),
    (128, 32, 4, 368, 480, 3.24),
    (64, 16, 4, 32, 240, 3.06),
    (64, 32, 4, 92, 240, 3.06),
    (16, 16, 3, 92, 240, 2.66),
    (3, 3, 2, 92, 240, 2.56),
    (32, 32, 3, 92, 240, 2.40),
    (64, 64, 4, 92, 240, 2.39),
    (64, 16, 4, 184, 120, 2.38),
    (16, 16, 2, 92, 240, 1.94),
    (64, 16, 4, 24, 128, 1.89),
    (32, 16, 2, 32, 240, 1.78),
    (64, 16, 4, 16, 240, 1.74),
    (64, 16, 4, 184, 60, 1.56),
    (32, 16, 2, 184, 120, 1.36),
    (128, 32, 4, 92, 240, 1.30),
    (64, 16, 4, 8, 240, 1.07),
    (32, 16, 2, 16, 240, 1.03),
    (128, 64, 4, 92, 240, 1.00),
    (32, 16, 2, 8, 240, 0.98),
    (64, 16, 4, 4, 240, 0.91),
]
# The same on a logical core of two physical cores (LNC=2), where each core gets half of the work: near the work floor
# both paths sit at the launch floor.
_TRANSPOSE_MEASURED_LNC2 = [
    (64, 16, 4, 736, 960, 14.80),
    (64, 16, 4, 368, 576, 9.93),
    (32, 16, 2, 540, 960, 8.72),
    (64, 16, 4, 184, 480, 6.99),
    (32, 16, 2, 184, 480, 4.00),
    (16, 3, 4, 184, 240, 3.53),
    (64, 16, 4, 184, 240, 3.50),
    (128, 32, 4, 368, 480, 3.12),
    (32, 16, 2, 64, 480, 2.98),
    (8, 8, 4, 92, 240, 2.93),
    (64, 32, 4, 92, 240, 2.87),
    (16, 16, 3, 92, 240, 2.39),
    (32, 32, 3, 92, 240, 2.31),
    (16, 16, 3, 48, 240, 1.84),
    (64, 16, 4, 32, 240, 1.77),
    (64, 16, 4, 24, 240, 1.37),
    (32, 16, 2, 16, 240, 1.05),
    (64, 16, 4, 8, 240, 1.02),
    (64, 16, 4, 16, 240, 1.00),
    (16, 16, 3, 32, 240, 1.00),
    (128, 64, 4, 92, 240, 1.00),
]
_TRANSPOSE_PADDING = {2: (0, 0), 3: (1, 1), 4: (1, 0)}


def _transpose_banded_wins(
    C_in=64,
    C_out=16,
    K=4,
    H=64,
    W=240,
    B=1,
    dtype=nl.bfloat16,
    stride=2,
    pad=None,
    out_pad=None,
    activation_fn=None,
    filter_shape="KDHW_CI_CO",
    has_caller_sbm=False,
    D=1,
    K_d=1,
    stride_d=1,
    dilation=1,
    K_w=None,
    padding=None,
    output_padding=None,
):
    """
    _banded_transpose_wins for a K x K_w filter, torch-style padding and output_padding (K defaults of bench_conv.py).
    padding (pad_d_lo, pad_d_hi, pad_h_lo, pad_h_hi, pad_w_lo, pad_w_hi) and output_padding override pad and out_pad.
    """
    K_w = K if K_w is None else K_w
    default_pad, default_out_pad = _TRANSPOSE_PADDING.get(K, (0, 0))
    pad = default_pad if pad is None else pad
    out_pad = default_out_pad if out_pad is None else out_pad
    padding = (0, 0, pad, pad, pad, pad) if padding is None else padding
    output_padding = (0, out_pad, out_pad) if output_padding is None else output_padding
    return _banded_transpose_wins(
        (B, C_in, D, H, W),
        (K_d, K, K_w, C_in, C_out),
        dtype,
        (stride_d, stride, stride),
        padding,
        (1, dilation, dilation),
        output_padding,
        activation_fn,
        filter_shape,
        has_caller_sbm,
    )


@pytest.mark.fast
@pytest.mark.parametrize("measured", [_TRANSPOSE_MEASURED, _TRANSPOSE_MEASURED_LNC2], ids=["lnc1", "lnc2"])
def test_routed_transposed_layers_are_never_slower_on_measured_points(measured):
    """Every measured layer: routed implies the banded path won clearly, and a layer without a gain is not routed."""

    def decide():
        return [_transpose_banded_wins(C_in=c_in, C_out=c_out, K=k, H=h, W=w) for c_in, c_out, k, h, w, _ in measured]

    routed = _on_host(decide)
    for (c_in, c_out, k, h, w, speedup), is_routed in zip(measured, routed, strict=True):
        layer = f"{c_in}->{c_out} k{k} {h}x{w}"
        if is_routed:
            assert speedup >= _BANDED_MIN_ROUTED_SPEEDUP, f"{layer} routed to the banded path but measured {speedup}x"
        if speedup < _BANDED_NO_GAIN:
            assert not is_routed, f"{layer} routed to the banded path but measured {speedup}x"
    assert sum(routed) >= 12, "the cost model should still route the wide thin layers"


# (C_in, C_out, K, H, W, B, programs, measured speedup of the banded path over conv3d_transpose's own path): stride 2,
# padding and output_padding of _TRANSPOSE_PADDING, input H x W, bf16, trn2, profiled device time of the fifth of five
# back-to-back calls, one program = LNC=1 and two = LNC=2. conv3d_transpose's own path scales linearly with the batch
# (it has no image packing), so the gain holds or grows with B and the router needs no batch term.
_TRANSPOSE_BATCH_MEASURED = [
    (64, 16, 4, 368, 480, 1, 1, 24.12),
    (64, 16, 4, 368, 480, 2, 1, 25.84),
    (64, 16, 4, 368, 480, 4, 1, 26.74),
    (64, 16, 4, 368, 480, 1, 2, 16.37),
    (64, 16, 4, 368, 480, 2, 2, 18.24),
    (64, 16, 4, 368, 480, 4, 2, 19.78),
    (32, 16, 2, 270, 480, 1, 1, 17.98),
    (32, 16, 2, 270, 480, 2, 1, 19.81),
    (32, 16, 2, 270, 480, 4, 1, 20.72),
    (32, 16, 2, 270, 480, 1, 2, 9.75),
    (32, 16, 2, 270, 480, 2, 2, 10.91),
    (32, 16, 2, 270, 480, 4, 2, 11.55),
    (128, 32, 4, 184, 240, 1, 1, 3.45),
    (128, 32, 4, 184, 240, 2, 1, 3.65),
    (128, 32, 4, 184, 240, 4, 1, 3.79),
    (128, 32, 4, 184, 240, 1, 2, 2.68),
    (128, 32, 4, 184, 240, 2, 2, 3.00),
    (128, 32, 4, 184, 240, 4, 2, 3.26),
    (16, 16, 3, 184, 480, 1, 1, 22.51),
    (16, 16, 3, 184, 480, 2, 1, 26.15),
    (16, 16, 3, 184, 480, 4, 1, 28.24),
    (16, 16, 3, 184, 480, 1, 2, 11.98),
    (16, 16, 3, 184, 480, 2, 2, 13.62),
    (16, 16, 3, 184, 480, 4, 2, 14.70),
    (64, 32, 4, 184, 480, 1, 1, 16.84),
    (64, 32, 4, 184, 480, 2, 1, 18.56),
    (64, 32, 4, 184, 480, 4, 1, 19.58),
    (64, 32, 4, 184, 480, 1, 2, 12.72),
    (64, 32, 4, 184, 480, 2, 2, 14.18),
    (64, 32, 4, 184, 480, 4, 2, 14.93),
    (16, 3, 4, 368, 480, 1, 1, 59.62),
    (16, 3, 4, 368, 480, 2, 1, 77.21),
    (16, 3, 4, 368, 480, 4, 1, 95.75),
    (16, 3, 4, 368, 480, 1, 2, 16.43),
    (16, 3, 4, 368, 480, 4, 2, 20.96),
    (64, 64, 4, 184, 240, 1, 1, 7.62),
    (64, 64, 4, 184, 240, 2, 1, 8.16),
    (64, 64, 4, 184, 240, 4, 1, 8.52),
    (64, 64, 4, 184, 240, 1, 2, 5.88),
    (64, 64, 4, 184, 240, 2, 2, 6.01),
    (64, 64, 4, 184, 240, 4, 2, 6.33),
]


@pytest.mark.fast
def test_routed_transposed_layers_win_at_every_measured_batch():
    """
    Every measured (layer, batch, programs) point: a routed layer won clearly at that batch on that many programs, so
    the transposed router needs no batch term (unlike conv3d's, whose low-channel path packs images).
    """

    def decide():
        return [
            _transpose_banded_wins(C_in=c_in, C_out=c_out, K=k, H=h, W=w, B=b)
            for c_in, c_out, k, h, w, b, _, _ in _TRANSPOSE_BATCH_MEASURED
        ]

    routed = _on_host(decide)
    for (c_in, c_out, k, h, w, b, n_prgs, speedup), is_routed in zip(_TRANSPOSE_BATCH_MEASURED, routed, strict=True):
        layer = f"{c_in}->{c_out} k{k} {h}x{w} B={b} programs={n_prgs}"
        if is_routed:
            assert speedup >= _BANDED_MIN_ROUTED_SPEEDUP, f"{layer} routed to the banded path but measured {speedup}x"
    batched = [r for (*_, b, _, _), r in zip(_TRANSPOSE_BATCH_MEASURED, routed, strict=True) if b > 1]
    assert sum(batched) >= 20, "the thin transposed layers should stay routed with several images"


@pytest.mark.fast
def test_thin_transposed_layer_is_routed_and_the_rest_are_not():
    def decide():
        return {
            "thin": _transpose_banded_wins(),
            "fp16": _transpose_banded_wins(dtype=nl.float16),
            "fp32": _transpose_banded_wins(dtype=nl.float32),
            "relu": _transpose_banded_wins(activation_fn=ActFnType.ReLU),
            # the integration tests' layers: K_h != K_w with unequal padding and output_padding, padding past K - 1, lo != hi
            "unequal_padding": _transpose_banded_wins(
                K=4, K_w=2, H=40, W=480, padding=(0, 0, 1, 1, 0, 0), output_padding=(0, 1, 0)
            ),
            "crop_padding": _transpose_banded_wins(K=4, H=40, W=480, pad=4),
            "asymmetric_padding": _transpose_banded_wins(K=4, H=40, W=240, padding=(0, 0, 2, 0, 1, 3)),
            "squared_relu": _transpose_banded_wins(activation_fn=ActFnType.SquaredReLU),
            "co_ci_layout": _transpose_banded_wins(filter_shape="KDHW_CO_CI"),
            "caller_sbm": _transpose_banded_wins(has_caller_sbm=True),
            "depth": _transpose_banded_wins(D=4, K_d=3),
            "stride_d": _transpose_banded_wins(stride_d=2),
            "dilated": _transpose_banded_wins(dilation=2),
            "stride_1": _transpose_banded_wins(stride=1),
            "stride_3": _transpose_banded_wins(stride=3),
            "filter_1": _transpose_banded_wins(K=1),
            "filter_5": _transpose_banded_wins(K=5),
            "wide_cout": _transpose_banded_wins(C_in=64, C_out=96),
            "channels_256": _transpose_banded_wins(C_in=256, C_out=16),
            "batch_17": _transpose_banded_wins(B=17),
            "huge": _transpose_banded_wins(H=4096, W=4096),
            "empty_output": _transpose_banded_wins(K=2, H=1, W=1, pad=1),
        }

    decision = _on_host(decide)
    routed_names = ("thin", "fp16", "relu", "unequal_padding", "crop_padding", "asymmetric_padding")
    for name in routed_names:
        assert decision[name], name
    for name, routed in decision.items():
        if name not in routed_names:
            assert not routed, name


# Inputs the banded transposed path must refuse, at stride 2: x_in [B, C_in, 1, H, W] in bfloat16, filters
# [1, K_h, K_w, C_in, C_out] in filters_dtype, a [C_out] bias in bias_dtype (None for no bias), and the error raised.
_BANDED_TRANSPOSE_REJECTED = [
    pytest.param((1, 16, 1, 8, 16), (1, 2, 2, 16, 16), nl.float16, None, "dtype mismatch", id="filters_dtype"),
    pytest.param((1, 16, 1, 8, 16), (1, 2, 2, 8, 16), nl.bfloat16, None, "C_in mismatch", id="filters_c_in"),
    pytest.param((1, 16, 1, 8, 16), (1, 2, 2, 16, 16), nl.bfloat16, nl.float32, "bias dtype mismatch", id="bias_dtype"),
    pytest.param(
        (1, 16, 1, 8, 16), (1, 2, 1, 16, 16), nl.bfloat16, None, "phase 1 reads no filter column", id="column_phase"
    ),
    pytest.param((1, 256, 1, 8, 16), (1, 2, 2, 256, 16), nl.bfloat16, None, "C_in=256 must be at most", id="c_in"),
    pytest.param(
        (1, 16, 1, 8, 16), (1, 2, 2, 16, 96), nl.bfloat16, None, "a block holds whole row phases", id="c_out_x_stride"
    ),
]


@pytest.mark.parametrize("x_shape, filters_shape, filters_dtype, bias_dtype, error", _BANDED_TRANSPOSE_REJECTED)
@pytest.mark.fast
def test_banded_transpose_rejects_what_it_cannot_compute(x_shape, filters_shape, filters_dtype, bias_dtype, error):
    """
    The banded transposed path names the cause when it refuses a call: inputs conv3d_transpose's general path would
    refuse (the banded path bypasses its checks), an output column phase that no filter column reaches (K_w = 1 at
    stride 2) and channel counts its band plan cannot hold.
    """
    x_in = _as_tensor(_ShapeOnlyTensor(x_shape, nl.bfloat16))
    filters = _as_tensor(_ShapeOnlyTensor(filters_shape, filters_dtype))
    bias = None if bias_dtype is None else _as_tensor(_ShapeOnlyTensor((filters_shape[4],), bias_dtype))
    with pytest.raises(AssertionError, match=error):
        _on_host(
            lambda: _conv3d_transpose_banded(
                x_in, filters, bias, (1, 2, 2), (0, 0, 0, 0, 0, 0), (1, 1, 1), (0, 0, 0), None, True
            )
        )


@pytest.mark.fast
def test_every_routed_transposed_layer_has_a_banded_plan():
    """
    The router must never turn a call conv3d_transpose accepts into a failure: every layer it routes, over a grid of
    channel counts, filters, paddings, output paddings and image sizes up to the routing limits, has a banded config
    and band plan.
    """
    channels = (1, 3, 16, 33, 64, 128)
    filters = ((2, 2), (3, 3), (4, 4), (2, 4), (4, 2), (3, 2))
    layers = list(
        itertools.product(channels, channels, filters, (0, 1, 2), (0, 1), (8, 2048), (60, 240, 2048), (1, 16))
    )

    def decide():
        routed = 0
        unplanned = []
        for c_in, c_out, (k_h, k_w), pad, out_pad, h, w, batch in layers:
            if not _transpose_banded_wins(
                C_in=c_in, C_out=c_out, K=k_h, K_w=k_w, pad=pad, out_pad=out_pad, H=h, W=w, B=batch
            ):
                continue
            routed += 1
            layer = f"{c_in}->{c_out} k{k_h}x{k_w} pad={pad} out_pad={out_pad} {h}x{w} B={batch}"
            try:
                cfg = _build_conv2d_transpose_banded_config(
                    _as_tensor(_ShapeOnlyTensor((batch, c_in, h, w), nl.bfloat16)),
                    _as_tensor(_ShapeOnlyTensor((k_h, k_w, c_in, c_out), nl.bfloat16)),
                    None,
                    (2, 2),
                    (pad, pad, pad, pad),
                    (1, 1),
                    (out_pad, out_pad),
                    None,
                    True,
                )
                col_taps = _transpose_phase_taps(cfg.K_w, cfg.stride_w, cfg.pad_w_left, cfg.dilation_w)
                if cfg.H_out < 1 or cfg.W_out < 1:
                    unplanned.append(f"{layer}: empty output")
                for phase in range(min(cfg.stride_w, cfg.W_out)):
                    if len(col_taps[phase]) == 0:
                        unplanned.append(f"{layer}: output column phase {phase} gets no filter column")
                _build_transpose_band_tile_config(cfg, sizeinbytes(nl.bfloat16))
            except Exception as error:  # noqa: BLE001 - any failure of the plan is a routing bug
                unplanned.append(f"{layer}: {error}")
        return routed, unplanned

    routed, unplanned = _on_host(decide)
    assert routed >= 100, "the grid should route a good share of its layers"
    assert not unplanned, f"{len(unplanned)} routed layers have no banded plan, first: {unplanned[:3]}"
