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

"""upsample_conv2d's planner, folding and support check, on the host without a kernel."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from nkilib_src.nkilib.experimental.vision._upsample_conv2d_planner import (
    FOLD_ROWS,
    MAX_FREE,
    MIN_STEPS,
    P_MAX,
    PSUM_BANK_COLS,
    SBUF_SHARE,
    TRN2_SBUF_BYTES,
    WEIGHT_SHARE,
    folded_tap,
    plan_call,
)
from nkilib_src.nkilib.experimental.vision.upsample_conv2d import upsample_conv2d_supported
from nkilib_src.nkilib.experimental.vision.upsample_conv2d_torch import (
    upsample_conv2d_neuron,
    upsample_conv2d_torch_ref,
)


def _folded(w: np.ndarray) -> np.ndarray:
    """The 16 folded taps [16, C_out, C_in] of weight [C_out, C_in, 3, 3], in tap order 4 (2 py + px) + 2 u + v."""
    wf = np.zeros((16,) + w.shape[:2])
    for t in range(16):
        py, px, u, v = folded_tap(t)
        for kh in FOLD_ROWS[py][u]:
            for kw in FOLD_ROWS[px][v]:
                wf[t] += w[:, :, kh, kw]
    return wf


def _emulate(plan, x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    The kernel's algorithm in float64 from the same plan: per band the padded band buffer (rows the band does not
    use hold NaN, as a reused buffer holds stale rows), per PSUM group and phase the flat-shift products of the 4
    folded taps, then the stride-2 writes of the valid columns. Outputs never written stay NaN.
    """
    N, C_in, C_out, H, W, Wp = plan.N, plan.C_in, plan.C_out, plan.H, plan.W, plan.Wp
    wf = _folded(w)
    out = np.full((N, C_out, 2 * H, 2 * W), np.nan)
    for n in range(N):
        for band in plan.bands:
            buf = np.full((C_in, plan.R + 2, Wp), np.nan)
            buf[:, :, 0] = 0.0
            buf[:, :, W + 1] = 0.0
            for t_row in range(band.rows + 2):
                h = band.start - 1 + t_row
                buf[:, t_row, 1 : W + 1] = x[n, :, h, :] if 0 <= h < H else 0.0
            flat = buf.reshape(C_in, -1)
            for g in band.groups:
                cols = g.rows * Wp - 2 if g.whole_rows else g.cols
                assert 1 <= cols <= PSUM_BANK_COLS
                for phase in range(4):
                    py, px = divmod(phase, 2)
                    acc = np.zeros((C_out, cols))
                    for uv in range(4):
                        u, v = divmod(uv, 2)
                        if g.whole_rows:
                            s = (g.row + py + u) * Wp + px + v
                            moving = flat[:, s : s + cols]
                        else:
                            c = g.col + px + v
                            moving = buf[:, g.row + py + u, c : c + cols]
                        assert moving.shape[1] == cols
                        acc += wf[4 * phase + uv] @ moving
                    i0 = 2 * (band.start + g.row) + py
                    if g.whole_rows:
                        vals = np.concatenate([acc, np.full((C_out, 2), np.nan)], axis=1)
                        vals = vals.reshape(C_out, g.rows, Wp)[:, :, :W]
                        out[n, :, i0 : i0 + 2 * g.rows : 2, px : 2 * W : 2] = vals + b[:, None, None]
                    else:
                        c0 = 2 * g.col + px
                        out[n, :, i0, c0 : c0 + 2 * g.cols : 2] = acc + b[:, None]
    return out


def _reference(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """torch's F.conv2d of the nearest 2x upsample in float64."""
    t = [torch.from_numpy(a) for a in (x, w, b)]
    return upsample_conv2d_torch_ref(*t)["output"].numpy()


# (N, C_in, H, W, C_out, element bytes, SBUF bytes or None): one band and several, partial channel tiles, one padded
# row per group (W = 510), column segments (W > 510), several output channel blocks (small SBUF), edges of the range
_CALLS = [
    (1, 5, 9, 13, 6, 4, None),
    (2, 3, 40, 50, 4, 2, None),
    (1, 130, 7, 9, 129, 4, None),
    (4, 6, 30, 48, 5, 2, None),
    (1, 2, 5, 510, 3, 4, None),
    (1, 2, 3, 1100, 2, 2, None),
    (1, 256, 6, 10, 384, 4, 60000),
    (2, 4, 1, 1, 3, 4, None),
    (1, 1, 1, 700, 1, 4, None),
    (3, 2, 17, 1, 2, 2, None),
]


@pytest.mark.parametrize("N, C_in, H, W, C_out, eb, sbuf", _CALLS)
def test_emulated_kernel_matches_torch(N, C_in, H, W, C_out, eb, sbuf):
    """The kernel's bands, groups, shifts and folded taps (emulated in float64) give torch's result, all written."""
    plan, out_shape, reason = plan_call((N, C_in, H, W), (C_out, C_in, 3, 3), (C_out,), eb, sbuf or TRN2_SBUF_BYTES)
    assert plan is not None, reason
    rng = np.random.default_rng(N * 1000 + C_in * 10 + H)
    x = rng.standard_normal((N, C_in, H, W))
    w = rng.standard_normal((C_out, C_in, 3, 3))
    b = rng.standard_normal(C_out)
    ref = _reference(x, w, b)
    assert tuple(out_shape) == ref.shape
    got = _emulate(plan, x, w, b)
    assert not np.isnan(got).any()
    np.testing.assert_allclose(got, ref, rtol=1e-10, atol=1e-10)
    if sbuf is not None:
        assert len(plan.co_blocks) > 1


def test_folded_taps_cover_the_kernel():
    """Each phase's 4 folded taps use every kernel tap once: 9 per phase, 36 in all."""
    for phase in range(4):
        used = []
        for uv in range(4):
            py, px, u, v = folded_tap(4 * phase + uv)
            assert 2 * py + px == phase and 2 * u + v == uv
            used += [(kh, kw) for kh in FOLD_ROWS[py][u] for kw in FOLD_ROWS[px][v]]
        assert sorted(used) == [(kh, kw) for kh in range(3) for kw in range(3)]


# benchmark calls: the video VAE decoder's two upsamplers (4 frames) and an image VAE decoder's three
_BENCH = [
    (4, 192, 60, 96, 96),
    (4, 384, 30, 48, 192),
    (1, 512, 64, 64, 512),
    (1, 512, 128, 128, 512),
    (1, 256, 256, 256, 256),
]


@pytest.mark.parametrize("N, C_in, H, W, C_out", _BENCH)
@pytest.mark.parametrize("eb", [2, 4])
def test_plan_fits_sbuf_and_overlaps(N, C_in, H, W, C_out, eb):
    """The benchmark plans fit the SBUF budget and the tile limits, and keep MIN_STEPS bands to overlap."""
    plan, _, reason = plan_call((N, C_in, H, W), (C_out, C_in, 3, 3), (C_out,), eb, TRN2_SBUF_BYTES)
    assert plan is not None, reason
    budget = SBUF_SHARE * TRN2_SBUF_BYTES
    tiles = plan.co_blocks[0][1]
    assert plan.sbuf_bytes(plan.R, tiles) <= budget
    assert plan.n_ci * 16 * tiles * P_MAX * eb <= WEIGHT_SHARE * budget or tiles == 1
    assert (plan.R + 2) * plan.Wp <= MAX_FREE and 2 * W <= MAX_FREE
    assert N * len(plan.bands) >= MIN_STEPS
    assert plan.group_rows == PSUM_BANK_COLS // (W + 2)
    for band in plan.bands:
        assert sum(g.rows for g in band.groups) == band.rows
        assert all(g.rows <= max(1, plan.group_rows) for g in band.groups)


def test_matmul_count():
    """16 matmuls per (PSUM group, input channel tile, output channel tile, image)."""
    plan, _, _ = plan_call((2, 300, 20, 30), (200, 300, 3, 3), None, 2, TRN2_SBUF_BYTES)
    groups = sum(len(band.groups) for band in plan.bands)
    assert plan.matmuls == 2 * 16 * 3 * 2 * groups


@pytest.mark.parametrize(
    "kwargs, fragment",
    [
        ({"input_shape": (1, 8, 8), "weight_shape": (8, 8, 3, 3)}, "[N, C_in, H, W]"),
        ({"input_shape": (1, 8, 8, 8), "weight_shape": (8, 8, 3)}, "[C_out, C_in, 3, 3]"),
        ({"input_shape": (1, 8, 8, 8), "weight_shape": (8, 8, 5, 5)}, "3 x 3 kernel"),
        ({"input_shape": (1, 8, 8, 8), "weight_shape": (8, 4, 3, 3)}, "input channels"),
        ({"input_shape": (1, 8, 8, 8), "weight_shape": (8, 8, 3, 3), "bias_shape": (7,)}, "bias must be"),
        ({"input_shape": (1, 8, 0, 8), "weight_shape": (8, 8, 3, 3)}, "positive"),
        ({"input_shape": (1, 8, 8, 20000), "weight_shape": (8, 8, 3, 3)}, "width"),
        ({"input_shape": (64, 1024, 256, 256), "weight_shape": (8, 1024, 3, 3)}, "2^31"),
        ({"input_shape": (1, 256, 1, 4000), "weight_shape": (8, 256, 3, 3)}, "bytes of SBUF"),
        ({"input_shape": (1, 8, 8, 8), "weight_shape": (8, 8, 3, 3), "platform": "trn1"}, "trn2 only"),
        ({"input_shape": (1, 8, 8, 8), "weight_shape": (8, 8, 3, 3), "dtype": "int8"}, "dtype"),
    ],
)
def test_support_check_reasons(kwargs, fragment):
    """Rejected calls name their reason."""
    ok, reason = upsample_conv2d_supported(**kwargs)
    assert not ok and fragment in reason, reason


def test_support_check_accepts_and_gives_the_output_shape():
    """Accepted calls of several shapes plan torch's output shape."""
    for N, C_in, H, W, C_out in [(1, 3, 4, 5, 2), (2, 64, 32, 32, 32), (1, 512, 64, 64, 512), (1, 8, 2, 3000, 8)]:
        ok, reason = upsample_conv2d_supported((N, C_in, H, W), (C_out, C_in, 3, 3), (C_out,), "bfloat16")
        assert ok, reason
        _, out_shape, _ = plan_call((N, C_in, H, W), (C_out, C_in, 3, 3), (C_out,), 2, TRN2_SBUF_BYTES)
        t = torch.zeros((N, C_in, H, W), device="meta")
        ref = F.conv2d(
            F.interpolate(t, scale_factor=2, mode="nearest"), torch.zeros((C_out, C_in, 3, 3), device="meta"), padding=1
        )
        assert tuple(out_shape) == tuple(ref.shape)


def test_neuron_wrapper_falls_back_to_torch():
    """upsample_conv2d_neuron runs torch's ops (no torch-neuronx needed) off trn2 and when a gradient is needed."""
    rng = np.random.default_rng(0)
    x = torch.from_numpy(rng.standard_normal((1, 4, 5, 6)).astype(np.float32))
    w = torch.from_numpy(rng.standard_normal((3, 4, 3, 3)).astype(np.float32))
    b = torch.from_numpy(rng.standard_normal(3).astype(np.float32))
    ref = upsample_conv2d_torch_ref(x, w, b)["output"]
    assert torch.equal(upsample_conv2d_neuron(x, w, b, platform="trn1"), ref)
    xg = x.clone().requires_grad_()
    out = upsample_conv2d_neuron(xg, w, b)
    out.sum().backward()
    assert torch.equal(out.detach(), ref) and xg.grad is not None
