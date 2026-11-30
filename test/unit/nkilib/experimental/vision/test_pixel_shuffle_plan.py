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

"""pixel_shuffle's planner and support checks, on the host without a kernel."""

import itertools

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from nkilib_src.nkilib.experimental.vision._pixel_shuffle_planner import (
    MAX_FACTOR,
    P_MAX,
    SBUF_SHARE,
    TRN2_SBUF_BYTES,
    plan_call,
    plan_tiles,
)
from nkilib_src.nkilib.experimental.vision.pixel_shuffle import pixel_shuffle_supported, pixel_unshuffle_supported


def _emulate(plan, x: np.ndarray) -> np.ndarray:
    """
    The kernel's algorithm in numpy from the same plan: per step each group's DMA of its partitions' units between
    HBM and the SBUF tile of the loading side, the r interleaving copies over every partition, then the other side's
    DMAs. Outputs never written stay NaN.
    """
    M, H, W, r = plan.M, plan.H, plan.W, plan.r
    flat = x.reshape(-1).astype(np.float64)
    low_hbm = flat.reshape(M, r * r, H, W) if plan.shuffle else np.full((M, r * r, H, W), np.nan)
    high_hbm = flat.reshape(M, H * r, W * r) if not plan.shuffle else np.full((M, H * r, W * r), np.nan)
    G = plan.G
    for tile in plan.tiles:
        for col_start, cols in plan.chunks:
            low = np.zeros((P_MAX, r * r, G, plan.Wc))
            high = np.zeros((P_MAX, G, r, plan.Wc * r))
            units = []
            for g in tile.groups:
                for i in range(g.part_count):
                    units.append(
                        (g.part_start + i, g.plane_start + i * g.plane_step, g.row_start + i * g.row_step, g.rows)
                    )
            if plan.shuffle:
                for p, m, h0, rows in units:
                    low[p, :, :rows, :cols] = low_hbm[m, :, h0 : h0 + rows, col_start : col_start + cols]
            else:
                for p, m, h0, rows in units:
                    high[p, :rows, :, : cols * r] = high_hbm[
                        m, h0 * r : (h0 + rows) * r, col_start * r : (col_start + cols) * r
                    ].reshape(rows, r, cols * r)
            # high[p, g, i, w r + j] = low[p, i r + j, g, w]
            for i in range(r):
                view = high[: tile.parts, :, i, : cols * r].reshape(tile.parts, G, cols, r)
                src = low[: tile.parts, i * r : i * r + r, :, :cols].transpose(0, 2, 3, 1)
                if plan.shuffle:
                    view[...] = src
                else:
                    low[: tile.parts, i * r : i * r + r, :, :cols] = view.transpose(0, 3, 1, 2)
            if plan.shuffle:
                for p, m, h0, rows in units:
                    high_hbm[m, h0 * r : (h0 + rows) * r, col_start * r : (col_start + cols) * r] = high[
                        p, :rows, :, : cols * r
                    ].reshape(rows * r, cols * r)
            else:
                for p, m, h0, rows in units:
                    low_hbm[m, :, h0 : h0 + rows, col_start : col_start + cols] = low[p, :, :rows, :cols]
    return high_hbm if plan.shuffle else low_hbm


# (input shape, factor, shuffle, element bytes, SBUF bytes or None): block-major and plane-major tiles, partial last
# blocks, column chunks (small SBUF), several leading dimensions, factors 1 to 8, 16-bit elements
_CALLS = [
    ((1, 256, 18, 32), 2, True, 4, None),
    ((1, 12, 54, 96), 2, True, 4, None),
    ((1, 27, 36, 64), 3, True, 2, None),
    ((2, 3, 32, 5, 7), 4, True, 4, None),
    ((8, 3, 13), 2, True, 4, None),
    ((1, 4, 7, 300), 2, True, 4, 15000),
    ((1, 4 * 64, 3, 5), 8, True, 4, None),
    ((1, 3, 64, 64), 2, False, 4, None),
    ((1, 16, 128, 128), 2, False, 2, None),
    ((8, 3, 24, 24), 4, False, 4, None),
    ((1, 2, 45, 81), 3, False, 4, None),
    ((1, 130, 4, 6), 2, False, 4, None),
    ((2, 2, 3, 14, 600), 2, False, 4, 15000),
    ((2, 5, 7, 9), 1, True, 4, None),
    ((2, 5, 7, 9), 1, False, 4, None),
]


@pytest.mark.parametrize("shape, r, shuffle, eb, sbuf", _CALLS)
def test_emulated_kernel_matches_torch(shape, r, shuffle, eb, sbuf):
    """The kernel's tiles, DMAs and copies (emulated in numpy) give torch's result exactly, every output written."""
    plan, out_shape, reason = plan_call(shape, r, shuffle, eb, sbuf or TRN2_SBUF_BYTES, 1)
    assert plan is not None, reason
    x = np.random.default_rng(0).standard_normal(shape)
    xt = torch.from_numpy(x)
    ref = (F.pixel_shuffle(xt, r) if shuffle else F.pixel_unshuffle(xt, r)).numpy()
    assert tuple(out_shape) == ref.shape
    if plan.copy:
        assert np.array_equal(ref, x)
        return
    got = _emulate(plan, x).reshape(ref.shape)
    assert np.array_equal(got, ref)
    if sbuf is not None:
        assert len(plan.chunks) > 1


@pytest.mark.parametrize("M, H, G", list(itertools.product([1, 3, 16, 127, 128, 129, 300], [1, 7, 64, 135], [1, 2, 5])))
def test_tiles_cover_units(M, H, G):
    """Every (plane, row) is in exactly one group of one tile, partitions never overlap, tiles have at most 128."""
    seen = np.zeros((M, H), dtype=int)
    for tile in plan_tiles(M, H, G):
        assert 1 <= tile.parts <= P_MAX
        parts = np.zeros(tile.parts, dtype=int)
        for g in tile.groups:
            assert 1 <= g.rows <= G
            for i in range(g.part_count):
                parts[g.part_start + i] += 1
                m = g.plane_start + i * g.plane_step
                h0 = g.row_start + i * g.row_step
                seen[m, h0 : h0 + g.rows] += 1
        assert (parts == 1).all()
    assert (seen == 1).all()


def test_blocking_fits_sbuf_and_steps():
    """Every plan of the benchmark shapes fits two buffer sets and keeps several steps per program."""
    for shape, r, shuffle in [
        ((1, 256, 180, 320), 2, True),
        ((1, 12, 540, 960), 2, True),
        ((1, 27, 360, 640), 3, True),
        ((1, 64, 64, 64), 4, True),
        ((1, 3, 640, 640), 2, False),
        ((1, 16, 128, 128), 2, False),
        ((8, 3, 224, 224), 4, False),
        ((1, 64, 256, 256), 2, False),
    ]:
        for n_prgs in (1, 2):
            plan, _, reason = plan_call(shape, r, shuffle, 4, TRN2_SBUF_BYTES, n_prgs)
            assert plan is not None, reason
            assert plan.nbuf * plan.set_bytes(plan.G, plan.Wc) <= SBUF_SHARE * TRN2_SBUF_BYTES
            steps = len(plan.tiles) * len(plan.chunks)
            g1_steps = (plan.M * plan.H + P_MAX - 1) // P_MAX
            assert steps >= min(8 * n_prgs, g1_steps), (shape, n_prgs, steps)


def _torch_out(shape, r, shuffle):
    """torch's output shape, or None when torch rejects the call."""
    try:
        t = torch.zeros(shape, device="meta")
        return tuple((F.pixel_shuffle(t, r) if shuffle else F.pixel_unshuffle(t, r)).shape)
    except Exception:  # noqa: BLE001 -- any rejection
        return None


def test_support_check_agrees_with_torch():
    """The support checks reject every call torch rejects, and give torch's output shape when they accept."""
    shapes = [(1, 8, 4, 6), (2, 9, 6, 6), (1, 4, 5, 7), (4, 2, 3), (2, 2, 16, 3, 9), (8, 4), (1, 0, 4, 4)]
    n_accept = 0
    for shape, r, shuffle in itertools.product(shapes, [1, 2, 3, 4], [True, False]):
        ok, reason = (pixel_shuffle_supported if shuffle else pixel_unshuffle_supported)(shape, r)
        ref = _torch_out(shape, r, shuffle)
        if ref is None:
            assert not ok, (shape, r, shuffle)
            assert reason
            continue
        if ok:
            n_accept += 1
            _, out_shape, _ = plan_call(shape, r, shuffle, 4, TRN2_SBUF_BYTES, 2)
            assert tuple(out_shape) == ref
    assert n_accept >= 15


@pytest.mark.parametrize(
    "check, kwargs, fragment",
    [
        (
            pixel_shuffle_supported,
            {"input_shape": (1, 6, 4, 4), "upscale_factor": 2},
            "divisible by the factor squared",
        ),
        (pixel_unshuffle_supported, {"input_shape": (1, 3, 5, 4), "downscale_factor": 2}, "must be divisible"),
        (pixel_shuffle_supported, {"input_shape": (4, 4), "upscale_factor": 2}, "at least 3 dimensions"),
        (pixel_shuffle_supported, {"input_shape": (1, 4, 4, 4), "upscale_factor": 0}, "factor must be in"),
        (pixel_shuffle_supported, {"input_shape": (1, 4, 4, 4), "upscale_factor": MAX_FACTOR + 1}, "factor must be in"),
        (pixel_shuffle_supported, {"input_shape": (1, 4, 4, 4), "upscale_factor": 2.0}, "must be an int"),
        (pixel_shuffle_supported, {"input_shape": (1, 4, 4, 4), "upscale_factor": 2, "platform": "trn1"}, "trn2 only"),
        (pixel_shuffle_supported, {"input_shape": (1, 4, 4, 4), "upscale_factor": 2, "dtype": "int8"}, "dtype"),
    ],
)
def test_support_check_reasons(check, kwargs, fragment):
    """Rejected calls name their reason."""
    ok, reason = check(**kwargs)
    assert not ok and fragment in reason, reason
