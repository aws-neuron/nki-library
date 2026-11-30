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

"""interpolate's planner, its float32 coordinate arithmetic and its support check, on the host without a kernel."""

import itertools
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from nkilib_src.nkilib.experimental.vision._interpolate_planner import (
    ACTIVATIONS,
    BAND_W_OUT,
    DGE_ENGINES,
    MAX_BIAS_CHANNELS,
    MAX_STEPS,
    P_MAX,
    SBUF_SHARE,
    TRN2_SBUF_BYTES,
    BandPlan,
    Epilogue,
    Plan,
    _band_axis,
    _chunk_rows,
    _plan_blocking,
    _torch_rows,
    _transposed_axis,
    _transposed_rows,
    dge_pieces,
    f32,
    plan_axis,
    plan_backward,
    plan_band,
    plan_call,
    plan_fused_call,
    plan_kron,
    plan_tiles,
    torch_row,
)
from nkilib_src.nkilib.experimental.vision.interpolate import (
    _band_matrix,
    _kron_matrix,
    interpolate_backward_supported,
    interpolate_supported,
)
from nkilib_src.nkilib.experimental.vision.interpolate_torch import _ACTIVATIONS, _activation_grad

_LINEAR = ("bilinear", "bicubic")
_NEAREST = ("nearest", "nearest-exact")
_AREA = ("area",)


def _torch_operator(
    n_in: int, n_out: int, mode: str, align_corners, sf, by_size: bool, antialias: bool = False, dtype=torch.float32
) -> np.ndarray:
    """PyTorch's [n_out, n_in] operator of one axis in dtype: F.interpolate of the identity basis along W."""
    x = torch.eye(n_in, dtype=dtype).reshape(1, n_in, 1, n_in)
    kw: dict[str, Any] = {"mode": mode, "antialias": antialias}
    if mode in _LINEAR:
        kw["align_corners"] = align_corners
    if by_size:
        out = F.interpolate(x, size=(1, n_out), **kw)
    else:
        out = F.interpolate(x, scale_factor=(1.0, sf), **kw)
    return out.reshape(n_in, out.shape[-1]).T.numpy().astype(np.float64)


def _plan_operator(ax) -> np.ndarray:
    """The [n_out, n_in] operator of an axis plan: each phase's template taps, clamped into the input."""
    m = np.zeros((ax.n_out, ax.n_in))
    for o in range(ax.n_out):
        k, r = divmod(o, ax.p)
        for off, w in ax.taps[r]:
            m[o, min(max(ax.q * k + off, 0), ax.n_in - 1)] += w
    return m


def _emulated_operator(n_in, n_out, mode, align_corners, sf) -> np.ndarray:
    """The [n_out, n_in] operator of the planner's emulation of PyTorch's per-output arithmetic."""
    m = np.zeros((n_out, n_in))
    for o in range(n_out):
        idx, wts, _ = torch_row(n_in, n_out, mode, align_corners, sf, o, False)
        for i, w in zip(idx, wts, strict=True):
            m[o, i] += w
    return m


def _axis_cases():
    """(n_in, scale factor or None, n_out or None, mode, align_corners): sizes 1 .. 300 (odd, powers of two),
    integer, rational and arbitrary scales, both ways of giving the output size."""
    sizes = [1, 2, 3, 4, 5, 7, 8, 13, 16, 31, 32, 33, 37, 50, 64, 72, 100, 127, 128, 270, 300]
    sfs = [2.0, 3.0, 4.0, 5.0, 8.0, 0.5, 1.0 / 3.0, 0.25, 0.2, 0.125, 1.5, 2.25, 2.0 / 3.0, 0.75, 1.25, 0.6, 1.0, 1.01]
    cases = []
    for n, sf, mode in itertools.product(sizes, sfs, _LINEAR + _NEAREST + _AREA):
        if int(n * sf) < 1:
            continue
        acs = [False, True] if mode in _LINEAR else [None]
        for ac in acs:
            cases.append((n, sf, None, mode, ac))
            cases.append((n, None, int(n * sf), mode, ac))
    for n, n_out, mode in itertools.product([1, 2, 5, 37, 64, 1080, 1920], [1, 3, 64, 100, 128, 133, 720], _LINEAR):
        cases.append((n, None, n_out, mode, False))
        cases.append((n, None, n_out, mode, True))
    for n, n_out in itertools.product([1, 7, 37, 64, 200], [1, 3, 20, 37, 100, 129]):
        cases.append((n, None, n_out, "area", None))
    return cases


_AXIS_CASES = _axis_cases()


def test_f32_rounds_as_numpy():
    """f32 is float32 round-to-nearest-even, including ties, subnormals and large values."""
    rng = np.random.default_rng(0)
    vals = np.concatenate(
        [
            rng.standard_normal(20000) * 10.0 ** rng.integers(-40, 30, 20000),
            np.float32(rng.standard_normal(2000)).astype(np.float64) * (1.0 + 2.0**-24),  # ties
            np.array([0.0, 1.0, -1.0, 0.5, 1e-45, 3e-39, 16777217.0, 2.0**100]),
        ]
    )
    got = np.array([f32(float(v)) for v in vals])
    assert np.array_equal(got, vals.astype(np.float32).astype(np.float64))


@pytest.mark.parametrize("chunk", range(8))
def test_emulation_matches_torch(chunk: int):
    """The planner's float32 emulation of PyTorch's taps reproduces PyTorch's operator: nearest indices exactly,
    linear weights to two units in the last place of the source coordinate (PyTorch's CPU build may fuse the
    coordinate's multiply-add, and sums a clamped edge's two taps in float32)."""
    for n, sf, n_out, mode, ac in _AXIS_CASES[chunk::8]:
        ref = _torch_operator(n, n_out or int(n * sf), mode, ac, sf, sf is None)
        got = _emulated_operator(n, ref.shape[0], mode, ac, sf)
        if mode in _NEAREST:
            assert np.array_equal(got, ref), (n, sf, n_out, mode)
        else:
            # bicubic: PyTorch sums up to four clamped coefficients of one index in float32
            bound = 2.0**-20 if mode == "bicubic" else 2.0**-22
            assert np.abs(got - ref).max() <= bound * max(4 if mode == "bicubic" else 1, n), (n, sf, n_out, mode, ac)


@pytest.mark.parametrize("chunk", range(8))
def test_axis_plans_match_torch(chunk: int):
    """Every axis plan's periodic taps, clamped at the edges, give PyTorch's operator (nearest exactly; linear
    within PyTorch's own float32 coordinate rounding), and the integer scales always plan."""
    for n, sf, n_out, mode, ac in _AXIS_CASES[chunk::8]:
        m = n_out or int(n * sf)
        ax, reason = plan_axis(n, m, mode, bool(ac), sf)
        ratio = max(m // n, n // m)
        integer = (m % n == 0 or n % m == 0) and ratio <= 16 and (sf is None or sf in (2.0, 3.0, 4.0, 5.0, 8.0, 1.0))
        if ax is None:
            assert reason
            assert not (integer and not ac and mode != "nearest-exact" and (n_out is None or m == n * (m // n))), (
                n,
                sf,
                n_out,
                mode,
                reason,
            )
            continue
        ref = _torch_operator(n, m, mode, ac, sf, sf is None)
        got = _plan_operator(ax)
        if mode in _NEAREST:
            assert np.array_equal(got, ref), (n, sf, n_out, mode)
        else:
            assert np.abs(got - ref).max() <= 2.0**-20 * max(1, n), (n, sf, n_out, mode, ac)
        assert 1 <= ax.p <= 16 and ax.q >= 1


def test_phase1_scales_plan():
    """Phase 1's calls plan: integer up- and down-scales of nearest and bilinear (align_corners=False)."""
    for n in (1, 2, 3, 7, 32, 33, 64, 128, 270, 480):
        for s in (2, 3, 4, 8):
            for mode in ("nearest", "bilinear"):
                ax, reason = plan_axis(n, n * s, mode, False, float(s))
                assert ax is not None, (n, s, mode, reason)
                assert (ax.p, ax.q) == (s, 1)
                ax, reason = plan_axis(n, n * s, mode, False, None)
                assert ax is not None, (n, s, mode, reason)
        for d in (2, 3, 4):
            if n % d == 0:
                for mode in ("nearest", "bilinear"):
                    ax, reason = plan_axis(n, n // d, mode, False, 1.0 / d)
                    assert ax is not None and (ax.p, ax.q) == (1, d), (n, d, mode, reason)


def _tile_cover(M, K, G, n_top=1, n_bottom=1):
    """Check that plan_tiles covers every (plane, period) once, with valid partitions and one edge class per group (a
    clamping edge block alone, or interior blocks)."""
    tiles = plan_tiles(M, K, G, n_top, n_bottom)
    nb = -(-K // G)
    seen = np.zeros((M, K), dtype=np.int64)
    for t in tiles:
        assert 1 <= t.parts <= P_MAX
        used = np.zeros(t.parts, dtype=np.int64)
        for g in t.groups:
            assert g.part_count >= 1 and g.part_start + g.part_count <= t.parts
            used[g.part_start : g.part_start + g.part_count] += 1
            classes = set()
            for i in range(g.part_count):
                m = g.plane_start + i * g.plane_step
                period_start = g.period_start + i * g.period_step
                assert period_start % G == 0 and 0 <= m < M
                b = period_start // G
                period_count = min(G, K - period_start)
                assert period_count == g.period_count
                seen[m, period_start : period_start + period_count] += 1
                classes.add(b if (b < n_top or b >= nb - n_bottom) else -1)
            assert len(classes) == 1
        assert (used == 1).all()
    assert (seen == 1).all()


def test_tiles_with_long_tap_windows():
    """Bicubic-like windows: several clamping edge blocks per plane, each its own group."""
    for M, K, G, n_top, n_bottom in [(3, 270, 1, 2, 2), (2, 135, 1, 2, 3), (1, 40, 2, 1, 2), (5, 7, 1, 3, 4)]:
        _tile_cover(M, K, G, n_top, n_bottom)


@pytest.mark.parametrize(
    "M, K, G",
    [
        (1, 1, 1),
        (3, 1080, 6),
        (2, 270, 4),
        (512, 72, 36),
        (256, 64, 32),
        (1280, 32, 32),
        (64, 37, 5),
        (130, 3, 1),
        (5, 300, 7),
        (127, 129, 2),
        (1, 200, 1),
        (3, 129, 1),
        (300, 7, 3),
    ],
)
def test_tiles_cover_units(M, K, G):
    """Tiles hold every (plane, period) once, groups' partitions are disjoint and each group has one edge class."""
    _tile_cover(M, K, G)


@pytest.mark.parametrize(
    "count, expected",
    [
        (1, [(0, 1)]),
        (13, [(0, 13)]),
        (16, [(0, 16)]),
        (17, [(0, 16), (16, 1)]),
        (27, [(0, 16), (16, 11)]),
        (64, [(0, 64)]),
        (113, [(0, 112), (112, 1)]),
        (127, [(0, 112), (112, 15)]),
        (128, [(0, 128)]),
    ],
)
def test_dge_pieces(count, expected):
    """
    One hardware-DGE DMA's partitions in order, each piece spread over all of its engines: at most DGE_ENGINES
    partitions or a multiple of DGE_ENGINES.
    """
    pieces = dge_pieces(count)
    assert pieces == expected
    first = 0
    for start, n in pieces:
        assert start == first and n > 0
        assert n <= DGE_ENGINES or n % DGE_ENGINES == 0
        first = first + n
    assert first == count


def _emulate(plan, x: np.ndarray) -> np.ndarray:
    """
    The kernel's algorithm in numpy, from the same plan: per step the input window rows (clamped as the DMAs load
    them, columns padded as the on-chip copies do), the passes over every partition, then the stores of the valid
    rows and columns. Unwritten window rows stay zero.
    """
    N, C, H, W = x.shape
    h_axis, w_axis = plan.h_axis, plan.w_axis
    xf = x.reshape(N * C, H, W).astype(np.float64)
    y = np.full((N * C, plan.Ho, plan.Wo), np.nan)
    G = plan.G
    for tile in plan.tiles:
        for chunk_start, chunk_periods in plan.chunks:
            in_rows, in_cols = plan.rows_in(G), plan.cols_in(chunk_periods)
            inp = np.zeros((tile.parts, in_rows, in_cols))
            col_origin = w_axis.q * chunk_start + w_axis.lo
            cols = np.clip(np.arange(in_cols) + col_origin, 0, W - 1)
            c_lo, c_hi = max(0, -col_origin), min(in_cols - 1, W - 1 - col_origin)
            for g in tile.groups:
                for i in range(g.part_count):
                    m, period_start = g.plane_start + i * g.plane_step, g.period_start + i * g.period_step
                    if plan.selected:
                        rows_per_period = h_axis.hi - h_axis.lo + 1
                        for kk in range(g.period_count):
                            rows = h_axis.q * (period_start + kk) + h_axis.lo + np.arange(rows_per_period)
                            inp[
                                g.part_start + i, kk * rows_per_period : (kk + 1) * rows_per_period, c_lo : c_hi + 1
                            ] = xf[m][rows][:, cols[c_lo : c_hi + 1]]
                    else:
                        row_origin = h_axis.q * period_start + h_axis.lo
                        nrows = h_axis.q * (g.period_count - 1) + h_axis.hi - h_axis.lo + 1
                        rows = np.clip(np.arange(nrows) + row_origin, 0, H - 1)
                        inp[g.part_start + i, :nrows, c_lo : c_hi + 1] = xf[m][rows][:, cols[c_lo : c_hi + 1]]
            inp[:, :, :c_lo] = inp[:, :, c_lo : c_lo + 1]
            inp[:, :, c_hi + 1 :] = inp[:, :, c_hi : c_hi + 1]
            step = plan.row_step()

            def hpass(src, step=step):
                out = np.zeros((src.shape[0], h_axis.p * G, src.shape[2]))
                for r in range(h_axis.p):
                    for off, w in h_axis.taps[r]:
                        s0 = off - h_axis.lo
                        out[:, r :: h_axis.p] += w * src[:, s0 : s0 + step * (G - 1) + 1 : step]
                return out

            def wpass(src, chunk_periods=chunk_periods):
                out = np.zeros((src.shape[0], src.shape[1], w_axis.p * chunk_periods))
                for r in range(w_axis.p):
                    for off, w in w_axis.taps[r]:
                        s0 = off - w_axis.lo
                        out[:, :, r :: w_axis.p] += (
                            w * src[:, :, s0 : s0 + w_axis.q * (chunk_periods - 1) + 1 : w_axis.q]
                        )
                return out

            if h_axis.identity:
                out = wpass(inp)
            elif w_axis.identity:
                out = hpass(inp)
            elif plan.order == "hw" or plan.nearest:
                out = wpass(hpass(inp))
            else:
                out = hpass(wpass(inp))
            c0 = w_axis.p * chunk_start
            nc = min(w_axis.p * chunk_periods, plan.Wo - c0)
            for g in tile.groups:
                for i in range(g.part_count):
                    m, period_start = g.plane_start + i * g.plane_step, g.period_start + i * g.period_step
                    r0 = h_axis.p * period_start
                    nr = min(h_axis.p * g.period_count, plan.Ho - r0)
                    y[m, r0 : r0 + nr, c0 : c0 + nc] = out[g.part_start + i, :nr, :nc]
    return y.reshape(N, C, plan.Ho, plan.Wo)


# (input shape, F.interpolate keyword arguments, element bytes): phase 1's calls and the benchmark shapes, with
# small SBUF budgets that force partial blocks, column chunks and both tile layouts
_CALLS = [
    ((1, 2, 5, 7), {"scale_factor": 2.0, "mode": "nearest"}, 4, None),
    ((2, 3, 9, 11), {"scale_factor": 3.0, "mode": "bilinear", "align_corners": False}, 4, None),
    ((1, 3, 33, 40), {"scale_factor": 0.5, "mode": "bilinear", "align_corners": False}, 2, None),
    ((1, 3, 30, 42), {"scale_factor": 1.0 / 3.0, "mode": "bilinear", "align_corners": False}, 4, None),
    ((1, 3, 30, 42), {"scale_factor": 1.0 / 3.0, "mode": "nearest"}, 4, None),
    ((1, 2, 27, 48), {"scale_factor": 4.0, "mode": "bilinear", "align_corners": False}, 4, 40000),
    ((1, 2, 27, 48), {"scale_factor": 8.0, "mode": "bilinear", "align_corners": False}, 2, 60000),
    ((1, 1, 1, 1), {"scale_factor": 2.0, "mode": "bilinear", "align_corners": False}, 4, None),
    ((1, 1, 2, 3), {"size": (1, 1), "mode": "bilinear", "align_corners": False}, 4, None),
    ((3, 7, 13, 17), {"scale_factor": (2.0, 3.0), "mode": "nearest"}, 4, 30000),
    ((1, 3, 108, 192), {"size": (72, 128), "mode": "bilinear", "align_corners": False}, 4, None),
    ((1, 4, 17, 33), {"size": (33, 65), "mode": "bilinear", "align_corners": True}, 4, None),
    ((1, 4, 20, 30), {"scale_factor": 1.5, "mode": "bilinear", "align_corners": False}, 4, None),
    ((1, 4, 20, 30), {"scale_factor": 2.25, "mode": "nearest-exact"}, 4, None),
    ((200, 1, 6, 10), {"scale_factor": 2.0, "mode": "bilinear", "align_corners": False}, 4, 20000),
    ((1, 300, 4, 4), {"scale_factor": 2.0, "mode": "bilinear", "align_corners": False}, 2, None),
    ((2, 3, 50), {"scale_factor": 2.0, "mode": "linear", "align_corners": False}, 4, None),
    ((2, 3, 50), {"size": 25, "mode": "nearest"}, 4, None),
    ((1, 2, 64, 3000), {"scale_factor": 2.0, "mode": "bilinear", "align_corners": False}, 4, 50000),
    ((1, 3, 7, 9), {"scale_factor": (1.0, 2.0), "mode": "bilinear", "align_corners": False}, 4, None),
    ((1, 3, 7, 9), {"scale_factor": (2.0, 1.0), "mode": "bilinear", "align_corners": False}, 2, None),
    ((1, 3, 135, 240), {"scale_factor": 2.0, "mode": "bicubic", "align_corners": False}, 4, None),
    ((1, 2, 30, 42), {"scale_factor": 1.5, "mode": "bicubic", "align_corners": False}, 2, 30000),
    ((2, 3, 8, 6), {"scale_factor": 4.0, "mode": "bicubic", "align_corners": False}, 4, None),
]


def _call_plan(shape, kw, eb, sbuf, n_prgs=1):
    return plan_call(
        tuple(shape),
        kw.get("size"),
        kw.get("scale_factor"),
        kw["mode"],
        kw.get("align_corners"),
        kw.get("recompute_scale_factor"),
        False,
        eb,
        sbuf or TRN2_SBUF_BYTES,
        n_prgs,
    )


@pytest.mark.parametrize("shape, kw, eb, sbuf", _CALLS)
def test_emulated_kernel_matches_torch(shape, kw, eb, sbuf):
    """The kernel's tiles, windows, clamps and passes (emulated in numpy) give F.interpolate's float64 result."""
    plan, reason = _call_plan(shape, kw, eb, sbuf)
    assert plan is not None, reason
    x = np.random.default_rng(0).standard_normal(shape)
    ref = F.interpolate(torch.from_numpy(x), **kw).numpy()
    if plan.copy:
        assert ref.shape == x.shape
        return
    x4 = x.reshape(shape[0], shape[1], 1, shape[2]) if len(shape) == 3 else x
    emulate = _emulate_any
    got = emulate(plan, x4).reshape(ref.shape)
    tol = 0.0 if kw["mode"] in _NEAREST else 2e-4
    assert np.isfinite(got).all()
    assert np.abs(got - ref).max() <= tol
    assert _sbuf_used(plan) <= SBUF_SHARE * (sbuf or TRN2_SBUF_BYTES)


def _sbuf_used(plan) -> int:
    """SBUF bytes per partition a plan's buffers take (banded: resident operators and two buffer sets)."""
    if plan.banded:
        return plan.matrix_bytes() + 2 * plan.set_bytes(plan.planes_per_load)
    return plan.nbuf * plan.set_bytes(plan.G, plan.Gw)


# (input shape, keyword arguments): the benchmark shapes
_BENCH = [
    ((1, 512, 72, 128), {"scale_factor": 2.0, "mode": "nearest"}),
    ((1, 1280, 32, 32), {"scale_factor": 2.0, "mode": "nearest"}),
    ((1, 256, 64, 64), {"scale_factor": 2.0, "mode": "bilinear", "align_corners": False}),
    ((1, 256, 64, 64), {"scale_factor": 4.0, "mode": "bilinear", "align_corners": False}),
    ((1, 256, 64, 64), {"scale_factor": 8.0, "mode": "bilinear", "align_corners": False}),
    ((1, 2, 270, 480), {"scale_factor": 2.0, "mode": "bilinear", "align_corners": False}),
    ((1, 2, 270, 480), {"scale_factor": 4.0, "mode": "bilinear", "align_corners": False}),
    ((1, 2, 270, 480), {"scale_factor": 8.0, "mode": "bilinear", "align_corners": False}),
    ((1, 3, 2160, 3840), {"scale_factor": 0.5, "mode": "bilinear", "align_corners": False}),
    ((1, 3, 1080, 1920), {"size": (720, 1280), "mode": "bilinear", "align_corners": False}),
]


@pytest.mark.parametrize("shape, kw", _BENCH)
@pytest.mark.parametrize("eb", [4, 2])
@pytest.mark.parametrize("n_prgs", [1, 2])
def test_benchmark_shapes_plan(shape, kw, eb, n_prgs):
    """The benchmark shapes plan within SBUF and the unroll budget."""
    plan, reason = _call_plan(shape, kw, eb, None, n_prgs)
    assert plan is not None, reason
    assert _sbuf_used(plan) <= SBUF_SHARE * TRN2_SBUF_BYTES
    if not plan.banded:
        assert -(-len(plan.tiles) * len(plan.chunks) // n_prgs) <= MAX_STEPS


def _torch_accepts(shape, kw):
    """The output shape of F.interpolate on a meta tensor, or None when torch rejects the call."""
    try:
        return tuple(F.interpolate(torch.zeros(shape, device="meta"), **kw).shape)
    except Exception:  # noqa: BLE001 -- any rejection, including the meta decompositions' own errors
        return None


def test_support_check_agrees_with_torch_and_planner():
    """interpolate_supported rejects every call torch rejects, gives torch's output size when it accepts, and accepts
    exactly the calls the planner (the kernel's own check) plans."""
    shapes: list[tuple[int, ...]] = [(1, 3, 8, 8), (2, 2, 5, 7), (1, 1, 10), (1, 2, 3, 4, 5), (1, 3, 0, 4)]
    kws: list[dict[str, Any]] = []
    for mode in ("nearest", "nearest-exact", "bilinear", "linear", "bicubic", "area", "trilinear"):
        for ac in (None, False, True):
            for sz in (None, 4, (4, 6), (16, 16)):
                for sf in (None, 2.0, (2.0, 3.0), 0.5, 0.3):
                    for rsf in (None, True):
                        kw: dict[str, Any] = {
                            "mode": mode,
                            "size": sz,
                            "scale_factor": sf,
                            "recompute_scale_factor": rsf,
                        }
                        if ac is not None:
                            kw["align_corners"] = ac
                        kws.append(kw)
    n_accept = 0
    for shape, kw in itertools.product(shapes, kws):
        ok, reason = interpolate_supported(shape, dtype="float32", **kw)
        ref = _torch_accepts(shape, kw)
        if ref is None:
            assert not ok, (shape, kw)
        plan, _ = plan_call(
            shape,
            kw["size"],
            kw["scale_factor"],
            kw["mode"],
            kw.get("align_corners"),
            kw["recompute_scale_factor"],
            False,
            4,
            TRN2_SBUF_BYTES,
            2,
        )
        assert ok == (plan is not None), (shape, kw)
        if ok:
            n_accept += 1
            if plan.volumetric:
                out = plan.out_shape
            else:
                out = (plan.N, plan.C, plan.Ho, plan.Wo) if len(shape) == 4 else (plan.N, plan.C, plan.Wo)
            assert out == ref, (shape, kw)
        else:
            assert reason
    assert n_accept > 50


@pytest.mark.parametrize(
    "kwargs, fragment",
    [
        ({"platform": "trn1"}, "trn2 only"),
        ({"dtype": "float64"}, "dtype"),
        ({"antialias": True, "mode": "nearest"}, "antialias=True needs mode bilinear, bicubic or lanczos"),
        ({"mode": "trilinear"}, "trilinear needs 5-D input"),
        ({"mode": "cubic"}, "mode must be one of"),
        ({"mode": "lanczos"}, "lanczos needs antialias=True"),
        ({"mode": "lanczos", "antialias": True, "align_corners": True}, "lanczos does not support align_corners=True"),
        ({"input_shape": (1, 3, 64), "mode": "lanczos", "antialias": True}, "lanczos needs 4-D input"),
        ({"mode": "nearest", "align_corners": False}, "align_corners can only be set"),
        ({"input_shape": (1, 3, 300, 300), "mode": "area", "size": (2, 2)}, "inputs (more than 128)"),
    ],
)
def test_support_check_reasons(kwargs, fragment):
    """Rejected calls name their reason."""
    base: dict[str, Any] = {"input_shape": (1, 3, 64, 64), "scale_factor": 2.0, "mode": "bilinear"}
    base.update(kwargs)
    if "size" in kwargs:
        base.pop("scale_factor")
    ok, reason = interpolate_supported(**base)
    assert not ok and fragment in reason, reason


def _band_operator(axis) -> np.ndarray:
    """The [n_out, n_in] operator of a banded axis plan's rows."""
    m = np.zeros((axis.n_out, axis.n_in))
    for o, (idx, wts) in enumerate(axis.rows):
        for i, w in zip(idx, wts, strict=True):
            m[o, i] += w
    return m


@pytest.mark.parametrize("chunk", range(4))
def test_band_axes_match_torch(chunk: int):
    """Every banded axis plan reproduces PyTorch's operator (nearest exactly, linear and area to float32 rounding), and
    its chunks tile the outputs with inputs spanning at most P_MAX."""
    for n, sf, n_out, mode, ac in _AXIS_CASES[chunk::4]:
        m = n_out or int(n * sf)
        plan, reason = plan_band(1, 1, n, 1, m, 1, mode, bool(ac), sf, None, 4, TRN2_SBUF_BYTES, 1)
        if plan is None:
            assert "more than" in reason, reason
            continue
        axis = plan.h
        ref = _torch_operator(n, m, mode, ac, sf, sf is None)
        got = _band_operator(axis)
        if mode in _NEAREST:
            assert np.array_equal(got, ref), (n, m, mode)
        else:
            bound = 2.0**-20 if mode == "bicubic" else 2.0**-22
            assert np.abs(got - ref).max() <= bound * max(4 if mode == "bicubic" else 1, n), (n, m, mode, ac)
        covered = 0
        for o_start, o_count, i_start, i_count in axis.chunks:
            assert o_start == covered and 1 <= o_count <= P_MAX and 1 <= i_count <= P_MAX
            for o in range(o_start, o_start + o_count):
                assert all(i_start <= i < i_start + i_count for i in axis.rows[o][0])
            covered += o_count
        assert covered == m


def _emulate_banded(plan, x: np.ndarray) -> np.ndarray:
    """The banded path in numpy, from the same plan and resident operator blocks: per (plane group, H chunk) the
    input rows, per plane and W chunk T = rows^T MH_block, then out = T^T MW_block."""
    M = plan.N * plan.C
    xm = x.reshape(M, plan.H, plan.W).astype(np.float64)
    y = np.full((M, plan.Ho, plan.Wo), np.nan)
    mh = _band_matrix(plan.h, P_MAX).astype(np.float64)
    mw = _band_matrix(plan.w, BAND_W_OUT, plan.pack).astype(np.float64)
    W, Wo = plan.W, plan.Wo
    for h_chunk, (ho_start, ho_count, h_start, h_count) in enumerate(plan.h.chunks):
        if plan.pack > 1:
            # pack planes side by side in the first stationary, the second operator block-diagonal
            for pack_start in range(0, M, plan.pack):
                count = min(plan.pack, M - pack_start)
                rows = xm[pack_start : pack_start + count, h_start : h_start + h_count].transpose(1, 0, 2)
                t = rows.reshape(h_count, count * W).T @ mh[:h_count, h_chunk, :ho_count]
                out = t.T @ mw[: count * W, 0, : count * Wo]
                y[pack_start : pack_start + count, ho_start : ho_start + ho_count] = out.reshape(
                    ho_count, count, Wo
                ).transpose(1, 0, 2)
            continue
        for plane in range(M):
            rows = xm[plane, h_start : h_start + h_count]
            for w_chunk, (wo_start, wo_count, w_start, w_count) in enumerate(plan.w.chunks):
                t = rows[:, w_start : w_start + w_count].T @ mh[:h_count, h_chunk, :ho_count]
                y[plane, ho_start : ho_start + ho_count, wo_start : wo_start + wo_count] = (
                    t.T @ mw[:w_count, w_chunk, :wo_count]
                )
    return y


# (input shape, keyword arguments): calls on the banded path (no short period on some axis), with several H and W
# chunks, down-scales, area, nearest and 3-D input
_BANDED_CALLS = [
    ((1, 64, 37, 50), {"size": (100, 133), "mode": "bilinear", "align_corners": False}),
    ((1, 256, 64, 64), {"size": (128, 128), "mode": "bilinear", "align_corners": True}),
    ((1, 2, 300, 500), {"size": (217, 1333), "mode": "bilinear", "align_corners": False}),
    ((1, 2, 300, 500), {"size": (131, 177), "mode": "bilinear", "align_corners": True}),
    ((2, 3, 40, 60), {"size": (37, 59), "mode": "nearest"}),
    ((1, 3, 45, 70), {"size": (100, 31), "mode": "nearest-exact"}),
    ((1, 3, 200, 300), {"size": (37, 129), "mode": "area"}),
    ((2, 3, 50), {"size": 37, "mode": "linear", "align_corners": False}),
]


@pytest.mark.parametrize("shape, kw", _BANDED_CALLS)
def test_emulated_banded_matches_torch(shape, kw):
    """The banded path's chunks and operator blocks (emulated in numpy) give F.interpolate's result within the device
    tests' bar."""
    plan, reason = _call_plan(shape, kw, 4, None)
    assert plan is not None and plan.banded, reason
    x = np.random.default_rng(1).standard_normal(shape).astype(np.float32)
    xt = torch.from_numpy(x).double()
    ref = F.interpolate(xt, **kw).numpy()
    got = _emulate_banded(plan, x.reshape(shape[0], shape[1], 1, shape[2]) if len(shape) == 3 else x)
    err = float(np.abs(got.reshape(ref.shape) - ref).max())
    if kw["mode"] in _NEAREST:
        assert err == 0.0
    else:
        # the device tests' bar: twice torch's own float32 error (its float32 coordinates, which the planner repeats up
        # to an ulp: PyTorch's CPU build fuses the coordinate's multiply-add), or 1e-5 relative
        err32 = float(np.abs(F.interpolate(xt.float(), **kw).double().numpy() - ref).max())
        assert err <= max(2.0 * err32, 1e-5 * max(1.0, float(np.abs(ref).max()))), (err, err32)
    assert plan.matrix_bytes() + 2 * plan.set_bytes(plan.planes_per_load) <= SBUF_SHARE * TRN2_SBUF_BYTES


def test_area_integer_downscales_are_periodic():
    """Area with an integer down-scale d plans as a period of one output reading d inputs (the polyphase path)."""
    for n, d in ((64, 2), (63, 3), (128, 4), (30, 5)):
        ax, reason = plan_axis(n, n // d, "area", False, None)
        assert ax is not None and (ax.p, ax.q) == (1, d), reason
        assert [off for off, _ in ax.taps[0]] == list(range(d))


def _torch_grad(shape, kw, grad: np.ndarray, dtype=torch.float64) -> np.ndarray:
    """F.interpolate's input gradient by autograd for grad_output grad, in dtype."""
    x = torch.zeros(shape, dtype=dtype, requires_grad=True)
    F.interpolate(x, **kw).backward(torch.from_numpy(grad).to(dtype))
    assert x.grad is not None
    return x.grad.double().numpy()


# (forward input shape, keyword arguments): backward calls (transposed operators), up- and down-scales, every mode
_BACKWARD_CALLS = [
    ((1, 4, 16, 20), {"scale_factor": 2.0, "mode": "bilinear", "align_corners": False}),
    ((1, 4, 16, 20), {"scale_factor": 8.0, "mode": "bilinear", "align_corners": False}),
    ((1, 4, 64, 96), {"scale_factor": 0.5, "mode": "bilinear", "align_corners": False}),
    ((1, 64, 37, 50), {"size": (100, 133), "mode": "bilinear", "align_corners": False}),
    ((1, 8, 64, 64), {"size": (128, 128), "mode": "bilinear", "align_corners": True}),
    ((1, 2, 300, 500), {"size": (217, 1333), "mode": "bilinear", "align_corners": False}),
    ((2, 3, 9, 11), {"scale_factor": 3.0, "mode": "nearest"}),
    ((2, 3, 40, 60), {"size": (37, 59), "mode": "nearest-exact"}),
    ((1, 3, 17, 23), {"scale_factor": 2.0, "mode": "bicubic", "align_corners": False}),
    ((1, 3, 200, 300), {"size": (37, 129), "mode": "area"}),
    ((2, 3, 50), {"size": 37, "mode": "linear", "align_corners": False}),
    # transposed periods: the polyphase path
    ((2, 5, 12, 20), {"scale_factor": 2.0, "mode": "nearest"}),
    ((1, 3, 30, 40), {"size": (20, 26), "mode": "bilinear", "align_corners": False}),
    ((1, 3, 33, 48), {"size": (22, 32), "mode": "bicubic", "align_corners": False}),
    ((1, 4, 32, 48), {"scale_factor": 0.5, "mode": "area"}),
    ((1, 4, 9, 11), {"scale_factor": (2.0, 1.0), "mode": "bilinear", "align_corners": False}),
    ((2, 3, 50), {"scale_factor": 2.0, "mode": "linear", "align_corners": False}),
    ((1, 3, 8, 8), {"size": (8, 8), "mode": "bilinear", "align_corners": False}),
]

# (shape, scale factor, size) of the backward calls whose transposed axes are periodic and match their clamped
# template (a polyphase plan exists); identity axes count
_POLY_BACKWARD = {
    ((1, 4, 16, 20), 2.0, None),
    ((1, 4, 64, 96), 0.5, None),
    ((2, 3, 9, 11), 3.0, None),
    ((2, 5, 12, 20), 2.0, None),
    ((1, 3, 33, 48), None, (22, 32)),
    ((1, 4, 32, 48), 0.5, None),
    ((1, 4, 9, 11), (2.0, 1.0), None),
    ((2, 3, 50), 2.0, None),
    ((1, 3, 8, 8), None, (8, 8)),
}


@pytest.mark.parametrize("shape, kw", _BACKWARD_CALLS)
def test_emulated_backward_matches_autograd(shape, kw):
    """The backward plan (the polyphase path for transposed periods that match their clamped template, else the banded
    path of the transposed operators, both emulated) gives autograd's input gradient within the device tests' bar,
    and interpolate_backward_supported accepts the call."""
    out_shape = tuple(F.interpolate(torch.zeros(shape, device="meta"), **kw).shape)
    plan, reason = plan_backward(
        shape,
        out_shape,
        kw.get("size"),
        kw.get("scale_factor"),
        kw["mode"],
        kw.get("align_corners"),
        None,
        4,
        TRN2_SBUF_BYTES,
        1,
    )
    assert plan is not None, reason
    ok, reason = interpolate_backward_supported(shape, dtype="float32", lnc=1, **kw)
    assert ok, reason
    grad = np.random.default_rng(2).standard_normal(out_shape).astype(np.float32)
    ref = _torch_grad(shape, kw, grad)
    if plan.copy:
        assert np.array_equal(ref, grad)
        return
    g4 = grad.reshape(out_shape[0], out_shape[1], 1, out_shape[2]) if len(shape) == 3 else grad
    emulate = _emulate_any
    got = emulate(plan, g4).reshape(ref.shape)
    err = float(np.abs(got - ref).max())
    err32 = float(np.abs(_torch_grad(shape, kw, grad, torch.float32) - ref).max())
    assert err <= max(2.0 * err32, 1e-5 * max(1.0, float(np.abs(ref).max()))), (err, err32)


def _backward_poly_plan(shape, kw):
    """The polyphase backward plan of a call (both transposed axes periodic), whichever path the planner picks."""
    out_shape = tuple(F.interpolate(torch.zeros(shape, device="meta"), **kw).shape)
    sizes = out_shape[2:]
    hw_in = (1,) + tuple(shape[2:]) if len(shape) == 3 else tuple(shape[2:])
    hw_out = (1,) + tuple(sizes) if len(shape) == 3 else tuple(sizes)
    sf = kw.get("scale_factor")
    sfs = [None, None]
    if sf is not None:
        sfs = [None, sf] if len(shape) == 3 else list(sf) if isinstance(sf, tuple) else [sf, sf]
    ac = bool(kw.get("align_corners"))
    axes = [_transposed_axis(hw_in[i], hw_out[i], kw["mode"], ac, sfs[i])[0] for i in range(2)]
    if axes[0] is None or axes[1] is None:
        return None, out_shape
    plan = Plan(shape[0], shape[1], hw_out[0], hw_out[1], hw_in[0], hw_in[1], "linear", axes[0], axes[1], 4)
    plan, reason = _plan_blocking(plan, TRN2_SBUF_BYTES, 1)
    assert plan is not None, reason
    return plan, out_shape


@pytest.mark.parametrize("shape, kw", _BACKWARD_CALLS)
def test_emulated_polyphase_backward_matches_autograd(shape, kw):
    """
    Exactly the calls of _POLY_BACKWARD have a polyphase backward plan (bilinear 8x does not: its clamped edge outputs
    pile onto input 0; 40 -> 26 has a period of 20 inputs), and its emulation gives autograd's input gradient within
    the device tests' bar.
    """
    plan, out_shape = _backward_poly_plan(shape, kw)
    key = (tuple(shape), kw.get("scale_factor"), kw.get("size"))
    assert (plan is not None) == (key in _POLY_BACKWARD), key
    if plan is not None and plan.copy:
        return
    if plan is None:
        return
    grad = np.random.default_rng(2).standard_normal(out_shape).astype(np.float32)
    ref = _torch_grad(shape, kw, grad)
    g4 = grad.reshape(out_shape[0], out_shape[1], 1, out_shape[2]) if len(shape) == 3 else grad
    got = _emulate(plan, g4).reshape(ref.shape)
    err = float(np.abs(got - ref).max())
    err32 = float(np.abs(_torch_grad(shape, kw, grad, torch.float32) - ref).max())
    assert err <= max(2.0 * err32, 1e-5 * max(1.0, float(np.abs(ref).max()))), (err, err32)


def test_backward_rejects_wrong_grad_shape():
    """A grad_output that is not the forward output's shape is rejected with both shapes in the reason."""
    plan, reason = plan_backward((1, 3, 8, 8), (1, 3, 15, 16), None, 2.0, "nearest", None, None, 4, TRN2_SBUF_BYTES, 1)
    assert plan is None and "(1, 3, 15, 16)" in reason and "(1, 3, 16, 16)" in reason


def _emulate_any(plan, x: np.ndarray) -> np.ndarray:
    """The emulation of a 2-D plan of any path: polyphase, banded, or small-plane (x [planes, H W] times K)."""
    if plan.banded and plan.kron:
        M = plan.N * plan.C
        k = _kron_matrix(plan).astype(np.float64)
        return (x.reshape(M, plan.H * plan.W).astype(np.float64) @ k).reshape(M, plan.Ho, plan.Wo)
    if plan.banded:
        return _emulate_banded(plan, x)
    return _emulate(plan, x)


def _emulate_volume(plan, x: np.ndarray) -> np.ndarray:
    """A 5-D plan's stages in numpy: each stage's 2-D emulation over its [planes, rows, cols] view, through a
    float32-rounded intermediate (the kernel's fp32 HBM tensor)."""
    tensors = {"input": x.astype(np.float64)}
    for stage in plan.stages:
        p = stage.plan
        src = tensors[stage.src].reshape(p.N * p.C, 1, p.H, p.W)
        emulate = _emulate_any
        out = emulate(p, src)
        if stage.dst == "mid":
            out = out.astype(np.float32).astype(np.float64)
        tensors[stage.dst] = out
    return tensors["output"].reshape(plan.out_shape)


# (input shape, keyword arguments): 5-D calls, H/W stage first or D stage first, identity stages, banded stages
_VOLUME_CALLS = [
    ((1, 2, 4, 6, 8), {"scale_factor": 2.0, "mode": "trilinear", "align_corners": False}),
    ((1, 2, 16, 12, 10), {"scale_factor": (0.5, 2.0, 2.0), "mode": "trilinear", "align_corners": False}),
    ((2, 3, 5, 7, 9), {"size": (5, 14, 18), "mode": "trilinear", "align_corners": False}),
    ((1, 2, 6, 8, 8), {"size": (12, 8, 8), "mode": "trilinear", "align_corners": True}),
    ((1, 2, 7, 9, 11), {"size": (10, 13, 17), "mode": "trilinear", "align_corners": False}),
    ((1, 3, 4, 6, 8), {"scale_factor": 2.0, "mode": "nearest"}),
    ((1, 3, 8, 12, 16), {"scale_factor": 0.5, "mode": "area"}),
    ((1, 3, 9, 13, 10), {"size": (4, 5, 7), "mode": "area"}),
]


@pytest.mark.parametrize("shape, kw", _VOLUME_CALLS)
def test_emulated_volume_matches_torch(shape, kw):
    """A 5-D plan's two stages (emulated in numpy) give F.interpolate's float64 result within the device tests' bar,
    and the support check accepts the call."""
    plan, reason = _call_plan(shape, kw, 4, None)
    assert plan is not None and plan.volumetric, reason
    ok, reason = interpolate_supported(shape, dtype="float32", lnc=2, **kw)
    assert ok, reason
    x = np.random.default_rng(3).standard_normal(shape).astype(np.float32)
    xt = torch.from_numpy(x).double()
    ref = F.interpolate(xt, **kw).numpy()
    got = _emulate_volume(plan, x)
    err = float(np.abs(got - ref).max())
    if kw["mode"] in _NEAREST:
        assert err == 0.0
    else:
        err32 = float(np.abs(F.interpolate(xt.float(), **kw).double().numpy() - ref).max())
        assert err <= max(2.0 * err32, 1e-5 * max(1.0, float(np.abs(ref).max()))), (err, err32)


@pytest.mark.parametrize("shape, kw", _VOLUME_CALLS)
def test_emulated_volume_backward_matches_autograd(shape, kw):
    """
    The backward of a 5-D call runs the forward stages in reverse, each as its backward plan (emulated in numpy, through
    the float32-rounded intermediate): autograd's input gradient within the device tests' bar, and the support check
    accepts the backward.
    """
    out_shape = tuple(F.interpolate(torch.zeros(shape, device="meta"), **kw).shape)
    plan, reason = plan_backward(
        shape,
        out_shape,
        kw.get("size"),
        kw.get("scale_factor"),
        kw["mode"],
        kw.get("align_corners"),
        None,
        4,
        TRN2_SBUF_BYTES,
        2,
    )
    assert plan is not None and plan.volumetric, reason
    assert plan.shape == out_shape and plan.out_shape == tuple(shape)
    ok, reason = interpolate_backward_supported(shape, dtype="float32", lnc=2, **kw)
    assert ok, reason
    grad = np.random.default_rng(4).standard_normal(out_shape).astype(np.float32)
    ref = _torch_grad(shape, kw, grad)
    if plan.copy:
        assert np.array_equal(ref, grad)
        return
    got = _emulate_volume(plan, grad)
    err = float(np.abs(got - ref).max())
    err32 = float(np.abs(_torch_grad(shape, kw, grad, torch.float32) - ref).max())
    assert err <= max(2.0 * err32, 1e-5 * max(1.0, float(np.abs(ref).max()))), (err, err32)


# fmt: off
_FUSED_REJECTS = [
    ({"activation": "gelu_apprx_tanh"}, "activation must be one of"),
    ({"bias_shape": (4,)}, "bias shape (4,) must be (C,)"),
    ({"bias_shape": (3, 1)}, "bias shape (3, 1)"),
    ({"out_channel_offset": 1}, "needs an out tensor"),
    ({"out_shape": (2, 8, 16, 16), "out_channel_offset": 6}, "do not fit the out tensor's 8"),
    ({"out_shape": (2, 8, 16, 16), "out_channel_offset": -1}, "do not fit"),
    ({"out_shape": (1, 8, 16, 16)}, "must be (N, channels, *output size)"),
    ({"out_shape": (2, 8, 16)}, "must be (N, channels, *output size)"),
    ({"out_shape": (2, 8, 16, 15)}, "must have the output size (16, 16)"),
]
# fmt: on


@pytest.mark.parametrize("fused, fragment", _FUSED_REJECTS)
def test_fused_support_reasons(fused, fragment):
    """The support check rejects a malformed epilogue or output slice, with its reason."""
    ok, reason = interpolate_supported((2, 3, 8, 8), scale_factor=2.0, mode="nearest", **fused)
    assert not ok and fragment in reason, reason


def test_fused_support_limits():
    """The epilogue is 3-D and 4-D only; a banded call's bias has at most MAX_BIAS_CHANNELS channels (a polyphase
    call's has no such limit); a valid slice and every activation are accepted."""
    ok, reason = interpolate_supported((1, 2, 4, 6, 8), scale_factor=2.0, mode="trilinear", activation="relu")
    assert not ok and "3-D and 4-D" in reason
    big = (1, MAX_BIAS_CHANNELS + 1, 3, 3)
    ok, reason = interpolate_supported(big, size=(100, 100), mode="bilinear", bias_shape=(big[1],))
    assert not ok and "bias of C" in reason
    ok, reason = interpolate_supported(big, scale_factor=2.0, mode="nearest", bias_shape=(big[1],))
    assert ok, reason
    for act in ACTIVATIONS:
        ok, reason = interpolate_supported(
            (2, 3, 5), size=12, mode="linear", activation=act, out_shape=(2, 9, 12), out_channel_offset=6
        )
        assert ok, reason


@pytest.mark.parametrize("C, total, offset", [(3, 3, 0), (3, 8, 2), (5, 12, 7), (130, 133, 1), (1, 4, 3)])
def test_epilogue_plane_runs(C, total, offset):
    """plane_runs cuts any plane range where its output planes stop being consecutive, and out_plane maps plane
    n * C + c to n * total + offset + c."""
    epi = Epilogue(1.0, False, "none", total, offset)
    M = 4 * C
    for start in range(M):
        for count in range(1, M - start + 1):
            runs = epi.plane_runs(start, count, C)
            planes = [first + k for first, n in runs for k in range(n)]
            assert planes == list(range(start, start + count))
            for first, n in runs:
                outs = [epi.out_plane(first + k, C) for k in range(n)]
                assert outs == list(range(outs[0], outs[0] + n))
    for m in range(M):
        assert epi.out_plane(m, C) == (m // C) * total + offset + m % C


@pytest.mark.parametrize("N, C, K, G", [(1, 130, 5, 2), (2, 3, 9, 4), (3, 50, 3, 1), (1, 1, 40, 3), (4, 7, 2, 2)])
def test_block_major_tile_channels(N, C, K, G):
    """
    The kernel's per-partition bias column of a block-major tile is channel (first plane + i) % C at partition i:
    holds for every group of every tile (planes are a multiple of C when blocks share a tile).
    """
    M = N * C
    tiles = plan_tiles(M, K, G, 0, 1)
    for tile in tiles:
        key = tile.groups[0].plane_start % C
        for g in tile.groups:
            if g.plane_step == 1:
                for i in range(g.part_count):
                    assert (g.plane_start + i) % C == (key + g.part_start + i) % C


def test_identity_with_epilogue_plans_tiles():
    """Identity axes with an epilogue to compute plan as a tiled nearest copy (the values pass through SBUF); a
    slice alone stays a DMA copy."""
    args = ((2, 4, 8, 8), (8, 8), None, "bilinear", False, None, False, 4, TRN2_SBUF_BYTES, 1)
    plan, epi, reason = plan_fused_call(*args, 1.0, (4,), "tanh")
    assert plan is not None and not plan.copy and plan.nearest and len(plan.tiles) > 0 and epi.compute, reason
    plan, epi, reason = plan_fused_call(*args, out_shape=(2, 10, 8, 8), out_channel_offset=3)
    assert plan is not None and plan.copy and not epi.compute, reason


# (input shape, keyword arguments, backward): calls whose input planes have at most 128 elements
_KRON_CALLS = [
    ((1, 300, 8, 8), {"scale_factor": 3.0, "mode": "bicubic", "align_corners": False}, False),
    ((1, 512, 6, 10), {"scale_factor": 2.0, "mode": "bilinear", "align_corners": False}, False),
    ((2, 70, 4, 4), {"size": (23, 37), "mode": "bilinear", "align_corners": True}, False),
    ((2, 9, 40), {"size": 100, "mode": "linear", "align_corners": False}, False),
    ((1, 4, 5, 7), {"size": (11, 13), "mode": "nearest-exact"}, False),
    ((1, 512, 37, 50), {"size": (7, 7), "mode": "area"}, True),
    ((2, 100, 20, 24), {"size": (1, 1), "mode": "area"}, True),
    ((1, 3, 21, 33), {"size": (4, 6), "mode": "bilinear", "align_corners": False}, True),
]


def _kron_band(shape, kw, backward):
    """The banded plan of a call (or of its backward) and the small-plane plan made from it."""
    if backward:
        out_shape = tuple(F.interpolate(torch.zeros(shape, device="meta"), **kw).shape)
        nd = len(shape) - 2
        hw_in = (1,) * (2 - nd) + tuple(shape[2:])
        hw_out = (1,) * (2 - nd) + tuple(out_shape[2:])
        ac = bool(kw.get("align_corners"))
        h_rows = _transposed_rows(_torch_rows(hw_in[0], hw_out[0], kw["mode"], ac, None), hw_in[0])
        w_rows = _transposed_rows(_torch_rows(hw_in[1], hw_out[1], kw["mode"], ac, None), hw_in[1])
        h, _ = _chunk_rows(h_rows, hw_out[0], P_MAX)
        w, _ = _chunk_rows(w_rows, hw_out[1], BAND_W_OUT)
        band = BandPlan(shape[0], shape[1], hw_out[0], hw_out[1], hw_in[0], hw_in[1], h, w, 4, 1)
    else:
        nd = len(shape) - 2
        hw_in = (1,) * (2 - nd) + tuple(shape[2:])
        out_shape = tuple(F.interpolate(torch.zeros(shape, device="meta"), **kw).shape)
        hw_out = (1,) * (2 - nd) + tuple(out_shape[2:])
        sf = kw.get("scale_factor")
        sfs = [None, None] if sf is None else ([None, sf] if nd == 1 else [sf, sf])
        band, reason = plan_band(
            shape[0], shape[1], *hw_in, *hw_out, kw["mode"], bool(kw.get("align_corners")), *sfs, 4, TRN2_SBUF_BYTES, 1
        )
        assert band is not None, reason
    return band, plan_kron(band, TRN2_SBUF_BYTES), out_shape


@pytest.mark.parametrize("shape, kw, backward", _KRON_CALLS)
def test_emulated_small_plane_matches_torch(shape, kw, backward):
    """
    The small-plane path's whole-plane operator (built as the kernel builds it, applied in float64 to every plane)
    gives F.interpolate's result, or autograd's input gradient, within the device tests' bar; nearest exactly.
    """
    band, kron, out_shape = _kron_band(shape, kw, backward)
    assert kron is not None and kron.kron and kron.banded
    rng = np.random.default_rng(5)
    if backward:
        grad = rng.standard_normal(out_shape).astype(np.float32)
        ref = _torch_grad(shape, kw, grad)
        ref32 = _torch_grad(shape, kw, grad, torch.float32)
        x = grad
    else:
        x = rng.standard_normal(shape).astype(np.float32)
        xt = torch.from_numpy(x).double()
        ref = F.interpolate(xt, **kw).numpy()
        ref32 = F.interpolate(xt.float(), **kw).double().numpy()
    k = _kron_matrix(kron).astype(np.float64)
    assert k.shape == (kron.H * kron.W, kron.Ho * kron.Wo)
    got = (x.reshape(kron.N * kron.C, kron.H * kron.W).astype(np.float64) @ k).reshape(ref.shape)
    err = float(np.abs(got - ref).max())
    if kw["mode"] in _NEAREST:
        assert err == 0.0
    else:
        err32 = float(np.abs(ref32 - ref).max())
        assert err <= max(2.0 * err32, 1e-5 * max(1.0, float(np.abs(ref).max()))), (err, err32)


def test_small_plane_limits():
    """The small-plane plan needs input planes of at most P_MAX elements and at most KRON_MAX_COLS outputs each; an
    adaptive pool's backward picks it, and so does a 2x resize of many 8 x 8 maps."""
    band, kron, _ = _kron_band((1, 2, 12, 11), {"size": (5, 5), "mode": "area"}, False)
    assert kron is None  # 132 inputs per plane
    band, kron, _ = _kron_band((1, 2, 8, 8), {"size": (91, 91), "mode": "bilinear", "align_corners": True}, False)
    assert kron is None  # 8281 outputs per plane
    plan, reason = plan_backward(
        (1, 512, 37, 50), (1, 512, 7, 7), (7, 7), None, "area", None, None, 4, TRN2_SBUF_BYTES, 1
    )
    assert plan is not None and plan.kron, reason
    plan, reason = _call_plan(
        (1, 1024, 8, 8), {"scale_factor": 2.0, "mode": "bilinear", "align_corners": False}, 4, None
    )
    assert plan is not None and plan.kron, reason


def _aa_axis_cases():
    """(n_in, scale factor or None, n_out, mode, align_corners) of antialiased axes: down-scales to 1/20, up-scales,
    equal sizes with a scale factor, odd sizes (lanczos without align_corners=True, which torch refuses)."""
    cases = []
    sizes = [1, 2, 3, 5, 8, 13, 37, 64, 100, 127, 300]
    sfs = [0.5, 1.0 / 3.0, 0.25, 0.2, 0.125, 2.0 / 3.0, 0.75, 0.6, 1.0, 1.01, 2.0, 3.0, 1.5, 0.05]
    for n, sf, mode, ac in itertools.product(sizes, sfs, ("bilinear", "bicubic", "lanczos"), (False, True)):
        if int(n * sf) >= 1 and not (mode == "lanczos" and ac):
            cases.append((n, sf, int(n * sf), mode, ac))
            cases.append((n, None, int(n * sf), mode, ac))
    return cases


_AA_AXIS_CASES = _aa_axis_cases()


@pytest.mark.parametrize("chunk", range(4))
def test_antialias_axes_match_torch(chunk: int):
    """
    The planner's antialiased rows (every output) give PyTorch's antialias operator to float32 rounding; when the
    axis plans as a period, its clamped template does too (an antialiased window is renormalized at the edges, so
    the check rejects periods whose edge windows differ), and the banded rows match.
    """
    n_periodic = 0
    for n, sf, m, mode, ac in _AA_AXIS_CASES[chunk::4]:
        # PyTorch's float64 operator: the planner computes in float64 and rounds each weight once to float32
        ref = _torch_operator(n, m, mode, ac, sf, sf is None, antialias=True, dtype=torch.float64)
        aa_mode = mode + "-aa"
        got = _emulated_operator(n, m, aa_mode, ac, sf)
        assert got.shape == ref.shape
        assert np.abs(got - ref).max() <= 2.0**-23, (n, sf, m, mode, ac)
        ax, _ = plan_axis(n, m, aa_mode, ac, sf)
        if ax is not None:
            n_periodic += 1
            assert np.abs(_plan_operator(ax) - ref).max() <= 2.0**-20 * max(1, n), (n, sf, m, mode, ac)
        band, reason = _band_axis(n, m, aa_mode, ac, sf, P_MAX)
        if band is not None:
            assert np.abs(_band_operator(band) - ref).max() <= 2.0**-23, (n, sf, m, mode, ac)
        else:
            assert "more than" in reason
    assert n_periodic > 0


# (input shape, keyword arguments): antialiased calls; the banded, polyphase and small-plane paths
_AA_CALLS = [
    ((1, 3, 64, 96), {"scale_factor": 0.5, "mode": "bilinear", "antialias": True}),
    ((1, 3, 108, 192), {"size": (24, 24), "mode": "bilinear", "antialias": True}),
    ((1, 3, 100, 150), {"size": (37, 59), "mode": "bicubic", "antialias": True}),
    ((1, 2, 33, 47), {"scale_factor": 2.0, "mode": "bicubic", "antialias": True}),
    ((1, 4, 40, 40), {"size": (40, 40), "mode": "bilinear", "antialias": True}),
    ((1, 300, 8, 8), {"size": (3, 5), "mode": "bilinear", "antialias": True, "align_corners": True}),
    ((1, 2, 300, 500), {"size": (64, 64), "mode": "bicubic", "antialias": True}),
    ((1, 3, 64, 96), {"scale_factor": 0.5, "mode": "lanczos", "antialias": True}),
    ((1, 3, 108, 192), {"size": (24, 24), "mode": "lanczos", "antialias": True}),
    ((1, 2, 33, 47), {"scale_factor": 2.0, "mode": "lanczos", "antialias": True}),
    ((1, 300, 8, 8), {"size": (3, 5), "mode": "lanczos", "antialias": True}),
    ((1, 2, 300, 500), {"size": (37, 59), "mode": "lanczos", "antialias": True}),
]


@pytest.mark.parametrize("shape, kw", _AA_CALLS)
def test_emulated_antialias_matches_torch(shape, kw):
    """
    Antialiased calls and their backward (emulated on whichever path the planner picks) give F.interpolate's
    antialiased result and autograd's gradient within the device tests' bar, and both support checks accept them.
    """
    kw = dict(kw)
    kw.setdefault("align_corners", False)
    ok, reason = interpolate_supported(shape, dtype="float32", lnc=2, **kw)
    assert ok, reason
    ok, reason = interpolate_backward_supported(shape, dtype="float32", lnc=2, **kw)
    assert ok, reason
    args = (kw.get("size"), kw.get("scale_factor"), kw["mode"], kw["align_corners"], None)
    plan, reason = plan_call(shape, *args, True, 4, TRN2_SBUF_BYTES, 2)
    assert plan is not None, reason
    x = np.random.default_rng(6).standard_normal(shape).astype(np.float32)
    xt = torch.from_numpy(x).double()
    ref = F.interpolate(xt, **kw).numpy()
    err32 = float(np.abs(F.interpolate(xt.float(), **kw).double().numpy() - ref).max())
    got = ref if plan.copy else _emulate_any(plan, x).reshape(ref.shape)
    assert float(np.abs(got - ref).max()) <= max(2.0 * err32, 1e-5 * max(1.0, float(np.abs(ref).max())))
    plan, reason = plan_backward(shape, ref.shape, *args, 4, TRN2_SBUF_BYTES, 2, True)
    assert plan is not None, reason
    grad = np.random.default_rng(7).standard_normal(ref.shape).astype(np.float32)
    gref = _torch_grad(shape, kw, grad)
    g32 = float(np.abs(_torch_grad(shape, kw, grad, torch.float32) - gref).max())
    got = gref if plan.copy else _emulate_any(plan, grad).reshape(gref.shape)
    assert float(np.abs(got - gref).max()) <= max(2.0 * g32, 1e-5 * max(1.0, float(np.abs(gref).max())))


@pytest.mark.parametrize("activation", ["relu", "sigmoid", "tanh", "silu", "gelu"])
def test_activation_derivatives_match_autograd(activation):
    """interpolate_neuron's backward derivative of each epilogue activation (from its output, or its pre-activation
    for silu and gelu) matches torch autograd in float32."""
    z = torch.linspace(-6.0, 6.0, 2001, dtype=torch.float64).requires_grad_()
    out = _ACTIVATIONS[activation](z)
    (ref,) = torch.autograd.grad(out.sum(), z)
    got = _activation_grad(activation, out.detach().float(), z.detach().float())
    assert float((got.double() - ref).abs().max()) <= 1e-6, activation
