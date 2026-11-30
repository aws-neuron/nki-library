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

"""grid_sample_3d plans, its scratch build and its sampling arithmetic, checked on the host without running a kernel."""

import itertools
import sys
from typing import Optional, cast

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from nkilib_src.nkilib.experimental.vision.grid_sample import (
    _GATHER_BYTES,
    _MAX_COLS_DEEP,
    _MAX_DEPTH,
    _MAX_EXACT,
    _MAX_SCRATCH_BYTES,
    _SBUF_SHARE,
    _grid_sample_chunks,
)
from nkilib_src.nkilib.experimental.vision.grid_sample_3d import (
    _BLEND8_ELEMS,
    _BUILD_LOOP_SLICES,
    _BUILD_UNROLL,
    _grid_sample_3d_sbuf_bytes,
    _plan_grid_sample_3d,
    _plan_layout_3d,
    grid_sample_3d_supported,
)

_PMAX = 128
# nl.tile_size.total_available_sbuf_size while tracing for trn2
_TRN2_SBUF_BYTES = 212984

# (N, C, D, H, W, Do, Ho, Wo, mode, element bytes): registration warps (VoxelMorph's 160 x 192 x 224 brain volume,
# its 2x-downsampled flow integration, 16-channel feature warps), 3-D spatial transformers, resizes, point sampling
# from voxel-grid radiance fields (one density channel, 12 feature channels: the plain layout), nearest label warps,
# 16-bit inputs, wide channels (channel-major stores, the index layout), and the edges of the shape range
_CALLS = [
    (1, 1, 160, 192, 224, 160, 192, 224, "bilinear", 4),
    (1, 3, 80, 96, 112, 80, 96, 112, "bilinear", 4),
    (1, 16, 80, 96, 112, 80, 96, 112, "bilinear", 4),
    (2, 1, 160, 192, 224, 160, 192, 224, "nearest", 4),
    (8, 1, 64, 64, 64, 64, 64, 64, "bilinear", 4),
    (1, 8, 32, 32, 32, 64, 64, 64, "bilinear", 4),
    (1, 1, 160, 160, 160, 1, 1, 524288, "bilinear", 4),
    (1, 12, 160, 160, 160, 1, 1, 524288, "bilinear", 4),
    (1, 12, 160, 160, 160, 1, 1, 524288, "bilinear", 2),
    (1, 1, 160, 192, 224, 160, 192, 224, "bilinear", 2),
    (1, 32, 64, 64, 64, 64, 64, 64, "bilinear", 4),
    (1, 64, 32, 32, 32, 32, 32, 32, "bilinear", 4),
    (1, 300, 6, 6, 6, 6, 6, 6, "nearest", 4),
    (1, 2048, 4, 4, 4, 4, 4, 4, "nearest", 2),
    (1, 1, 1, 1, 1, 1, 1, 1, "bilinear", 4),
    (3, 3, 4, 1, 6, 2, 3, 4, "bilinear", 4),
    (1, 2, 1, 5, 7, 3, 3, 3, "nearest", 4),
    (1, 1, 300, 300, 180, 64, 64, 64, "bilinear", 4),
]


@pytest.mark.parametrize("N, C, D, H, W, Do, Ho, Wo, mode, eb", _CALLS)
def test_plan_fits_sbuf_and_indexes_exactly(N, C, D, H, W, Do, Ho, Wo, mode, eb):
    """
    Every plan fits its SBUF estimate, keeps its scratch's entries exact in fp32 and its gathered rows within
    _GATHER_BYTES; the oct scratch stays within _MAX_SCRATCH_BYTES; trilinear plans gather one row per sample from it
    or eight from the plain layout, nearest one; the sample layout serves exactly the calls whose chunks hold 32
    voxels per partition on 128 partitions, and the 8-instruction blend the trilinear chunks of at most _BLEND8_ELEMS
    output elements per partition.
    """
    T = Do * Ho * Wo
    plan = _plan_grid_sample_3d(N, C, D, H, W, T, mode, eb)
    assert _grid_sample_3d_sbuf_bytes(plan, C, eb) <= _SBUF_SHARE * _TRN2_SBUF_BYTES
    assert 2 <= plan.depth <= _MAX_DEPTH
    assert plan.ds * plan.hs * plan.ws < _MAX_EXACT
    assert 1 <= plan.cols <= _MAX_COLS_DEEP
    assert plan.cols == 1 or plan.taps * plan.cols * plan.row * eb <= _GATHER_BYTES
    if plan.oct:
        assert mode == "bilinear" and plan.taps == 1 and plan.row == 8 * C
        assert (plan.ds, plan.hs, plan.ws) == (D + 2, H + 2, W + 2)
        assert N * plan.ds * plan.hs * plan.ws * plan.row * eb <= _MAX_SCRATCH_BYTES
    else:
        assert plan.row == C
        pad = 3 if mode == "bilinear" else 2
        assert plan.taps == (8 if mode == "bilinear" else 1)
        assert (plan.ds, plan.hs, plan.ws) == (D + pad, H + pad, W + pad)
    parts, cols, _, _ = _grid_sample_chunks(T, plan.cols)
    assert plan.sample == (parts == _PMAX and cols == 32)
    assert plan.blend8 == (mode == "bilinear" and C * plan.cols <= _BLEND8_ELEMS)
    assert not plan.tstore or C > plan.taps * plan.cols


def test_plan_prefers_the_oct_scratch():
    """Warps, transformers and resizes gather from the oct scratch; point sampling of a volume much larger than the
    samples gathers eight rows from the plain layout instead, as does a call whose oct scratch would pass 2 GiB."""
    for args in ((1, 1, 160, 192, 224, 160 * 192 * 224), (8, 1, 64, 64, 64, 64**3), (1, 8, 32, 32, 32, 64**3)):
        assert _plan_grid_sample_3d(*args, "bilinear", 4).oct
    plain = _plan_grid_sample_3d(1, 12, 160, 160, 160, 524288, "bilinear", 4)
    assert not plain.oct and plain.taps == 8
    big = _plan_grid_sample_3d(4, 4, 160, 192, 224, 160 * 192 * 224, "bilinear", 4)
    assert not big.oct


def test_plan_keeps_eight_chunks_in_flight_for_registration_warps():
    """One- to three-channel warps run 8 chunks deep in the sample layout with the 8-instruction blend."""
    for args in ((1, 1, 160, 192, 224, 160 * 192 * 224), (1, 3, 80, 96, 112, 80 * 96 * 112)):
        plan = _plan_grid_sample_3d(*args, "bilinear", 4)
        assert plan.depth == _MAX_DEPTH and plan.sample and plan.blend8


def test_plan_layout_needs_whole_chunks_for_the_sample_layout():
    """A call of fewer than 128 x 32 output voxels, or with chunks of fewer than 32 voxels per partition, keeps the
    index layout."""
    assert not _plan_layout_3d(1, 8, 8, 8, 4095, "bilinear", 4, True, True).sample
    assert _plan_layout_3d(1, 8, 8, 8, 4096, "bilinear", 4, True, True).sample
    wide = _plan_layout_3d(32, 64, 64, 64, 64**3, "bilinear", 4, True, True)
    assert wide.cols < 32 and not wide.sample


class _Tile:
    """An SBUF tile (or a view of one) of the host emulation of the scratch build: an array, partitions first."""

    def __init__(self, a, dtype):
        self.a = a
        self.dtype = dtype

    def __getitem__(self, idx):
        return _Tile(self.a[idx], self.dtype)

    def reshape_dim(self, dim, shape):
        v = self.a.reshape(self.a.shape[:dim] + tuple(shape) + self.a.shape[dim + 1 :])
        assert np.shares_memory(v, self.a) or v.size == 0
        return _Tile(v, self.dtype)

    def slice(self, dim, start, end, step):
        return _Tile(self.a[(slice(None),) * dim + (slice(start, end, step),)], self.dtype)

    def permute(self, perm):
        return _Tile(self.a.transpose(perm), self.dtype)


class _HBM:
    """An HBM tensor of the emulation: a flat array viewed in a shape; .ap() gives the element offsets of an access
    pattern (plus an integer scalar offset, the device loop's index arithmetic) in the order a DMA moves them."""

    def __init__(self, flat, shape, dtype):
        self.flat = flat
        self.shape = shape
        self.dtype = dtype

    def reshape(self, shape):
        return _HBM(self.flat, shape, self.dtype)

    def ap(self, pattern, offset, scalar_offset=None, indirect_dim=0):
        assert indirect_dim == 0 and self.shape[1] == 1
        if scalar_offset is not None:
            offset = offset + scalar_offset
        idx = np.full([n for _, n in pattern], offset, dtype=np.int64)
        for d, (stride, n) in enumerate(pattern):
            shape = [1] * len(pattern)
            shape[d] = n
            idx = idx + stride * np.arange(n).reshape(shape)
        return (self, idx)


class _Build:
    """nisa and nl for the emulation: DMAs (with the lowering's rule that an HBM access pattern's outer dimension
    splits evenly over the SBUF partitions), copies, memsets and device loops (the loop index a Python int); scratch
    writes are logged as (program, offsets, zeros or voxels)."""

    def __init__(self, nisa, nl):
        self._nisa = nisa
        self._nl = nl
        self.engine = nisa.engine
        self.dge_mode = nisa.dge_mode
        self.prg = 0
        self.writes = []
        self.loops = 0

    def __getattr__(self, name):
        return getattr(self._nl, name)

    def ndarray(self, shape, dtype, buffer, name=None):
        return _Tile(np.full(shape, np.nan), dtype)

    def fori_loop(self, lo, hi, body):
        self.loops = self.loops + 1
        for i in range(lo, hi):
            body(i)

    def memset(self, dst, value):
        dst.a[...] = value

    def tensor_copy(self, dst, src, engine):
        assert dst.a.shape == src.a.shape
        assert not np.isnan(src.a).any(), "a copy reads SBUF that no load or memset wrote"
        dst.a[...] = src.a

    def dma_copy(self, dst, src, dge_mode=None, engine=None):
        if isinstance(dst, tuple):
            hbm, idx = dst
            assert idx.shape[0] % src.a.shape[0] == 0, "an HBM outer dimension must split over the partitions"
            assert idx.size == src.a.size and idx.min() >= 0 and idx.max() < hbm.flat.size
            vals = src.a.ravel()
            assert not np.isnan(vals).any()
            hbm.flat[idx.ravel()] = vals
            zero = bool((vals == 0).all())
            self.writes.append((self.prg, idx.ravel(), zero, vals != 0))
        else:
            hbm, idx = src
            assert idx.shape[0] % dst.a.shape[0] == 0, "an HBM outer dimension must split over the partitions"
            assert idx.size == dst.a.size and idx.min() >= 0 and idx.max() < hbm.flat.size
            dst.a[...] = hbm.flat[idx.ravel()].reshape(dst.a.shape)


def _expected_scratch(x, plan):
    """The scratch grid_sample_3d gathers from: plain, entry (z, y, x) holds voxel (z - 1, y - 1, x - 1); oct, tap
    k = 4 dz + 2 dy + dx of entry (z, y, x) holds voxel (z - 1 + dz, y - 1 + dy, x - 1 + dx); zeros elsewhere."""
    N, C, D, H, W = x.shape
    xl = x.transpose(0, 2, 3, 4, 1)
    if plan.oct:
        s = np.zeros((N, plan.ds, plan.hs, plan.ws, 8, C))
        for dz, dy, dx in itertools.product((0, 1), (0, 1), (0, 1)):
            k = 4 * dz + 2 * dy + dx
            s[:, 1 - dz : D + 1 - dz, 1 - dy : H + 1 - dy, 1 - dx : W + 1 - dx, k, :] = xl
    else:
        s = np.zeros((N, plan.ds, plan.hs, plan.ws, C))
        s[:, 1 : D + 1, 1 : H + 1, 1 : W + 1, :] = xl
    return s.ravel()


@pytest.mark.parametrize(
    "N, C, D, H, W, mode, eb, n_prgs",
    [
        (1, 1, 40, 24, 24, "bilinear", 4, 1),  # oct, more uniform slices than are unrolled: a device loop
        (2, 3, 6, 9, 11, "bilinear", 4, 2),  # oct, two batches, two programs
        (1, 2, 70, 5, 6, "bilinear", 2, 2),  # oct, 16 bits, a device loop per program
        (1, 1, 3, 130, 7, "bilinear", 4, 1),  # oct, slices of two row tiles
        (1, 3, 5, 6, 600, "bilinear", 4, 1),  # oct, rows wider than a build tile
        (1, 1, 1, 1, 1, "bilinear", 4, 1),  # oct, a single voxel
        (1, 12, 9, 10, 11, "bilinear", 4, 2),  # plain trilinear (pad 3)
        (2, 2, 37, 6, 5, "nearest", 4, 1),  # plain nearest (pad 2), a device loop
        (1, 300, 4, 3, 5, "nearest", 4, 2),  # plain, wide entries
    ],
)
def test_build_writes_the_scratch(monkeypatch, N, C, D, H, W, mode, eb, n_prgs):
    """_build_3d, run on a host emulation of its instructions for every program, writes the scratch grid_sample_3d
    reads: every element, each program each voxel once (an edge slice once per program), and its DMAs obey the
    lowering's partition rule."""
    import nki.isa as nisa
    import nki.language as nl
    from nkilib_src.nkilib.experimental.vision import grid_sample as gs
    from nkilib_src.nkilib.experimental.vision import grid_sample_3d as gs3

    T = D * H * W
    plan = _plan_grid_sample_3d(N, C, D, H, W, T, mode, eb)
    if C == 12:
        plan = _plan_layout_3d(C, D, H, W, T, mode, eb, False, True)
    fake = _Build(nisa, nl)
    for mod in (gs, gs3):
        monkeypatch.setattr(mod, "nisa", fake)
        monkeypatch.setattr(mod, "nl", fake)
    dt = nl.float32 if eb == 4 else nl.bfloat16
    rng = np.random.default_rng(N * C + D * H * W)
    x = rng.uniform(1.0, 2.0, (N, C, D, H, W))
    inp = _HBM(x.ravel().copy(), (N, C, D, H, W), dt)
    sc = _HBM(np.full(N * plan.ds * plan.hs * plan.ws * plan.row, np.nan), (-1, plan.row), dt)
    for p in range(n_prgs):
        fake.prg = p
        gs3._build_3d(cast(nl.NkiTensor, inp), cast(nl.NkiTensor, sc), plan, n_prgs, p)
    np.testing.assert_array_equal(sc.flat, _expected_scratch(x, plan))
    uniform = D - 1 if plan.oct else D
    assert (fake.loops > 0) == (-(-uniform // n_prgs) > _BUILD_UNROLL and -(-uniform // n_prgs) >= _BUILD_LOOP_SLICES)
    for p in range(n_prgs):
        mine = np.zeros(sc.flat.size, dtype=np.int64)
        for prg, idx, _, nonzero in fake.writes:
            if prg == p:
                np.add.at(mine, idx[nonzero], 1)
        assert mine.max() <= 1  # a program writes each voxel once


def _unnormalize(g, size, align_corners):
    """ATen's grid_sampler_unnormalize in float32."""
    g = g.astype(np.float32)
    if align_corners:
        return ((g + np.float32(1.0)) / np.float32(2.0) * np.float32(size - 1)).astype(np.float32)
    return (((g + np.float32(1.0)) * np.float32(size) - np.float32(1.0)) / np.float32(2.0)).astype(np.float32)


def _kernel_coords(g, size, align_corners, padding_mode):
    """The sample layout's coordinate arithmetic for zeros and border padding in float32 (per-operation rounding, as
    the engines): with align_corners (g + 1) ((size - 1) / 2) in one rounding, else ((g + 1) size - 1) / 2; then the
    clamp to [-1, size] (zeros) or [0, size - 1] (border)."""
    g = g.astype(np.float32)
    if align_corners:
        x = (g + np.float32(1.0)) * np.float32(0.5 * (size - 1))
    else:
        x = ((g + np.float32(1.0)) * np.float32(size) - np.float32(1.0)) * np.float32(0.5)
    if padding_mode == "zeros":
        return np.clip(x, np.float32(-1.0), np.float32(size)).astype(np.float32)
    return np.clip(x, np.float32(0.0), np.float32(size - 1)).astype(np.float32)


def _emulate_3d(x, grid, mode, padding_mode, align_corners):
    """grid_sample_3d the way the kernel computes it, in float32: taps from a zero-padded volume, floors or nearest
    integers of the clamped coordinates, the weights F = c - floor and G = 1 - F, each tap's weight (wx wy) wz, the
    eight products added in ATen's order."""
    N, C, D, H, W = x.shape
    x = x.astype(np.float32)
    out = np.zeros((N, C) + grid.shape[1:4], dtype=np.float32)
    for n in range(N):
        pad = np.zeros((C, D + 3, H + 3, W + 3), dtype=np.float32)
        pad[:, 1 : D + 1, 1 : H + 1, 1 : W + 1] = x[n]
        ix, iy, iz = (_kernel_coords(grid[n, ..., a], s, align_corners, padding_mode) for a, s in enumerate((W, H, D)))
        if mode == "nearest":
            xn, yn, zn = (np.rint(c).astype(np.int64) + 1 for c in (ix, iy, iz))
            out[n] = pad[:, zn, yn, xn]
            continue
        f = [c - np.floor(c) for c in (ix, iy, iz)]
        lo = [np.float32(1.0) - fa for fa in f]
        b = [np.floor(c).astype(np.int64) + 1 for c in (ix, iy, iz)]
        acc = None
        for dz, dy, dx in itertools.product((0, 1), (0, 1), (0, 1)):
            w = ((f[0] if dx else lo[0]) * (f[1] if dy else lo[1])) * (f[2] if dz else lo[2])
            p = pad[:, b[2] + dz, b[1] + dy, b[0] + dx] * w
            acc = p if acc is None else acc + p
        out[n] = acc
    return out


@pytest.mark.parametrize(
    "mode, padding_mode, align_corners",
    list(itertools.product(("bilinear", "nearest"), ("zeros", "border"), (False, True))),
)
def test_sampling_arithmetic_matches_torch_float32(mode, padding_mode, align_corners):
    """
    The kernel's float32 arithmetic (the folded unnormalization, the clamp, the weights from F and 1 - F, ATen's
    products and sum order) gives torch's own float32 grid_sample result exactly, for coordinates well outside
    [-1, 1], on the edges and voxel centers, and for single-voxel extents; nearest keeps clear of rounding ties.
    """
    rng = np.random.default_rng(hash((mode, padding_mode, align_corners)) % (1 << 31))
    for N, C, D, H, W, Do, Ho, Wo in ((2, 3, 5, 7, 9, 4, 5, 6), (1, 2, 1, 1, 1, 3, 3, 3), (1, 1, 1, 6, 1, 2, 4, 3)):
        x = rng.standard_normal((N, C, D, H, W)).astype(np.float32)
        grid = rng.uniform(-3.0, 3.0, (N, Do, Ho, Wo, 3)).astype(np.float32)
        grid.reshape(-1, 3)[:6] = [[-1, -1, -1], [1, 1, 1], [-1, 1, 0], [0, 0, 0], [3e5, -2e6, 0.5], [0.5, 1, -1]]
        if mode == "nearest":
            for a, s in enumerate((W, H, D)):
                c = _unnormalize(grid[..., a], s, align_corners).astype(np.float64)
                tie = np.abs(c - np.floor(c) - 0.5) < 1e-3
                grid[..., a] = np.where(tie, grid[..., a] + np.float32(0.37 / s), grid[..., a])
        ref = F.grid_sample(
            torch.from_numpy(x),
            torch.from_numpy(grid),
            mode=mode,
            padding_mode=padding_mode,
            align_corners=align_corners,
        ).numpy()
        np.testing.assert_array_equal(_emulate_3d(x, grid, mode, padding_mode, align_corners), ref)


@pytest.fixture
def nki_0_7(monkeypatch):
    """grid_sample_3d_supported as with nki 0.7.0 or later installed (uv.lock pins an earlier nki)."""
    monkeypatch.setattr(sys.modules[grid_sample_3d_supported.__module__], "_GRID_SAMPLE_NKI_SUPPORTED", True)


def _supported(
    input_shape: tuple[int, ...] = (2, 3, 8, 8, 8),
    grid_shape: tuple[int, ...] = (2, 4, 4, 4, 3),
    dtype: str = "float32",
    mode: str = "bilinear",
    padding_mode: str = "zeros",
    platform_target: str = "trn2",
    grid_dtype: Optional[str] = None,
) -> bool:
    """grid_sample_3d_supported of a call grid_sample_3d accepts (the defaults), with the given arguments changed."""
    return grid_sample_3d_supported(input_shape, grid_shape, dtype, mode, padding_mode, platform_target, grid_dtype)


@pytest.mark.parametrize(
    "input_shape, grid_shape, dtype, mode",
    [
        ((1, 1, 160, 192, 224), (1, 160, 192, 224, 3), "float32", "bilinear"),
        ((1, 3, 80, 96, 112), (1, 80, 96, 112, 3), "bfloat16", "bilinear"),
        ((8, 1, 64, 64, 64), (8, 64, 64, 64, 3), "float16", "bilinear"),
        ((1, 12, 160, 160, 160), (1, 1, 1, 524288, 3), "float32", "bilinear"),
        ((1, 2048, 4, 4, 4), (1, 4, 4, 4, 3), "bfloat16", "nearest"),
        ((1, 1, 1, 1, 1), (1, 1, 1, 1, 3), "float32", "nearest"),
    ],
)
def test_grid_sample_3d_supported_accepts_calls_the_kernel_runs(nki_0_7, input_shape, grid_shape, dtype, mode):
    """Registration warps, transformers, point sampling, wide channels and a one-voxel call, with every padding mode,
    and with the grid's dtype given or left to default."""
    for padding_mode in ("zeros", "border", "reflection"):
        for kwargs in ({}, {"grid_dtype": dtype}):
            assert grid_sample_3d_supported(input_shape, grid_shape, dtype, mode, padding_mode, "trn2", **kwargs)


@pytest.mark.parametrize(
    "change",
    [
        {"platform_target": "trn1"},
        {"mode": "bicubic"},
        {"padding_mode": "circular"},
        {"dtype": "float64"},
        {"dtype": "int32"},
        {"grid_dtype": "float16"},
        {"input_shape": (2, 3, 8, 8)},
        {"grid_shape": (2, 4, 4, 4, 2)},
        {"grid_shape": (2, 4, 4, 3)},
        {"grid_shape": (1, 4, 4, 4, 3)},
        {"input_shape": (2, 0, 8, 8, 8)},
        {"grid_shape": (2, 0, 4, 4, 3)},
        # the kernel's limits: channels past SBUF, a scratch past exact index arithmetic, 2^31 output voxels
        {"input_shape": (1, 16384, 2, 2, 2), "grid_shape": (1, 2, 2, 2, 3), "mode": "nearest"},
        {"input_shape": (1, 1, 256, 256, 256), "grid_shape": (1, 2, 2, 2, 3)},
        {"input_shape": (1, 1, 4, 4, 4), "grid_shape": (1, 1 << 11, 1 << 10, 1 << 10, 3)},
    ],
)
def test_grid_sample_3d_supported_rejects_calls_the_kernel_rejects(nki_0_7, change):
    """Each change to a supported call is one that grid_sample_3d rejects while tracing."""
    assert _supported()
    assert not _supported(**change)


@pytest.mark.parametrize("N, C, D, H, W, Do, Ho, Wo, mode, eb", _CALLS)
def test_grid_sample_3d_supported_accepts_the_planned_calls(nki_0_7, N, C, D, H, W, Do, Ho, Wo, mode, eb):
    """Every call whose plan the tests above check is one grid_sample_3d accepts."""
    dtype = "float32" if eb == 4 else "bfloat16"
    assert grid_sample_3d_supported((N, C, D, H, W), (N, Do, Ho, Wo, 3), dtype, mode, "zeros", "trn2")


def test_grid_sample_3d_supported_needs_nki_0_7(monkeypatch):
    """Before nki 0.7.0 no call is supported."""
    monkeypatch.setattr(sys.modules[grid_sample_3d_supported.__module__], "_GRID_SAMPLE_NKI_SUPPORTED", False)
    assert not _supported()


def test_grid_sample_3d_supported_reports_trn2_only(nki_0_7):
    """The kernel compiles for trn3 as well, but grid_sample_3d_supported reports only the platforms it has run on."""
    assert _supported(platform_target="trn2")
    assert not _supported(platform_target="trn3")
