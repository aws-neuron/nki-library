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

"""grid_sample_bicubic plans, its scratch build and its sampling arithmetic, checked on the host without running a
kernel."""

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
from nkilib_src.nkilib.experimental.vision.grid_sample_bicubic import (
    _BUILD_UNROLL,
    _grid_sample_bicubic_sbuf_bytes,
    _interior_bands,
    _plan_grid_sample_bicubic,
    grid_sample_bicubic_supported,
)

_PMAX = 128
# nl.tile_size.total_available_sbuf_size while tracing for trn2
_TRN2_SBUF_BYTES = 212984

# (N, C, H, W, Ho, Wo, element bytes): image warps and augmentations (3 channels), 2x upscales and downscales, flow
# fields, 16-bit inputs, feature maps (the index layout and channel-major stores), and the edges of the shape range
_CALLS = [
    (1, 3, 512, 512, 512, 512, 4),
    (8, 3, 256, 256, 256, 256, 4),
    (1, 3, 512, 512, 1024, 1024, 4),
    (4, 3, 512, 512, 256, 256, 2),
    (2, 2, 384, 512, 384, 512, 4),
    (1, 1, 2048, 2048, 2048, 2048, 4),
    (1, 12, 128, 128, 128, 128, 4),
    (1, 32, 128, 128, 128, 128, 4),
    (1, 64, 64, 64, 64, 64, 2),
    (1, 300, 6, 6, 6, 6, 4),
    (1, 1, 1, 1, 1, 1, 4),
    (3, 3, 4, 1, 3, 4, 4),
    (1, 2, 1, 5, 3, 3, 2),
]


@pytest.mark.parametrize("N, C, H, W, Ho, Wo, eb", _CALLS)
def test_plan_fits_sbuf_and_indexes_exactly(N, C, H, W, Ho, Wo, eb):
    """
    Every plan fits its SBUF estimate, keeps its scratch's entries exact in fp32, its scratch within
    _MAX_SCRATCH_BYTES and its gathered rows within _GATHER_BYTES; the scratch pads the image by 4 on each side (entries
    of 16 C elements); the sample layout serves exactly the calls whose chunks hold 32 pixels per partition on 128
    partitions, and the channel-major store the chunks with more channels than pixels per partition.
    """
    T = Ho * Wo
    plan = _plan_grid_sample_bicubic(N, C, H, W, T, eb)
    assert _grid_sample_bicubic_sbuf_bytes(plan, C, eb) <= _SBUF_SHARE * _TRN2_SBUF_BYTES
    assert 2 <= plan.depth <= _MAX_DEPTH
    assert (plan.hs, plan.ws, plan.row) == (H + 5, W + 5, 16 * C)
    assert plan.hs * plan.ws < _MAX_EXACT
    assert N * plan.hs * plan.ws * plan.row * eb <= _MAX_SCRATCH_BYTES
    assert 1 <= plan.cols <= _MAX_COLS_DEEP
    assert plan.cols == 1 or plan.cols * plan.row * eb <= _GATHER_BYTES
    assert 1 <= plan.seg <= plan.ws
    parts, cols, _, _ = _grid_sample_chunks(T, plan.cols)
    assert plan.sample == (parts == _PMAX and cols == 32)
    assert plan.tstore == (C > plan.cols)


def test_plan_keeps_eight_chunks_in_flight_for_image_warps():
    """Three-channel image warps and resizes run 8 chunks deep in the sample layout."""
    for args in ((1, 3, 512, 512, 512 * 512, 4), (4, 3, 512, 512, 256 * 256, 2), (1, 1, 2048, 2048, 2048**2, 4)):
        plan = _plan_grid_sample_bicubic(*args)
        assert plan.depth == _MAX_DEPTH and plan.sample and not plan.tstore


def test_interior_bands_read_only_input_rows():
    """Band u of the interior bands covers entry rows 4 + 128 u .. 4 + 128 u + 127, whose taps read input rows
    128 u .. 128 u + 130: all of them inside the input, and the next band would not be."""
    for H in range(1, 700):
        n = _interior_bands(H)
        assert _PMAX * (n - 1) + 130 < H or n == 0
        assert _PMAX * n + 130 >= H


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

    def broadcast(self, dim, size):
        assert self.a.shape[dim] == 1 and dim > 0
        shape = list(self.a.shape)
        shape[dim] = size
        return _Tile(np.broadcast_to(self.a, shape), self.dtype)

    def select(self, dim, index):
        assert dim > 0
        return _Tile(self.a[(slice(None),) * dim + (index,)], self.dtype)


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
    writes are logged as (program, offsets)."""

    def __init__(self, nisa, nl):
        self._nisa = nisa
        self._nl = nl
        self.engine = nisa.engine
        self.dge_mode = nisa.dge_mode
        self.prg = 0
        self.writes = []
        self.loops = 0
        self.queues = set()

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
        self.queues.add((dge_mode, engine))
        if isinstance(dst, tuple):
            hbm, idx = dst
            assert idx.shape[0] % src.a.shape[0] == 0, "an HBM outer dimension must split over the partitions"
            assert idx.size == src.a.size and idx.min() >= 0 and idx.max() < hbm.flat.size
            vals = src.a.ravel()
            assert not np.isnan(vals).any()
            hbm.flat[idx.ravel()] = vals
            self.writes.append((self.prg, idx.ravel()))
        else:
            hbm, idx = src
            assert idx.shape[0] % dst.a.shape[0] == 0, "an HBM outer dimension must split over the partitions"
            assert idx.size == dst.a.size and idx.min() >= 0 and idx.max() < hbm.flat.size
            dst.a[...] = hbm.flat[idx.ravel()].reshape(dst.a.shape)


def _padded(x, padding_mode):
    """The image padded by 4 pixels on each side: zeros, or the nearest edge pixel (border)."""
    N, C, H, W = x.shape
    if padding_mode == "zeros":
        return np.pad(x, ((0, 0), (0, 0), (4, 4), (4, 4)))
    yy = np.clip(np.arange(H + 8) - 4, 0, H - 1)
    xx = np.clip(np.arange(W + 8) - 4, 0, W - 1)
    return x[:, :, yy][:, :, :, xx]


def _expected_scratch(x, plan, padding_mode):
    """The scratch grid_sample_bicubic gathers from: tap k = 4 dy + dx of entry (y, x) holds padded pixel
    (y + dy, x + dx), channels last."""
    N, C, H, W = x.shape
    p = _padded(x, padding_mode).transpose(0, 2, 3, 1)
    s = np.zeros((N, plan.hs, plan.ws, 16, C))
    for dy, dx in itertools.product(range(4), range(4)):
        s[:, :, :, 4 * dy + dx, :] = p[:, dy : dy + plan.hs, dx : dx + plan.ws, :]
    return s.ravel()


@pytest.mark.parametrize(
    "N, C, H, W, padding_mode, eb, n_prgs",
    [
        (2, 3, 9, 11, "border", 4, 2),  # edge bands only, two batches, two programs
        (2, 3, 9, 11, "zeros", 2, 1),  # 16 bits
        (1, 1, 131, 3, "zeros", 4, 2),  # one interior band, built by both programs
        (1, 1, 130, 3, "border", 4, 1),  # one row short of an interior band
        (1, 3, 300, 40, "border", 4, 2),  # two interior bands, one per program
        (1, 1, 1300, 8, "zeros", 4, 1),  # more interior bands than are unrolled: a device loop
        (1, 2, 2300, 6, "border", 4, 2),  # ... per program
        (1, 3, 6, 600, "border", 4, 1),  # rows wider than a build tile, one DMA per channel plane
        (1, 3, 9, 81, "border", 4, 1),  # a last build tile wholly right of the input, channels in the access pattern
        (1, 160, 4, 5, "border", 2, 2),  # tiles of one entry: some wholly left or right of the input
        (1, 160, 4, 5, "zeros", 4, 1),
        (1, 1, 1, 1, "border", 4, 1),  # a single pixel
        (1, 1, 1, 1, "zeros", 4, 1),
        (1, 4, 3, 1, "border", 4, 1),  # a single column
    ],
)
def test_build_writes_the_scratch(monkeypatch, N, C, H, W, padding_mode, eb, n_prgs):
    """_build_bc, run on a host emulation of its instructions for every program, writes the scratch
    grid_sample_bicubic reads: every element, each program each element at most once, and its DMAs obey the
    lowering's partition rule."""
    import nki.isa as nisa
    import nki.language as nl
    from nkilib_src.nkilib.experimental.vision import grid_sample as gs
    from nkilib_src.nkilib.experimental.vision import grid_sample_bicubic as gsbc

    plan = _plan_grid_sample_bicubic(N, C, H, W, H * W, eb)
    fake = _Build(nisa, nl)
    for mod in (gs, gsbc):
        monkeypatch.setattr(mod, "nisa", fake)
        monkeypatch.setattr(mod, "nl", fake)
    dt = nl.float32 if eb == 4 else nl.bfloat16
    rng = np.random.default_rng(N * C + H * W)
    x = rng.uniform(1.0, 2.0, (N, C, H, W))
    inp = _HBM(x.ravel().copy(), (N, C, H, W), dt)
    sc = _HBM(np.full(N * plan.hs * plan.ws * plan.row, np.nan), (-1, plan.row), dt)
    for p in range(n_prgs):
        fake.prg = p
        gsbc._build_bc(cast(nl.NkiTensor, inp), cast(nl.NkiTensor, sc), plan, padding_mode, n_prgs, p)
    np.testing.assert_array_equal(sc.flat, _expected_scratch(x, plan, padding_mode))
    per_prg = -(-_interior_bands(H) // n_prgs)
    assert (fake.loops > 0) == (per_prg > _BUILD_UNROLL)
    for p in range(n_prgs):
        mine = np.zeros(sc.flat.size, dtype=np.int64)
        for prg, idx in fake.writes:
            if prg == p:
                np.add.at(mine, idx, 1)
        assert mine.max() <= 1  # a program writes each element once


def _kernel_coords(g, size, align_corners):
    """The kernel's source coordinates in float32 (per-operation rounding, as the engines): with align_corners
    (g + 1) ((size - 1) / 2), else (g + 1) (size / 2) - 1/2, both ATen's unnormalization with the same rounding;
    clamped to [-2^22, 2^22]."""
    f32 = np.float32
    g = g.astype(f32)
    if align_corners:
        c = (g + f32(1.0)) * f32(0.5 * (size - 1))
    else:
        c = (g + f32(1.0)) * f32(0.5 * size) - f32(0.5)
    return np.clip(c, f32(-(1 << 22)), f32(1 << 22)).astype(f32)


def _kernel_coefficients(t):
    """The kernel's cubic convolution coefficients of fractions t in float32, ATen's formulas (A = -0.75) in the
    kernel's operation order."""
    f32 = np.float32
    a = f32(-0.75)

    def outer(x):
        u = x * a - f32(5.0 * -0.75)
        u = u * x
        u = (u + f32(8.0 * -0.75)) * x
        return u - f32(4.0 * -0.75)

    def inner(x):
        u = x * (a + f32(2.0)) - (a + f32(3.0))
        return (u * x) * x + f32(1.0)

    return [outer(t + f32(1.0)), inner(t), inner(t * f32(-1.0) + f32(1.0)), outer(t * f32(-1.0) + f32(2.0))]


def _emulate_bicubic(x, grid, padding_mode, align_corners):
    """grid_sample_bicubic the way the kernel computes it, in float32: taps from the padded image at the floors
    clamped to [-3, size + 1], coefficients from the unclamped fractions, each tap row's products with the x
    coefficients added left to right, then the rows' products with the y coefficients."""
    N, C, H, W = x.shape
    f32 = np.float32
    pad = _padded(x.astype(f32), padding_mode)
    out = np.zeros((N, C) + grid.shape[1:3], dtype=f32)
    for n in range(N):
        cx = _kernel_coords(grid[n, ..., 0], W, align_corners)
        cy = _kernel_coords(grid[n, ..., 1], H, align_corners)
        fx, fy = np.floor(cx), np.floor(cy)
        wx = _kernel_coefficients((cx - fx).astype(f32))
        wy = _kernel_coefficients((cy - fy).astype(f32))
        x0 = np.clip(fx, -3, W + 1).astype(np.int64) + 3
        y0 = np.clip(fy, -3, H + 1).astype(np.int64) + 3
        acc = None
        for i in range(4):
            s = None
            for j in range(4):
                p = pad[n][:, y0 + i, x0 + j] * wx[j]
                s = p if s is None else s + p
            p = s * wy[i]
            acc = p if acc is None else acc + p
        out[n] = acc
    return out


@pytest.mark.parametrize("padding_mode, align_corners", list(itertools.product(("zeros", "border"), (False, True))))
def test_sampling_arithmetic_is_as_accurate_as_torch_float32(padding_mode, align_corners):
    """
    The kernel's float32 arithmetic (the unnormalization, the clamped floors, ATen's coefficient formulas and sum
    orders) stays within twice torch's own float32 error of the float64 result, or 1e-5 of the largest output, for
    coordinates well outside [-1, 1], on the edges and pixel centers, and for single-pixel extents.
    """
    rng = np.random.default_rng(hash((padding_mode, align_corners)) % (1 << 31))
    for N, C, H, W, Ho, Wo in ((2, 3, 7, 9, 5, 6), (1, 2, 1, 1, 3, 3), (1, 1, 1, 6, 2, 8), (1, 4, 16, 20, 13, 17)):
        x = rng.standard_normal((N, C, H, W)).astype(np.float32)
        grid = rng.uniform(-3.0, 3.0, (N, Ho, Wo, 2)).astype(np.float32)
        grid.reshape(-1, 2)[:6] = [[-1, -1], [1, 1], [0, 0], [3e5, -2e6], [0.5, -0.25], [1e30, -1e30]]
        kw = {"mode": "bicubic", "padding_mode": padding_mode, "align_corners": align_corners}
        ref = F.grid_sample(torch.from_numpy(x).double(), torch.from_numpy(grid).double(), **kw).numpy()
        r32 = F.grid_sample(torch.from_numpy(x), torch.from_numpy(grid), **kw).numpy()
        err32 = float(np.abs(r32 - ref).max())
        err = float(np.abs(_emulate_bicubic(x, grid, padding_mode, align_corners) - ref).max())
        assert err <= max(2.0 * err32, 1e-5 * max(1.0, float(np.abs(ref).max())))


@pytest.fixture
def nki_0_7(monkeypatch):
    """grid_sample_bicubic_supported as with nki 0.7.0 or later installed (uv.lock pins an earlier nki)."""
    monkeypatch.setattr(sys.modules[grid_sample_bicubic_supported.__module__], "_GRID_SAMPLE_NKI_SUPPORTED", True)


def _supported(
    input_shape: tuple[int, ...] = (2, 3, 16, 16),
    grid_shape: tuple[int, ...] = (2, 8, 8, 2),
    dtype: str = "float32",
    padding_mode: str = "zeros",
    platform_target: str = "trn2",
    grid_dtype: Optional[str] = None,
) -> bool:
    """grid_sample_bicubic_supported of a call grid_sample_bicubic accepts (the defaults), with the given arguments
    changed."""
    return grid_sample_bicubic_supported(input_shape, grid_shape, dtype, padding_mode, platform_target, grid_dtype)


@pytest.mark.parametrize(
    "input_shape, grid_shape, dtype",
    [
        ((8, 3, 256, 256), (8, 256, 256, 2), "float32"),
        ((1, 3, 512, 512), (1, 1024, 1024, 2), "bfloat16"),
        ((4, 3, 512, 512), (4, 256, 256, 2), "float16"),
        ((1, 64, 64, 64), (1, 64, 64, 2), "float32"),
        ((1, 300, 6, 6), (1, 6, 6, 2), "float32"),
        ((1, 1, 1, 1), (1, 1, 1, 2), "float32"),
    ],
)
def test_grid_sample_bicubic_supported_accepts_calls_the_kernel_runs(nki_0_7, input_shape, grid_shape, dtype):
    """Warps, resizes, feature maps, wide channels and a one-pixel call, with both padding modes, and with the grid's
    dtype given or left to default."""
    for padding_mode in ("zeros", "border"):
        for kwargs in ({}, {"grid_dtype": dtype}):
            assert grid_sample_bicubic_supported(input_shape, grid_shape, dtype, padding_mode, "trn2", **kwargs)


@pytest.mark.parametrize(
    "change",
    [
        {"platform_target": "trn1"},
        {"padding_mode": "reflection"},
        {"padding_mode": "circular"},
        {"dtype": "float64"},
        {"dtype": "int32"},
        {"grid_dtype": "float16"},
        {"input_shape": (2, 3, 16, 16, 16)},
        {"grid_shape": (2, 8, 8, 3)},
        {"grid_shape": (2, 8, 8, 8, 2)},
        {"grid_shape": (1, 8, 8, 2)},
        {"input_shape": (2, 0, 16, 16)},
        {"grid_shape": (2, 0, 8, 2)},
        # the kernel's limits: channels past SBUF, a scratch past exact index arithmetic or 2 GiB, 2^31 output pixels
        {"input_shape": (1, 1024, 2, 2), "grid_shape": (1, 2, 2, 2)},
        {"input_shape": (1, 1, 4096, 4096), "grid_shape": (1, 2, 2, 2)},
        {"input_shape": (4096, 256, 1, 1), "grid_shape": (4096, 1, 1, 2)},
        {"input_shape": (1, 1, 4, 4), "grid_shape": (1, 1 << 16, 1 << 15, 2)},
    ],
)
def test_grid_sample_bicubic_supported_rejects_calls_the_kernel_rejects(nki_0_7, change):
    """Each change to a supported call is one that grid_sample_bicubic rejects while tracing."""
    assert _supported()
    assert not _supported(**change)


@pytest.mark.parametrize("N, C, H, W, Ho, Wo, eb", _CALLS)
def test_grid_sample_bicubic_supported_accepts_the_planned_calls(nki_0_7, N, C, H, W, Ho, Wo, eb):
    """Every call whose plan the tests above check is one grid_sample_bicubic accepts."""
    dtype = "float32" if eb == 4 else "bfloat16"
    assert grid_sample_bicubic_supported((N, C, H, W), (N, Ho, Wo, 2), dtype, "zeros", "trn2")


def test_grid_sample_bicubic_supported_needs_nki_0_7(monkeypatch):
    """Before nki 0.7.0 no call is supported."""
    monkeypatch.setattr(sys.modules[grid_sample_bicubic_supported.__module__], "_GRID_SAMPLE_NKI_SUPPORTED", False)
    assert not _supported()


def test_grid_sample_bicubic_supported_reports_trn2_only(nki_0_7):
    """The kernel compiles for trn3 as well, but grid_sample_bicubic_supported reports only the platforms it has run
    on."""
    assert _supported(platform_target="trn2")
    assert not _supported(platform_target="trn3")
