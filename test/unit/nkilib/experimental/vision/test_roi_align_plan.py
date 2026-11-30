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

"""roi_align plans, its scratch build and its reference arithmetic, checked on the host without running a kernel."""

import sys
from typing import Optional, cast

import numpy as np
import pytest
import torch
from nkilib_src.nkilib.experimental.vision.grid_sample import _GATHER_BYTES, _SBUF_SHARE
from nkilib_src.nkilib.experimental.vision.roi_align import (
    _BUILD_PX,
    _BUILD_UNROLL,
    _MAX_DEPTH,
    _STAGE_BYTES,
    _plan_roi_align,
    _roi_align_sbuf_bytes,
    _roi_units,
    roi_align_supported,
)
from nkilib_src.nkilib.experimental.vision.roi_align_torch import roi_align_torch_math

_PMAX = 128
# nl.tile_size.sbuf_fmax_bytes while tracing for trn2
_TRN2_SBUF_BYTES = 212984

# (C, PH, PW, S, element bytes): detector box heads (256 FPN channels, 7 x 7, ratio 2), mask heads (14 x 14),
# 16-bit inputs, wide backbones (1024 and 2048 channels), other ratios and a one-channel map
_CALLS = [
    (256, 7, 7, 2, 4),
    (256, 14, 14, 2, 4),
    (256, 7, 7, 2, 2),
    (1024, 14, 14, 2, 2),
    (2048, 7, 7, 1, 4),
    (64, 7, 7, 4, 4),
    (1, 7, 7, 2, 4),
]


@pytest.mark.parametrize("C, PH, PW, S, eb", _CALLS)
def test_plan_fits_sbuf(C, PH, PW, S, eb):
    """Every plan fits its SBUF estimate with at least two gather sets in flight, works in blocks of up to 128
    channels, gathers whole bins within _GATHER_BYTES (or one bin), and stages whole output rows of a block within
    _STAGE_BYTES over its two staging tiles (or one row)."""
    plan = _plan_roi_align(C, PH, PW, S, eb, 4, _TRN2_SBUF_BYTES)
    cb = min(C, _PMAX)
    assert plan.cbk == cb
    assert 2 <= plan.depth <= _MAX_DEPTH
    assert _roi_align_sbuf_bytes(plan, C, eb) <= _SBUF_SHARE * _TRN2_SBUF_BYTES
    assert plan.ns == 2 * S * S
    prod = 4 if eb < 4 else 0
    n_min = max(1, 32 // plan.ns)
    assert plan.nb == n_min or plan.nb * plan.ns * 2 * cb * (eb + prod) <= _GATHER_BYTES
    assert 2 * cb * plan.stage_rows * PW * eb <= _STAGE_BYTES or plan.stage_rows == 1
    assert plan.nb == n_min or plan.nb <= plan.stage_rows * PW
    # the batched gather's index permutation: a power of two of entries per partition, 32 to 64 (8192 rows)
    assert plan.nu == plan.nb * plan.ns and plan.nu in (32, 64)


@pytest.mark.parametrize("C, PH, PW, S, eb", _CALLS)
def test_units_cover_every_bin_once(C, PH, PW, S, eb):
    """A group's units cover the bins in order, each within one staging block, the last of each block marked."""
    plan = _plan_roi_align(C, PH, PW, S, eb, 4, _TRN2_SBUF_BYTES)
    units = _roi_units(plan, 0, plan.nblk)
    seen = []
    cols = set()
    for j, k, b0, nb, ph0, rows, last in units:
        assert ph0 * PW <= b0 and b0 + nb <= (ph0 + rows) * PW and nb <= plan.nb
        assert last == (b0 + nb == (ph0 + rows) * PW)
        seen.extend((j, b) for b in range(b0, b0 + nb))
        if j == 0:
            cols.add(k)
    assert seen == [(j, b) for j in range(-(-C // _PMAX)) for b in range(PH * PW)]
    assert cols == set(range(plan.units))


class _Tile:
    """An SBUF or PSUM tile (or a view of one) of the host emulation of the scratch build: an array, partitions
    first."""

    def __init__(self, a, dtype):
        self.a = a
        self.dtype = dtype

    def __getitem__(self, idx):
        return _Tile(self.a[idx], self.dtype)

    def reshape_dim(self, dim, shape):
        v = self.a.reshape(self.a.shape[:dim] + tuple(shape) + self.a.shape[dim + 1 :])
        assert np.shares_memory(v, self.a) or v.size == 0
        return _Tile(v, self.dtype)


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
    splits evenly over the SBUF partitions), copies, transposes, memsets and device loops (the loop index a Python
    int); scratch writes are logged as (program, offsets)."""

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

    def nc_transpose(self, dst, data, engine):
        assert dst.a.shape == data.a.shape[::-1]
        assert not np.isnan(data.a).any(), "a transpose reads SBUF that no load wrote"
        dst.a[...] = data.a.T

    def tensor_copy(self, dst, src, engine):
        assert dst.a.shape == src.a.shape
        dst.a[...] = src.a

    def dma_copy(self, dst, src, dge_mode=None, engine=None):
        if isinstance(dst, tuple):
            hbm, idx = dst
            assert idx.shape[0] % src.a.shape[0] == 0, "an HBM outer dimension must split over the partitions"
            assert idx.size == src.a.size and idx.min() >= 0 and idx.max() < hbm.flat.size
            vals = src.a.ravel()
            assert not np.isnan(vals).any(), "a store moves SBUF that nothing wrote"
            hbm.flat[idx.ravel()] = vals
            self.writes.append((self.prg, idx.ravel()))
        else:
            hbm, idx = src
            assert idx.shape[0] % dst.a.shape[0] == 0, "an HBM outer dimension must split over the partitions"
            assert idx.size == dst.a.size and idx.min() >= 0 and idx.max() < hbm.flat.size
            dst.a[...] = hbm.flat[idx.ravel()].reshape(dst.a.shape)


def _expected_scratches(x):
    """The scratches roi_align gathers from, one per block of 128 channels: entry (n, y, x) = (the block's channels
    of pixel (y, x), of the next pixel of the batch), channels last; the batch's last entry has a zero neighbour."""
    N, C, H, W = x.shape
    px = x.transpose(0, 2, 3, 1).reshape(N, H * W, C)
    nxt = np.concatenate([px[:, 1:], np.zeros((N, 1, C))], 1)
    out = []
    for c0 in range(0, C, _PMAX):
        c1 = min(C, c0 + _PMAX)
        out.append(np.concatenate([px[..., c0:c1], nxt[..., c0:c1]], 2).ravel())
    return out


@pytest.mark.parametrize(
    "N, C, H, W, n_prgs",
    [
        (2, 3, 4, 5, 1),  # fewer pixels than a unit
        (1, 256, 20, 26, 2),  # two channel blocks, a partial last unit, two programs
        (2, 300, 16, 32, 1),  # a partial channel block, whole units only
        (1, 8, 100, 101, 1),  # more units than are unrolled: a device loop over pairs
        (2, 8, 100, 101, 2),  # ... per program
        (1, 1, 1, 1, 1),  # a single pixel
    ],
)
def test_build_writes_the_scratch(monkeypatch, N, C, H, W, n_prgs):
    """_build_roi, run on a host emulation of its instructions for every program, writes the scratch roi_align reads:
    every element, its DMAs obeying the lowering's partition rule, and loops past _BUILD_UNROLL units per program."""
    import nki.isa as nisa
    import nki.language as nl
    from nkilib_src.nkilib.experimental.vision import roi_align as ra

    fake = _Build(nisa, nl)
    monkeypatch.setattr(ra, "nisa", fake)
    monkeypatch.setattr(ra, "nl", fake)
    rng = np.random.default_rng(N * C + H * W)
    x = rng.uniform(1.0, 2.0, (N, C, H, W))
    inp = _HBM(x.ravel().copy(), (N, C, H, W), nl.float32)
    scs = []
    for c0 in range(0, C, _PMAX):
        cb = min(_PMAX, C - c0)
        scs.append(_HBM(np.full(N * H * W * 2 * cb, np.nan), (N * H * W, 2 * cb), nl.float32))
    for p in range(n_prgs):
        fake.prg = p
        ra._build_roi(cast(nl.NkiTensor, inp), scs, n_prgs, p)
    for sc, want in zip(scs, _expected_scratches(x), strict=True):
        np.testing.assert_array_equal(sc.flat, want)
    per_prg = -(-(H * W // _BUILD_PX) // n_prgs)
    assert (fake.loops > 0) == (per_prg > _BUILD_UNROLL and (per_prg - 1) // 2 > 0)


def _kernel_sample_arithmetic(x, rois, scale, PH, PW, S, aligned):
    """roi_align the way the kernel computes it, in float32: the boxes, sizes and bins (times 1 / PW and 1 / PH),
    each axis's coordinates (start + i bin) + ((s + 0.5) bin) (1 / S), validity, clamp, floor and weights (1 - f, f)
    times validity, the tap weights wy wx, each sample's products added as w1 v1 + w2 v2 + w3 v3 + w4 v4, the samples
    in (iy, ix) order, times 1 / S^2; taps from the pair scratch (x_low and its right neighbour)."""
    f32 = np.float32
    N, C, H, W = x.shape
    K = rois.shape[0]
    x = x.astype(f32)
    r = rois.astype(f32)
    off = f32(0.5 if aligned else 0.0)
    box = r[:, 1:5] * f32(scale) - off
    size = box[:, 2:4] - box[:, 0:2]
    if not aligned:
        size = np.maximum(size, f32(1.0))
    bw = size[:, 0] * f32(1.0 / PW)
    bh = size[:, 1] * f32(1.0 / PH)
    base = r[:, 0] * f32(H * W)

    def axis(start, binsz, n, lim):
        a = np.arange(n, dtype=f32)[None, :] * binsz[:, None] + start[:, None]
        b = (np.arange(S, dtype=f32)[None, :] + f32(0.5)) * binsz[:, None] * f32(1.0 / S)
        c = (a[:, :, None] + b[:, None, :]).reshape(K, n * S)
        v = ((c >= f32(-1.0)) & (c <= f32(lim))).astype(f32)
        c = np.minimum(np.maximum(c, f32(0.0)), f32(lim - 1))
        lo = np.floor(c)
        fr = c - lo
        return lo, ((f32(1.0) - fr) * v, fr * v)

    ylo, (wy0, wy1) = axis(box[:, 1], bh, PH, H)
    xlo, (wx0, wx1) = axis(box[:, 0], bw, PW, W)
    yhi = np.minimum(ylo + f32(1.0), f32(H - 1))
    pad = np.concatenate([x.transpose(0, 2, 3, 1).reshape(N * H * W, C), np.zeros((1, C), f32)], 0)
    out = np.zeros((K, C, PH, PW), f32)
    for k in range(K):
        for ph in range(PH):
            for pw in range(PW):
                acc = None
                for iy in range(S):
                    for ix in range(S):
                        i, j = ph * S + iy, pw * S + ix
                        e_lo = int(base[k] + ylo[k, i] * W + xlo[k, j])
                        e_hi = int(base[k] + yhi[k, i] * W + xlo[k, j])
                        s = (wy0[k, i] * wx0[k, j]) * pad[e_lo] + (wy0[k, i] * wx1[k, j]) * pad[e_lo + 1]
                        s = s + (wy1[k, i] * wx0[k, j]) * pad[e_hi]
                        s = s + (wy1[k, i] * wx1[k, j]) * pad[e_hi + 1]
                        acc = s if acc is None else acc + s
                assert acc is not None
                out[k, :, ph, pw] = acc * f32(1.0 / (S * S))
    return out


@pytest.mark.parametrize("aligned", [False, True])
@pytest.mark.parametrize("S", [1, 2, 4])
def test_kernel_arithmetic_is_as_accurate_as_torchvision(aligned, S):
    """The kernel's float32 arithmetic (torchvision's CPU kernel's, its divisions as reciprocal multiplies) stays
    within twice torchvision's own float32 error of the float64 result, or 1e-6 of the largest output, for boxes
    inside, across and wholly outside the input, tiny and empty boxes, and both batch images."""
    rng = np.random.default_rng(S * 2 + aligned)
    N, C, H, W, K, PH, PW, scale = 2, 3, 9, 11, 40, 3, 4, 0.5
    x = rng.standard_normal((N, C, H, W)).astype(np.float32)
    xy = rng.uniform(-0.3, 1.1, (K, 2)) * np.array([W, H])
    wh = np.exp(rng.uniform(np.log(0.2), np.log(12.0), (K, 2)))
    boxes = np.concatenate([xy, xy + wh], 1)
    boxes[:3] = [[-30.0, -20.0, -12.0, -11.0], [0.3, 0.2, 0.5, 0.6], [2.0, 3.0, 2.0, 3.0]]
    rois = np.concatenate([rng.integers(0, N, (K, 1)), boxes / scale], 1).astype(np.float32)
    xt, rt = torch.from_numpy(x), torch.from_numpy(rois)
    ref = roi_align_torch_math(xt.double(), rt.double(), scale, PH, PW, S, aligned).numpy()
    err32 = np.abs(roi_align_torch_math(xt, rt, scale, PH, PW, S, aligned).numpy() - ref).max()
    err = np.abs(_kernel_sample_arithmetic(x, rois, scale, PH, PW, S, aligned) - ref).max()
    assert err <= max(2.0 * err32, 1e-6 * max(1.0, np.abs(ref).max()))


@pytest.fixture
def nki_0_7(monkeypatch):
    """roi_align_supported as with nki 0.7.0 or later installed (uv.lock pins an earlier nki)."""
    monkeypatch.setattr(sys.modules[roi_align_supported.__module__], "_GRID_SAMPLE_NKI_SUPPORTED", True)


def _supported(
    input_shape: tuple[int, ...] = (2, 256, 50, 68),
    rois_shape: tuple[int, ...] = (512, 5),
    dtype: str = "float32",
    pooled_height: int = 7,
    pooled_width: int = 7,
    sampling_ratio: int = 2,
    platform_target: str = "trn2",
    rois_dtype: Optional[str] = None,
) -> bool:
    """roi_align_supported of a call roi_align accepts (the defaults), with the given arguments changed."""
    return roi_align_supported(
        input_shape, rois_shape, dtype, pooled_height, pooled_width, sampling_ratio, platform_target, rois_dtype
    )


def test_roi_align_supported_accepts_calls_the_kernel_runs(nki_0_7):
    """Box and mask heads, 16-bit inputs with float32 or 16-bit regions, wide backbones, a one-pixel map."""
    assert _supported()
    assert _supported(pooled_height=14, pooled_width=14)
    assert _supported(dtype="bfloat16", rois_dtype="float32")
    assert _supported(dtype="float16", rois_dtype="float16")
    assert _supported(input_shape=(1, 1024, 50, 50), pooled_height=14, pooled_width=14, dtype="bfloat16")
    assert _supported(input_shape=(1, 4096, 4, 4))
    assert _supported(input_shape=(1, 3, 1, 1), rois_shape=(8, 5))


@pytest.mark.parametrize(
    "change",
    [
        {"platform_target": "trn1"},
        {"platform_target": "trn3"},
        {"sampling_ratio": 0},
        {"sampling_ratio": 3},
        {"sampling_ratio": 8},
        {"pooled_height": 0},
        {"dtype": "float64"},
        {"rois_dtype": "bfloat16"},
        {"input_shape": (2, 256, 50)},
        {"rois_shape": (512, 4)},
        {"rois_shape": (0, 5)},
        {"input_shape": (2, 0, 50, 68)},
        # the kernel's limits: 2^24 scratch entries, bins past SBUF
        {"input_shape": (1, 1, 4100, 4100)},
        {"pooled_height": 64, "pooled_width": 64},
    ],
)
def test_roi_align_supported_rejects_calls_the_kernel_rejects(nki_0_7, change):
    """Each change to a supported call is one that roi_align rejects while tracing (trn3: compiles, not reported)."""
    assert _supported()
    assert not _supported(**change)


def test_roi_align_supported_needs_nki_0_7(monkeypatch):
    """Before nki 0.7.0 no call is supported."""
    monkeypatch.setattr(sys.modules[roi_align_supported.__module__], "_GRID_SAMPLE_NKI_SUPPORTED", False)
    assert not _supported()
