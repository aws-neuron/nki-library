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

"""deform_conv2d plans, its scratch build and its host check, checked on the host without running a kernel."""

import itertools
import sys
from typing import cast

import numpy as np
import pytest
from nkilib_src.nkilib.experimental.vision.deform_conv2d import (
    _MAX_COLS,
    _deform_conv2d_sbuf_bytes,
    _plan_deform_conv2d,
    _PlanDcn,
    deform_conv2d_supported,
)
from nkilib_src.nkilib.experimental.vision.grid_sample import _SBUF_SHARE

_PMAX = 128
# nl.tile_size.sbuf_fmax_bytes while tracing for trn2
_TRN2_SBUF_BYTES = 212984

# (C, Cout, K, output pixels, element bytes): DCNv2 3 x 3 layers of detection backbones (64 to 512 channels), video
# restoration networks (64 channels on large frames), 5 x 5 and 1 x 1 kernels, 16-bit inputs, one channel
_CALLS = [
    (64, 64, 9, 64 * 64, 4),
    (256, 256, 9, 50 * 68, 4),
    (512, 512, 9, 25 * 34, 4),
    (512, 512, 9, 25 * 34, 2),
    (64, 64, 9, 180 * 320, 2),
    (32, 32, 25, 64 * 64, 4),
    (128, 64, 1, 32 * 32, 4),
    (1, 1, 9, 7 * 8, 4),
]


@pytest.mark.parametrize("C, Cout, K, T, eb", _CALLS)
def test_plan_fits_sbuf(C, Cout, K, T, eb):
    """Every plan fits its SBUF estimate with units of whole blocks of 128 pixels: at most _MAX_COLS (the matmul's
    PSUM bank) and the output's pixels, halved only while they do not fit."""
    plan = _plan_deform_conv2d(C, Cout, K, T, eb)
    assert _deform_conv2d_sbuf_bytes(plan, eb) <= _SBUF_SHARE * _TRN2_SBUF_BYTES
    full = min(_MAX_COLS, -(-T // _PMAX))
    assert 1 <= plan.cols <= full
    if plan.cols < full:
        bigger = _PlanDcn(C, Cout, K, 2 * plan.cols)
        assert _deform_conv2d_sbuf_bytes(bigger, eb) > _SBUF_SHARE * _TRN2_SBUF_BYTES
    assert (plan.nblk, plan.oblk) == (-(-C // _PMAX), -(-Cout // _PMAX))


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
    pattern in the order a DMA moves them."""

    def __init__(self, flat, shape, dtype):
        self.flat = flat
        self.shape = shape
        self.dtype = dtype

    def reshape(self, shape):
        return _HBM(self.flat, shape, self.dtype)

    def ap(self, pattern, offset, scalar_offset=None, indirect_dim=0):
        assert indirect_dim == 0 and self.shape[1] == 1 and scalar_offset is None
        idx = np.full([n for _, n in pattern], offset, dtype=np.int64)
        for d, (stride, n) in enumerate(pattern):
            shape = [1] * len(pattern)
            shape[d] = n
            idx = idx + stride * np.arange(n).reshape(shape)
        return (self, idx)


class _Build:
    """nisa and nl for the emulation: DMAs (with the lowering's rule that an HBM access pattern's outer dimension
    splits evenly over the SBUF partitions), copies, transposes and memsets."""

    def __init__(self, nisa, nl):
        self._nisa = nisa
        self._nl = nl
        self.engine = nisa.engine
        self.dge_mode = nisa.dge_mode

    def __getattr__(self, name):
        return getattr(self._nl, name)

    def ndarray(self, shape, dtype, buffer, name=None):
        return _Tile(np.full(shape, np.nan), dtype)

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
            assert not np.isnan(src.a).any(), "a store moves SBUF that nothing wrote"
            hbm.flat[idx.ravel()] = src.a.ravel()
        else:
            hbm, idx = src
            assert idx.shape[0] % dst.a.shape[0] == 0, "an HBM outer dimension must split over the partitions"
            assert idx.size == dst.a.size and idx.min() >= 0 and idx.max() < hbm.flat.size
            dst.a[...] = hbm.flat[idx.ravel()].reshape(dst.a.shape)


def _expected_scratches(x):
    """The scratches deform_conv2d gathers from, one per block of 128 channels: entry (n, r, s) holds tap 2 dy + dx =
    padded pixel (r + dy, s + dx), the padded image being the input with one zero row and column before it and two
    after it (entries r < H + 2, s < W + 2)."""
    N, C, H, W = x.shape
    pad = np.zeros((N, C, H + 3, W + 3))
    pad[:, :, 1 : H + 1, 1 : W + 1] = x
    out = []
    for c0 in range(0, C, _PMAX):
        c1 = min(C, c0 + _PMAX)
        s = np.zeros((N, H + 2, W + 2, 4, c1 - c0))
        for dy, dx in itertools.product(range(2), range(2)):
            s[:, :, :, 2 * dy + dx] = pad[:, c0:c1, dy : dy + H + 2, dx : dx + W + 2].transpose(0, 2, 3, 1)
        out.append(s.ravel())
    return out


@pytest.mark.parametrize(
    "N, C, H, W, n_prgs",
    [
        (1, 8, 6, 7, 1),  # a single block of rows
        (2, 3, 40, 9, 2),  # several row blocks, two batches, two programs
        (1, 200, 5, 140, 1),  # two channel blocks (a partial one), rows wider than 128 pixels
        (1, 1, 1, 1, 1),  # a single pixel
    ],
)
def test_build_writes_the_scratch(monkeypatch, N, C, H, W, n_prgs):
    """_build_dcn, run on a host emulation of its instructions for every program, writes every element of the
    scratches deform_conv2d gathers from, and its DMAs obey the lowering's partition rule."""
    import nki.isa as nisa
    import nki.language as nl
    from nkilib_src.nkilib.experimental.vision import deform_conv2d as dc

    fake = _Build(nisa, nl)
    monkeypatch.setattr(dc, "nisa", fake)
    monkeypatch.setattr(dc, "nl", fake)
    rng = np.random.default_rng(N * C + H * W)
    x = rng.uniform(1.0, 2.0, (N, C, H, W))
    inp = _HBM(x.ravel().copy(), (N, C, H, W), nl.float32)
    scs = []
    for c0 in range(0, C, _PMAX):
        cb = min(_PMAX, C - c0)
        scs.append(_HBM(np.full(N * (H + 2) * (W + 2) * 4 * cb, np.nan), (N * (H + 2) * (W + 2), 4 * cb), nl.float32))
    for p in range(n_prgs):
        dc._build_dcn(cast(nl.NkiTensor, inp), scs, n_prgs, p)
    for sc, want in zip(scs, _expected_scratches(x), strict=True):
        np.testing.assert_array_equal(sc.flat, want)


@pytest.fixture
def nki_0_7(monkeypatch):
    """deform_conv2d_supported as with nki 0.7.0 or later installed (uv.lock pins an earlier nki)."""
    monkeypatch.setattr(sys.modules[deform_conv2d_supported.__module__], "_GRID_SAMPLE_NKI_SUPPORTED", True)


def _supported(**change) -> bool:
    """deform_conv2d_supported of a DCNv2 3 x 3 layer deform_conv2d accepts, with the given arguments changed."""
    args = {
        "input_shape": (2, 64, 32, 40),
        "offset_shape": (2, 18, 32, 40),
        "weight_shape": (64, 64, 3, 3),
        "dtype": "float32",
        "platform_target": "trn2",
        "stride": (1, 1),
        "padding": (1, 1),
        "dilation": (1, 1),
        "has_mask": True,
        "mask_shape": (2, 9, 32, 40),
        "has_bias": True,
    }
    args.update(change)
    return deform_conv2d_supported(**args)


def test_deform_conv2d_supported_accepts_calls_the_kernel_runs(nki_0_7):
    """DCNv2 and DCNv1, 16-bit inputs, strides and dilations, different H and W options, 512 channels."""
    assert _supported()
    assert _supported(has_mask=False, mask_shape=None, has_bias=False)
    assert _supported(dtype="bfloat16")
    assert _supported(offset_shape=(2, 18, 16, 20), mask_shape=(2, 9, 16, 20), stride=(2, 2))
    assert _supported(offset_shape=(2, 18, 30, 38), mask_shape=(2, 9, 30, 38), dilation=(2, 2))
    assert _supported(
        offset_shape=(2, 18, 32, 20), mask_shape=(2, 9, 32, 20), stride=(1, 2), padding=(2, 1), dilation=(2, 1)
    )
    assert _supported(
        input_shape=(1, 512, 25, 34),
        offset_shape=(1, 18, 25, 34),
        weight_shape=(512, 512, 3, 3),
        mask_shape=(1, 9, 25, 34),
    )


@pytest.mark.parametrize(
    "change",
    [
        {"platform_target": "trn1"},
        {"platform_target": "trn3"},
        {"dtype": "float64"},
        {"offset_shape": (2, 36, 32, 40)},  # two offset groups
        {"weight_shape": (64, 32, 3, 3)},  # two weight groups
        {"offset_shape": (2, 18, 30, 40)},  # not the convolution's output size
        {"mask_shape": (2, 18, 32, 40)},
        {"has_mask": True, "mask_shape": None},
        {"input_shape": (2, 600, 32, 40), "weight_shape": (64, 600, 3, 3)},
        {"weight_shape": (64, 64, 9, 9), "offset_shape": (2, 162, 26, 34), "mask_shape": (2, 81, 26, 34)},
        {"stride": (0, 1)},
        {
            "input_shape": (1, 1, 4096, 4097),
            "offset_shape": (1, 18, 4096, 4097),
            "weight_shape": (64, 1, 3, 3),
            "mask_shape": (1, 9, 4096, 4097),
        },
    ],
)
def test_deform_conv2d_supported_rejects_calls_the_kernel_rejects(nki_0_7, change):
    """Each change to a supported call is one that deform_conv2d rejects while tracing (trn3: compiles, not
    reported)."""
    assert _supported()
    assert not _supported(**change)


def test_deform_conv2d_supported_needs_nki_0_7(monkeypatch):
    """Before nki 0.7.0 no call is supported."""
    monkeypatch.setattr(sys.modules[deform_conv2d_supported.__module__], "_GRID_SAMPLE_NKI_SUPPORTED", False)
    assert not _supported()
