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

"""grid_sample_backward and bilinear_splat plans, the deduplication and the gradient arithmetic, checked on the host
without running a kernel."""

import itertools
import sys

import numpy as np
import pytest
import torch
from nkilib_src.nkilib.experimental.vision.grid_sample import _MAX_EXACT, _SBUF_SHARE
from nkilib_src.nkilib.experimental.vision.grid_sample_backward import (
    _KEY_OFF,
    _MAX_COLS,
    _bwd_sbuf_bytes,
    _grid_sample_backward_work,
    _plan_grid_sample_backward,
    bilinear_splat_supported,
    grid_sample_backward_supported,
)
from nkilib_src.nkilib.experimental.vision.grid_sample_backward_torch import (
    bilinear_splat_reference,
    grid_sample_backward_reference,
)

_TRN2_SBUF_BYTES = 212984
_MODES = {"bilinear": 0, "nearest": 1}
_PADDING_MODES = {"zeros": 0, "border": 1, "reflection": 2}

# (N, C, H, W, Ho, Wo, mode, element bytes): frame warps (RIFE 720p, 4K), point and RoI sampling (PointRend,
# deformable DETR level 0), spatial transformers and PyTorch's GridSampler benchmark shapes (segments of many
# batches), upsampling, nearest, 16-bit inputs, wide channels, single rows and pixels, output sizes without a
# fitting divisor, and past the unroll budget
_CALLS = [
    (1, 3, 720, 1280, 720, 1280, "bilinear", 4),
    (1, 3, 2160, 3840, 2160, 3840, "bilinear", 4),
    (2, 256, 200, 336, 19600, 1, "bilinear", 4),
    (8, 32, 100, 134, 17821, 4, "bilinear", 4),
    (32, 3, 224, 224, 224, 224, "bilinear", 4),
    (500, 5, 20, 20, 15, 15, "bilinear", 4),
    (1, 4, 16, 16, 64, 64, "bilinear", 4),
    (2, 5, 40, 50, 30, 70, "nearest", 4),
    (1, 8, 48, 64, 48, 64, "bilinear", 2),
    (2, 768, 16, 16, 16, 16, "bilinear", 4),
    (4, 256, 16, 16, 16, 16, "nearest", 2),
    (1, 1, 1, 1, 1, 1, "bilinear", 4),
    (5, 7, 1, 300, 1, 129, "bilinear", 4),
    (70, 2, 10, 10, 97, 97, "bilinear", 4),
    (3, 4, 50, 60, 97, 97, "bilinear", 4),
    (7040, 1, 6, 16, 9, 9, "bilinear", 4),
    (2, 256, 20, 34, 1960, 1, "bilinear", 4),
    (1, 3, 2048, 2304, 2048, 2304, "bilinear", 4),
]


def _scattered(plan, T, n_prgs):
    """
    For each segment, how often each of its pixels scatters and how often its grid gradient is computed over all
    programs, emulating the chunk counters (chunk i of a range at the next chunk's pixel, the last at its static
    start) and the scatter masks.
    """
    out = []
    works = [_grid_sample_backward_work(plan, T, n_prgs, p) for p in range(n_prgs)]
    for si in range(len(plan.fwd.segments)):
        n0, n1 = plan.fwd.segments[si]
        S = (n1 - n0) * T
        scat = np.zeros(S, dtype=np.int64)
        grad = np.zeros(S, dtype=np.int64)
        for p in range(n_prgs):
            _, _, parts, cols, n_full, tail, first, count, last_start, skip, first_skip = works[p][si]
            chunk = parts * cols
            for i in range(count):
                start = (first + i) * chunk
                masked = 0
                if i == count - 1:
                    start = last_start
                    masked = skip
                elif i == 0 and first_skip:
                    masked = chunk
                assert 0 <= start and start + chunk <= S, (start, chunk, S)
                grad[start : start + chunk] += 1
                scat[start + masked : start + chunk] += 1
        out.append((scat, grad))
    return out


@pytest.mark.parametrize("N, C, H, W, Ho, Wo, mode, eb", _CALLS)
def test_work_scatters_every_pixel_once(N, C, H, W, Ho, Wo, mode, eb):
    """
    With LNC 1 and 2, every output pixel scatters exactly once and gets its grid gradient at least once, and every
    chunk lies inside its segment (no counter runs past it): the tail's overlap with the chunk before it and a
    program's first chunk that the previous program also holds do not scatter.
    """
    plan = _plan_grid_sample_backward(N, C, H, W, Ho, Wo, mode, eb, True, True, _TRN2_SBUF_BYTES)
    for n_prgs in (1, 2):
        for scat, grad in _scattered(plan, Ho * Wo, n_prgs):
            assert (scat == 1).all()
            assert (grad >= 1).all()


@pytest.mark.parametrize("N, C, H, W, Ho, Wo, mode, eb", _CALLS)
def test_plan_fits_sbuf(N, C, H, W, Ho, Wo, mode, eb):
    """Every plan of the call list fits SBUF with at least two chunks in flight, at most _MAX_COLS pixels per
    partition, for each requested gradient set; the scratch is never grid_sample's direct read."""
    for input_grad, grid_grad in ((True, True), (True, False), (False, True)):
        plan = _plan_grid_sample_backward(N, C, H, W, Ho, Wo, mode, eb, input_grad, grid_grad, _TRN2_SBUF_BYTES)
        assert not plan.fwd.direct
        assert 1 <= plan.cols <= _MAX_COLS and plan.depth >= 2
        assert _bwd_sbuf_bytes(plan, C, eb) <= _SBUF_SHARE * _TRN2_SBUF_BYTES
        assert plan.gather == (grid_grad and mode == "bilinear")


def test_plan_layouts():
    """Warps and deformable DETR scatter quads (one row of 4 C per sample), PointRend the plain layout (four rows of C:
    its quad scratch would be 4x the input for few samples), nearest one row of C; wide channels load channel-major."""
    assert _plan_grid_sample_backward(1, 3, 720, 1280, 720, 1280, "bilinear", 4, True, True).fwd.quad
    assert _plan_grid_sample_backward(8, 32, 100, 134, 17821, 4, "bilinear", 4, True, True).fwd.quad
    plan = _plan_grid_sample_backward(2, 256, 200, 336, 19600, 1, "bilinear", 4, True, True)
    assert not plan.fwd.quad and plan.fwd.taps == 4 and plan.tload
    plan = _plan_grid_sample_backward(2, 5, 40, 50, 30, 70, "nearest", 4, True, False)
    assert not plan.fwd.quad and plan.fwd.taps == 1 and plan.fwd.row == 5
    assert not _plan_grid_sample_backward(1, 3, 720, 1280, 720, 1280, "bilinear", 4, True, True).tload


def _dedup(keys, vals):
    """
    _dedup_group in numpy fp32: the keys plus _KEY_OFF where a < b, transposed, compared with each partition's key:
    E and its row sums cnt; sums = E^T vals; the last sample of each key (cnt == 1) writes its sum.
    """
    P = len(keys)
    k = keys.astype(np.float32)
    a = np.arange(P)
    off = np.where(a[:, None] < a[None, :], np.float32(_KEY_OFF), np.float32(0.0))
    b1 = (off + k[:, None]).astype(np.float32)
    r1 = b1.T
    e = (r1 == k[:, None]).astype(np.float64)
    cnt = e.sum(1)
    sums = e.T @ vals
    return cnt, sums


@pytest.mark.parametrize("pattern", ["distinct", "pairs", "all_equal", "runs", "large_keys"])
def test_dedup_sums_every_key_once(pattern):
    """
    For any repeats inside a group of 128 samples, exactly one sample per key writes (cnt == 1, the last one) and its
    sum is the sum of all rows with that key: the scatter equals np.add.at of every row. Keys up to 2^24 - 1 stay
    exact with _KEY_OFF.
    """
    rng = np.random.default_rng(len(pattern))
    P = 128
    if pattern == "distinct":
        keys = rng.permutation(10000)[:P]
    elif pattern == "pairs":
        keys = np.repeat(rng.permutation(10000)[: P // 2], 2)
        rng.shuffle(keys)
    elif pattern == "all_equal":
        keys = np.full(P, 77)
    elif pattern == "runs":
        keys = np.repeat(rng.permutation(1000)[:16], 8)
    else:
        keys = (1 << 24) - 1 - rng.integers(0, 3, P)
    vals = rng.standard_normal((P, 12))
    cnt, sums = _dedup(keys, vals)
    writers = cnt == 1
    assert len(set(keys[writers].tolist())) == writers.sum() == len(set(keys.tolist()))
    got = {}
    for p in np.nonzero(writers)[0]:
        got[int(keys[p])] = sums[p]
    want = {}
    for p in range(P):
        want[int(keys[p])] = want.get(int(keys[p]), 0.0) + vals[p]
    for key, v in want.items():
        np.testing.assert_allclose(got[key], v, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("N, C, H, W, Ho, Wo, mode, eb", _CALLS)
def test_dummy_rows_are_never_folded(N, C, H, W, Ho, Wo, mode, eb):
    """The dummy scatter rows (the last scratch row, or column if longer) lie inside a batch's scratch, and the fold
    never reads them."""
    fwd = _plan_grid_sample_backward(N, C, H, W, Ho, Wo, mode, eb, True, False).fwd
    hs, ws = fwd.hs, fwd.ws
    base, step, m = (hs - 1) * ws, 1, ws
    if hs > ws:
        base, step, m = ws - 1, ws, hs
    dummy = {base + (p % m) * step for p in range(128)}
    assert all(0 <= d < hs * ws for d in dummy)
    ys, xs = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    if fwd.quad:
        read = {int(e) for dy in (0, 1) for dx in (0, 1) for e in ((ys + 1 - dy) * ws + xs + 1 - dx).ravel()}
    else:
        read = {int(e) for e in ((ys + 1) * ws + xs + 1).ravel()}
    assert not dummy & read


def _grad_mult(g, size, align_corners, padding_mode):
    """The kernel's coordinate gradient (_source_coords with grad) in numpy fp32: the unnormalization's scale, times
    (u >= -1) for zeros, else times (0 < c < size - 1) on the (reflected) coordinate c, times the reflection's sign."""
    g = g.astype(np.float32)
    if align_corners:
        u = (g + np.float32(1.0)) * np.float32(0.5) * np.float32(size - 1)
        scale = 0.5 * (size - 1)
    else:
        u = ((g + np.float32(1.0)) * np.float32(size) - np.float32(1.0)) * np.float32(0.5)
        scale = 0.5 * size
    if padding_mode == "zeros":
        return np.float32(scale) * (u >= -1).astype(np.float32)
    gm = np.full_like(u, scale)
    c = u
    if padding_mode == "reflection":
        lo, hi = (0.0, 2.0 * (size - 1)) if align_corners else (-1.0, 2.0 * size - 1)
        if lo == hi:
            return np.zeros_like(u)
        sign = 1 - 2 * ((u - np.float32(lo / 2)) < 0).astype(np.float32)
        # the reflected coordinate before the clamp (grid_sample's _reflect)
        mn = np.float32(lo / 2)
        span = np.float32((hi - lo) / 2)
        t = np.minimum(np.abs(u - mn), np.float32(1 << 23))
        flips = np.floor(t / span)
        extra = t - flips * span
        odd = flips - 2 * np.floor(flips * np.float32(0.5))
        c = extra + mn + odd * (span - 2 * extra)
        gm = gm * sign * (1 - 2 * odd)
    return gm * ((c > 0) & (c < size - 1)).astype(np.float32)


@pytest.mark.parametrize(
    "padding_mode, align_corners", list(itertools.product(("zeros", "border", "reflection"), (False, True)))
)
def test_coordinate_gradients_match_aten(padding_mode, align_corners):
    """The kernel's coordinate gradients (_grad_mult) match ATen's grid_sampler_compute_source_index_set_grad as the
    reference evaluates it, at random coordinates inside and around the input and far outside it."""
    from nkilib_src.nkilib.experimental.vision.grid_sample_backward_torch import source_coords_fp32

    rng = np.random.default_rng(3)
    for size in (1, 2, 7, 64):
        g = np.concatenate([rng.uniform(-1.5, 1.5, 2000), rng.uniform(-40, 40, 2000)]).astype(np.float32)
        c_ref, gm_ref = source_coords_fp32(torch.from_numpy(g), size, padding_mode, align_corners)
        gm = _grad_mult(g, size, align_corners, padding_mode)
        if padding_mode == "zeros":
            # ATen keeps the scale below -1, where every tap it reads is outside the input; the kernel, whose clamp to
            # -1 brings the upper tap inside, zeroes it there: the grid gradients are 0 in both
            below = c_ref.numpy() < -1
            assert (gm[below] == 0).all()
            np.testing.assert_array_equal(gm[~below], gm_ref.numpy()[~below])
        else:
            np.testing.assert_array_equal(gm, gm_ref.numpy())


@pytest.mark.parametrize(
    "mode, padding_mode, align_corners",
    list(itertools.product(("bilinear", "nearest"), ("zeros", "border", "reflection"), (False, True))),
)
def test_reference_matches_aten(mode, padding_mode, align_corners):
    """The reference (fp32 coordinates as ATen, the rest in float64) matches ATen's float32
    grid_sampler_2d_backward to float32 rounding, so both make the same coordinate decisions."""
    rng = np.random.default_rng(5)
    for N, C, H, W, Ho, Wo, scale in ((2, 3, 9, 11, 7, 5, 1.3), (1, 4, 6, 7, 8, 9, 3.0), (1, 2, 1, 5, 3, 3, 1.2)):
        x = torch.from_numpy(rng.standard_normal((N, C, H, W)).astype(np.float32))
        g = torch.from_numpy(rng.uniform(-scale, scale, (N, Ho, Wo, 2)).astype(np.float32))
        go = torch.from_numpy(rng.standard_normal((N, C, Ho, Wo)).astype(np.float32))
        gi, gg = grid_sample_backward_reference(go, x, g, mode, padding_mode, align_corners)
        a = torch.ops.aten.grid_sampler_2d_backward(
            go, x, g, _MODES[mode], _PADDING_MODES[padding_mode], align_corners, [True, True]
        )
        np.testing.assert_allclose(gi.numpy(), a[0].double().numpy(), atol=2e-5 * max(1.0, float(gi.abs().max())))
        np.testing.assert_allclose(gg.numpy(), a[1].double().numpy(), atol=2e-5 * max(1.0, float(gg.abs().max())))


def test_splat_reference_matches_a_loop():
    """bilinear_splat_reference equals a per-pixel loop of softmax splatting's summation kernel."""
    rng = np.random.default_rng(7)
    x = torch.from_numpy(rng.standard_normal((2, 3, 5, 6)).astype(np.float32))
    f = torch.from_numpy(rng.uniform(-3, 3, (2, 2, 5, 6)).astype(np.float32))
    out = bilinear_splat_reference(x, f).numpy()
    ref = np.zeros((2, 3, 5, 6))
    for n, y, xx in itertools.product(range(2), range(5), range(6)):
        tx = float(np.float32(xx) + f[n, 0, y, xx].numpy())
        ty = float(np.float32(y) + f[n, 1, y, xx].numpy())
        x0, y0 = int(np.floor(tx)), int(np.floor(ty))
        for dy, dx in itertools.product((0, 1), (0, 1)):
            w = (tx - x0 if dx else 1 - (tx - x0)) * (ty - y0 if dy else 1 - (ty - y0))
            if 0 <= x0 + dx < 6 and 0 <= y0 + dy < 5:
                ref[n, :, y0 + dy, x0 + dx] += w * x[n, :, y, xx].double().numpy()
    np.testing.assert_allclose(out, ref, rtol=0, atol=1e-12)


@pytest.fixture
def nki_0_7(monkeypatch):
    monkeypatch.setattr(sys.modules[grid_sample_backward_supported.__module__], "_GRID_SAMPLE_NKI_SUPPORTED", True)


@pytest.mark.parametrize("N, C, H, W, Ho, Wo, mode, eb", _CALLS)
def test_supported_accepts_the_planned_calls(nki_0_7, N, C, H, W, Ho, Wo, mode, eb):
    """grid_sample_backward_supported accepts every call of the list, for each set of requested gradients."""
    dt = {4: "float32", 2: "bfloat16"}[eb]
    for ig, gg in ((True, True), (True, False), (False, True)):
        assert grid_sample_backward_supported((N, C, H, W), (N, Ho, Wo, 2), dt, mode, "zeros", "trn2", None, ig, gg)


@pytest.mark.parametrize(
    "change",
    [
        {"platform_target": "trn1"},
        {"mode": "bicubic"},
        {"padding_mode": "circular"},
        {"dtype": "float64"},
        {"grid_dtype": "float16"},
        {"input_grad": False, "grid_grad": False},
        {"input_shape": (1, 3, 8)},
        {"grid_shape": (2, 8, 8, 2)},
        {"grid_shape": (1, 8, 8, 3)},
        {"input_shape": (1, 3, 0, 8)},
        {"input_shape": (1, 1, 4096, 4100), "grid_shape": (1, 8, 8, 2)},
        {"input_shape": (1, 16384, 4, 4), "grid_shape": (1, 4, 4, 2), "mode": "nearest", "grid_grad": False},
        {"input_shape": (2, 1024, 16, 16), "grid_shape": (2, 16, 16, 2)},
    ],
)
def test_supported_rejects_calls_the_kernel_rejects(nki_0_7, change):
    """Unsupported targets, options, dtypes and shapes, no requested gradient, scratches past 2^24 entries and
    channels past SBUF (16384 for nearest, 1024 with both gradients) are rejected."""
    args = {
        "input_shape": (1, 3, 8, 8),
        "grid_shape": (1, 8, 8, 2),
        "dtype": "float32",
        "mode": "bilinear",
        "padding_mode": "zeros",
        "platform_target": "trn2",
        "grid_dtype": None,
        "input_grad": True,
        "grid_grad": True,
    }
    assert grid_sample_backward_supported(**args)
    args.update(change)
    assert not grid_sample_backward_supported(**args)


@pytest.mark.parametrize(
    "dtype, mode, input_grad, grid_grad",
    [
        ("float32", "bilinear", True, True),
        ("float32", "bilinear", True, False),
        ("float32", "bilinear", False, True),
        ("float32", "nearest", True, False),
        ("bfloat16", "bilinear", True, True),
    ],
)
def test_supported_channels_have_no_gaps(nki_0_7, dtype, mode, input_grad, grid_grad):
    """The channel counts a call accepts run from 1 to a limit, with no gaps: where two tile sets of a chunk would not
    fit SBUF, the chunk takes fewer pixels per partition (28 channels with both gradients, 130 nearest ones)."""
    ok = [
        grid_sample_backward_supported(
            (1, c, 64, 64), (1, 64, 64, 2), dtype, mode, "zeros", "trn2", None, input_grad, grid_grad
        )
        for c in range(1, 1601)
    ]
    limit = ok.index(False) if False in ok else len(ok)
    assert limit >= 512 and not any(ok[limit:])


def test_supported_needs_nki_0_7(monkeypatch):
    """Without nki 0.7.0 nothing is supported."""
    monkeypatch.setattr(sys.modules[grid_sample_backward_supported.__module__], "_GRID_SAMPLE_NKI_SUPPORTED", False)
    assert not grid_sample_backward_supported((1, 3, 8, 8), (1, 8, 8, 2), "float32", "bilinear", "zeros", "trn2")
    assert not bilinear_splat_supported((1, 3, 8, 8), (1, 2, 8, 8), "float32", "trn2")


def test_splat_supported(nki_0_7):
    """bilinear_splat_supported: trn2, [N, 2, H, W] flows of the input's dtype or float32, scratches below 2^24
    entries."""
    assert bilinear_splat_supported((1, 3, 720, 1280), (1, 2, 720, 1280), "float32", "trn2")
    assert bilinear_splat_supported((1, 8, 48, 64), (1, 2, 48, 64), "bfloat16", "trn2", "float32")
    assert bilinear_splat_supported((1, 8, 48, 64), (1, 2, 48, 64), "bfloat16", "trn2", "bfloat16")
    assert not bilinear_splat_supported((1, 8, 48, 64), (1, 2, 48, 64), "bfloat16", "trn2", "float16")
    assert not bilinear_splat_supported((1, 3, 720, 1280), (1, 2, 720, 640), "float32", "trn2")
    assert not bilinear_splat_supported((1, 1, 4096, 4100), (1, 2, 4096, 4100), "float32", "trn2")
    assert (4098 * 4102) >= _MAX_EXACT


def test_supported_reports_trn2_only(nki_0_7):
    """The kernels compile for trn3 as well, but grid_sample_backward_supported and bilinear_splat_supported report
    only the platforms they have run on."""
    call = ((1, 3, 8, 8), (1, 8, 8, 2), "float32", "bilinear", "zeros")
    assert grid_sample_backward_supported(*call, "trn2")
    assert not grid_sample_backward_supported(*call, "trn3")
    assert bilinear_splat_supported((1, 3, 720, 1280), (1, 2, 720, 1280), "float32", "trn2")
    assert not bilinear_splat_supported((1, 3, 720, 1280), (1, 2, 720, 1280), "float32", "trn3")
