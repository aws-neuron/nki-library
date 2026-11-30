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

"""Planner of the interpolate kernel (host and trace time): PyTorch's float32 resize taps, axis periods, blocking."""

import math
from typing import Optional

import nki
import nki.language as nl

from ...core.utils.kernel_helpers import div_ceil

P_MAX = nl.tile_size.pmax
MODES = ("nearest", "nearest-exact", "bilinear", "linear", "bicubic", "trilinear", "lanczos", "area")
DTYPE_BYTES = {"float32": 4, "bfloat16": 2, "float16": 2}  # input dtypes by name (see interpolate_supported)
TRN2_SBUF_BYTES = 212984  # nl.tile_size.sbuf_fmax_bytes on trn2: the planner's default outside a kernel
SBUF_SHARE = 0.85  # share of SBUF the buffer sets may fill
_MAX_PHASES = 16  # output phases per period of an axis, at most (longer periods need a banded operator)
_MAX_TAPS = 16  # taps per output phase of the polyphase path, at most (wider area windows go to the banded path)
MAX_STEPS = 2048  # unrolled (tile, column chunk) steps per program, at most
_MAX_DIM = 1 << 24  # sizes past this lose exact float32 coordinates
_MAX_ROWS = 1 << 31  # rows of the flattened (N, C, H) input or output, below this (int32 DMA offsets)
_MAX_FREE = 32767  # elements of one SBUF tile dimension, at most
_MAX_BUFFER_SETS = 4  # buffer sets in rotation across steps, at most
_MIN_BUFFER_SETS = 2  # buffer sets a blocking must fit: one loading while another computes
_MAX_HALVINGS = 32  # halvings of the column chunk tried before a row is declared too wide for SBUF
_FP32_BYTES = 4  # bytes per element of the fp32 intermediate and of a 16-bit output's fp32 accumulator
# relative tolerance of a period: p * scale must be within this of the integer q (float32 scales of p/q fractions)
_PERIOD_RTOL = 1e-5
# banded operator (axes without a short period, see plan_band): one TensorE matmul contracts at most P_MAX input rows
# or columns; an H chunk has at most P_MAX outputs (they become the stationary free axis of the W pass), a W chunk
# at most BAND_W_OUT (one PSUM bank of fp32 per partition)
BAND_W_OUT = 512
_MAX_BAND_MATMULS = 8192  # unrolled matmuls of the banded path per program, at most
_BAND_MATRIX_SHARE = 0.5  # share of the SBUF budget the resident banded operators may take
# banded path's Tensor Engine time per moving column of an fp32 matmul (several passes), and its fixed columns per
# matmul (trn2, measured: 1.18 us per packed pair of 64 x 64 -> 128 x 128 planes)
_PE_NS_PER_COL = 2.3
_PE_FIXED_COLS = 64
# a call with both axes periodic takes the banded path only when its estimate is below this share of the polyphase
# estimate (the two models' measured ranking errors stay within it)
_BAND_PREFERENCE = 0.65
_BAND_MIN_LOADS = 4  # input loads per program of the banded path, at least (when it has as many packs of planes)
# small-plane path (see plan_kron): an input plane of at most P_MAX elements against the whole-plane operator, at most
# this many output elements per plane (the resident operator's fp32 columns)
KRON_MAX_COLS = 8192
# float32 weights of a period's template may differ from PyTorch's per-output float32 weights by this many units in the
# last place of the source coordinate: PyTorch's own rounding (its coordinates drift with the output index)
_WEIGHT_ULPS = 8.0
_CUBIC_A = -0.75  # PyTorch's cubic convolution coefficient
_AA_CUBIC_A = -0.5  # the antialiased bicubic filter's coefficient (PyTorch follows Pillow)
_LANCZOS_A = 3.0  # lanczos mode's window: Lanczos-3, support [-3, 3) (PyTorch follows Pillow's LANCZOS)
# antialiased modes, internal to the planner: their taps come from PyTorch's separable antialias filters
_AA_SUFFIX = "-aa"

# Cost model of the planner's blocking choice (trn2, one NeuronCore, measured): ns per contiguous element-operation
# per partition of the Vector and Scalar Engines, HBM <-> SBUF bytes per ns, and fixed ns per step
_VEC_NS = 1.0
# cost of an element-strided Vector or Scalar Engine access relative to a contiguous one (trn2: 1.72 vs 0.98 ns per
# element for scalar_tensor_tensor, 1.80 vs 0.82 for activation, at a stride of 8)
_STRIDED_COST = 1.75
_COPY_NS = 0.5  # nearest's broadcast copies, ns per element
_DMA_BYTES_PER_NS = 390.0  # HBM <-> SBUF (16 queues)
_STEP_NS = 1500.0
# DMA engines of one NeuronCore that a hardware-DGE DMA spreads its partitions over (trn2), see dge_pieces
DGE_ENGINES = 16

# powers of two 2^(k - _POW2_BIAS) for k < 2 * _POW2_BIAS, for float32 rounding without numpy (the planner also
# runs while the kernel is traced); _EXP_BISECTIONS halvings find an exponent in [-_POW2_BIAS, _POW2_BIAS)
_POW2_BIAS = 200
_POW2 = [2.0 ** (k - _POW2_BIAS) for k in range(2 * _POW2_BIAS)]
_EXP_BISECTIONS = 9
_F32_MANTISSA_BITS = 23
_F32_MIN_EXP = -126


# ----------------------------------------------------------------------------------------------------------------
# float32 arithmetic of PyTorch's coordinates (pure Python: also runs while the kernel is traced)


def f32(v: float) -> float:
    """v rounded to the nearest float32, ties to even (|v| below 2^127; subnormals kept)."""
    if v == 0.0:
        return 0.0
    sign = 1.0
    a = v
    if v < 0.0:
        sign = -1.0
        a = -v
    # e with 2^e <= a < 2^(e + 1), by bisection over [-_POW2_BIAS, _POW2_BIAS)
    lo = -_POW2_BIAS
    hi = _POW2_BIAS - 1
    for _ in range(_EXP_BISECTIONS):
        mid = (lo + hi + 1) // 2
        if _POW2[mid + _POW2_BIAS] <= a:
            lo = mid
        else:
            hi = mid - 1
    e = lo
    if e < _F32_MIN_EXP:
        e = _F32_MIN_EXP
    ulp = _POW2[e - _F32_MANTISSA_BITS + _POW2_BIAS]
    t = a / ulp
    n = int(t)
    r = t - n
    if r > 0.5 or (r == 0.5 and n % 2 == 1):
        n = n + 1
    return sign * n * ulp


def _abs(v: float) -> float:
    """|v|."""
    if v < 0.0:
        return -v
    return v


def _floor(v: float) -> int:
    """floor(v) as an int."""
    i = int(v)
    if i > v:
        i = i - 1
    return i


def _scale_value(n_in: int, n_out: int, scale_factor: Optional[float]) -> float:
    """compute_scales_value<float>: 1 / scale_factor when one is used, else n_in / n_out."""
    if scale_factor is not None and scale_factor > 0.0:
        return f32(1.0 / scale_factor)
    return f32(float(n_in) / float(n_out))


def _linear_scale(n_in: int, n_out: int, align_corners: bool, scale_factor: Optional[float]) -> float:
    """area_pixel_compute_scale<float>."""
    if align_corners:
        if n_out > 1:
            return f32(float(n_in - 1) / float(n_out - 1))
        return 0.0
    return _scale_value(n_in, n_out, scale_factor)


def _linear_src(scale: float, o: int, align_corners: bool, clamp: bool) -> float:
    """area_pixel_compute_source_index<float> (not cubic): the source coordinate of output o."""
    if align_corners:
        return f32(scale * float(o))
    src = f32(f32(scale * f32(float(o) + 0.5)) - 0.5)
    if clamp and src < 0.0:
        return 0.0
    return src


def _linear_taps(n_in: int, n_out: int, align_corners: bool, scale: float, o: int, virtual: bool):
    """
    PyTorch's linear taps of output o: ([i0, i1], [w0, w1], src). virtual: the same arithmetic on an unbounded
    axis (no clamps), for a period's template.
    """
    if n_out == n_in and not virtual:
        return [o, o], [1.0, 0.0], float(o)
    src = _linear_src(scale, o, align_corners, not virtual)
    i0 = _floor(src)
    if not virtual and i0 > n_in - 1:
        i0 = n_in - 1
    lam = f32(src - float(i0))
    if lam < 0.0:
        lam = 0.0
    if lam > 1.0:
        lam = 1.0
    i1 = i0 + 1
    if not virtual and i0 >= n_in - 1:
        i1 = i0
    return [i0, i1], [f32(1.0 - lam), lam], src


def _nearest_index(n_in: int, n_out: int, scale_factor: Optional[float], exact: bool, o: int, virtual: bool) -> int:
    """PyTorch's nearest (nearest_idx) or nearest-exact source index of output o (virtual: no clamp)."""
    if not exact:
        if n_out == n_in:
            return o
        if n_out == 2 * n_in:
            return o // 2
    scale = _scale_value(n_in, n_out, scale_factor)
    if exact:
        # (o + 0.5) * scale in double, converted to float by floorf
        i = _floor(f32((float(o) + 0.5) * scale))
    else:
        i = _floor(f32(float(o) * scale))
    if not virtual and i > n_in - 1:
        i = n_in - 1
    return i


def _cubic_conv1(x: float) -> float:
    """cubic_convolution1<float>(x, A): ((A + 2) x - (A + 3)) x x + 1, each step rounded to float32."""
    return f32(f32(f32(f32(f32((_CUBIC_A + 2.0) * x) - (_CUBIC_A + 3.0)) * x) * x) + 1.0)


def _cubic_conv2(x: float) -> float:
    """cubic_convolution2<float>(x, A): ((A x - 5 A) x + 8 A) x - 4 A, each step rounded to float32."""
    return f32(f32(f32(f32(f32(f32(_CUBIC_A * x) - 5.0 * _CUBIC_A) * x) + 8.0 * _CUBIC_A) * x) - 4.0 * _CUBIC_A)


def _cubic_taps(n_in: int, n_out: int, align_corners: bool, scale: float, o: int, virtual: bool):
    """
    PyTorch's bicubic taps of output o (HelperInterpCubic): the source coordinate without the clamp at 0,
    guard_index_and_lambda, get_cubic_upsample_coefficients, and the four indices i0 - 1 .. i0 + 2 clamped into the
    input. virtual: no clamps, for a period's template. Returns ([indices], [weights], source coordinate).
    """
    if align_corners:
        src = f32(scale * float(o))
    else:
        src = f32(f32(scale * f32(float(o) + 0.5)) - 0.5)
    i0 = _floor(src)
    if not virtual and i0 > n_in - 1:
        i0 = n_in - 1
    lam = f32(src - float(i0))
    if lam < 0.0:
        lam = 0.0
    if lam > 1.0:
        lam = 1.0
    opposite = f32(1.0 - lam)
    wts = [_cubic_conv2(f32(lam + 1.0)), _cubic_conv1(lam), _cubic_conv1(opposite), _cubic_conv2(f32(opposite + 1.0))]
    idx = []
    for k in range(4):
        i = i0 - 1 + k
        if not virtual:
            if i < 0:
                i = 0
            if i > n_in - 1:
                i = n_in - 1
        idx.append(i)
    return idx, wts, src


def _area_row(n_in: int, n_out: int, o: int):
    """
    adaptive_avg_pool's row of output o (mode="area"): the inputs floor(o n_in / n_out) .. ceil((o + 1) n_in /
    n_out) - 1, each with weight 1 / count in float32 (PyTorch divides their sum by the count: up to an ulp apart).
    """
    start = (o * n_in) // n_out
    end = ((o + 1) * n_in + n_out - 1) // n_out
    w = f32(1.0 / float(end - start))
    idx = []
    wts = []
    for i in range(start, end):
        idx.append(i)
        wts.append(w)
    return idx, wts, float(start)


def _sinc(x: float) -> float:
    """sin(pi x) / (pi x), 1 at 0."""
    if x == 0.0:
        return 1.0
    px = math.pi * x
    return math.sin(px) / px


def _aa_filter(kind: str, x: float) -> float:
    """
    PyTorch's antialias filters: the triangle (bilinear), Keys' cubic with A = -0.5 (bicubic) or the Lanczos-3
    windowed sinc on [-3, 3) (lanczos, Pillow's LANCZOS).
    """
    if kind == "lanczos":
        if -_LANCZOS_A <= x and x < _LANCZOS_A:
            return _sinc(x) * _sinc(x / _LANCZOS_A)
        return 0.0
    a = _abs(x)
    if kind == "bilinear":
        if a < 1.0:
            return 1.0 - a
        return 0.0
    if a < 1.0:
        return ((_AA_CUBIC_A + 2.0) * a - (_AA_CUBIC_A + 3.0)) * a * a + 1.0
    if a < 2.0:
        return ((_AA_CUBIC_A * a - 5.0 * _AA_CUBIC_A) * a + 8.0 * _AA_CUBIC_A) * a - 4.0 * _AA_CUBIC_A
    return 0.0


def _aa_row(
    n_in: int, n_out: int, kind: str, align_corners: bool, scale_factor: Optional[float], o: int, virtual: bool
):
    """
    PyTorch's antialiased row of output o (_compute_indices_min_size_weights_aa) for the filter of mode ``kind``:
    support interp_size / 2 (2 taps for bilinear, 4 for bicubic, 6 for lanczos), widened by the scale when
    down-scaling, centred at scale (o + 0.5), over the inputs inside the axis, normalized to sum 1. In double
    precision, each weight rounded once to float32. An axis that keeps its size is a copy. virtual: no clipping to
    the axis (a period's template).
    """
    if n_out == n_in and not virtual:
        # PyTorch copies an axis that keeps its size, whatever the scale factor
        return [o], [1.0], float(o)
    interp_size = 2
    if kind == "bicubic":
        interp_size = 4
    if kind == "lanczos":
        interp_size = 2 * int(_LANCZOS_A)
    # area_pixel_compute_scale in float64 (the float64 reference; PyTorch's float32 scale is within its own error)
    if align_corners:
        scale = 0.0
        if n_out > 1:
            scale = float(n_in - 1) / float(n_out - 1)
    elif scale_factor is not None and scale_factor > 0.0:
        scale = 1.0 / scale_factor
    else:
        scale = float(n_in) / float(n_out)
    support = interp_size * 0.5
    invscale = 1.0
    if scale >= 1.0:
        support = support * scale
        invscale = 1.0 / scale
    ceil_support = int(support)
    if ceil_support < support:
        ceil_support = ceil_support + 1
    max_size = 2 * ceil_support + 1
    center = scale * (float(o) + 0.5)
    xmin = _floor(center - support + 0.5)
    xend = _floor(center + support + 0.5)
    if not virtual:
        if xmin < 0:
            xmin = 0
        if xend > n_in:
            xend = n_in
    xsize = xend - xmin
    if xsize > max_size:
        xsize = max_size
    if xsize < 0:
        xsize = 0
    wts = []
    total = 0.0
    for j in range(xsize):
        w = _aa_filter(kind, (float(j + xmin) - center + 0.5) * invscale)
        wts.append(w)
        total = total + w
    idx = []
    out_wts = []
    for j in range(xsize):
        w = wts[j]
        if total != 0.0:
            w = w / total
        idx.append(xmin + j)
        out_wts.append(f32(w))
    return idx, out_wts, center - 0.5


def torch_row(
    n_in: int, n_out: int, mode: str, align_corners: bool, scale_factor: Optional[float], o: int, virtual: bool
):
    """PyTorch's operator row of output o on one axis: ([indices], [weights], source coordinate)."""
    if mode.endswith(_AA_SUFFIX):
        return _aa_row(n_in, n_out, mode[: -len(_AA_SUFFIX)], align_corners, scale_factor, o, virtual)
    if mode == "area":
        return _area_row(n_in, n_out, o)
    if mode == "nearest" or mode == "nearest-exact":
        i = _nearest_index(n_in, n_out, scale_factor, mode == "nearest-exact", o, virtual)
        return [i], [1.0], float(i)
    scale = _linear_scale(n_in, n_out, align_corners, scale_factor)
    if mode == "bicubic":
        return _cubic_taps(n_in, n_out, align_corners, scale, o, virtual)
    return _linear_taps(n_in, n_out, align_corners, scale, o, virtual)


# ----------------------------------------------------------------------------------------------------------------
# per-axis plan


class AxisPlan(nl.NKIObject):
    """
    The taps of one axis: output p * k + r (phase r of period k) is sum over (offset, weight) in taps[r] of
    weight * input[clamp(q * k + offset)], for k < K periods (the last may be partial: n_out outputs).
    """

    def __init__(self, n_in: int, n_out: int, p: int, q: int, taps: list, identity: bool):
        self.n_in = n_in
        self.n_out = n_out
        self.p = p
        self.q = q
        self.taps = taps  # [phase r] -> [(offset, weight)], weights nonzero
        self.K = div_ceil(n_out, p)
        lo = 0
        hi = 0
        first = True
        for r in range(len(taps)):
            for t in range(len(taps[r])):
                off = taps[r][t][0]
                if first or off < lo:
                    lo = off
                if first or off > hi:
                    hi = off
                first = False
        self.lo = lo  # least tap offset
        self.hi = hi  # largest tap offset
        self.identity = identity  # n_out == n_in with the identity taps: the axis has no pass


def _equal_size_is_identity(mode: str) -> bool:
    """
    Whether PyTorch copies an axis whose size does not change, whatever its scale factor: nearest, the linear modes
    and area do; nearest-exact and bicubic apply their scale factor's coordinates.
    """
    return mode != "nearest-exact" and mode != "bicubic"


def _axis_period(n_in: int, n_out: int, mode: str, align_corners: bool, scale_factor: Optional[float]):
    """(p, q): the period of an axis's taps, from its float32 scale (0, 0: none within _MAX_PHASES outputs)."""
    if n_out == n_in and _equal_size_is_identity(mode):
        return 1, 1
    if (mode == "nearest") and n_out == 2 * n_in:
        return 2, 1
    if mode == "area":
        # exact integer windows: the period is the reduced fraction n_out / n_in
        divisor = math.gcd(n_in, n_out)
        if n_out // divisor <= _MAX_PHASES:
            return n_out // divisor, n_in // divisor
        return 0, 0
    if mode == "nearest" or mode == "nearest-exact":
        scale = _scale_value(n_in, n_out, scale_factor)
    else:
        scale = _linear_scale(n_in, n_out, align_corners, scale_factor)
    if scale <= 0.0:
        return 0, 0
    for p in range(1, _MAX_PHASES + 1):
        q = _floor(scale * p + 0.5)
        if q >= 1 and _abs(scale * p - q) <= _PERIOD_RTOL * q:
            return p, q
    return 0, 0


def _axis_template(
    n_in: int, n_out: int, mode: str, align_corners: bool, scale_factor: Optional[float], p: int, q: int
):
    """The taps of one period, PyTorch's arithmetic on an unbounded axis at period 1 (no clamped taps)."""
    taps = []
    for r in range(p):
        idx, wts, _ = torch_row(n_in, n_out, mode, align_corners, scale_factor, p + r, True)
        row = []
        for t in range(len(idx)):
            if wts[t] != 0.0:
                row.append((idx[t] - q, wts[t]))
        taps.append(row)
    return taps


def _row_dict_add(keys: list, vals: list, i: int, w: float):
    """Add weight w at index i of a sparse row held as parallel lists."""
    found = False
    for t in range(len(keys)):
        if keys[t] == i:
            vals[t] = vals[t] + w
            found = True
    if not found:
        keys.append(i)
        vals.append(w)


def plan_axis(n_in: int, n_out: int, mode: str, align_corners: bool, scale_factor: Optional[float]):
    """(AxisPlan, "") or (None, reason): the period of one axis's taps, checked against PyTorch at every output."""
    if n_out == n_in and _equal_size_is_identity(mode):
        return AxisPlan(n_in, n_out, 1, 1, [[(0, 1.0)]], True), ""
    p, q = _axis_period(n_in, n_out, mode, align_corners, scale_factor)
    if p == 0:
        return None, f"axis {n_in} -> {n_out}: no period of at most {_MAX_PHASES} outputs (needs a banded operator)"
    taps = _axis_template(n_in, n_out, mode, align_corners, scale_factor, p, q)
    for phase in range(p):
        if len(taps[phase]) > _MAX_TAPS:
            return None, f"axis {n_in} -> {n_out}: {len(taps[phase])} taps per output (more than {_MAX_TAPS})"
    nearest = mode == "nearest" or mode == "nearest-exact"
    for out_idx in range(n_out):
        period_idx, phase = divmod(out_idx, p)
        plan_idx = []
        plan_wts = []
        for tap_idx in range(len(taps[phase])):
            i = q * period_idx + taps[phase][tap_idx][0]
            if i < 0:
                i = 0
            if i > n_in - 1:
                i = n_in - 1
            _row_dict_add(plan_idx, plan_wts, i, taps[phase][tap_idx][1])
        idx, wts, src = torch_row(n_in, n_out, mode, align_corners, scale_factor, out_idx, False)
        ref_idx = []
        ref_wts = []
        for tap_idx in range(len(idx)):
            _row_dict_add(ref_idx, ref_wts, idx[tap_idx], wts[tap_idx])
        if nearest:
            if plan_idx[0] != ref_idx[0]:
                return None, (
                    f"axis {n_in} -> {n_out}: nearest index of output {out_idx} breaks the period of {p} outputs "
                    "(float32 rounding)"
                )
        else:
            mag = _abs(src)
            if mag < 1.0:
                mag = 1.0
            tol = _WEIGHT_ULPS * mag * _POW2[_POW2_BIAS - _F32_MANTISSA_BITS]
            for tap_idx in range(len(ref_idx)):
                _row_dict_add(plan_idx, plan_wts, ref_idx[tap_idx], -ref_wts[tap_idx])
            for tap_idx in range(len(plan_idx)):
                if _abs(plan_wts[tap_idx]) > tol:
                    return None, (
                        f"axis {n_in} -> {n_out}: taps of output {out_idx} differ from the period of {p} outputs "
                        "(clamped edge taps or float32 drift)"
                    )
    return AxisPlan(n_in, n_out, p, q, taps, False), ""


# ----------------------------------------------------------------------------------------------------------------
# call resolution (F.interpolate's argument handling) and the 2-D plan


def internal_mode(mode: str, antialias: bool) -> str:
    """
    The planner's mode of a call: the antialiased modes carry their own taps (bilinear-aa, bicubic-aa, lanczos-aa).
    """
    if antialias:
        return mode + _AA_SUFFIX
    return mode


def _as_tuple(v: Optional[int | float | tuple | list], n: int) -> Optional[tuple]:
    """v as a tuple of n values (a scalar repeats); None stays None."""
    if v is None:
        return None
    if type(v) == tuple or type(v) == list:  # noqa: E721
        return tuple(v)
    out = []
    for _ in range(n):
        out.append(v)
    return tuple(out)


def _resolve_call(
    shape: tuple,
    size: Optional[int | tuple],
    scale_factor: Optional[float | tuple],
    mode: str,
    align_corners: Optional[bool],
    recompute_scale_factor: Optional[bool],
    antialias: bool,
):
    """
    F.interpolate's argument handling: (output sizes, per-axis scale factors passed to the op or None, align_corners,
    "") or (None, None, None, reason).
    """
    nd = len(shape) - 2
    if nd != 1 and nd != 2 and nd != 3:
        return None, None, None, f"input must be 3-D, 4-D or 5-D, got {len(shape)}-D"
    if mode not in MODES:
        return None, None, None, f"mode must be one of {MODES}, got {mode}"
    if antialias and mode != "bilinear" and mode != "bicubic" and mode != "lanczos":
        return None, None, None, f"antialias=True needs mode bilinear, bicubic or lanczos, got {mode}"
    if (mode == "bilinear" or mode == "bicubic" or mode == "lanczos") and nd != 2:
        return None, None, None, f"{mode} needs 4-D input, got {len(shape)}-D {shape}"
    if mode == "linear" and nd != 1:
        return None, None, None, f"linear needs 3-D input, got {len(shape)}-D {shape}"
    if mode == "trilinear" and nd != 3:
        return None, None, None, f"trilinear needs 5-D input, got {len(shape)}-D {shape}"
    if mode == "lanczos" and not antialias:
        return None, None, None, "lanczos needs antialias=True"
    # lanczos takes align_corners=False (or None) as torch does, and refuses True
    linear = mode == "bilinear" or mode == "linear" or mode == "bicubic" or mode == "trilinear" or mode == "lanczos"
    if not linear and align_corners is not None:
        return None, None, None, "align_corners can only be set with the linear modes"
    if mode == "lanczos" and align_corners:
        return None, None, None, "lanczos does not support align_corners=True"
    use_corners = False
    if linear and align_corners:
        use_corners = True
    if (size is None) == (scale_factor is None):
        return None, None, None, f"exactly one of size and scale_factor must be given, got {size} and {scale_factor}"
    for d in shape:
        if d < 1:
            return None, None, None, f"input shape {shape} has an empty dimension"
    sizes = None
    scale_factors = None
    if size is not None:
        if recompute_scale_factor:
            return None, None, None, "recompute_scale_factor is not meaningful with an explicit size"
        sizes = _as_tuple(size, nd)
        if len(sizes) != nd:
            return None, None, None, f"size {size} must have {nd} entries"
    else:
        scale_factors = _as_tuple(scale_factor, nd)
        if len(scale_factors) != nd:
            return None, None, None, f"scale_factor {scale_factor} must have {nd} entries"
        out = []
        for i in range(nd):
            out.append(int(float(shape[2 + i]) * float(scale_factors[i])))
        sizes = tuple(out)
        if recompute_scale_factor:
            scale_factors = None
    for i in range(nd):
        if sizes[i] < 1:
            return None, None, None, f"output size {sizes} has an empty dimension"
        if sizes[i] >= _MAX_DIM or shape[2 + i] >= _MAX_DIM:
            return None, None, None, f"sizes must stay below 2^24, got {shape} -> {sizes}"
    return sizes, scale_factors, use_corners, ""


class Group(nl.NKIObject):
    """
    Partitions part_start .. part_start + part_count - 1 of a tile: partition part_start + i holds plane
    plane_start + i * plane_step, periods period_start + i * period_step .. + period_count - 1 of the H axis (one edge
    class: every partition clamps the same window rows).
    """

    def __init__(
        self,
        part_start: int,
        part_count: int,
        plane_start: int,
        plane_step: int,
        period_start: int,
        period_step: int,
        period_count: int,
    ):
        self.part_start = part_start
        self.part_count = part_count
        self.plane_start = plane_start
        self.plane_step = plane_step
        self.period_start = period_start
        self.period_step = period_step
        self.period_count = period_count


class Tile(nl.NKIObject):
    """The partitions [0, parts) of one step, as groups."""

    def __init__(self, parts: int, groups: list):
        self.parts = parts
        self.groups = groups


class Plan(nl.NKIObject):
    """The whole call: axis plans, blocking (G periods of H per partition, column chunks), tiles and buffers."""

    def __init__(
        self,
        N: int,
        C: int,
        H: int,
        W: int,
        Ho: int,
        Wo: int,
        mode: str,
        h_axis: AxisPlan,
        w_axis: AxisPlan,
        elem_bytes: int,
    ):
        self.N = N
        self.C = C
        self.H = H
        self.W = W
        self.Ho = Ho
        self.Wo = Wo
        self.mode = mode
        self.nearest = mode == "nearest" or mode == "nearest-exact"
        self.h_axis = h_axis
        self.w_axis = w_axis
        self.elem_bytes = elem_bytes  # bytes per output element
        self.in_bytes = elem_bytes  # bytes per input element (a 5-D call's fp32 intermediate differs)
        self.copy = h_axis.identity and w_axis.identity
        self.banded = False
        self.volumetric = False
        # H rows of a block: the window of input rows q * k + lo .. q * (k + G - 1) + hi (with neighbours and
        # clamped rows), or ("selected", down-scales whose taps stay inside their period) only rows q * k + lo .. hi
        self.selected = (
            h_axis.q > 1
            and h_axis.lo >= 0
            and h_axis.hi < h_axis.q
            and h_axis.q * (h_axis.K - 1) + h_axis.hi <= h_axis.n_in - 1
        )
        self.order = "hw"  # pass order of the linear modes: H then W, or "wh"
        self.G = 1
        self.Gw = w_axis.K
        self.nbuf = 1  # buffer sets in rotation
        self.tiles = []
        self.chunks = []  # [(first W period, periods)]
        self.block_major = True

    def rows_in(self, G: int) -> int:
        h_axis = self.h_axis
        if self.selected:
            return G * (h_axis.hi - h_axis.lo + 1)
        return h_axis.q * (G - 1) + h_axis.hi - h_axis.lo + 1

    def row_step(self) -> int:
        """Window rows from one period to the next."""
        if self.selected:
            return self.h_axis.hi - self.h_axis.lo + 1
        return self.h_axis.q

    def cols_in(self, Gw: int) -> int:
        w_axis = self.w_axis
        return w_axis.q * (Gw - 1) + w_axis.hi - w_axis.lo + 1

    def set_bytes(self, G: int, Gw: int) -> int:
        """SBUF bytes per partition of one buffer set."""
        in_rows = self.rows_in(G)
        in_cols = self.cols_in(Gw)
        out_rows = self.h_axis.p * G
        out_cols = self.w_axis.p * Gw
        b = in_rows * in_cols * self.in_bytes + out_rows * out_cols * self.elem_bytes
        if not self.nearest:
            if not self.h_axis.identity and not self.w_axis.identity:
                if self.order == "hw":
                    b = b + out_rows * in_cols * _FP32_BYTES
                else:
                    b = b + in_rows * out_cols * _FP32_BYTES
            if self.elem_bytes != _FP32_BYTES:
                b = b + out_rows * out_cols * _FP32_BYTES
        return b

    def pass_elems(self, order: str, G: int, Gw: int) -> float:
        """
        Engine cost per partition of a step's passes in order, in contiguous element-operations: a W pass reads or
        writes element-strided views (its phases interleave within rows), which measured _STRIDED_COST times
        slower than the H pass's row-strided ones.
        """
        in_rows = self.rows_in(G)
        in_cols = self.cols_in(Gw)
        out_rows = self.h_axis.p * G
        out_cols = self.w_axis.p * Gw
        th = _tap_count(self.h_axis)
        tw = _tap_count(self.w_axis) * _STRIDED_COST
        if self.h_axis.identity:
            return out_rows * out_cols * tw
        if self.w_axis.identity:
            return out_rows * out_cols * th
        if order == "hw":
            return out_rows * in_cols * th + out_rows * out_cols * tw
        return in_rows * out_cols * tw + out_rows * out_cols * th


def _tap_count(ax: AxisPlan) -> int:
    """Instructions' worth of element operations per output of an axis (mean taps per phase)."""
    if ax.identity:
        return 0
    n = 0
    for r in range(ax.p):
        n = n + len(ax.taps[r])
    return div_ceil(n, ax.p)


def dtype_name(dt: nki.dtype) -> str:
    """The name of an NKI dtype among DTYPE_BYTES, or "" for another."""
    s = str(dt)
    if s == str(nl.float32):
        return "float32"
    if s == str(nl.bfloat16):
        return "bfloat16"
    if s == str(nl.float16):
        return "float16"
    return ""


def plan_call(
    shape: tuple,
    size: Optional[int | tuple],
    scale_factor: Optional[float | tuple],
    mode: str,
    align_corners: Optional[bool],
    recompute_scale_factor: Optional[bool],
    antialias: bool,
    elem_bytes: int,
    sbuf_bytes: int,
    n_prgs: int,
):
    """
    (Plan or BandPlan, "") or (None, reason): every check interpolate makes, and its blocking. Both axes periodic: the
    polyphase plan (Plan); otherwise the banded Tensor Engine plan (BandPlan).
    """
    sizes, scale_factors, use_corners, reason = _resolve_call(
        shape, size, scale_factor, mode, align_corners, recompute_scale_factor, antialias
    )
    if sizes is None:
        return None, reason
    mode = internal_mode(mode, antialias)
    N = shape[0]
    C = shape[1]
    if len(shape) == 5:
        return _plan_volume(shape, sizes, scale_factors, mode, use_corners, elem_bytes, sbuf_bytes, n_prgs)
    if len(shape) == 3:
        H = 1
        W = shape[2]
        Ho = 1
        Wo = sizes[0]
        sf_h = None
        sf_w = None
        if scale_factors is not None:
            sf_w = scale_factors[0]
    else:
        H = shape[2]
        W = shape[3]
        Ho = sizes[0]
        Wo = sizes[1]
        sf_h = None
        sf_w = None
        if scale_factors is not None:
            sf_h = scale_factors[0]
            sf_w = scale_factors[1]
    return _plan_2d(N, C, H, W, Ho, Wo, mode, use_corners, sf_h, sf_w, elem_bytes, elem_bytes, sbuf_bytes, n_prgs)


def _plan_2d(
    N: int,
    C: int,
    H: int,
    W: int,
    Ho: int,
    Wo: int,
    mode: str,
    use_corners: bool,
    sf_h: Optional[float],
    sf_w: Optional[float],
    elem_bytes: int,
    in_bytes: int,
    sbuf_bytes: int,
    n_prgs: int,
):
    """plan_call after argument handling: the polyphase or banded plan of N * C planes H x W -> Ho x Wo."""
    if N * C * H >= _MAX_ROWS or N * C * Ho >= _MAX_ROWS:
        return None, f"N * C * H = {N * C * H} input or N * C * Ho = {N * C * Ho} output rows reach 2^31"
    h_axis, reason_h = plan_axis(H, Ho, mode, use_corners, sf_h)
    w_axis, reason_w = plan_axis(W, Wo, mode, use_corners, sf_w)
    if h_axis is None or w_axis is None:
        # no short period on an axis: the banded Tensor Engine path, for both axes
        return plan_band(N, C, H, W, Ho, Wo, mode, use_corners, sf_h, sf_w, elem_bytes, sbuf_bytes, n_prgs, in_bytes)
    plan = Plan(N, C, H, W, Ho, Wo, mode, h_axis, w_axis, elem_bytes)
    plan.in_bytes = in_bytes
    if plan.copy:
        return plan, ""
    plan, reason = _plan_blocking(plan, sbuf_bytes, n_prgs)
    if plan is None:
        return plan, reason
    band, _ = plan_band(N, C, H, W, Ho, Wo, mode, use_corners, sf_h, sf_w, elem_bytes, sbuf_bytes, n_prgs, in_bytes)
    return _choose_plan(plan, band, sbuf_bytes, n_prgs)


def _choose_plan(poly, band, sbuf_bytes: int, n_prgs: int):
    """
    (plan, ""): the fastest by the time models of a polyphase plan (or None) and the banded plan (or None) of one call,
    or its small-plane plan (from the banded plan's operator rows). Matmul plans must beat the polyphase estimate by
    _BAND_PREFERENCE (its ranking error); among matmul plans the lower estimate wins.
    """
    best = poly
    best_ns = 0.0
    matmul_bar = 0.0
    if poly is not None:
        best_ns = estimate_poly_ns(poly, n_prgs)
        matmul_bar = _BAND_PREFERENCE * best_ns
    candidates = []
    if band is not None:
        candidates.append(band)
        kron = plan_kron(band, sbuf_bytes)
        if kron is not None:
            candidates.append(kron)
    for cand_idx in range(len(candidates)):
        cand = candidates[cand_idx]
        if cand.kron:
            t = estimate_kron_ns(cand)
        else:
            t = estimate_band_ns(cand)
        if best is None or (poly is not None and best is poly and t < matmul_bar) or (best is not poly and t < best_ns):
            best = cand
            best_ns = t
    return best, ""


def _plan_blocking(plan: Plan, sbuf_bytes: int, n_prgs: int):
    """Pass order, column chunks, rows per partition and buffer count of a plan, then its tiles."""
    h_axis = plan.h_axis
    w_axis = plan.w_axis
    budget = SBUF_SHARE * sbuf_bytes
    # column chunk: the whole width while one period of rows fits two buffer sets, else as many periods as do
    # (narrower chunks measured slower: each step's fixed costs and halo columns grow)
    Gw = w_axis.K
    ok = False
    for _ in range(_MAX_HALVINGS):
        if not ok:
            fits = _MIN_BUFFER_SETS * plan.set_bytes(1, Gw) <= budget
            plan.order = "wh"
            fits = fits and _MIN_BUFFER_SETS * plan.set_bytes(1, Gw) <= budget
            plan.order = "hw"
            if fits and plan.cols_in(Gw) <= _MAX_FREE and w_axis.p * Gw <= _MAX_FREE:
                ok = True
            elif Gw > 1:
                Gw = div_ceil(Gw, 2)
    if not ok:
        return None, (
            f"one period of rows of W = {plan.W} -> Wo = {plan.Wo} does not fit {_MIN_BUFFER_SETS} buffer sets in "
            f"{int(budget)} bytes of SBUF per partition"
        )
    n_chunks = div_ceil(w_axis.K, Gw)
    # pass order and rows per partition: the fewest-time pair (see _estimate_ns) among the period counts that fit
    # two buffer sets
    M = plan.N * plan.C
    orders = ["hw"]
    if not plan.nearest and not h_axis.identity and not w_axis.identity:
        orders = ["hw", "wh"]
    G = 0
    best = 0.0
    best_order = "hw"
    for order_idx in range(len(orders)):
        plan.order = orders[order_idx]
        for g in range(1, h_axis.K + 1):
            fits = _MIN_BUFFER_SETS * plan.set_bytes(g, Gw) <= budget
            fits = fits and plan.rows_in(g) <= _MAX_FREE and h_axis.p * g <= _MAX_FREE
            if fits:
                t = _estimate_ns(plan, M, g, Gw, n_chunks, n_prgs)
                if G == 0 or t < best:
                    G = g
                    best = t
                    best_order = orders[order_idx]
    if G == 0:
        return None, (
            f"one period of H = {plan.H} -> Ho = {plan.Ho} rows by {Gw} periods of columns does not fit "
            f"{_MIN_BUFFER_SETS} buffer sets in {int(budget)} bytes of SBUF per partition"
        )
    plan.order = best_order
    plan.Gw = Gw
    plan.G = G
    plan.chunks = []
    for c in range(n_chunks):
        chunk_start = c * Gw
        plan.chunks.append((chunk_start, min(Gw, w_axis.K - chunk_start)))
    n_top, n_bottom = _edge_blocks(plan, G)
    plan.tiles = plan_tiles(M, h_axis.K, G, n_top, n_bottom)
    plan.block_major = _block_major(M, h_axis.K, G, n_top, n_bottom)
    steps = div_ceil(len(plan.tiles) * n_chunks, n_prgs)
    if steps > MAX_STEPS:
        return None, f"{steps} steps per program pass the unroll budget of {MAX_STEPS}"
    # buffer sets: as many as fit (up to _MAX_BUFFER_SETS), at most one per step
    nbuf = 1
    for set_count in range(2, _MAX_BUFFER_SETS + 1):
        if set_count <= steps and set_count * plan.set_bytes(G, Gw) <= budget:
            nbuf = set_count
    plan.nbuf = nbuf
    return plan, ""


def _estimate_ns(plan: Plan, M: int, G: int, Gw: int, n_chunks: int, n_prgs: int) -> float:
    """
    Time model of a blocking (trn2, measured rates): the steps of a program run pipelined at the pace of their
    slowest resource, plus one step's load and store (pipeline fill and drain) and a fixed cost per step. Both
    engines handle every output of a 2-tap blend (the Scalar Engine the second tap's product, the Vector Engine the
    fused multiply-add); nearest's copies split between them. Engines process all partitions of a step at once, so
    halo rows and empty partitions cost engine time; DMA time follows the bytes moved through SBUF.
    """
    n_blocks = div_ceil(plan.h_axis.K, G)
    planes_per_tile = min(M, P_MAX)
    tiles = div_ceil(M * n_blocks, P_MAX)
    n_top, n_bottom = _edge_blocks(plan, G)
    if _block_major(M, plan.h_axis.K, G, n_top, n_bottom):
        blocks_per_tile = max(1, min(n_blocks, P_MAX // planes_per_tile))
        tiles = div_ceil(M, planes_per_tile) * div_ceil(n_blocks, blocks_per_tile)
    steps = div_ceil(tiles * n_chunks, n_prgs)
    if plan.nearest:
        eng = plan.h_axis.p * G * plan.w_axis.p * Gw * _COPY_NS / 2.0
    else:
        eng = plan.pass_elems(plan.order, G, Gw) * _VEC_NS
    parts = div_ceil(M * div_ceil(plan.h_axis.K, G), tiles)
    if parts > P_MAX:
        parts = P_MAX
    io = plan.rows_in(G) * plan.cols_in(Gw) * plan.in_bytes + plan.h_axis.p * G * plan.w_axis.p * Gw * plan.elem_bytes
    dma = parts * io / _DMA_BYTES_PER_NS
    pace = eng
    if dma > pace:
        pace = dma
    return steps * (pace + _STEP_NS) + dma


def _edge_blocks(plan: Plan, G: int) -> tuple[int, int]:
    """
    (first, last): how many leading and trailing blocks of G periods have windows that reach past the plane's first
    or last row (and so load clamped rows). A long tap window (bicubic) can make several blocks clamp; the last block
    always counts (it may be partial).
    """
    h_axis = plan.h_axis
    n_blocks = div_ceil(h_axis.K, G)
    if plan.selected:
        return 0, 1
    first = 0
    for block in range(n_blocks):
        if h_axis.q * block * G + h_axis.lo < 0:
            first = block + 1
    last = 1
    for block in range(n_blocks - 1):
        if h_axis.q * (block * G + G - 1) + h_axis.hi > plan.H - 1:
            last = max(last, n_blocks - block)
    if first + last > n_blocks:
        first = n_blocks - last
    return first, last


def _block_major(M: int, K: int, G: int, n_top: int, n_bottom: int) -> bool:
    """
    Whether plan_tiles lays the units out block-major: when that makes fewer groups (one per block of each tile)
    than plane-major (per plane of each tile, a group per edge block and one for its interior blocks).
    """
    block_total = div_ceil(K, G)
    planes_per_tile = min(M, P_MAX)
    groups_bm = div_ceil(M, planes_per_tile) * block_total
    groups_pm = (n_top + n_bottom + 1) * (M + div_ceil(M * block_total, P_MAX))
    return groups_bm <= groups_pm


def plan_tiles(M: int, K: int, G: int, n_top: int = 1, n_bottom: int = 1) -> list:
    """
    Tiles of the units (plane m < M, block b < block_total of G periods each): block-major (partition = block-local
    index * planes + plane-local index: one group per block, every partition of a group in the same rows of its plane)
    when that makes fewer groups, else plane-major (consecutive units: per plane a group for each of its n_top first and
    n_bottom last blocks, whose windows clamp differently, and one for its interior blocks).
    """
    block_total = div_ceil(K, G)
    planes_per_tile = min(M, P_MAX)
    blocks_per_tile = max(1, min(block_total, P_MAX // planes_per_tile))
    units = M * block_total
    tiles = []
    if _block_major(M, K, G, n_top, n_bottom):
        for plane_tile_start in range(0, M, planes_per_tile):
            plane_count = min(planes_per_tile, M - plane_tile_start)
            for block_tile_start in range(0, block_total, blocks_per_tile):
                block_count = min(blocks_per_tile, block_total - block_tile_start)
                groups = []
                for block_idx in range(block_count):
                    period_start = (block_tile_start + block_idx) * G
                    groups.append(
                        Group(
                            block_idx * plane_count,
                            plane_count,
                            plane_tile_start,
                            1,
                            period_start,
                            0,
                            min(G, K - period_start),
                        )
                    )
                tiles.append(Tile(block_count * plane_count, groups))
        return tiles
    for unit_start in range(0, units, P_MAX):
        unit_end = min(units, unit_start + P_MAX)
        groups = []
        plane_idx = unit_start // block_total
        for _ in range(P_MAX + 1):
            unit_lo = max(unit_start, plane_idx * block_total)
            unit_hi = min(unit_end, (plane_idx + 1) * block_total)
            if unit_lo < unit_hi:
                block_lo = unit_lo - plane_idx * block_total
                block_hi = unit_hi - plane_idx * block_total
                # each clamping edge block alone, the interior blocks together (each group one edge class)
                cuts = [block_lo]
                for block in range(block_lo + 1, block_hi):
                    if block <= n_top or block >= block_total - n_bottom:
                        cuts.append(block)
                cuts.append(block_hi)
                for cut_idx in range(len(cuts) - 1):
                    cut_lo = cuts[cut_idx]
                    cut_hi = cuts[cut_idx + 1]
                    period_count = G
                    if cut_hi == block_total:
                        period_count = K - (block_total - 1) * G
                    groups.append(
                        Group(
                            plane_idx * block_total + cut_lo - unit_start,
                            cut_hi - cut_lo,
                            plane_idx,
                            0,
                            cut_lo * G,
                            G,
                            period_count,
                        )
                    )
            plane_idx = plane_idx + 1
        tiles.append(Tile(unit_end - unit_start, groups))
    return tiles


def dge_pieces(count: int) -> list:
    """
    [(first, count)]: the pieces of one hardware-DGE DMA over count partitions. The hardware DGE splits a DMA's
    partitions evenly over the largest number of DGE_ENGINES DMA engines that divides their count (measured on trn2:
    128 partitions take all 16 engines, 27 take 9, a prime 127 or 113 takes one, which then moves the whole DMA). A
    count above DGE_ENGINES that is not a multiple of it is cut into its largest multiple of DGE_ENGINES (all engines)
    and the rest (one partition per engine).
    """
    rest = count % DGE_ENGINES
    if count <= DGE_ENGINES or rest == 0:
        return [(0, count)]
    return [(0, count - rest), (count - rest, rest)]


# ----------------------------------------------------------------------------------------------------------------
# banded operator: axes whose taps have no short period


class BandAxis(nl.NKIObject):
    """
    PyTorch's operator of one axis as banded blocks: rows[o] = ([input indices], [weights]) of output o; chunks =
    [(first output, outputs, first input, inputs)], consecutive outputs whose inputs span at most P_MAX.
    """

    def __init__(self, n_in: int, n_out: int, rows: list, chunks: list):
        self.n_in = n_in
        self.n_out = n_out
        self.rows = rows
        self.chunks = chunks


class BandPlan(nl.NKIObject):
    """
    A call on the banded path: per plane, out = MH^T x MW on the Tensor Engine, by output chunks. planes_per_load
    planes share each input and output DMA, pack planes each pair of matmuls.
    """

    def __init__(
        self, N: int, C: int, H: int, W: int, Ho: int, Wo: int, h: BandAxis, w: BandAxis, elem_bytes: int, n_prgs: int
    ):
        self.N = N
        self.C = C
        self.H = H
        self.W = W
        self.Ho = Ho
        self.Wo = Wo
        self.h = h
        self.w = w
        self.elem_bytes = elem_bytes  # bytes per output element
        self.in_bytes = elem_bytes  # bytes per input element (a 5-D call's fp32 intermediate differs)
        self.n_prgs = n_prgs
        self.planes_per_load = 1
        # planes per matmul pair when both axes are one chunk: the first pass's stationary holds pack planes side by
        # side (pack * W <= P_MAX), the second pass's moving operator is block-diagonal (pack * Wo <= BAND_W_OUT)
        self.pack = 1
        if len(w.chunks) == 1 and w.chunks[0][2] == 0 and w.chunks[0][3] == W:
            self.pack = max(1, min(P_MAX // W, BAND_W_OUT // Wo))
        self.banded = True
        self.kron = False  # the small-plane path (KronPlan)
        self.volumetric = False
        self.copy = False

    def set_bytes(self, planes: int) -> int:
        """SBUF bytes per partition of one input and output buffer set for planes planes."""
        b = planes * self.W * self.in_bytes + planes * self.Wo * self.elem_bytes
        if self.in_bytes != _FP32_BYTES:
            b = b + planes * self.W * _FP32_BYTES
        return b

    def matrix_bytes(self) -> int:
        """SBUF bytes per partition of the resident operators (H blocks P_MAX wide, W blocks BAND_W_OUT wide)."""
        return (len(self.h.chunks) * P_MAX + len(self.w.chunks) * BAND_W_OUT) * _FP32_BYTES


def _torch_rows(n_in: int, n_out: int, mode: str, align_corners: bool, scale_factor: Optional[float]) -> list:
    """PyTorch's operator rows of an axis without zero weights, duplicate indices merged: [([indices], [weights])]."""
    rows = []
    for out_idx in range(n_out):
        idx, wts, _ = torch_row(n_in, n_out, mode, align_corners, scale_factor, out_idx, False)
        keep_idx = []
        keep_wts = []
        for tap_idx in range(len(idx)):
            if wts[tap_idx] != 0.0:
                _row_dict_add(keep_idx, keep_wts, idx[tap_idx], wts[tap_idx])
        rows.append((keep_idx, keep_wts))
    return rows


def _transposed_rows(rows: list, n_in: int) -> list:
    """The rows of an operator's transpose: for each input index, the outputs that read it with their weights."""
    t_idx = []
    t_wts = []
    for _ in range(n_in):
        t_idx.append([])
        t_wts.append([])
    for out_idx in range(len(rows)):
        idx, wts = rows[out_idx]
        for tap_idx in range(len(idx)):
            t_idx[idx[tap_idx]].append(out_idx)
            t_wts[idx[tap_idx]].append(wts[tap_idx])
    t_rows = []
    for i in range(n_in):
        t_rows.append((t_idx[i], t_wts[i]))
    return t_rows


def _chunk_rows(rows: list, n_in: int, max_out: int):
    """(BandAxis, "") or (None, reason): operator rows cut greedily into chunks of at most max_out outputs whose
    inputs span at most P_MAX."""
    n_out = len(rows)
    chunks = []
    o_start = 0
    lo = 0
    hi = 0
    for out_idx in range(n_out):
        keep_idx = rows[out_idx][0]
        if len(keep_idx) == 0:
            # an input no output reads (a backward row): any span works, use the previous one
            row_lo = lo
            row_hi = lo
        else:
            row_lo = keep_idx[0]
            row_hi = keep_idx[0]
            for tap_idx in range(len(keep_idx)):
                row_lo = min(row_lo, keep_idx[tap_idx])
                row_hi = max(row_hi, keep_idx[tap_idx])
        if row_hi - row_lo + 1 > P_MAX:
            return (
                None,
                f"axis {n_in} -> {n_out}: output {out_idx} reads {row_hi - row_lo + 1} inputs (more than {P_MAX})",
            )
        if out_idx == o_start:
            lo = row_lo
            hi = row_hi
        elif out_idx - o_start + 1 > max_out or max(hi, row_hi) - min(lo, row_lo) + 1 > P_MAX:
            chunks.append((o_start, out_idx - o_start, lo, hi - lo + 1))
            o_start = out_idx
            lo = row_lo
            hi = row_hi
        else:
            lo = min(lo, row_lo)
            hi = max(hi, row_hi)
    chunks.append((o_start, n_out - o_start, lo, hi - lo + 1))
    return BandAxis(n_in, n_out, rows, chunks), ""


def _band_axis(n_in: int, n_out: int, mode: str, align_corners: bool, scale_factor: Optional[float], max_out: int):
    """(BandAxis, "") or (None, reason): PyTorch's rows of an axis in chunks (see _chunk_rows)."""
    return _chunk_rows(_torch_rows(n_in, n_out, mode, align_corners, scale_factor), n_in, max_out)


def plan_band(
    N: int,
    C: int,
    H: int,
    W: int,
    Ho: int,
    Wo: int,
    mode: str,
    align_corners: bool,
    sf_h: Optional[float],
    sf_w: Optional[float],
    elem_bytes: int,
    sbuf_bytes: int,
    n_prgs: int,
    in_bytes: int = 0,
):
    """
    (BandPlan, "") or (None, reason): the banded path's chunks, planes per DMA (as many as fit two buffer sets next to
    the resident operators, at most a program's planes) and its limits.
    """
    h, reason = _band_axis(H, Ho, mode, align_corners, sf_h, P_MAX)
    if h is None:
        return None, "H " + reason
    w, reason = _band_axis(W, Wo, mode, align_corners, sf_w, BAND_W_OUT)
    if w is None:
        return None, "W " + reason
    plan = BandPlan(N, C, H, W, Ho, Wo, h, w, elem_bytes, n_prgs)
    if in_bytes > 0:
        plan.in_bytes = in_bytes
    return _fit_band(plan, sbuf_bytes)


def _fit_band(plan: BandPlan, sbuf_bytes: int):
    """(plan, "") or (None, reason): planes per load of a banded plan, as many as fit, and its limits."""
    N, C, H, W, Ho, Wo = plan.N, plan.C, plan.H, plan.W, plan.Ho, plan.Wo
    h = plan.h
    w = plan.w
    n_prgs = plan.n_prgs
    budget = SBUF_SHARE * sbuf_bytes
    if plan.matrix_bytes() > _BAND_MATRIX_SHARE * budget:
        return None, (
            f"banded operators of {H} -> {Ho} and {W} -> {Wo} need {plan.matrix_bytes()} bytes of SBUF per partition, "
            f"more than {int(_BAND_MATRIX_SHARE * budget)}"
        )
    planes = div_ceil(N * C, n_prgs)
    per_load = 0
    for count in range(1, planes + 1):
        if plan.matrix_bytes() + _MIN_BUFFER_SETS * plan.set_bytes(count) <= budget and count * W <= _MAX_FREE:
            if count * Wo <= _MAX_FREE:
                per_load = count
    if per_load == 0:
        return None, f"one plane's rows of W = {W} -> Wo = {Wo} do not fit {_MIN_BUFFER_SETS} buffer sets in SBUF"
    # at least _BAND_MIN_LOADS loads per program, so that loads, matmuls and stores overlap; whole packs per load
    per_load = min(per_load, max(plan.pack, div_ceil(div_ceil(planes, _BAND_MIN_LOADS), plan.pack) * plan.pack))
    plan.planes_per_load = per_load
    matmuls = 2 * div_ceil(planes, plan.pack) * len(h.chunks) * len(w.chunks)
    if matmuls > _MAX_BAND_MATMULS:
        return None, f"{matmuls} banded matmuls per program pass the unroll budget of {_MAX_BAND_MATMULS}"
    return plan, ""


def estimate_band_ns(plan: BandPlan) -> float:
    """
    Time model of a banded plan: per program, the Tensor Engine's two fp32 matmuls per (plane pack, H chunk, W chunk)
    against the DMA of its input and output bytes; the slower of the two, with one load and store of fill and drain.
    """
    planes = div_ceil(plan.N * plan.C, plan.n_prgs)
    cols = 0
    for h_idx in range(len(plan.h.chunks)):
        for w_idx in range(len(plan.w.chunks)):
            ho = plan.h.chunks[h_idx][1]
            wo = plan.w.chunks[w_idx][1]
            cols = cols + ho + _PE_FIXED_COLS + plan.pack * wo + _PE_FIXED_COLS
    pe = div_ceil(planes, plan.pack) * cols * _PE_NS_PER_COL
    io = planes * (plan.H * plan.W * plan.in_bytes + plan.Ho * plan.Wo * plan.elem_bytes) / _DMA_BYTES_PER_NS
    pace = pe
    if io > pace:
        pace = io
    return pace + io / _BAND_MIN_LOADS


def estimate_poly_ns(plan: Plan, n_prgs: int) -> float:
    """Time model of a polyphase plan's chosen blocking (see _estimate_ns)."""
    return _estimate_ns(plan, plan.N * plan.C, plan.G, plan.Gw, len(plan.chunks), n_prgs)


class KronPlan(nl.NKIObject):
    """
    A call on the small-plane path: every input plane has at most P_MAX elements, so out[m, :] = x[m, :] K for the
    whole-plane operator K = kron(MH^T, MW^T) [H W, Ho Wo] in one contraction. Planes go on the output partitions,
    P_MAX per tile: the tile's rows are transposed on the Tensor Engine (against an identity), then multiplied by K in
    chunks of BAND_W_OUT columns; each plane's output is one contiguous run.
    """

    def __init__(self, band: BandPlan):
        self.N = band.N
        self.C = band.C
        self.H = band.H
        self.W = band.W
        self.Ho = band.Ho
        self.Wo = band.Wo
        self.h = band.h
        self.w = band.w
        self.elem_bytes = band.elem_bytes
        self.in_bytes = band.in_bytes
        self.n_prgs = band.n_prgs
        self.banded = True
        self.kron = True
        self.volumetric = False
        self.copy = False
        self.nearest = False


def plan_kron(band: BandPlan, sbuf_bytes: int):
    """The small-plane plan of a banded call, or None when a plane has more than P_MAX inputs, more than
    KRON_MAX_COLS outputs, or the program passes the matmul budget."""
    HW = band.H * band.W
    HoWo = band.Ho * band.Wo
    if HW > P_MAX or HoWo > KRON_MAX_COLS:
        return None
    # the resident operator, two output tiles and two input tiles (fp32 copies of 16-bit inputs)
    need = HoWo * _FP32_BYTES + _MIN_BUFFER_SETS * (HoWo * band.elem_bytes + HW * (band.in_bytes + _FP32_BYTES))
    need = need + P_MAX * _FP32_BYTES * 2  # identity and the transposed tile
    if need > SBUF_SHARE * sbuf_bytes:
        return None
    tiles = div_ceil(div_ceil(band.N * band.C, P_MAX), band.n_prgs)
    if tiles * (1 + div_ceil(HoWo, BAND_W_OUT)) > _MAX_BAND_MATMULS:
        return None
    return KronPlan(band)


def estimate_kron_ns(plan: KronPlan) -> float:
    """
    Time model of a small-plane plan: per program, the Tensor Engine's transpose and operator matmuls per tile of
    P_MAX planes, the PSUM evictions (split between the Vector and Scalar Engines), and the DMA of the input and output
    bytes; the slowest, plus one tile's DMA of fill and drain.
    """
    M = plan.N * plan.C
    tiles = div_ceil(div_ceil(M, P_MAX), plan.n_prgs)
    HoWo = plan.Ho * plan.Wo
    chunks = div_ceil(HoWo, BAND_W_OUT)
    pe = tiles * (P_MAX + _PE_FIXED_COLS + HoWo + chunks * _PE_FIXED_COLS) * _PE_NS_PER_COL
    eng = tiles * HoWo * _VEC_NS / 2.0
    planes = div_ceil(M, plan.n_prgs)
    io = planes * (plan.H * plan.W * plan.in_bytes + HoWo * plan.elem_bytes) / _DMA_BYTES_PER_NS
    pace = pe
    if eng > pace:
        pace = eng
    if io > pace:
        pace = io
    return pace + io / tiles + _STEP_NS


def plan_backward(
    input_shape: tuple,
    grad_shape: tuple,
    size: Optional[int | tuple],
    scale_factor: Optional[float | tuple],
    mode: str,
    align_corners: Optional[bool],
    recompute_scale_factor: Optional[bool],
    elem_bytes: int,
    sbuf_bytes: int,
    n_prgs: int,
    antialias: bool = False,
):
    """
    (plan, "") or (None, reason): the backward of interpolate(input of input_shape, ...) for a grad_output of
    grad_shape. grad_input = MH grad_output MW^T with the transposed operators (rows of input indices over the outputs
    that read them), so no scatter: see _plan_backward_2d; 5-D input runs the two stages of the forward call in
    reverse, each as its backward.
    """
    sizes, scale_factors, use_corners, reason = _resolve_call(
        input_shape, size, scale_factor, mode, align_corners, recompute_scale_factor, antialias
    )
    if sizes is None:
        return None, reason
    mode = internal_mode(mode, antialias)
    if len(input_shape) == 5:
        out_shape = (input_shape[0], input_shape[1]) + tuple(sizes)
        if tuple(grad_shape) != out_shape:
            return None, f"grad_output shape {tuple(grad_shape)} must be the forward output shape {out_shape}"
        return _plan_volume(
            tuple(input_shape), sizes, scale_factors, mode, use_corners, elem_bytes, sbuf_bytes, n_prgs, True
        )
    N = input_shape[0]
    C = input_shape[1]
    H = 1
    Ho = 1
    sf_h = None
    sf_w = None
    if len(input_shape) == 3:
        W = input_shape[2]
        Wo = sizes[0]
        out_shape = (N, C, Wo)
        if scale_factors is not None:
            sf_w = scale_factors[0]
    else:
        H = input_shape[2]
        W = input_shape[3]
        Ho = sizes[0]
        Wo = sizes[1]
        out_shape = (N, C, Ho, Wo)
        if scale_factors is not None:
            sf_h = scale_factors[0]
            sf_w = scale_factors[1]
    if tuple(grad_shape) != out_shape:
        return None, f"grad_output shape {tuple(grad_shape)} must be the forward output shape {out_shape}"
    return _plan_backward_2d(
        N, C, H, W, Ho, Wo, mode, use_corners, sf_h, sf_w, elem_bytes, elem_bytes, sbuf_bytes, n_prgs
    )


def _transposed_axis(n_in: int, n_out: int, mode: str, align_corners: bool, scale_factor: Optional[float]):
    """
    (AxisPlan or None, transposed rows): the backward of a forward axis n_in -> n_out as a polyphase axis over
    n_out gradients. A forward period of p outputs per q inputs transposes to q outputs per p inputs; the template is
    a middle period of the transposed rows, checked against every row with clamped taps as plan_axis checks the
    forward taps. None when the forward axis has no period, an input is read by no output, or the edge rows differ
    from the clamped template (bilinear 4x: its clamped forward edge outputs pile onto input 0).
    """
    rows = _transposed_rows(_torch_rows(n_in, n_out, mode, align_corners, scale_factor), n_in)
    if n_out == n_in and _equal_size_is_identity(mode):
        return AxisPlan(n_out, n_in, 1, 1, [[(0, 1.0)]], True), rows
    p_fwd, q_fwd = _axis_period(n_in, n_out, mode, align_corners, scale_factor)
    if p_fwd == 0 or q_fwd > _MAX_PHASES:
        return None, rows
    p = q_fwd
    q = p_fwd
    full = n_in // p
    if full == 0:
        return None, rows
    middle = (full - 1) // 2
    taps = []
    for phase in range(p):
        idx, wts = rows[p * middle + phase]
        if len(idx) == 0 or len(idx) > _MAX_TAPS:
            return None, rows
        row = []
        for tap_idx in range(len(idx)):
            row.append((idx[tap_idx] - q * middle, wts[tap_idx]))
        taps.append(row)
    for in_idx in range(n_in):
        period_idx, phase = divmod(in_idx, p)
        plan_idx = []
        plan_wts = []
        for tap_idx in range(len(taps[phase])):
            o = q * period_idx + taps[phase][tap_idx][0]
            if o < 0:
                o = 0
            if o > n_out - 1:
                o = n_out - 1
            _row_dict_add(plan_idx, plan_wts, o, taps[phase][tap_idx][1])
        ref_idx, ref_wts = rows[in_idx]
        for tap_idx in range(len(ref_idx)):
            _row_dict_add(plan_idx, plan_wts, ref_idx[tap_idx], -ref_wts[tap_idx])
        # the forward weights drift by PyTorch's float32 rounding of coordinates near in_idx
        mag = float(in_idx)
        if mag < 1.0:
            mag = 1.0
        tol = _WEIGHT_ULPS * mag * _POW2[_POW2_BIAS - _F32_MANTISSA_BITS]
        for tap_idx in range(len(plan_idx)):
            if _abs(plan_wts[tap_idx]) > tol:
                return None, rows
    return AxisPlan(n_out, n_in, p, q, taps, False), rows


def _plan_backward_2d(
    N: int,
    C: int,
    H: int,
    W: int,
    Ho: int,
    Wo: int,
    mode: str,
    use_corners: bool,
    sf_h: Optional[float],
    sf_w: Optional[float],
    elem_bytes: int,
    in_bytes: int,
    sbuf_bytes: int,
    n_prgs: int,
):
    """
    (Plan or BandPlan, "") or (None, reason): the backward of the forward resize H x W -> Ho x Wo of N * C planes, from
    gradients Ho x Wo to H x W. Both transposed axes periodic: the polyphase plan, unless the banded plan's estimate is
    well below it (as for the forward); otherwise the banded plan of the transposed operators.
    """
    h_axis, h_rows = _transposed_axis(H, Ho, mode, use_corners, sf_h)
    w_axis, w_rows = _transposed_axis(W, Wo, mode, use_corners, sf_w)
    h, reason = _chunk_rows(h_rows, Ho, P_MAX)
    if h is None:
        return None, "H backward " + reason
    w, reason = _chunk_rows(w_rows, Wo, BAND_W_OUT)
    if w is None:
        return None, "W backward " + reason
    band_plan = BandPlan(N, C, Ho, Wo, H, W, h, w, elem_bytes, n_prgs)
    band_plan.in_bytes = in_bytes
    band, band_reason = _fit_band(band_plan, sbuf_bytes)
    plan = None
    if h_axis is not None and w_axis is not None:
        # the transposed blends sum several gradients per output, as the linear modes' blends do
        plan = Plan(N, C, Ho, Wo, H, W, "linear", h_axis, w_axis, elem_bytes)
        plan.in_bytes = in_bytes
        if plan.copy:
            return plan, ""
        plan, _ = _plan_blocking(plan, sbuf_bytes, n_prgs)
    if plan is None and band is None:
        return None, band_reason
    return _choose_plan(plan, band, sbuf_bytes, n_prgs)


# ----------------------------------------------------------------------------------------------------------------
# 5-D input: two separable stages


class Stage(nl.NKIObject):
    """
    One stage of a 5-D call: plan (Plan or BandPlan) over a [planes, rows, cols] view of its source and destination
    (each the call's input, its output or the fp32 intermediate).
    """

    def __init__(self, plan, src: str, dst: str):
        self.plan = plan
        self.src = src  # "input" or "mid"
        self.dst = dst  # "output" or "mid"


class VolumePlan(nl.NKIObject):
    """
    A 5-D call [N, C, D, H, W] -> [N, C, Do, Ho, Wo]: the (H, W) resize of N C D planes and the D resize of N C planes
    of D rows by H W (or Ho Wo) columns, in the order that keeps the fp32 intermediate smaller, through shared HBM; an
    identity stage is dropped.
    """

    def __init__(self, shape: tuple, out_shape: tuple, stages: list, mid_shape: tuple):
        self.shape = shape
        self.out_shape = out_shape
        self.stages = stages
        self.mid_shape = mid_shape  # (planes, rows, cols) of the intermediate, or () with one stage
        self.volumetric = True
        self.banded = False
        self.copy = len(stages) == 0


def _plan_volume(
    shape: tuple,
    sizes: tuple,
    scale_factors: Optional[tuple],
    mode: str,
    use_corners: bool,
    elem_bytes: int,
    sbuf_bytes: int,
    n_prgs: int,
    backward: bool = False,
):
    """
    (VolumePlan, "") or (None, reason): a 5-D call [N, C, D, H, W] -> sizes (Do, Ho, Wo) as an (H, W) stage and a D
    stage (see VolumePlan); backward: the backward of that call, from gradients [N, C, Do, Ho, Wo] to [N, C, D, H, W],
    with backward plans of the stages (the transposed resize of each).
    """
    N, C, D, H, W = shape
    Do, Ho, Wo = sizes
    sf_d = None
    sf_h = None
    sf_w = None
    if scale_factors is not None:
        sf_d, sf_h, sf_w = scale_factors
    # the per-axis taps of trilinear are linear ones
    axis_mode = mode
    if mode == "trilinear":
        axis_mode = "linear"
    # the stages map source sizes to target sizes: the forward call's, or their reverse for the backward
    src_sizes = (D, H, W)
    dst_sizes = (Do, Ho, Wo)
    if backward:
        src_sizes = (Do, Ho, Wo)
        dst_sizes = (D, H, W)
    sD, sH, sW = src_sizes
    tD, tH, tW = dst_sizes
    hw_identity = sH == tH and sW == tW and _equal_size_is_identity(mode)
    d_identity = sD == tD and _equal_size_is_identity(mode)
    hw_first = N * C * sD * tH * tW <= N * C * tD * sH * sW
    stages = []
    mid_shape = ()
    for stage_idx in range(2):
        do_hw = (stage_idx == 0) == hw_first
        if do_hw and hw_identity:
            continue
        if not do_hw and d_identity:
            continue
        stages.append(do_hw)
    plans = []
    for stage_idx in range(len(stages)):
        do_hw = stages[stage_idx]
        first = stage_idx == 0
        # the stage's source sizes: the call's source, or the intermediate after the other stage
        src_d = sD
        src_h = sH
        src_w = sW
        if not first:
            if hw_first:
                src_h = tH
                src_w = tW
            else:
                src_d = tD
        in_bytes = elem_bytes
        if not first:
            in_bytes = _FP32_BYTES
        out_bytes = elem_bytes
        if first and len(stages) == 2:
            out_bytes = _FP32_BYTES  # the first of two stages writes the fp32 intermediate
        if do_hw:
            plan, reason = _volume_stage(
                N * C * src_d,
                src_h,
                src_w,
                tH,
                tW,
                axis_mode,
                use_corners,
                sf_h,
                sf_w,
                out_bytes,
                in_bytes,
                sbuf_bytes,
                n_prgs,
                backward,
            )
        else:
            cols = src_h * src_w
            plan, reason = _volume_stage(
                N * C,
                src_d,
                cols,
                tD,
                cols,
                axis_mode,
                use_corners,
                sf_d,
                None,
                out_bytes,
                in_bytes,
                sbuf_bytes,
                n_prgs,
                backward,
            )
        if plan is None:
            return None, ("(H, W) stage: " if do_hw else "D stage: ") + reason
        src = "input"
        if not first:
            src = "mid"
        dst = "output"
        if first and len(stages) == 2:
            dst = "mid"
        plans.append(Stage(plan, src, dst))
    if len(plans) == 2:
        if hw_first:
            mid_shape = (N * C * sD, tH, tW)
        else:
            mid_shape = (N * C, tD, sH * sW)
    return VolumePlan((N, C, sD, sH, sW), (N, C, tD, tH, tW), plans, mid_shape), ""


def _volume_stage(
    planes: int,
    rows_in: int,
    cols_in: int,
    rows_out: int,
    cols_out: int,
    mode: str,
    use_corners: bool,
    sf_rows: Optional[float],
    sf_cols: Optional[float],
    out_bytes: int,
    in_bytes: int,
    sbuf_bytes: int,
    n_prgs: int,
    backward: bool,
):
    """
    The 2-D plan of one 5-D stage from [planes, rows_in, cols_in] to [planes, rows_out, cols_out]: the forward resize,
    or the backward of the forward resize rows_out x cols_out -> rows_in x cols_in (the scale factors are the forward
    call's).
    """
    if backward:
        return _plan_backward_2d(
            planes,
            1,
            rows_out,
            cols_out,
            rows_in,
            cols_in,
            mode,
            use_corners,
            sf_rows,
            sf_cols,
            out_bytes,
            in_bytes,
            sbuf_bytes,
            n_prgs,
        )
    return _plan_2d(
        planes,
        1,
        rows_in,
        cols_in,
        rows_out,
        cols_out,
        mode,
        use_corners,
        sf_rows,
        sf_cols,
        out_bytes,
        in_bytes,
        sbuf_bytes,
        n_prgs,
    )


def plan_copy(planes: int, H: int, W: int, elem_bytes: int) -> Plan:
    """The plan of a copy of planes planes H x W (both axes identity)."""
    identity_h = AxisPlan(H, H, 1, 1, [[(0, 1.0)]], True)
    identity_w = AxisPlan(W, W, 1, 1, [[(0, 1.0)]], True)
    return Plan(planes, 1, H, W, H, W, "nearest", identity_h, identity_w, elem_bytes)


# ----------------------------------------------------------------------------------------------------------------
# fused epilogue and output slice

ACTIVATIONS = ("none", "relu", "sigmoid", "tanh", "silu", "gelu")
MAX_BIAS_CHANNELS = 8192  # channels of a per-channel bias on the banded path (a resident [P_MAX, C] fp32 table)


class Epilogue(nl.NKIObject):
    """
    out = activation(out_scale * resized + bias[channel]), written to channels channel_offset .. + C of an output of
    total_channels channels (total_channels = C and channel_offset = 0 without an out tensor).
    """

    def __init__(self, out_scale: float, has_bias: bool, activation: str, total_channels: int, channel_offset: int):
        self.out_scale = out_scale
        self.has_bias = has_bias
        self.activation = activation
        self.total_channels = total_channels
        self.channel_offset = channel_offset
        # whether the resized values need an instruction of their own (a slice alone is only store addressing)
        self.compute = out_scale != 1.0 or has_bias or activation != "none"

    def out_plane(self, plane: int, C: int) -> int:
        """The output plane (of N * total_channels) of input plane plane = n * C + c."""
        return (plane // C) * self.total_channels + self.channel_offset + plane % C

    def plane_runs(self, plane_start: int, count: int, C: int) -> list:
        """[(first plane, planes)]: planes plane_start .. + count - 1 cut where their output planes stop being
        consecutive (at every batch boundary of a slice)."""
        runs = []
        start = plane_start
        end = plane_start + count
        for _ in range(count):
            if start < end:
                stop = end
                if self.total_channels != C:
                    stop = min(end, (start // C + 1) * C)
                runs.append((start, stop - start))
                start = stop
        return runs


def plan_fused_call(
    shape: tuple,
    size: Optional[int | tuple],
    scale_factor: Optional[float | tuple],
    mode: str,
    align_corners: Optional[bool],
    recompute_scale_factor: Optional[bool],
    antialias: bool,
    elem_bytes: int,
    sbuf_bytes: int,
    n_prgs: int,
    out_scale: float = 1.0,
    bias_shape: Optional[tuple] = None,
    activation: str = "none",
    out_shape: Optional[tuple] = None,
    out_channel_offset: int = 0,
):
    """
    (plan, Epilogue, "") or (None, None, reason): plan_call with the fused epilogue (out_scale, a per-channel bias of
    shape (C,), activation) and the output slice (channels out_channel_offset .. + C of out_shape [N, total, *output
    size]) checked. 3-D and 4-D input only. A call whose axes are both identity runs as a tiled nearest plan when it
    computes (the epilogue needs the values in SBUF); a banded plan keeps the bias table out of its SBUF budget.
    """
    if activation not in ACTIVATIONS:
        return None, None, f"activation must be one of {ACTIVATIONS}, got {activation}"
    shape = tuple(shape)
    rank = len(shape)
    C = 0
    if rank >= 2:
        C = shape[1]
    total = C
    if out_shape is not None:
        if len(out_shape) != rank or out_shape[0] != shape[0]:
            return None, None, f"out shape {tuple(out_shape)} must be (N, channels, *output size) of input {shape}"
        total = out_shape[1]
        if out_channel_offset < 0 or out_channel_offset + C > total:
            return (
                None,
                None,
                (f"channels {out_channel_offset} .. {out_channel_offset + C} do not fit the out tensor's {total}"),
            )
    elif out_channel_offset != 0:
        return None, None, f"out_channel_offset = {out_channel_offset} needs an out tensor"
    if bias_shape is not None and tuple(bias_shape) != (C,):
        return None, None, f"bias shape {tuple(bias_shape)} must be (C,) = ({C},)"
    epilogue = Epilogue(float(out_scale), bias_shape is not None, activation, total, out_channel_offset)
    if (epilogue.compute or out_shape is not None) and rank == 5:
        return None, None, "the fused epilogue and the output slice support 3-D and 4-D input only"
    args = (shape, size, scale_factor, mode, align_corners, recompute_scale_factor, antialias, elem_bytes)
    plan, reason = plan_call(*args, sbuf_bytes, n_prgs)
    if plan is not None and plan.banded and not plan.kron and epilogue.has_bias:
        if C > MAX_BIAS_CHANNELS:
            return None, None, f"a bias of C = {C} channels on the banded path (at most {MAX_BIAS_CHANNELS})"
        # the resident bias table [P_MAX, C] fp32 comes out of the budget
        plan, reason = plan_call(*args, sbuf_bytes - int(C * _FP32_BYTES / SBUF_SHARE) - 1, n_prgs)
    if plan is None:
        return None, None, reason
    if plan.volumetric:
        return plan, epilogue, ""
    out_size = (plan.Ho, plan.Wo)
    if rank == 3:
        out_size = (plan.Wo,)
    if out_shape is not None and tuple(out_shape[2:]) != out_size:
        return None, None, f"out shape {tuple(out_shape)} must have the output size {out_size}"
    if plan.copy and epilogue.compute:
        plan = Plan(plan.N, plan.C, plan.H, plan.W, plan.Ho, plan.Wo, "nearest", plan.h_axis, plan.w_axis, elem_bytes)
        plan, reason = _plan_blocking(plan, sbuf_bytes, n_prgs)
        if plan is None:
            return None, None, reason
        plan.copy = False
    return plan, epilogue, ""
