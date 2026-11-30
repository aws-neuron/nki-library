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

"""
Host and trace-time planner of upsample_conv2d (pure Python: also runs while the kernel is traced).

The kernel computes conv2d(nearest_up2(x), w, b, padding=1) for a 3 x 3 kernel w without building the upsampled
input. Output row 2 i + py reads the upsampled rows 2 i + py - 1 .. 2 i + py + 1, which are the low-resolution rows
i + py + u - 1 for u in {0, 1}: kernel row kh lands on u = FOLD_ROWS[py] (the same for columns). So each output phase
(py, px) is a 2 x 2 convolution of the zero-padded low-resolution input xp [C_in, H + 2, W + 2] with folded weights:

    out[co, 2 i + py, 2 j + px] = b[co] + sum over u, v, ci of wf[py, px, u, v][co, ci] xp[ci, i + py + u, j + px + v]
    wf[py, px, u, v] = sum of w[:, :, kh, kw] over kh in FOLD_ROWS[py][u] and kw in FOLD_ROWS[px][v]

16 folded taps instead of 9 taps on 4x the pixels: 2.25x fewer multiply-adds than the convolution of the upsampled
input.
"""

import nki.language as nl

from ...core.utils.kernel_helpers import div_ceil

P_MAX = nl.tile_size.pmax
PSUM_BANK_COLS = 512  # fp32 elements of one PSUM bank per partition on trn2: one matmul accumulation group
DTYPE_BYTES = {"float32": 4, "bfloat16": 2, "float16": 2}  # dtypes by name (see upsample_conv2d_supported)
TRN2_SBUF_BYTES = 212984  # nl.tile_size.sbuf_fmax_bytes on trn2: the planner's default outside a kernel
SBUF_SHARE = 0.85  # share of SBUF the planned buffers may fill
WEIGHT_SHARE = 0.5  # share of that budget the resident folded weights may fill (else output channel blocks)
MAX_FREE = 32767  # elements of one SBUF tile dimension, at most
MAX_MATMULS = 1 << 17  # unrolled matmuls per call, at most (trace time and instruction count)
MAX_ELEMENTS = 1 << 31  # elements of the input and of the output, below this (int32 DMA offsets)
BAND_BUFS = 2  # input row bands in rotation: one loading while another computes
OUT_BUFS = 2  # output bands in rotation: one storing while another fills
MIN_STEPS = 8  # bands per call, at least when the shape allows it, so that loads, matmuls and stores overlap

# FOLD_ROWS[p][u]: the kernel rows (or columns) of phase p that read the padded low-resolution row (column) i + p + u
FOLD_ROWS = (((0,), (1, 2)), ((0, 1), (2,)))


def folded_tap(t: int) -> tuple:
    """Folded tap t = 4 (2 py + px) + 2 u + v as (py, px, u, v)."""
    phase, uv = divmod(t, 4)
    py, px = divmod(phase, 2)
    u, v = divmod(uv, 2)
    return py, px, u, v


class Group(nl.NKIObject):
    """
    One PSUM accumulation group of a band: rows band-relative low-resolution rows from row, columns col .. col + cols
    - 1. Whole rows (col 0, cols W) when a padded row fits a bank (the flat-shift matmuls span rows padded rows),
    else one row in segments of at most a bank's columns.
    """

    def __init__(self, row: int, rows: int, col: int, cols: int, whole_rows: bool):
        self.row = row
        self.rows = rows
        self.col = col
        self.cols = cols
        self.whole_rows = whole_rows


class Band(nl.NKIObject):
    """Low-resolution rows start .. start + rows - 1 of an image and their PSUM groups."""

    def __init__(self, start: int, rows: int, groups: list):
        self.start = start
        self.rows = rows
        self.groups = groups


class UpsampleConvPlan(nl.NKIObject):
    """
    One call: input [N, C_in, H, W], weight [C_out, C_in, 3, 3]; padded width Wp = W + 2, R rows per band, the bands,
    the output channel blocks [(first 128-channel tile, tiles)] whose folded weights are resident together.
    """

    def __init__(self, N: int, C_in: int, C_out: int, H: int, W: int, elem_bytes: int, has_bias: bool):
        self.N = N
        self.C_in = C_in
        self.C_out = C_out
        self.H = H
        self.W = W
        self.Wp = W + 2
        self.elem_bytes = elem_bytes
        self.has_bias = has_bias
        self.n_ci = div_ceil(C_in, P_MAX)
        self.n_co = div_ceil(C_out, P_MAX)
        # low-resolution rows of one whole-row PSUM group (0: rows wider than a bank, in column segments)
        self.group_rows = PSUM_BANK_COLS // self.Wp
        self.R = 1
        self.bands = []
        self.co_blocks = []
        self.matmuls = 0

    def sbuf_bytes(self, R: int, co_tiles: int) -> int:
        """
        SBUF bytes per partition of R rows per band and co_tiles output channel tiles per block: the folded weights
        of a block, the staging of one weight chunk (its raw taps, the 9 transposed taps and 6 column sums in fp32),
        the bias, the band and output buffers in rotation.
        """
        eb = self.elem_bytes
        weights = self.n_ci * 16 * co_tiles * P_MAX * eb
        staging = 9 * P_MAX * eb + 15 * P_MAX * 4
        bias = self.n_co * (4 + eb)
        band = BAND_BUFS * self.n_ci * (R + 2) * self.Wp * eb
        out = OUT_BUFS * 4 * R * self.W * eb
        return weights + staging + bias + band + out


def band_groups(rows: int, W: int, group_rows: int) -> list:
    """The PSUM groups of a band of rows low-resolution rows (see Group)."""
    groups = []
    if group_rows >= 1:
        for row in range(0, rows, group_rows):
            groups.append(Group(row, min(group_rows, rows - row), 0, W, True))
        return groups
    for row in range(rows):
        for col in range(0, W, PSUM_BANK_COLS):
            groups.append(Group(row, 1, col, min(PSUM_BANK_COLS, W - col), False))
    return groups


def _fits(plan: UpsampleConvPlan, R: int, co_tiles: int, budget: float) -> bool:
    """Whether bands of R rows fit the SBUF budget and the tile limits."""
    fits = plan.sbuf_bytes(R, co_tiles) <= budget and 2 * R <= MAX_FREE
    # whole-row groups read the band as one flat row of (R + 2) Wp elements
    if plan.group_rows >= 1 and (R + 2) * plan.Wp > MAX_FREE:
        fits = False
    return fits


def _band_rows(plan: UpsampleConvPlan, co_tiles: int, budget: float) -> int:
    """
    Rows per band: whole groups of the whole-row group's rows (any number of rows for column segments), split
    evenly into the fewest bands per image that fit SBUF and the tile limits and give the call MIN_STEPS bands (or
    all the bands of one group each, if fewer). 0 when even one group per band does not fit.
    """
    unit = max(1, plan.group_rows)
    units = div_ceil(plan.H, unit)
    want_steps = min(MIN_STEPS, plan.N * units)
    best = 0
    for bands_per_image in range(1, units + 1):
        R = min(plan.H, unit * div_ceil(units, bands_per_image))
        if best == 0 and plan.N * div_ceil(plan.H, R) >= want_steps and _fits(plan, R, co_tiles, budget):
            best = R
    return best


def plan_call(input_shape: tuple, weight_shape: tuple, bias_shape: tuple | None, elem_bytes: int, sbuf_bytes: int):
    """
    (UpsampleConvPlan, output shape, "") for a supported call, else (None, None, the reason). bias_shape is None
    without a bias.
    """
    input_shape = tuple(input_shape)
    weight_shape = tuple(weight_shape)
    if len(input_shape) != 4:
        return None, None, f"input must be [N, C_in, H, W], got {input_shape}"
    if len(weight_shape) != 4:
        return None, None, f"weight must be [C_out, C_in, 3, 3], got {weight_shape}"
    N, C_in, H, W = input_shape[0], input_shape[1], input_shape[2], input_shape[3]
    C_out = weight_shape[0]
    for d in input_shape + weight_shape:
        if d < 1:
            return None, None, f"input {input_shape} and weight {weight_shape} need every dimension positive"
    if weight_shape[2] != 3 or weight_shape[3] != 3:
        return None, None, f"weight must be a 3 x 3 kernel [C_out, C_in, 3, 3], got {weight_shape}"
    if weight_shape[1] != C_in:
        return None, None, f"weight has {weight_shape[1]} input channels, input has {C_in}"
    has_bias = bias_shape is not None
    if has_bias and tuple(bias_shape) != (C_out,):
        return None, None, f"bias must be [C_out] = [{C_out}], got {tuple(bias_shape)}"
    if N * C_in * H * W >= MAX_ELEMENTS or N * C_out * 4 * H * W >= MAX_ELEMENTS:
        return None, None, f"input {input_shape} with {C_out} output channels reaches 2^31 elements"
    if 2 * W > MAX_FREE:
        return None, None, f"width {W} is above the {MAX_FREE // 2} columns an output row tile holds"
    plan = UpsampleConvPlan(N, C_in, C_out, H, W, elem_bytes, has_bias)
    budget = SBUF_SHARE * sbuf_bytes
    # output channel tiles per block: all while their folded weights fit WEIGHT_SHARE of the budget
    co_tiles = plan.n_co
    for _ in range(plan.n_co):
        if co_tiles > 1 and plan.n_ci * 16 * co_tiles * P_MAX * elem_bytes > WEIGHT_SHARE * budget:
            co_tiles = co_tiles - 1
    R = _band_rows(plan, co_tiles, budget)
    if R == 0:
        need = plan.sbuf_bytes(min(max(1, plan.group_rows), H), co_tiles)
        return (
            None,
            None,
            (
                f"C_in {C_in}, C_out {C_out} and width {W} need {need} bytes of SBUF per partition for the smallest band, "
                f"more than the {int(budget)} planned"
            ),
        )
    plan.R = R
    for start in range(0, H, R):
        rows = min(R, H - start)
        plan.bands.append(Band(start, rows, band_groups(rows, W, plan.group_rows)))
    for first in range(0, plan.n_co, co_tiles):
        plan.co_blocks.append((first, min(co_tiles, plan.n_co - first)))
    groups = 0
    for band in plan.bands:
        groups = groups + len(band.groups)
    plan.matmuls = N * plan.n_co * plan.n_ci * 16 * groups
    if plan.matmuls > MAX_MATMULS:
        return None, None, f"the call needs {plan.matmuls} matmuls, more than the {MAX_MATMULS} unrolled per call"
    return plan, (N, C_out, 2 * H, 2 * W), ""


def dtype_name(dt) -> str:
    """The name of an NKI dtype among DTYPE_BYTES, or "" for another."""
    s = str(dt)
    if s == str(nl.float32):
        return "float32"
    if s == str(nl.bfloat16):
        return "bfloat16"
    if s == str(nl.float16):
        return "float16"
    return ""


def support(
    input_shape: tuple, weight_shape: tuple, bias_shape: tuple | None, dtype: str, platform: str
) -> tuple[bool, str]:
    """The host support check (see upsample_conv2d_supported)."""
    if platform != "trn2":
        return False, f"platform {platform} is not supported (trn2 only)"
    if dtype not in DTYPE_BYTES:
        return False, f"dtype {dtype} is not supported (float32, bfloat16, float16)"
    bias = None
    if bias_shape is not None:
        bias = tuple(int(d) for d in bias_shape)
    plan, _, reason = plan_call(
        tuple(int(d) for d in input_shape),
        tuple(int(d) for d in weight_shape),
        bias,
        DTYPE_BYTES[dtype],
        TRN2_SBUF_BYTES,
    )
    return plan is not None, reason
