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

"""Bicubic grid sample of 4-D inputs (torch.nn.functional.grid_sample(mode="bicubic"), aten.grid_sampler_2d with
interpolation mode 2) on trn2, by batched indirect DMA gathers from a scratch whose entries hold a pixel's 4 x 4
neighbourhood."""

from typing import Optional

import nki
import nki.isa as nisa
import nki.language as nl

from ...core.utils.allocator import sizeinbytes
from ...core.utils.kernel_assert import kernel_assert
from ...core.utils.kernel_helpers import div_ceil, get_verified_program_sharding_info
from .grid_sample import (
    _DTYPE_BYTES,
    _GATHER_BYTES,
    _GRID_SAMPLE_NKI_SUPPORTED,
    _MAX_COLS_DEEP,
    _MAX_DEPTH,
    _MAX_EXACT,
    _MAX_PIXELS,
    _MAX_SCRATCH_BYTES,
    _P_MAX,
    _SBUF_SHARE,
    _SUPPORTED_TARGETS,
    _TRN2_SBUF_BYTES,
    _UNROLL_CHUNKS,
    _floor,
    _grid_sample_chunks,
    _grid_sample_loop,
    _load_coords,
    _store_channel_major,
    _StoreTarget,
    _target_supported,
    _tstore_regions,
)

_PADDING_MODES_BC = ("zeros", "border")
_BORDER = 4  # padded pixels on each side of the image: the taps of floors clamped to [-3, size + 1] stay inside
_A = -0.75  # the cubic convolution's coefficient, as ATen's
_COORD_MAX = float(1 << 22)  # coordinates are clamped to [-2^22, 2^22] before their floor (an int32 conversion)
_BUILD_ELEMS = 4096  # elements per partition of one scratch-build tile's entries
_BUILD_UNROLL = 8  # interior row bands per batch (and program) built unrolled; beyond, a device loop over them
# a build tile's sources load one DMA per channel plane (rows of one channel) while they take at most
# _BUILD_SPLIT_DMAS DMAs and an input row has at least _BUILD_SPLIT_MIN_BYTES; else one DMA per source with the
# channels in its access pattern. The loads take turns on the queues of _BUILD_PLANE_ENGINES (one channel plane) and
# _BUILD_SPAN_ENGINES (the channels in the access pattern)
_BUILD_SPLIT_DMAS = 0
_BUILD_SPLIT_MIN_BYTES = 512
_BUILD_PLANE_ENGINES = ("gpsimd",)
_BUILD_SPAN_ENGINES = ("sync", "scalar")
# the engines of stage A's multiply-add steps and of the floors' float/int conversions: the Scalar Engine, since the
# Vector Engine's fp32 tensor_scalar and conversions (2x mode) stall while a GpSimd gather builds its descriptors
_COEF_SCALAR_ENGINE = nisa.engine.scalar
_FLOOR_ENGINE = nisa.engine.scalar
_TS_COLS = 25  # sample-layout working tiles per chunk, cols columns each (see _sample_tiles_bc)


@nki.jit
def grid_sample_bicubic(
    input: nl.NkiTensor,
    grid: nl.NkiTensor,
    padding_mode: str = "zeros",
    align_corners: bool = False,
) -> nl.NkiTensor:
    """
    Sample an image bicubically at the grid's normalized coordinates, as torch.nn.functional.grid_sample with
    mode="bicubic" (aten.grid_sampler_2d, interpolation mode 2), for zeros and border padding.

    The input is first rewritten into an HBM scratch whose entry (y, x) holds the 4 x 4 pixels from (y, x) of the
    image padded by 4 pixels on each side (zeros, or the nearest edge pixel for border padding), channels last (16 C
    elements), so a sample is one gathered row. Each chunk of up to 128 x 32 output pixels computes its source
    coordinates as ATen's unnormalization does (the padding acts on the taps, not on the coordinate), their floors
    clamped to [-3, size + 1] (outside, every tap is a zero or the same edge pixel) and the fractions from the
    unclamped coordinates, gathers its entries with a batched indirect DMA gather, and interpolates channel-planar:
    each tap row with the four cubic convolution coefficients of the x fraction (A = -0.75), then the rows with those
    of the y fraction, each sum in ATen's order. The outputs agree with torch's float32 grid_sample to within its own
    rounding error (torch's CPU kernel rounds some of its products differently). A batch's scratch must have fewer
    than 2^24 entries and the call's scratch at most 2 GiB.

    The build rewrites the scratch in tiles of up to 128 entry rows, the next tile's loads issued before this tile's
    interleave and store; past 8 interior row bands per batch and program a device loop builds them. Sampling is
    software-pipelined over up to 8 tile sets; a call of more than 512 chunks runs each batch's steady state in a
    device loop. Chunks with more channels than pixels per partition are transposed channel-major on the Tensor
    Engine before the store. With LNC=2 both programs build halves of one shared scratch and meet at a core barrier,
    then each takes half of every batch's chunks.

    Dimensions:
        N: Batch size
        C: Channels
        H, W: Input height and width
        Ho, Wo: Output height and width (the grid's)

    Args:
        input (nl.NkiTensor): [N, C, H, W], float32, bfloat16 or float16.
        grid (nl.NkiTensor): [N, Ho, Wo, 2], normalized (x, y) sample coordinates, the dtype of input.
        padding_mode (str): "zeros" or "border".
        align_corners (bool): As torch: True maps -1 and 1 to the centers of the corner pixels, False to their outer
            edges.

    Returns:
        output (nl.NkiTensor): [N, C, Ho, Wo] in input's dtype.

    Pseudocode:
        scratch[n, y, x] = 4 x 4 pixels from (y, x) of input[n] padded by 4 (zeros or edge), channels last
        for chunk of output pixels (128 partitions x cols):
            ix, iy = unnormalize(grid[chunk])
            x0, y0 = floor(ix), floor(iy); tx, ty = ix - x0, iy - y0
            rows = gather(scratch, (clamp(y0, -3, H + 1) + 3) Ws + clamp(x0, -3, W + 1) + 3)
            out[chunk] = sum_i cubic(ty)[i] * sum_j cubic(tx)[j] * rows[i, j]
    """
    _validate_bicubic_inputs(input, grid, padding_mode)
    N, C, H, W = input.shape
    Ho, Wo = grid.shape[1], grid.shape[2]
    T = Ho * Wo
    dt = input.dtype
    elem_bytes = sizeinbytes(dt)
    budget = nl.tile_size.sbuf_fmax_bytes
    plan = _plan_grid_sample_bicubic(N, C, H, W, T, elem_bytes, budget)
    kernel_assert(
        plan.hs * plan.ws < _MAX_EXACT,
        f"grid_sample_bicubic: input {H} x {W}: a scratch of {plan.hs} x {plan.ws} entries per batch is past fp32 "
        "index arithmetic (2^24 entries)",
    )
    kernel_assert(
        N * plan.hs * plan.ws * plan.row * elem_bytes <= _MAX_SCRATCH_BYTES,
        f"grid_sample_bicubic: input {N} x {C} x {H} x {W}: its scratch would pass 2 GiB",
    )
    kernel_assert(T < _MAX_PIXELS, f"grid_sample_bicubic: output {Ho} x {Wo} has 2^31 pixels or more")
    kernel_assert(
        _grid_sample_bicubic_sbuf_bytes(plan, C, elem_bytes) <= _SBUF_SHARE * budget,
        f"grid_sample_bicubic: C = {C} channels do not fit in SBUF",
    )
    output = nl.ndarray((N, C, Ho, Wo), dtype=dt, buffer=nl.shared_hbm)
    _, n_prgs, prg_id = get_verified_program_sharding_info("grid_sample_bicubic", (0, 1))
    kind = nl.private_hbm
    if n_prgs > 1:
        kind = nl.shared_hbm
    scratch = nl.ndarray((N * plan.hs * plan.ws, plan.row), dtype=dt, buffer=kind, name="gsbc_scratch")
    _build_bc(input, scratch, plan, padding_mode, n_prgs, prg_id)
    if n_prgs > 1:
        nisa.core_barrier(scratch, (0, 1))
    parts, cols, n_full, tail = _grid_sample_chunks(T, plan.cols)
    consts = _coord_consts_bc(cols, (W, H), align_corners)
    ctx = _CtxBc(input, grid, scratch, plan, align_corners, elem_bytes, T, consts)
    n_chunks = n_full
    if tail >= 0:
        n_chunks = n_full + 1
    count = div_ceil(n_chunks, n_prgs)
    first = min(count * prg_id, n_chunks - count)
    out = output.reshape((N * C * T, 1))
    for n in range(N):
        dst = _StoreTarget(out, n * C * T, T)
        _sample_bc(ctx, n, parts, cols, first, count, n_full, tail, dst, N * count <= _UNROLL_CHUNKS)
    return output


def grid_sample_bicubic_supported(
    input_shape: tuple[int, ...],
    grid_shape: tuple[int, ...],
    dtype: str,
    padding_mode: str,
    platform_target: str,
    grid_dtype: Optional[str] = None,
) -> bool:
    """
    Whether grid_sample_bicubic accepts a call, decided on the host without tracing the kernel: the checks it makes
    while tracing, so that a caller (torch-neuronx's grid_sampler_2d decomposition) can route bicubic calls to the
    kernel or keep its own decomposition. True does not say that the kernel is the faster choice.

    True when the platform is trn2, the installed nki is 0.7.0 or later, input is [N, C, H, W] and grid
    [N, Ho, Wo, 2] with no empty dimension, padding_mode is zeros or border, the dtype is float32, bfloat16 or
    float16, the grid has the input's dtype, and the call fits the kernel's limits: scratch entries indexed in fp32
    (fewer than 2^24 per batch), a scratch of at most 2 GiB, fewer than 2^31 output pixels per batch, and its tiles in
    SBUF.

    Args:
        input_shape (tuple[int, ...]): The input's shape, [N, C, H, W].
        grid_shape (tuple[int, ...]): The grid's shape, [N, Ho, Wo, 2].
        dtype (str): The input's dtype name: "float32", "bfloat16" or "float16".
        padding_mode (str): "zeros" or "border" ("reflection" is not supported).
        platform_target (str): The Neuron platform the call compiles for, as torch-neuronx's get_platform_target()
            names it ("trn1", "trn2", "trn3"). grid_sample_bicubic compiles for trn2 and trn3 and has run on trn2
            only: only trn2 is reported (grid_sample's _SUPPORTED_TARGETS).
        grid_dtype (Optional[str]): The grid's dtype name. None means the input's.

    Returns:
        bool: Whether grid_sample_bicubic accepts the call.
    """
    if platform_target not in _SUPPORTED_TARGETS or not _GRID_SAMPLE_NKI_SUPPORTED:
        return False
    if padding_mode not in _PADDING_MODES_BC:
        return False
    if dtype not in _DTYPE_BYTES or (dtype if grid_dtype is None else grid_dtype) != dtype:
        return False
    if len(input_shape) != 4 or len(grid_shape) != 4 or grid_shape[3] != 2 or grid_shape[0] != input_shape[0]:
        return False
    N, C, H, W = (int(d) for d in input_shape)
    Ho, Wo = int(grid_shape[1]), int(grid_shape[2])
    if min(N, C, H, W, Ho, Wo) < 1:
        return False
    elem_bytes = _DTYPE_BYTES[dtype]
    T = Ho * Wo
    plan = _plan_grid_sample_bicubic(N, C, H, W, T, elem_bytes, _TRN2_SBUF_BYTES)
    return (
        plan.hs * plan.ws < _MAX_EXACT
        and N * plan.hs * plan.ws * plan.row * elem_bytes <= _MAX_SCRATCH_BYTES
        and T < _MAX_PIXELS
        and _grid_sample_bicubic_sbuf_bytes(plan, C, elem_bytes) <= _SBUF_SHARE * _TRN2_SBUF_BYTES
    )


class _PlanBc(nl.NKIObject):
    """Scratch layout and chunking of one grid_sample_bicubic call (see _plan_grid_sample_bicubic)."""

    def __init__(self, hs: int, ws: int, row: int, cols: int, seg: int, tstore: bool, sample: bool):
        self.hs = hs  # scratch entry rows per batch
        self.ws = ws  # scratch entries per row
        self.row = row  # elements per scratch entry (16 C)
        self.cols = cols  # output pixels per partition of a chunk, at most
        self.seg = seg  # scratch-build tile width in entries
        # True: chunks are transposed channel-major on the Tensor Engine before the store (see _store_channel_major)
        self.tstore = tstore
        self.sample = sample  # True: stage A runs in the sample layout (_stage_a_bc_sample)
        self.depth = 2  # chunks in flight in the sampling pipeline (tile sets), 2 .. _MAX_DEPTH


def _plan_grid_sample_bicubic(
    N: int, C: int, H: int, W: int, T: int, elem_bytes: int, sbuf_bytes: int = _TRN2_SBUF_BYTES
) -> _PlanBc:
    """
    Scratch layout and chunking of grid_sample_bicubic (T output pixels per batch): entries (y, x) for y in
    [0, H + 5) and x in [0, W + 5), each the 4 x 4 pixels from (y, x) of the image padded by _BORDER (16 C elements).
    Chunks hold up to _MAX_COLS_DEEP pixels per partition, fewer when their gathered rows would pass _GATHER_BYTES,
    halved until two sets of chunk tiles fit SBUF (16-bit inputs: the fp32 products are twice the gathered rows);
    chunks with more channels than pixels per partition store channel-major. Stage A runs in the sample layout when
    the chunks hold 32 pixels per partition on 128 partitions. Then as many chunks in flight as fit SBUF.
    """
    row = 16 * C
    plan = _plan_cols_bc(C, H, W, T, max(1, min(_MAX_COLS_DEEP, _GATHER_BYTES // (row * elem_bytes))))
    for _ in range(5):
        if plan.cols > 1 and _grid_sample_bicubic_sbuf_bytes(plan, C, elem_bytes) > _SBUF_SHARE * sbuf_bytes:
            plan = _plan_cols_bc(C, H, W, T, plan.cols // 2)
    depth = 2
    for d in range(3, _MAX_DEPTH + 1):
        plan.depth = d
        if depth == d - 1 and _grid_sample_bicubic_sbuf_bytes(plan, C, elem_bytes) <= _SBUF_SHARE * sbuf_bytes:
            depth = d
    plan.depth = depth
    return plan


def _plan_cols_bc(C: int, H: int, W: int, T: int, cols: int) -> _PlanBc:
    """_plan_grid_sample_bicubic for chunks of up to cols pixels per partition, two chunks in flight."""
    row = 16 * C
    ws = W + 2 * _BORDER - 3
    parts, seg_cols, _, _ = _grid_sample_chunks(T, cols)
    sample = parts == _P_MAX and seg_cols % 32 == 0
    return _PlanBc(H + 2 * _BORDER - 3, ws, row, cols, max(1, min(ws, _BUILD_ELEMS // row)), C > cols, sample)


def _grid_sample_bicubic_sbuf_bytes(plan: _PlanBc, C: int, elem_bytes: int) -> int:
    """
    Estimated SBUF bytes per partition of grid_sample_bicubic: plan.depth sets of chunk tiles (coordinates in the
    sample layout and, for index-layout plans, the index layout, scratch entries and their transposed indices,
    gathered rows, working tiles, the x pass's sixteen and the y pass's four fp32 products, the fp32 sum, the stored
    16-bit tile, the channel-major store tile), the coordinate constants, and the scratch build's two tile sets.
    """
    cols, row = plan.cols, plan.row
    one = 2 * cols * 4 + cols * 4 + cols * row * elem_bytes + _TS_COLS * cols * 4
    if elem_bytes < 4:
        one = one + 2 * cols * elem_bytes
    if plan.sample:
        one = one + _P_MAX * 4
    else:
        one = one + 2 * _P_MAX * 4 + _P_MAX * 4 + 8 * _P_MAX * 4
        if elem_bytes < 4:
            one = one + 2 * _P_MAX * elem_bytes
    one = one + (16 + 4 + 1) * C * cols * 4
    if not plan.tstore and elem_bytes < 4:
        one = one + C * cols * elem_bytes
    if plan.tstore:
        one = one + _tstore_regions(plan, C, elem_bytes) * _P_MAX * cols * elem_bytes
    build = 2 * (4 * C * (plan.seg + 3) + plan.seg * row) * elem_bytes
    return plan.depth * one + 2 * _P_MAX * 4 + 16 + 4 * cols * 4 + build


class _CtxBc(nl.NKIObject):
    """The tensors and options every chunk of a call shares (and what _store_channel_major reads)."""

    def __init__(
        self,
        input: nl.NkiTensor,
        grid: nl.NkiTensor,
        scratch: nl.NkiTensor,
        plan: _PlanBc,
        align_corners: bool,
        elem_bytes: int,
        T: int,
        consts: tuple[nl.NkiTensor, nl.NkiTensor],
    ):
        self.input = input
        self.grid = grid
        self.scratch = scratch
        self.plan = plan
        self.align_corners = align_corners
        self.elem_bytes = elem_bytes
        self.T = T
        # per-axis constants of the sample layout's coordinate transform (see _coord_consts_bc), [128, 2 cols] fp32
        self.consts = consts


def _validate_bicubic_inputs(input: nl.NkiTensor, grid: nl.NkiTensor, padding_mode: str):
    """Validate shapes, dtypes and options of grid_sample_bicubic."""
    kernel_assert(_target_supported(), "grid_sample_bicubic supports trn2 and trn3 (NeuronCore-v3 and v4) only")
    kernel_assert(
        _GRID_SAMPLE_NKI_SUPPORTED,
        f"grid_sample_bicubic needs nki 0.7.0 or later (Neuron SDK 2.33), got {nki.__version__}: earlier releases "
        "reject its batched indirect DMA gathers",
    )
    kernel_assert(len(input.shape) == 4, f"input must be [N, C, H, W], got {input.shape}")
    kernel_assert(len(grid.shape) == 4 and grid.shape[3] == 2, f"grid must be [N, Ho, Wo, 2], got {grid.shape}")
    kernel_assert(grid.shape[0] == input.shape[0], f"batch mismatch: input {input.shape} vs grid {grid.shape}")
    kernel_assert(
        padding_mode in _PADDING_MODES_BC, f"padding_mode must be one of {_PADDING_MODES_BC}, got {padding_mode}"
    )
    kernel_assert(
        input.dtype == nl.float32 or input.dtype == nl.bfloat16 or input.dtype == nl.float16,
        f"input dtype must be float32, bfloat16 or float16, got {input.dtype}",
    )
    kernel_assert(grid.dtype == input.dtype, f"grid dtype {grid.dtype} must match input dtype {input.dtype}")


def _interior_bands(H: int) -> int:
    """Row bands of 128 entry rows from entry row _BORDER on whose source rows all lie inside the input: band u's
    last source row is _BORDER + 128 u + 127 + 3 - _BORDER, below H while u <= (H - 131) / 128."""
    return max(0, (H - 131) // _P_MAX + 1)


def _build_bc(input: nl.NkiTensor, scratch: nl.NkiTensor, plan: _PlanBc, padding_mode: str, n_prgs: int, prg_id: int):
    """
    The scratch of every batch: tap (dy, dx) of entry (y, x) holds pixel (y + dy - 4, x + dx - 4) of the input, zero
    outside it (zeros padding) or the nearest edge pixel (border padding). Tiles of up to 128 entry rows by plan.seg
    entries (_build_bc_load, _build_bc_store), software-pipelined over two tile sets. The interior row bands (whose
    source rows all lie inside the input, see _interior_bands) are split between the n_prgs programs (the scratch is
    shared; the caller places a core barrier) and, past _BUILD_UNROLL per program, run in a device loop, their DMAs
    offset by the loop index (an NkiScalar); the edge bands (the first _BORDER entry rows and those past the interior
    bands) are built by every program.
    """
    N, C, H, W = input.shape
    dt = input.dtype
    hs, ws, row = plan.hs, plan.ws, plan.row
    sc = scratch.reshape((N * hs * ws * row, 1))
    inp = input.reshape((N * C * H * W, 1))
    sets = []
    for s in range(2):
        # the four tap rows' sources [P, dy, C, plan.seg + 3], channel-planar
        src = nl.ndarray((_P_MAX, 4 * C * (plan.seg + 3)), dtype=dt, buffer=nl.sbuf)
        q = nl.ndarray((_P_MAX, plan.seg * row), dtype=dt, buffer=nl.sbuf)
        sets.append((src, q))
    bc = (inp, sc, plan, C, H, W, padding_mode, sets)
    n_int = _interior_bands(H)
    cnt = div_ceil(n_int, n_prgs)
    first = min(cnt * prg_id, n_int - cnt)
    n_loop = 0
    if cnt > _BUILD_UNROLL:
        n_loop = cnt
    y_end = _BORDER + n_int * _P_MAX
    for n in range(N):
        tiles = _build_bc_tiles(plan, n, 0, _BORDER, None)
        y = y_end
        while y < hs:
            tiles = tiles + _build_bc_tiles(plan, n, y, min(_P_MAX, hs - y), None)
            y = y + _P_MAX
        if n_loop == 0:
            for u in range(first, first + cnt):
                tiles = tiles + _build_bc_tiles(plan, n, _BORDER + u * _P_MAX, _P_MAX, None)
        _build_bc_run(bc, tiles)
        if n_loop > 0:

            def body(i):
                dyn = (i * (_P_MAX * W), i * (_P_MAX * ws * row))
                _build_bc_run(bc, _build_bc_tiles(plan, n, _BORDER + first * _P_MAX, _P_MAX, dyn))

            nl.fori_loop(0, n_loop, body)


def _build_bc_tiles(plan: _PlanBc, n: int, y0: int, r: int, dyn: tuple | None) -> list:
    """The build tiles of entry rows y0 .. y0 + r - 1 of batch n: (n, y0, r, first entry, dyn), dyn the device loop's
    (input, scratch) element offsets past them (NkiScalars) or None."""
    tiles = []
    for x0 in range(0, plan.ws, plan.seg):
        tiles.append((n, y0, r, x0, dyn))
    return tiles


def _build_bc_run(bc: tuple, tiles: list):
    """Build tiles in order over the two tile sets, each tile's loads issued ahead of the previous tile's interleave
    and store."""
    sets = bc[7]
    for t in range(len(tiles) + 1):
        if t < len(tiles):
            _build_bc_load(bc, tiles[t], sets[t % 2][0])
        if t > 0:
            _build_bc_store(bc, tiles[t - 1], sets[(t - 1) % 2])


def _build_bc_cols(W: int, x0: int, wsrc: int, border: bool) -> tuple[int, int, int]:
    """
    The source columns of a build tile from entry x0 that load from the input: [j_lo, j_hi), padded columns x0 + j,
    from input column xa on (j_lo == j_hi: none). Border padding loads the nearest edge column into the column next
    to the input of a tile that lies wholly outside it; _build_bc_store copies the edge columns over the rest.
    """
    j_lo = max(0, _BORDER - x0)
    j_hi = min(wsrc, W + _BORDER - x0)
    xa = x0 + j_lo - _BORDER
    if j_lo >= j_hi:
        j_lo, j_hi, xa = 0, 0, 0
        if border and x0 + wsrc <= _BORDER:
            j_lo, j_hi, xa = wsrc - 1, wsrc, 0
        elif border:
            j_lo, j_hi, xa = 0, 1, W - 1
    return j_lo, j_hi, xa


def _build_bc_runs(H: int, y0: int, r: int, border: bool, rows4: bool) -> list:
    """
    The loads of a build tile's sources (entry rows y0 .. y0 + r - 1), as runs (a, b, dy, n_dy, yy, stride): partitions
    a .. b - 1 of tap rows dy .. dy + n_dy - 1 hold input rows from yy, partition p's tap row dy + i at
    yy + (p - a) stride + i. Tap row dy of partition p is input row y0 + p + dy - 4 while that lies in [0, H). rows4:
    the partitions whose four tap rows all lie inside load them in one run (each input row read by up to four
    partitions). Border padding reads the nearest edge row for the rest, one partition per run.
    """
    lo = []
    hi = []
    for dy in range(4):
        lo.append(max(0, _BORDER - dy - y0))
        hi.append(min(r, H + _BORDER - dy - y0))
    runs = []
    c_lo = lo[0]
    c_hi = hi[3]
    if rows4 and c_lo < c_hi:
        runs.append((c_lo, c_hi, 0, 4, y0 + c_lo - _BORDER, 1))
    for dy in range(4):
        spans = [(lo[dy], hi[dy])]
        if rows4 and c_lo < c_hi:
            spans = [(lo[dy], min(hi[dy], c_lo)), (max(lo[dy], c_hi), hi[dy])]
        for a, b in spans:
            if a < b:
                runs.append((a, b, dy, 1, y0 + a + dy - _BORDER, 1))
        if border:
            for p in range(min(lo[dy], r)):
                runs.append((p, p + 1, dy, 1, 0, 1))
            for p in range(max(hi[dy], 0), r):
                runs.append((p, p + 1, dy, 1, H - 1, 1))
    return runs


def _build_bc_load(bc: tuple, tile: tuple, src: nl.NkiTensor):
    """
    The sources of a build tile (entry rows y0 .. y0 + r - 1, entries x0 .. x0 + wseg - 1), src [P, dy, C, seg + 3]:
    partition p holds, per tap row dy and channel, padded row y0 + p + dy at padded columns x0 .. x0 + wseg + 2. Zeros
    padding clears the tile where the input does not cover it; border padding loads an outside row's nearest edge row
    instead (_build_bc_runs). The loads go one per channel plane, the four tap rows of the partitions inside in one,
    while the tile takes at most _BUILD_SPLIT_DMAS of them and an input row has at least _BUILD_SPLIT_MIN_BYTES; else
    one per tap row with the channels in the access pattern.
    """
    inp, sc, plan, C, H, W, padding_mode, sets = bc
    n, y0, r, x0, dyn = tile
    wseg = min(plan.seg, plan.ws - x0)
    wsrc = wseg + 3
    S = plan.seg + 3
    d_in = None
    if dyn is not None:
        d_in = dyn[0]
    split = C == 1 or (4 * C <= _BUILD_SPLIT_DMAS and W * sizeinbytes(inp.dtype) >= _BUILD_SPLIT_MIN_BYTES)
    border = padding_mode == "border"
    j_lo, j_hi, xa = _build_bc_cols(W, x0, wsrc, border)
    t4 = src[0:r, 0 : 4 * C * S].reshape_dim(1, (4, C, S))
    if not border:
        for dy in range(4):
            p_lo = max(0, _BORDER - dy - y0)
            p_hi = min(r, H + _BORDER - dy - y0)
            if not (p_lo == 0 and p_hi == r and j_lo == 0 and j_hi == wsrc):
                nisa.memset(dst=t4[0:r, dy : dy + 1, 0:C, 0:wsrc], value=0.0)
    if j_lo >= j_hi:
        return
    k = 0
    for a, b, dy, n_dy, yy, stride in _build_bc_runs(H, y0, r, border, split):
        off = (n * C * H + yy) * W + xa
        dst = t4[a:b, dy : dy + n_dy, 0:C, j_lo:j_hi]
        if split:
            for c in range(C):
                _build_bc_dma(
                    dst.select(2, c),
                    inp.ap(
                        pattern=[[stride * W, b - a], [W, n_dy], [1, j_hi - j_lo]],
                        offset=off + c * H * W,
                        scalar_offset=d_in,
                    ),
                    _BUILD_PLANE_ENGINES[k % len(_BUILD_PLANE_ENGINES)],
                )
                k = k + 1
        else:
            _build_bc_dma(
                dst.select(1, 0),
                inp.ap(pattern=[[stride * W, b - a], [H * W, C], [1, j_hi - j_lo]], offset=off, scalar_offset=d_in),
                _BUILD_SPAN_ENGINES[k % len(_BUILD_SPAN_ENGINES)],
            )
            k = k + 1


def _build_bc_store(bc: tuple, tile: tuple, tset: tuple):
    """
    Border padding: copy each source tile's edge columns over its columns outside the input. Interleave the four
    source tiles channels-last into q (tap k = 4 dy + dx of entry x at x * 16 C + k * C; the Vector Engine, and the
    Scalar Engine for every fourth fp32 tap) and store q with one DMA from the Scalar queue.
    """
    inp, sc, plan, C, H, W, padding_mode, sets = bc
    n, y0, r, x0, dyn = tile
    src, q = tset
    dt = inp.dtype
    row = plan.row
    wseg = min(plan.seg, plan.ws - x0)
    wsrc = wseg + 3
    S = plan.seg + 3
    t4 = src[0:r, 0 : 4 * C * S].reshape_dim(1, (4, C, S))
    if padding_mode == "border":
        # the edge columns over the columns outside the input, all tap rows at once
        j_lo, j_hi, _ = _build_bc_cols(W, x0, wsrc, True)
        cols4 = src[0:r, 0 : 4 * C * S].reshape_dim(1, (4 * C, S))
        if j_lo > 0:
            nisa.tensor_copy(
                dst=cols4.slice(dim=2, start=0, end=j_lo, step=1),
                src=cols4.slice(dim=2, start=j_lo, end=j_lo + 1, step=1).broadcast(2, j_lo),
                engine=nisa.engine.vector,
            )
        if j_hi < wsrc:
            nisa.tensor_copy(
                dst=cols4.slice(dim=2, start=j_hi, end=wsrc, step=1),
                src=cols4.slice(dim=2, start=j_hi - 1, end=j_hi, step=1).broadcast(2, wsrc - j_hi),
                engine=nisa.engine.vector,
            )
    qv = q[0:r, 0 : wseg * row].reshape_dim(1, (wseg, 16 * C))
    for dy in range(4):
        planar = t4.select(1, dy)
        for dx in range(4):
            k = 4 * dy + dx
            eng = nisa.engine.vector
            if dt == nl.float32 and dx == 3:
                eng = nisa.engine.scalar
            nisa.tensor_copy(
                dst=qv.slice(dim=2, start=k * C, end=(k + 1) * C, step=1).permute((0, 2, 1)),
                src=planar.slice(dim=2, start=dx, end=dx + wseg, step=1),
                engine=eng,
            )
    d_sc = None
    if dyn is not None:
        d_sc = dyn[1]
    off = ((n * plan.hs + y0) * plan.ws + x0) * row
    _build_bc_dma(
        sc.ap(pattern=[[plan.ws * row, r], [1, wseg * row]], offset=off, scalar_offset=d_sc),
        q[0:r, 0 : wseg * row],
        "scalar",
    )


def _build_bc_dma(dst: nl.NkiTensor, src: nl.NkiTensor, eng: str):
    """A scratch-build copy from the queue of eng: "sync" or "scalar" (hardware DGE), "gpsimd" (software DGE)."""
    if eng == "gpsimd":
        nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.swdge)
    elif eng == "scalar":
        nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar)
    else:
        nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)


def _coord_consts_bc(cols: int, sizes: tuple[int, int], align_corners: bool) -> tuple[nl.NkiTensor, nl.NkiTensor]:
    """
    The sample layout's per-axis constants, [128, 2 cols] fp32, axis a (sizes: W, H) at columns a cols ..: the
    unnormalization's scale ((size - 1) / 2 with align_corners, else size / 2) and the floors' upper clamp, size + 1.
    """
    scale = nl.ndarray((_P_MAX, 2 * cols), dtype=nl.float32, buffer=nl.sbuf)
    hi = nl.ndarray((_P_MAX, 2 * cols), dtype=nl.float32, buffer=nl.sbuf)
    for a in range(2):
        s = sizes[a]
        sc = 0.5 * s
        if align_corners:
            sc = 0.5 * (s - 1)
        nisa.memset(dst=scale[0:_P_MAX, a * cols : (a + 1) * cols], value=sc)
        nisa.memset(dst=hi[0:_P_MAX, a * cols : (a + 1) * cols], value=float(s + 1))
    return (scale, hi)


def _sample_bc(
    ctx: _CtxBc,
    n: int,
    parts: int,
    cols: int,
    first: int,
    count: int,
    n_full: int,
    tail: int,
    dst: _StoreTarget,
    unroll: bool,
):
    """
    Chunks first .. first + count - 1 of batch n (chunk j at pixel j * parts * cols for j < n_full, chunk n_full at
    pixel tail), stored channel-major at dst, as grid_sample_3d's _sample_3d schedules them: stage A (coordinates,
    scratch entries, gather, coefficients) runs D - 1 chunks ahead of stage B (interpolation, store) over D tile sets;
    a chunk's position is (static pixel, the device loop's index times the pixels of one iteration, or None).
    """
    plan = ctx.plan
    chunk = parts * cols
    D = min(plan.depth, count)
    bufs = []
    for s in range(D):
        bufs.append(_buffers_bc(plan, ctx.input.shape[1], ctx.input.dtype))
    seg = (n, parts, cols, dst)
    last_start = tail
    if first + count - 1 < n_full:
        last_start = (first + count - 1) * chunk
    starts = []
    for c in range(count):
        starts.append((first + c) * chunk)
    starts[count - 1] = last_start
    for j in range(D - 1):
        _stage_a_bc(ctx, seg, bufs[j % D], (starts[j], None))
    per_it, n_loop = _grid_sample_loop(count, D, unroll)
    if n_loop > 0:

        def body(i):
            dyn = i * (per_it * chunk)
            for r in range(per_it):
                _stage_a_bc(ctx, seg, bufs[(r + D - 1) % D], (starts[D - 1 + r], dyn))
                _stage_b_bc(ctx, seg, bufs[r % D], (starts[r], dyn))

        nl.fori_loop(0, n_loop, body)
    for i in range(n_loop * per_it, count):
        j = i + D - 1
        if j < count:
            _stage_a_bc(ctx, seg, bufs[j % D], (starts[j], None))
        _stage_b_bc(ctx, seg, bufs[i % D], (starts[i], None))


def _buffers_bc(plan: _PlanBc, C: int, dt: nki.dtype) -> dict:
    """One set of per-chunk tiles."""
    cols = plan.cols
    t = {}
    t["cn"] = nl.ndarray((_P_MAX, 2 * cols), dtype=nl.float32, buffer=nl.sbuf)
    t["cn16"] = None
    if dt != nl.float32:
        t["cn16"] = nl.ndarray((_P_MAX, 2 * cols), dtype=dt, buffer=nl.sbuf)
    t["idx"] = nl.ndarray((_P_MAX, _P_MAX), dtype=nl.float32, buffer=nl.sbuf)
    if not plan.sample:
        t["cx"] = nl.ndarray((_P_MAX, 2 * _P_MAX), dtype=nl.float32, buffer=nl.sbuf)
        t["cx16"] = None
        if dt != nl.float32:
            t["cx16"] = nl.ndarray((_P_MAX, 2 * _P_MAX), dtype=dt, buffer=nl.sbuf)
        # coordinate working tiles of the index layout [cols, parts]
        t["ti"] = nl.ndarray((_P_MAX, 8 * _P_MAX), dtype=nl.float32, buffer=nl.sbuf)
    t["vidx"] = nl.ndarray((_P_MAX, cols), dtype=nl.uint32, buffer=nl.sbuf)
    t["rows"] = nl.ndarray((_P_MAX, cols * plan.row), dtype=dt, buffer=nl.sbuf)
    # coordinate working tiles of the sample layout [parts, cols] (see _sample_tiles_bc)
    t["ts"] = nl.ndarray((_P_MAX, _TS_COLS * cols), dtype=nl.float32, buffer=nl.sbuf)
    t["px"] = nl.ndarray((_P_MAX, 16 * C * cols), dtype=nl.float32, buffer=nl.sbuf)
    t["py"] = nl.ndarray((_P_MAX, 4 * C * cols), dtype=nl.float32, buffer=nl.sbuf)
    t["acc"] = nl.ndarray((_P_MAX, C * cols), dtype=nl.float32, buffer=nl.sbuf)
    t["res"] = None
    if not plan.tstore and dt != nl.float32:
        t["res"] = nl.ndarray((_P_MAX, C * cols), dtype=dt, buffer=nl.sbuf)
    t["tst"] = None
    if plan.tstore:
        t["tst"] = nl.ndarray(
            (_P_MAX, _tstore_regions(plan, C, sizeinbytes(dt)) * _P_MAX * cols), dtype=dt, buffer=nl.sbuf
        )
    return t


def _sample_tiles_bc(ts: nl.NkiTensor, parts: int, cols: int) -> tuple:
    """Views of the sample layout's working tiles (cols columns per unit): the coordinates [ix | iy] (2), their floors
    (2), the coefficient arguments of taps 0 and 3 (4: fractions + 1, then 2 - fractions) and of taps 1 and 2 (4: the
    fractions, then 1 - fractions), the coefficients [P, 4 taps, 2 axes, cols] (8), a working tile (2), the clamped
    floors (2) and the scratch entry (1)."""
    c2 = ts[0:parts, 0 : 2 * cols]
    fl2 = ts[0:parts, 2 * cols : 4 * cols]
    x03 = ts[0:parts, 4 * cols : 8 * cols]
    x12 = ts[0:parts, 8 * cols : 12 * cols]
    cc = ts[0:parts, 12 * cols : 20 * cols]
    tmp = ts[0:parts, 20 * cols : 22 * cols]
    flc = ts[0:parts, 22 * cols : 24 * cols]
    ia = ts[0:parts, 24 * cols : 25 * cols]
    return c2, fl2, x03, x12, cc, tmp, flc, ia


def _coords_bc(cn: nl.NkiTensor, c2: nl.NkiTensor, fl2: nl.NkiTensor, tmp: nl.NkiTensor, ctx: _CtxBc):
    """
    Sample layout: from interleaved (x, y) coordinates cn [parts, 2 cols], c2 = [ix | iy], ATen's unnormalization
    with the same rounding ((g + 1) ((size - 1) / 2) with align_corners, else (g + 1) (size / 2) - 1/2: the halvings
    are exact), clamped to [-2^22, 2^22], and fl2 their floors; both axes per instruction, the sizes from ctx.consts.
    """
    parts = c2.shape[0]
    cols = c2.shape[1] // 2
    scale, hi = ctx.consts
    nisa.scalar_tensor_tensor(
        dst=c2.reshape_dim(1, (2, cols)),
        data=cn.reshape_dim(1, (cols, 2)).permute((0, 2, 1)),
        op0=nl.add,
        operand0=1.0,
        op1=nl.multiply,
        operand1=scale[0:parts, 0 : 2 * cols].reshape_dim(1, (2, cols)),
    )
    if not ctx.align_corners:
        nisa.tensor_scalar(dst=c2, data=c2, op0=nl.add, operand0=-0.5, engine=_COEF_SCALAR_ENGINE)
    nisa.tensor_scalar(dst=c2, data=c2, op0=nl.maximum, operand0=-_COORD_MAX, op1=nl.minimum, operand1=_COORD_MAX)
    _floor(fl2, c2, tmp, _FLOOR_ENGINE)


def _entries_bc(fl2: nl.NkiTensor, flc: nl.NkiTensor, ia: nl.NkiTensor, ctx: _CtxBc):
    """The scratch entry (clamp(y0, -3, H + 1) + 3) ws + clamp(x0, -3, W + 1) + 3, less the constant 3 ws + 3, into
    ia."""
    parts = fl2.shape[0]
    cols = fl2.shape[1] // 2
    hi = ctx.consts[1]
    nisa.scalar_tensor_tensor(
        dst=flc, data=fl2, op0=nl.maximum, operand0=-3.0, op1=nl.minimum, operand1=hi[0:parts, 0 : 2 * cols]
    )
    nisa.scalar_tensor_tensor(
        dst=ia,
        data=flc[0:parts, cols : 2 * cols],
        op0=nl.multiply,
        operand0=float(ctx.plan.ws),
        op1=nl.add,
        operand1=flc[0:parts, 0:cols],
    )


def _coefficients_bc(c2: nl.NkiTensor, fl2: nl.NkiTensor, x03: nl.NkiTensor, x12: nl.NkiTensor, cc: nl.NkiTensor):
    """
    The cubic convolution coefficients of both axes' fractions t = coordinate - floor, as ATen's (A = -0.75), into cc
    [parts, 4 taps, 2 axes, cols]: taps 0 and 3 ((A x - 5 A) x + 8 A) x - 4 A at x = t + 1 and 2 - t, taps 1 and 2
    ((A + 2) x - (A + 3)) x x + 1 at x = t and 1 - t; each formula over both of its taps and both axes at once.
    """
    parts = c2.shape[0]
    cols = c2.shape[1] // 2
    n2 = 2 * cols
    t = x12[0:parts, 0:n2]
    act = _COEF_SCALAR_ENGINE
    nisa.tensor_tensor(dst=t, data1=c2, data2=fl2, op=nl.subtract)
    nisa.tensor_scalar(
        dst=x12[0:parts, n2 : 2 * n2], data=t, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0, engine=act
    )
    nisa.tensor_scalar(dst=x03[0:parts, 0:n2], data=t, op0=nl.add, operand0=1.0, engine=act)
    nisa.tensor_scalar(
        dst=x03[0:parts, n2 : 2 * n2], data=t, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=2.0, engine=act
    )
    cc4 = cc.reshape_dim(1, (4, n2))
    c03 = cc4.slice(dim=1, start=0, end=4, step=3)
    c12 = cc4.slice(dim=1, start=1, end=3, step=1)
    x03v = x03.reshape_dim(1, (2, n2))
    x12v = x12.reshape_dim(1, (2, n2))
    a = _A
    # x - k is computed as x + (-k), the same rounding, so that these run on the Scalar Engine (multiply and add only)
    nisa.tensor_scalar(dst=c03, data=x03v, op0=nl.multiply, operand0=a, op1=nl.add, operand1=-5.0 * a, engine=act)
    nisa.tensor_tensor(dst=c03, data1=c03, data2=x03v, op=nl.multiply)
    nisa.scalar_tensor_tensor(dst=c03, data=c03, op0=nl.add, operand0=8.0 * a, op1=nl.multiply, operand1=x03v)
    nisa.tensor_scalar(dst=c03, data=c03, op0=nl.add, operand0=-4.0 * a, engine=act)
    nisa.tensor_scalar(
        dst=c12, data=x12v, op0=nl.multiply, operand0=a + 2.0, op1=nl.add, operand1=-(a + 3.0), engine=act
    )
    nisa.tensor_tensor(dst=c12, data1=c12, data2=x12v, op=nl.multiply)
    nisa.tensor_tensor(dst=c12, data1=c12, data2=x12v, op=nl.multiply)
    nisa.tensor_scalar(dst=c12, data=c12, op0=nl.add, operand0=1.0, engine=act)


def _stage_a_bc(ctx: _CtxBc, seg: tuple, t: dict, pos: tuple):
    """
    Stage A of the chunk at pos (its first pixel, (static, dynamic or None)); _stage_a_bc_sample for sample-layout
    plans. Index layout (pixel m * parts + p on partition m): the coordinates, their clamped floors and scratch
    entries, transposed into gather order on the Tensor Engine, the gather; then the coefficients from the coordinates
    in the sample layout (pixel r * cols + j on partition r).
    """
    if ctx.plan.sample:
        _stage_a_bc_sample(ctx, seg, t, pos)
        return
    start, dyn = pos
    n, parts, cols, _ = seg
    plan = ctx.plan
    N, C, H, W = ctx.input.shape
    T = ctx.T
    grid2 = ctx.grid.reshape((N * T, 2))
    cx = _load_coords(
        t["cx"][0:cols, 0 : 2 * parts],
        t["cx16"],
        grid2.ap(pattern=[[2 * parts, cols], [1, 2 * parts]], offset=(n * T + start) * 2, scalar_offset=dyn),
    )
    ti = []
    for i in range(8):
        ti.append(t["ti"][0:cols, i * _P_MAX : i * _P_MAX + parts])
    ix, iy, x0, y0, tmp, xc, yc, i0 = ti
    sizes = (W, H)
    for a in range(2):
        g = cx.slice(dim=1, start=a, end=2 * parts, step=2)
        c = (ix, iy)[a]
        s = sizes[a]
        sc = 0.5 * s
        if ctx.align_corners:
            sc = 0.5 * (s - 1)
        nisa.tensor_scalar(dst=c, data=g, op0=nl.add, operand0=1.0, op1=nl.multiply, operand1=sc)
        if not ctx.align_corners:
            nisa.tensor_scalar(dst=c, data=c, op0=nl.subtract, operand0=0.5)
        nisa.tensor_scalar(dst=c, data=c, op0=nl.maximum, operand0=-_COORD_MAX, op1=nl.minimum, operand1=_COORD_MAX)
        fl = (x0, y0)[a]
        _floor(fl, c, tmp)
        nisa.tensor_scalar(
            dst=(xc, yc)[a], data=fl, op0=nl.maximum, operand0=-3.0, op1=nl.minimum, operand1=float(s + 1)
        )
    nisa.scalar_tensor_tensor(dst=i0, data=yc, op0=nl.multiply, operand0=float(plan.ws), op1=nl.add, operand1=xc)
    idx = t["idx"]
    nisa.tensor_scalar(dst=idx[0:cols, 0:parts], data=i0, op0=nl.add, operand0=float(3 * plan.ws + 3))
    vidx = t["vidx"]
    ps = nl.ndarray((_P_MAX, _P_MAX), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_transpose(dst=ps[0:parts, 0:cols], data=idx[0:cols, 0:parts], engine=nisa.engine.tensor)
    nisa.tensor_copy(dst=vidx[0:parts, 0:cols], src=ps[0:parts, 0:cols], engine=nisa.engine.scalar)
    _gather_bc(ctx, n, t, parts, cols)
    cn = _load_coords(
        t["cn"][0:parts, 0 : 2 * cols],
        t["cn16"],
        grid2.ap(pattern=[[2 * cols, parts], [1, 2 * cols]], offset=(n * T + start) * 2, scalar_offset=dyn),
    )
    c2, fl2, x03, x12, cc, tmp2, _, _ = _sample_tiles_bc(t["ts"], parts, cols)
    _coords_bc(cn, c2, fl2, tmp2, ctx)
    _coefficients_bc(c2, fl2, x03, x12, cc)


def _stage_a_bc_sample(ctx: _CtxBc, seg: tuple, t: dict, pos: tuple):
    """
    _stage_a_bc for chunks of 128 partitions holding q = 128 / cols rows of cols pixels (cols a multiple of 32): every
    step in the sample layout, both axes per instruction; the scratch entries X[r, j] placed q times side by side, so
    that one Tensor Engine transpose and q strided copies put them in gather order (as grid_sample_3d's
    _stage3_a_sample). Then the gather and the coefficients.
    """
    start, dyn = pos
    n, parts, cols, _ = seg
    plan = ctx.plan
    N = ctx.input.shape[0]
    T = ctx.T
    q = parts // cols
    grid2 = ctx.grid.reshape((N * T, 2))
    cn = _load_coords(
        t["cn"][0:parts, 0 : 2 * cols],
        t["cn16"],
        grid2.ap(pattern=[[2 * cols, parts], [1, 2 * cols]], offset=(n * T + start) * 2, scalar_offset=dyn),
    )
    c2, fl2, x03, x12, cc, tmp, flc, ia = _sample_tiles_bc(t["ts"], parts, cols)
    _coords_bc(cn, c2, fl2, tmp, ctx)
    _entries_bc(fl2, flc, ia, ctx)
    X = t["idx"]
    nisa.tensor_scalar(
        dst=X[0:parts, 0:parts].reshape_dim(1, (q, cols)),
        data=ia.expand_dim(1).broadcast(1, q),
        op0=nl.add,
        operand0=float(3 * plan.ws + 3),
        engine=_COEF_SCALAR_ENGINE,
    )
    ps = nl.ndarray((_P_MAX, _P_MAX), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_transpose(dst=ps[0:parts, 0:parts], data=X[0:parts, 0:parts], engine=nisa.engine.tensor)
    vidx = t["vidx"]
    for h in range(q):
        nisa.tensor_copy(
            dst=vidx[h * cols : (h + 1) * cols, 0:cols],
            src=ps[h * cols : (h + 1) * cols, 0:parts].slice(dim=1, start=h, end=parts, step=q),
            engine=nisa.engine.scalar,
        )
    _gather_bc(ctx, n, t, parts, cols)
    _coefficients_bc(c2, fl2, x03, x12, cc)


def _gather_bc(ctx: _CtxBc, n: int, t: dict, parts: int, cols: int):
    """The chunk's batched indirect gather from batch n's scratch at the entries t["vidx"]: the rows land in the
    sample layout (pixel r * cols + j on partition r)."""
    plan = ctx.plan
    row = plan.row
    nisa.dma_copy(
        dst=t["rows"][0:parts, 0 : cols * row],
        src=ctx.scratch.ap(
            pattern=[[row, parts * cols], [1, row]],
            offset=n * plan.hs * plan.ws * row,
            vector_offset=t["vidx"][0:parts, 0:cols],
            indirect_dim=0,
        ),
        dge_mode=nisa.dge_mode.swdge,
    )


def _stage_b_bc(ctx: _CtxBc, seg: tuple, t: dict, pos: tuple):
    """
    Stage B of the chunk at pos: interpolate channel-planar in ATen's order: each tap row's four taps times the x
    coefficients (one multiply per tap row), added left to right over all rows at once (three adds), then the rows
    times the y coefficients (one multiply), added left to right (three adds); store (channel-major through the Tensor
    Engine with plan.tstore, else straight from the sample layout).
    """
    start, dyn = pos
    n, parts, cols, dst = seg
    plan = ctx.plan
    C = ctx.input.shape[1]
    nel = C * cols
    rows = t["rows"][0:parts, 0 : cols * plan.row].reshape_dim(1, (cols, 16 * C))
    cc = t["ts"][0:parts, 12 * cols : 20 * cols].reshape_dim(1, (4, 2 * cols))
    wx = cc.slice(dim=2, start=0, end=cols, step=1).expand_dim(2).broadcast(2, C)
    wy = cc.slice(dim=2, start=cols, end=2 * cols, step=1).expand_dim(2).broadcast(2, C)
    px = t["px"]
    for dy in range(4):
        # taps (dy, dx) of every pixel [parts, dx, c, j]
        tap = rows.slice(dim=2, start=dy * 4 * C, end=(dy + 1) * 4 * C, step=1).reshape_dim(2, (4, C))
        nisa.tensor_tensor(
            dst=px[0:parts, dy * 4 * nel : (dy + 1) * 4 * nel].reshape_dim(1, (4, C, cols)),
            data1=tap.permute((0, 2, 3, 1)),
            data2=wx,
            op=nl.multiply,
        )
    py = t["py"]
    pyv = py[0:parts, 0 : 4 * nel].reshape_dim(1, (4, nel))
    pxs = px[0:parts, 0 : 16 * nel].reshape_dim(1, (4, 4, nel))
    for dx in range(1, 4):
        a = pyv
        if dx == 1:
            a = pxs.select(2, 0)
        nisa.tensor_tensor(dst=pyv, data1=a, data2=pxs.select(2, dx), op=nl.add)
    py3 = py[0:parts, 0 : 4 * nel].reshape_dim(1, (4, C, cols))
    nisa.tensor_tensor(dst=py3, data1=py3, data2=wy, op=nl.multiply)
    acc = t["acc"][0:parts, 0:nel]
    # the tile the last add writes: the stored 16-bit tile (the add's own rounding is the cast), else acc
    last = acc
    if ctx.input.dtype != nl.float32 and not plan.tstore:
        last = t["res"][0:parts, 0:nel]
    for i in range(1, 4):
        a = acc
        if i == 1:
            a = py[0:parts, 0:nel]
        out = acc
        if i == 3:
            out = last
        nisa.tensor_tensor(dst=out, data1=a, data2=py[0:parts, i * nel : (i + 1) * nel], op=nl.add)
    if plan.tstore:
        _store_channel_major(
            ctx, t, last, False, parts, cols, (dyn,), _StoreTarget(dst.t, dst.base + start, dst.stride)
        )
    else:
        nisa.dma_copy(
            dst=dst.t.ap(
                pattern=[[cols, parts], [dst.stride, C], [1, cols]], offset=dst.base + start, scalar_offset=dyn
            ),
            src=last,
            dge_mode=nisa.dge_mode.hwdge,
        )
