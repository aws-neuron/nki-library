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

"""Grid sample of 5-D inputs (torch.nn.functional.grid_sample, aten.grid_sampler_3d) on trn2, by batched indirect DMA
gathers from an oct scratch (each entry a voxel's 2 x 2 x 2 neighbourhood) or a zero-padded channels-last copy."""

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
    _MODES,
    _P_MAX,
    _PADDING_MODES,
    _SBUF_SHARE,
    _SUPPORTED_TARGETS,
    _TRN2_SBUF_BYTES,
    _UNROLL_CHUNKS,
    _cm_zero_elems,
    _floor,
    _grid_sample_chunks,
    _grid_sample_loop,
    _load_coords,
    _source_coords,
    _store_channel_major,
    _StoreTarget,
    _target_supported,
    _tstore_regions,
    _zero_runs,
)

# oct scratch only while a batch's padded input (bytes) is at most this per output voxel: building it writes 8x the
# input, which pays off through the 7 gathered rows per sample it saves
_OCT_BYTES_PER_SAMPLE = 256
_BUILD_ELEMS = 4096  # elements per partition of one scratch-build tile's channels-last rows
_BUILD_UNROLL = 32  # scratch slices per batch whose build runs unrolled; beyond, a device loop over slice counters
_BUILD_LOOP_SLICES = 4  # uniform scratch slices per iteration of the build's device loop
# the queues the scratch build's DMAs are issued from, in turn: loads of one channel plane's rows (the software DGE
# spreads them evenly over the DMA engines, the Sync queue's hardware DGE does not), loads whose access pattern spans
# the channels (the software DGE splits those into 16-byte descriptors), and stores
_BUILD_LOAD_ENGINES = ("gpsimd",)
_BUILD_LOAD_ENGINES_3D = ("sync", "scalar")
_BUILD_STORE_ENGINE = "scalar"
# a build tile's sources load one DMA per channel (rows of one channel plane, contiguous) while they take at most
# _BUILD_SPLIT_DMAS DMAs and an input row has at least _BUILD_SPLIT_MIN_BYTES; else one DMA per source with the
# channels in its access pattern (whose descriptors alternate between channel planes and move slower)
_BUILD_SPLIT_DMAS = 16
_BUILD_SPLIT_MIN_BYTES = 512
_BUILD_SCALAR_TAPS = (3, 7)  # oct taps whose fp32 interleave copy runs on the Scalar Engine (the others on Vector)
_BLEND8_ELEMS = 256  # trilinear chunks of at most this many output elements per partition blend in 8 instructions
_TS_COLS = 20  # sample-layout working tiles per chunk, cols columns each (see _stage3_a_sample)


@nki.jit
def grid_sample_3d(
    input: nl.NkiTensor,
    grid: nl.NkiTensor,
    mode: str = "bilinear",
    padding_mode: str = "zeros",
    align_corners: bool = False,
) -> nl.NkiTensor:
    """
    Sample a volume at the grid's normalized coordinates, as torch.nn.functional.grid_sample for 5-D input
    (aten.grid_sampler_3d): trilinear ("bilinear") or nearest.

    The input is first rewritten into an HBM scratch in channels-last order with a zero border. For trilinear samples
    each scratch entry normally holds a voxel's 2 x 2 x 2 neighbourhood (the oct layout, 8 C contiguous elements), so a
    sample is one gathered row; an input much larger than the output, or whose oct scratch would pass 2 GiB, gathers
    the eight taps from the padded volume instead (the plain layout, 8 rows of C), as nearest samples gather one. Each
    chunk of up to 128 x 32 output voxels computes its scratch entries, moves them into gather order with a Tensor
    Engine transpose, fetches them with batched indirect DMA gathers and blends the taps with the trilinear weights,
    channel-planar. Chunks of 128 x 32 voxels do all of it in the sample layout (one voxel row per partition), the
    three axes' coordinates in one instruction per step. Coordinates follow ATen's fp32 operation order (the padding
    mode acts on each axis's source coordinate as in grid_sample; zeros relies on the zero border, onto which
    coordinates outside [-1, size] are clamped), and the weights and sums are ATen's: each tap weight the product
    (wx wy) wz of its axes' weights, the taps added in ATen's order (tnw, tne, tsw, tse, bnw, bne, bsw, bse). Scratch
    entries are indexed in fp32, so a batch's scratch must have fewer than 2^24 entries.

    The build rewrites one scratch slice at a time, in tiles of up to 128 rows, the next tile's loads issued before
    this tile's interleave and store: the input rows each tap needs load channel-planar (one DMA per channel plane
    for few channels, else one run of columns per channel and row) and are interleaved channels-last on the Vector and
    Scalar engines. Sampling is software-pipelined over up to 8 tile sets, as many as fit SBUF; a call of more than
    512 chunks runs each batch's steady state in a device loop. Chunks with more channels than gathered rows per
    partition are transposed channel-major on the Tensor Engine before the store. With LNC=2 both programs build
    halves of one shared scratch and meet at a core barrier, then each takes half of every batch's chunks.

    Dimensions:
        N: Batch size
        C: Channels
        D, H, W: Input depth, height and width
        Do, Ho, Wo: Output depth, height and width (the grid's)

    Args:
        input (nl.NkiTensor): [N, C, D, H, W], float32, bfloat16 or float16.
        grid (nl.NkiTensor): [N, Do, Ho, Wo, 3], normalized (x, y, z) sample coordinates (-1 and 1 are the input's
            edges), the dtype of input.
        mode (str): "bilinear" (trilinear) or "nearest" (round half to even, as torch).
        padding_mode (str): "zeros", "border" or "reflection".
        align_corners (bool): As torch: True maps -1 and 1 to the centers of the corner voxels, False to their outer
            edges.

    Returns:
        output (nl.NkiTensor): [N, C, Do, Ho, Wo] in input's dtype.

    Pseudocode:
        scratch[n, z, y, x] = 2 x 2 x 2 neighbourhood of zero-padded input[n] at (z, y, x), channels last
        for chunk of output voxels (128 partitions x cols):
            ix, iy, iz = unnormalize(grid[chunk]); apply padding_mode; clamp to [-1, W] x [-1, H] x [-1, D]
            x0, y0, z0 = floor(ix), floor(iy), floor(iz)
            rows = gather(scratch, ((z0 + 1) Hs + y0 + 1) Ws + x0 + 1)    # indirect DMA, one row per sample
            out[chunk] = sum over taps (dz, dy, dx) of (wx wy) wz * rows[tap]
    """
    _validate_grid_sample_3d_inputs(input, grid, mode, padding_mode)
    N, C, D, H, W = input.shape
    Do, Ho, Wo = grid.shape[1], grid.shape[2], grid.shape[3]
    T = Do * Ho * Wo
    dt = input.dtype
    elem_bytes = sizeinbytes(dt)
    budget = nl.tile_size.sbuf_fmax_bytes
    plan = _plan_grid_sample_3d(N, C, D, H, W, T, mode, elem_bytes, budget)
    kernel_assert(
        plan.ds * plan.hs * plan.ws < _MAX_EXACT,
        f"grid_sample_3d: input {D} x {H} x {W}: a scratch of {plan.ds} x {plan.hs} x {plan.ws} entries per batch is "
        "past fp32 index arithmetic (2^24 entries)",
    )
    kernel_assert(T < _MAX_PIXELS, f"grid_sample_3d: output {Do} x {Ho} x {Wo} has 2^31 voxels or more")
    kernel_assert(
        _grid_sample_3d_offsets_fit(plan, C, D, H, W),
        f"grid_sample_3d: input {C} x {D} x {H} x {W}: a batch's input or scratch has 2^31 elements or more",
    )
    kernel_assert(
        _grid_sample_3d_sbuf_bytes(plan, C, elem_bytes) <= _SBUF_SHARE * budget,
        f"grid_sample_3d: C = {C} channels do not fit in SBUF",
    )
    output = nl.ndarray((N, C, Do, Ho, Wo), dtype=dt, buffer=nl.shared_hbm)
    _, n_prgs, prg_id = get_verified_program_sharding_info("grid_sample_3d", (0, 1))
    kind = nl.private_hbm
    if n_prgs > 1:
        kind = nl.shared_hbm
    scratch = nl.ndarray((N * plan.ds * plan.hs * plan.ws, plan.row), dtype=dt, buffer=kind, name="gs3_scratch")
    _build_3d(input, scratch, plan, n_prgs, prg_id)
    if n_prgs > 1:
        nisa.core_barrier(scratch, (0, 1))
    parts, cols, n_full, tail = _grid_sample_chunks(T, plan.cols)
    consts = None
    if padding_mode != "reflection":
        consts = _coord_consts_3d(cols, (W, H, D), padding_mode, align_corners)
    ctx = _Ctx3d(input, grid, scratch, plan, mode, padding_mode, align_corners, elem_bytes, T, consts)
    n_chunks = n_full
    if tail >= 0:
        n_chunks = n_full + 1
    count = div_ceil(n_chunks, n_prgs)
    first = min(count * prg_id, n_chunks - count)
    out = output.reshape((N * C * T, 1))
    for n in range(N):
        dst = _StoreTarget(out, n * C * T, T)
        _sample_3d(ctx, n, parts, cols, first, count, n_full, tail, dst, N * count <= _UNROLL_CHUNKS)
    return output


def grid_sample_3d_supported(
    input_shape: tuple[int, ...],
    grid_shape: tuple[int, ...],
    dtype: str,
    mode: str,
    padding_mode: str,
    platform_target: str,
    grid_dtype: Optional[str] = None,
) -> bool:
    """
    Whether grid_sample_3d accepts a call, decided on the host without tracing the kernel: the checks it makes while
    tracing, so that a caller (torch-neuronx's grid_sampler_3d decomposition) can route the call to the kernel or keep
    its own decomposition. True does not say that the kernel is the faster choice.

    True when the platform is trn2, the installed nki is 0.7.0 or later, input is [N, C, D, H, W] and grid
    [N, Do, Ho, Wo, 3] with no empty dimension, mode, padding_mode and the dtype are ones grid_sample_3d supports, the
    grid has the input's dtype, and the call fits the kernel's limits: scratch entries indexed in fp32 (fewer than 2^24
    per batch), fewer than 2^31 output voxels and input and scratch elements per batch, and its tiles in SBUF.

    Args:
        input_shape (tuple[int, ...]): The input's shape, [N, C, D, H, W].
        grid_shape (tuple[int, ...]): The grid's shape, [N, Do, Ho, Wo, 3].
        dtype (str): The input's dtype name: "float32", "bfloat16" or "float16".
        mode (str): "bilinear" or "nearest".
        padding_mode (str): "zeros", "border" or "reflection".
        platform_target (str): The Neuron platform the call compiles for, as torch-neuronx's get_platform_target()
            names it ("trn1", "trn2", "trn3"). grid_sample_3d compiles for trn2 and trn3 and has run on trn2
            only: only trn2 is reported (grid_sample's _SUPPORTED_TARGETS).
        grid_dtype (Optional[str]): The grid's dtype name. None means the input's.

    Returns:
        bool: Whether grid_sample_3d accepts the call.
    """
    if platform_target not in _SUPPORTED_TARGETS or not _GRID_SAMPLE_NKI_SUPPORTED:
        return False
    if mode not in _MODES or padding_mode not in _PADDING_MODES:
        return False
    if dtype not in _DTYPE_BYTES or (dtype if grid_dtype is None else grid_dtype) != dtype:
        return False
    if len(input_shape) != 5 or len(grid_shape) != 5 or grid_shape[4] != 3 or grid_shape[0] != input_shape[0]:
        return False
    N, C, D, H, W = (int(d) for d in input_shape)
    Do, Ho, Wo = int(grid_shape[1]), int(grid_shape[2]), int(grid_shape[3])
    if min(N, C, D, H, W, Do, Ho, Wo) < 1:
        return False
    elem_bytes = _DTYPE_BYTES[dtype]
    T = Do * Ho * Wo
    plan = _plan_grid_sample_3d(N, C, D, H, W, T, mode, elem_bytes, _TRN2_SBUF_BYTES)
    return (
        plan.ds * plan.hs * plan.ws < _MAX_EXACT
        and T < _MAX_PIXELS
        and _grid_sample_3d_offsets_fit(plan, C, D, H, W)
        and _grid_sample_3d_sbuf_bytes(plan, C, elem_bytes) <= _SBUF_SHARE * _TRN2_SBUF_BYTES
    )


def _grid_sample_3d_offsets_fit(plan: "_Plan3d", C: int, D: int, H: int, W: int) -> bool:
    """Whether a batch's input and scratch have fewer than 2^31 elements: the build's device loop offsets them by
    32-bit scalars."""
    return C * D * H * W < _MAX_PIXELS and plan.ds * plan.hs * plan.ws * plan.row < _MAX_PIXELS


class _Plan3d(nl.NKIObject):
    """Scratch layout and chunking of one grid_sample_3d call (see _plan_grid_sample_3d)."""

    def __init__(
        self,
        oct: bool,
        ds: int,
        hs: int,
        ws: int,
        row: int,
        taps: int,
        cols: int,
        seg: int,
        tstore: bool,
        sample: bool,
        blend8: bool,
    ):
        self.oct = oct  # True: one scratch row per trilinear sample (its 2 x 2 x 2 neighbourhood, 8 C elements)
        self.ds = ds  # scratch slices per batch
        self.hs = hs  # scratch rows per slice
        self.ws = ws  # scratch entries per row
        self.row = row  # elements per scratch entry (8 C for oct, C otherwise)
        self.taps = taps  # gathers per chunk: 1 (oct or nearest) or 8 (plain trilinear)
        self.cols = cols  # output voxels per partition of a chunk, at most
        self.seg = seg  # scratch-build tile width in scratch entries
        # True: chunks are transposed channel-major on the Tensor Engine before the store (see _store_channel_major)
        self.tstore = tstore
        self.sample = sample  # True: stage A runs in the sample layout (_stage3_a_sample)
        self.blend8 = blend8  # True: the eight tap products of a chunk in one instruction (see _stage3_b)
        self.depth = 2  # chunks in flight in the sampling pipeline (tile sets), 2 .. _MAX_DEPTH


def _plan_grid_sample_3d(
    N: int,
    C: int,
    D: int,
    H: int,
    W: int,
    T: int,
    mode: str,
    elem_bytes: int,
    sbuf_bytes: int = _TRN2_SBUF_BYTES,
) -> _Plan3d:
    """
    Scratch layout and chunking of grid_sample_3d (T output voxels per batch). Trilinear samples gather from the oct
    scratch, entry (z, y, x) holding taps (dz, dy, dx) of padded voxel (z, y, x) at k = 4 dz + 2 dy + dx (8 C
    contiguous elements, one gathered row per sample), while it fits _MAX_SCRATCH_BYTES and the input is not much
    larger than the output (see _OCT_BYTES_PER_SAMPLE); otherwise from the zero-padded channels-last volume (8 rows of C
    per sample; one for nearest). Chunks hold up to _MAX_COLS_DEEP voxels per partition, fewer when their gathered
    rows would pass _GATHER_BYTES; chunks with more channels than gathered rows per partition store channel-major. The
    channel-major store's tile, then the oct layout, give way when SBUF runs short; then as many chunks in flight as
    fit.
    """
    in_bytes = (D + 2) * (H + 2) * (W + 2) * C * elem_bytes
    layouts = [False]
    if mode == "bilinear" and N * 8 * in_bytes <= _MAX_SCRATCH_BYTES and in_bytes <= _OCT_BYTES_PER_SAMPLE * T:
        layouts = [True, False]
    plan = None
    for oct in layouts:
        for allow_tstore in (True, False):
            cand = _plan_layout_3d(C, D, H, W, T, mode, elem_bytes, oct, allow_tstore)
            fits = _grid_sample_3d_sbuf_bytes(cand, C, elem_bytes) <= _SBUF_SHARE * sbuf_bytes
            if plan is None and (fits or (not oct and not allow_tstore)):
                plan = cand
    depth = 2
    for d in range(3, _MAX_DEPTH + 1):
        plan.depth = d
        if depth == d - 1 and _grid_sample_3d_sbuf_bytes(plan, C, elem_bytes) <= _SBUF_SHARE * sbuf_bytes:
            depth = d
    plan.depth = depth
    return plan


def _plan_layout_3d(
    C: int, D: int, H: int, W: int, T: int, mode: str, elem_bytes: int, oct: bool, allow_tstore: bool
) -> _Plan3d:
    """_plan_grid_sample_3d for one scratch layout, with or without the channel-major store. The plain trilinear
    layout pads two more slices, rows and columns (taps at floor + 1 of a coordinate clamped to the size). Stage A
    runs in the sample layout when the chunks hold 32 voxels per partition (each block of cols index partitions must
    start at a multiple of 32: engine accesses do), else in the index layout."""
    pad = 2
    row = C
    taps = 1
    if oct:
        row = 8 * C
    elif mode == "bilinear":
        pad = 3
        taps = 8
    cols = max(1, min(_MAX_COLS_DEEP, _GATHER_BYTES // (taps * row * elem_bytes)))
    tstore = allow_tstore and C > taps * cols
    ws = W + pad
    seg = max(1, min(ws, _BUILD_ELEMS // row))
    parts, seg_cols, _, _ = _grid_sample_chunks(T, cols)
    sample = parts == _P_MAX and seg_cols % 32 == 0
    blend8 = mode == "bilinear" and C * cols <= _BLEND8_ELEMS
    return _Plan3d(oct, D + pad, H + pad, ws, row, taps, cols, seg, tstore, sample, blend8)


def _grid_sample_3d_sbuf_bytes(plan: _Plan3d, C: int, elem_bytes: int) -> int:
    """
    Estimated SBUF bytes per partition of grid_sample_3d: plan.depth sets of chunk tiles (coordinates in the sample
    layout and, for index-layout plans, the index layout, scratch entries and their transposed indices, gathered rows,
    working tiles, the blend's fp32 sum, products and the eight weights for trilinear, the stored 16-bit tile, the
    channel-major store tile), the chunk counters, the coordinate constants, and the scratch build's two tile sets
    and zero tile.
    """
    cols, taps, row = plan.cols, plan.taps, plan.row
    bilinear = plan.oct or taps == 8
    one = 3 * cols * 4 + taps * cols * 4 + taps * cols * row * elem_bytes + _TS_COLS * cols * 4
    if elem_bytes < 4:
        one = one + 3 * cols * elem_bytes
    if plan.sample:
        one = one + _P_MAX * 4
    else:
        one = one + 3 * _P_MAX * 4 + taps * _P_MAX * 4 + 10 * _P_MAX * 4
        if elem_bytes < 4:
            one = one + 3 * _P_MAX * elem_bytes
    if bilinear:
        n_prod = C * cols
        if plan.blend8:
            n_prod = 8 * C * cols
        one = one + (C * cols + n_prod + 8 * cols) * 4
    if not plan.tstore and (not bilinear or elem_bytes < 4) and (bilinear or C > 1):
        one = one + C * cols * elem_bytes
    if plan.tstore:
        one = one + _tstore_regions(plan, C, elem_bytes) * _P_MAX * cols * elem_bytes
    n_src = 1
    if plan.oct:
        n_src = 4
    build = 2 * (n_src * C * (plan.seg + 1) + plan.seg * row) * elem_bytes + _cm_zero_elems(C, elem_bytes) * elem_bytes
    return plan.depth * one + 2 * _P_MAX * 4 + 16 + 6 * cols * 4 + build


class _Ctx3d(nl.NKIObject):
    """The tensors and options every chunk of a call shares (and what _store_channel_major reads)."""

    def __init__(
        self,
        input: nl.NkiTensor,
        grid: nl.NkiTensor,
        scratch: nl.NkiTensor,
        plan: _Plan3d,
        mode: str,
        padding_mode: str,
        align_corners: bool,
        elem_bytes: int,
        T: int,
        consts: tuple[nl.NkiTensor, nl.NkiTensor] | None,
    ):
        self.input = input
        self.grid = grid
        self.scratch = scratch
        self.plan = plan
        self.mode = mode
        self.padding_mode = padding_mode
        self.align_corners = align_corners
        self.elem_bytes = elem_bytes
        self.T = T
        # zeros and border padding: per-axis constants of the sample layout's coordinate transform (see
        # _coords_sample_3d), [128, 3 cols] fp32 each, axis a (x, y, z) at columns a cols ..
        self.consts = consts


def _validate_grid_sample_3d_inputs(input: nl.NkiTensor, grid: nl.NkiTensor, mode: str, padding_mode: str):
    """Validate shapes, dtypes and options of grid_sample_3d."""
    kernel_assert(_target_supported(), "grid_sample_3d supports trn2 and trn3 (NeuronCore-v3 and v4) only")
    kernel_assert(
        _GRID_SAMPLE_NKI_SUPPORTED,
        f"grid_sample_3d needs nki 0.7.0 or later (Neuron SDK 2.33), got {nki.__version__}: earlier releases reject "
        "its batched indirect DMA gathers",
    )
    kernel_assert(len(input.shape) == 5, f"input must be [N, C, D, H, W], got {input.shape}")
    kernel_assert(len(grid.shape) == 5 and grid.shape[4] == 3, f"grid must be [N, Do, Ho, Wo, 3], got {grid.shape}")
    kernel_assert(grid.shape[0] == input.shape[0], f"batch mismatch: input {input.shape} vs grid {grid.shape}")
    kernel_assert(mode in _MODES, f"mode must be one of {_MODES}, got {mode}")
    kernel_assert(padding_mode in _PADDING_MODES, f"padding_mode must be one of {_PADDING_MODES}, got {padding_mode}")
    kernel_assert(
        input.dtype == nl.float32 or input.dtype == nl.bfloat16 or input.dtype == nl.float16,
        f"input dtype must be float32, bfloat16 or float16, got {input.dtype}",
    )
    kernel_assert(grid.dtype == input.dtype, f"grid dtype {grid.dtype} must match input dtype {input.dtype}")


def _build_3d(input: nl.NkiTensor, scratch: nl.NkiTensor, plan: _Plan3d, n_prgs: int, prg_id: int):
    """
    The scratch of every batch, slice by slice. Plain: entry (z, y, x) holds voxel (z - 1, y - 1, x - 1); oct: tap
    (dz, dy, dx) of entry (z, y, x) holds voxel (z - 1 + dz, y - 1 + dy, x - 1 + dx); zeros outside the input. Slices
    whose every tap is outside the input are cleared by DMAs from a zero tile; the others build in tiles of up to 128
    rows by plan.seg entries (_build_3d_load, _build_3d_store), software-pipelined over two tile sets: a tile's loads
    are issued before the previous tile's interleave and store. The slices whose taps all lie inside the input (the
    uniform ones) are split between the n_prgs programs (the scratch is shared; the caller places a core barrier) and,
    past _BUILD_UNROLL per program, run in a device loop of _BUILD_LOOP_SLICES slices per iteration, their DMAs
    offset by the loop index (an NkiScalar); the edge slices are built by every program (the same values twice).
    """
    N, C, D, H, W = input.shape
    dt = input.dtype
    ds, hs, ws, row = plan.ds, plan.hs, plan.ws, plan.row
    sc = scratch.reshape((N * ds * hs * ws * row, 1))
    inp = input.reshape((N * C * D * H * W, 1))
    zl = _cm_zero_elems(C, sizeinbytes(dt))
    zero = nl.ndarray((_P_MAX, zl), dtype=dt, buffer=nl.sbuf)
    nisa.memset(dst=zero, value=0.0)
    n_src = 1
    n_dz = 1
    if plan.oct:
        n_src = 4
        n_dz = 2
    sets = []
    for s in range(2):
        srcs = []
        for i in range(n_src):
            srcs.append(nl.ndarray((_P_MAX, C * (plan.seg + 1)), dtype=dt, buffer=nl.sbuf))
        q = nl.ndarray((_P_MAX, plan.seg * row), dtype=dt, buffer=nl.sbuf)
        sets.append((srcs, q))
    bc = (inp, sc, plan, C, D, H, W, sets)
    # uniform slices: z in [lo, hi) read input slices z - 1 (plain) or z - 1 and z (oct), all inside it
    lo = 1
    hi = D + 1
    if plan.oct:
        hi = D
    n_u = max(0, hi - lo)
    cnt_u = div_ceil(n_u, n_prgs)
    first_u = min(cnt_u * prg_id, n_u - cnt_u)
    n_it = 0
    if cnt_u > _BUILD_UNROLL:
        n_it = cnt_u // _BUILD_LOOP_SLICES
    for n in range(N):
        tiles = []
        for z in range(ds):
            if z < lo or z >= hi:
                inside = False
                for dz in range(n_dz):
                    if 0 <= z - 1 + dz < D:
                        inside = True
                if inside:
                    tiles = tiles + _build_3d_tiles(plan, n, z, None)
                else:
                    _zero_runs(sc, ((n * ds + z) * hs) * ws * row, hs * ws, row, row, zero, zl)
        for u in range(first_u + n_it * _BUILD_LOOP_SLICES, first_u + cnt_u):
            tiles = tiles + _build_3d_tiles(plan, n, lo + u, None)
        _build_3d_run(bc, tiles)
        if n_it > 0:

            def body(i):
                dyn = (i * (_BUILD_LOOP_SLICES * H * W), i * (_BUILD_LOOP_SLICES * hs * ws * row))
                tl = []
                for k in range(_BUILD_LOOP_SLICES):
                    tl = tl + _build_3d_tiles(plan, n, lo + first_u + k, dyn)
                _build_3d_run(bc, tl)

            nl.fori_loop(0, n_it, body)


def _build_3d_tiles(plan: _Plan3d, n: int, z: int, dyn: tuple | None) -> list:
    """The build tiles of scratch slice z of batch n: (n, z, first row, first entry, dyn), dyn the device loop's
    (input, scratch) element offsets of the slice past z (NkiScalars) or None."""
    tiles = []
    for y0 in range(0, plan.hs, _P_MAX):
        for x0 in range(0, plan.ws, plan.seg):
            tiles.append((n, z, y0, x0, dyn))
    return tiles


def _build_3d_run(bc: tuple, tiles: list):
    """Build tiles in order over the two tile sets, each tile's loads issued ahead of the previous tile's interleave
    and store."""
    sets = bc[7]
    for t in range(len(tiles) + 1):
        if t < len(tiles):
            _build_3d_load(bc, tiles[t], sets[t % 2][0])
        if t > 0:
            _build_3d_store(bc, tiles[t - 1], sets[(t - 1) % 2])


def _build_3d_load(bc: tuple, tile: tuple, srcs: list):
    """
    The source tiles of a build tile (scratch rows y0 .. y0 + r - 1, entries x0 .. x0 + wseg - 1 of slice z): oct, one
    per (dz, dy); plain, one. Each loads channel-planar: partition p holds, per channel, the input row
    (z - 1 + dz, y0 + p - 1 + dy) at columns x0 - 1 .. (one more for oct), zeros outside the input; the tile is
    cleared first where the load does not cover it. While a tile's sources take at most _BUILD_SPLIT_DMAS DMAs they
    load one per channel; the loads alternate between the queues of _BUILD_LOAD_ENGINES.
    """
    inp, sc, plan, C, D, H, W, sets = bc
    n, z, y0, x0, dyn = tile
    r = min(_P_MAX, plan.hs - y0)
    wseg = min(plan.seg, plan.ws - x0)
    wsrc = wseg
    pairs = [(0, 0)]
    if plan.oct:
        wsrc = wseg + 1
        pairs = [(0, 0), (0, 1), (1, 0), (1, 1)]
    d_in = None
    if dyn is not None:
        d_in = dyn[0]
    split = C == 1 or (len(pairs) * C <= _BUILD_SPLIT_DMAS and W * sizeinbytes(inp.dtype) >= _BUILD_SPLIT_MIN_BYTES)
    engines = _BUILD_LOAD_ENGINES
    if not split:
        engines = _BUILD_LOAD_ENGINES_3D
    k = 0
    for i in range(len(pairs)):
        dz, dy = pairs[i]
        src = srcs[i][0:r, 0 : C * wsrc]
        zz = z - 1 + dz
        z_in = 0 <= zz < D
        p_lo = max(0, 1 - dy - y0)
        p_hi = min(r, H + 1 - dy - y0)
        j_lo = max(0, 1 - x0)
        j_hi = min(wsrc, W + 1 - x0)
        covered = p_lo == 0 and p_hi == r and j_lo == 0 and j_hi == wsrc and z_in
        if not covered:
            nisa.memset(dst=src, value=0.0)
        if z_in and p_lo < p_hi and j_lo < j_hi:
            off = (n * C * D + zz) * H * W + (y0 + p_lo + dy - 1) * W + x0 - 1 + j_lo
            if split:
                for c in range(C):
                    _build_3d_dma(
                        srcs[i][p_lo:p_hi, c * wsrc + j_lo : c * wsrc + j_hi],
                        inp.ap(
                            pattern=[[W, p_hi - p_lo], [1, j_hi - j_lo]], offset=off + c * D * H * W, scalar_offset=d_in
                        ),
                        engines[k % len(engines)],
                    )
                    k = k + 1
            else:
                _build_3d_dma(
                    srcs[i][p_lo:p_hi, 0 : C * wsrc]
                    .reshape_dim(1, (C, wsrc))
                    .slice(dim=2, start=j_lo, end=j_hi, step=1),
                    inp.ap(
                        pattern=[[W, p_hi - p_lo], [D * H * W, C], [1, j_hi - j_lo]], offset=off, scalar_offset=d_in
                    ),
                    engines[k % len(engines)],
                )
                k = k + 1


def _build_3d_store(bc: tuple, tile: tuple, tset: tuple):
    """
    Interleave a build tile's source tiles channels-last into q (oct: tap k = 4 dz + 2 dy + dx of entry x at
    x * 8 C + k * C, on the Vector Engine, and on the Scalar Engine for the fp32 taps in _BUILD_SCALAR_TAPS), and store
    q with one DMA from _BUILD_STORE_ENGINE's queue.
    """
    inp, sc, plan, C, D, H, W, sets = bc
    n, z, y0, x0, dyn = tile
    srcs, q = tset
    dt = inp.dtype
    row = plan.row
    r = min(_P_MAX, plan.hs - y0)
    wseg = min(plan.seg, plan.ws - x0)
    if plan.oct:
        wsrc = wseg + 1
        qv = q[0:r, 0 : wseg * row].reshape_dim(1, (wseg, 8 * C))
        for i in range(4):
            planar = srcs[i][0:r, 0 : C * wsrc].reshape_dim(1, (C, wsrc))
            for dx in range(2):
                k = 2 * i + dx
                eng = nisa.engine.vector
                if dt == nl.float32 and k in _BUILD_SCALAR_TAPS:
                    eng = nisa.engine.scalar
                nisa.tensor_copy(
                    dst=qv.slice(dim=2, start=k * C, end=(k + 1) * C, step=1).permute((0, 2, 1)),
                    src=planar.slice(dim=2, start=dx, end=dx + wseg, step=1),
                    engine=eng,
                )
    else:
        nisa.tensor_copy(
            dst=q[0:r, 0 : wseg * C].reshape_dim(1, (wseg, C)).permute((0, 2, 1)),
            src=srcs[0][0:r, 0 : C * wseg].reshape_dim(1, (C, wseg)),
            engine=nisa.engine.vector,
        )
    d_sc = None
    if dyn is not None:
        d_sc = dyn[1]
    off = ((n * plan.ds + z) * plan.hs + y0) * plan.ws * row + x0 * row
    _build_3d_dma(
        sc.ap(pattern=[[plan.ws * row, r], [1, wseg * row]], offset=off, scalar_offset=d_sc),
        q[0:r, 0 : wseg * row],
        _BUILD_STORE_ENGINE,
    )


def _build_3d_dma(dst: nl.NkiTensor, src: nl.NkiTensor, eng: str):
    """A scratch-build copy from the queue of eng: "sync" or "scalar" (hardware DGE), "gpsimd" (software DGE)."""
    if eng == "gpsimd":
        nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.swdge)
    elif eng == "scalar":
        nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar)
    else:
        nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)


def _coord_consts_3d(
    cols: int, sizes: tuple[int, int, int], padding_mode: str, align_corners: bool
) -> tuple[nl.NkiTensor, nl.NkiTensor]:
    """
    The sample layout's per-axis constants for zeros and border padding (see _coords_sample_3d), [128, 3 cols] fp32,
    axis a (sizes: W, H, D) at columns a cols ..: the unnormalization's scale ((size - 1) / 2 with align_corners,
    else size) and the clamp's upper bound (size for zeros, size - 1 for border).
    """
    scale = nl.ndarray((_P_MAX, 3 * cols), dtype=nl.float32, buffer=nl.sbuf)
    hi = nl.ndarray((_P_MAX, 3 * cols), dtype=nl.float32, buffer=nl.sbuf)
    for a in range(3):
        s = sizes[a]
        sc = float(s)
        if align_corners:
            sc = 0.5 * (s - 1)
        top = float(s)
        if padding_mode == "border":
            top = float(s - 1)
        nisa.memset(dst=scale[0:_P_MAX, a * cols : (a + 1) * cols], value=sc)
        nisa.memset(dst=hi[0:_P_MAX, a * cols : (a + 1) * cols], value=top)
    return (scale, hi)


def _sample_3d(
    ctx: _Ctx3d,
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
    Chunks first .. first + count - 1 of batch n (chunk j at voxel j * parts * cols for j < n_full, chunk n_full at
    voxel tail), stored channel-major at dst, as grid_sample's _sample_segment schedules them: stage A (coordinates,
    scratch entries, gathers, weights) runs D - 1 chunks ahead of stage B (blend, store) over D tile sets. A chunk's
    position is its first voxel within the batch, (static voxel, dynamic voxels or None): the unrolled chunks' are
    static (the last chunk's at its own voxel), and the device loop's add the loop index times the voxels of one
    iteration, an NkiScalar the DMAs take as their scalar offset.
    """
    plan = ctx.plan
    chunk = parts * cols
    D = min(plan.depth, count)
    bufs = []
    for s in range(D):
        bufs.append(_buffers_3d(plan, ctx.input.shape[1], ctx.input.dtype, ctx.mode))
    seg = (n, parts, cols, dst)
    last_start = tail
    if first + count - 1 < n_full:
        last_start = (first + count - 1) * chunk
    starts = []
    for c in range(count):
        starts.append((first + c) * chunk)
    starts[count - 1] = last_start
    for j in range(D - 1):
        _stage3_a(ctx, seg, bufs[j % D], (starts[j], None))
    per_it, n_loop = _grid_sample_loop(count, D, unroll)
    if n_loop > 0:

        def body(i):
            dyn = i * (per_it * chunk)
            for r in range(per_it):
                _stage3_a(ctx, seg, bufs[(r + D - 1) % D], (starts[D - 1 + r], dyn))
                _stage3_b(ctx, seg, bufs[r % D], (starts[r], dyn))

        nl.fori_loop(0, n_loop, body)
    for i in range(n_loop * per_it, count):
        j = i + D - 1
        if j < count:
            _stage3_a(ctx, seg, bufs[j % D], (starts[j], None))
        _stage3_b(ctx, seg, bufs[i % D], (starts[i], None))


def _buffers_3d(plan: _Plan3d, C: int, dt: nki.dtype, mode: str) -> dict:
    """One set of per-chunk tiles."""
    cols, taps = plan.cols, plan.taps
    t = {}
    t["cn"] = nl.ndarray((_P_MAX, 3 * cols), dtype=nl.float32, buffer=nl.sbuf)
    t["cn16"] = None
    if dt != nl.float32:
        t["cn16"] = nl.ndarray((_P_MAX, 3 * cols), dtype=dt, buffer=nl.sbuf)
    if plan.sample:
        t["idx"] = nl.ndarray((_P_MAX, _P_MAX), dtype=nl.float32, buffer=nl.sbuf)
    else:
        t["cx"] = nl.ndarray((_P_MAX, 3 * _P_MAX), dtype=nl.float32, buffer=nl.sbuf)
        t["cx16"] = None
        if dt != nl.float32:
            t["cx16"] = nl.ndarray((_P_MAX, 3 * _P_MAX), dtype=dt, buffer=nl.sbuf)
        t["idx"] = nl.ndarray((_P_MAX, taps * _P_MAX), dtype=nl.float32, buffer=nl.sbuf)
        # coordinate working tiles of the index layout [cols, parts]
        t["ti"] = nl.ndarray((_P_MAX, 10 * _P_MAX), dtype=nl.float32, buffer=nl.sbuf)
    t["vidx"] = nl.ndarray((_P_MAX, taps * cols), dtype=nl.uint32, buffer=nl.sbuf)
    t["rows"] = nl.ndarray((_P_MAX, taps * cols * plan.row), dtype=dt, buffer=nl.sbuf)
    # coordinate working tiles of the sample layout [parts, cols] (see _sample_tiles_3d)
    t["ts"] = nl.ndarray((_P_MAX, _TS_COLS * cols), dtype=nl.float32, buffer=nl.sbuf)
    bilinear = mode == "bilinear"
    if bilinear:
        n_prod = C * cols
        if plan.blend8:
            n_prod = 8 * C * cols
        t["acc"] = nl.ndarray((_P_MAX, C * cols), dtype=nl.float32, buffer=nl.sbuf)
        t["prod"] = nl.ndarray((_P_MAX, n_prod), dtype=nl.float32, buffer=nl.sbuf)
        t["wts"] = nl.ndarray((_P_MAX, 8 * cols), dtype=nl.float32, buffer=nl.sbuf)
    t["res"] = None
    if not plan.tstore and (not bilinear or dt != nl.float32) and (bilinear or C > 1):
        t["res"] = nl.ndarray((_P_MAX, C * cols), dtype=dt, buffer=nl.sbuf)
    t["tst"] = None
    if plan.tstore:
        t["tst"] = nl.ndarray(
            (_P_MAX, _tstore_regions(plan, C, sizeinbytes(dt)) * _P_MAX * cols), dtype=dt, buffer=nl.sbuf
        )
    return t


def _sample_tiles_3d(ts: nl.NkiTensor, parts: int, cols: int) -> tuple:
    """Views of the sample layout's working tiles: (coordinates [ix | iy | iz], their floors, the products of the x
    and y weights (4 cols), three working tiles of 3 cols, one of cols). The coordinates and floors are adjacent:
    _weights_3d turns them into the weights [G | F] in place."""
    c3 = ts[0:parts, 0 : 3 * cols]
    fl3 = ts[0:parts, 3 * cols : 6 * cols]
    wxy = ts[0:parts, 6 * cols : 10 * cols]
    tmp = (ts[0:parts, 10 * cols : 13 * cols], ts[0:parts, 13 * cols : 16 * cols], ts[0:parts, 16 * cols : 19 * cols])
    ia = ts[0:parts, 19 * cols : 20 * cols]
    return c3, fl3, wxy, tmp, ia


def _coords_3d(
    c: nl.NkiTensor,
    out: list[nl.NkiTensor],
    floors: list[nl.NkiTensor],
    tmp: tuple[nl.NkiTensor, nl.NkiTensor, nl.NkiTensor],
    ctx: _Ctx3d,
):
    """Index layout: from interleaved (x, y, z) coordinates c [rows, 3 cols]: the source coordinates out = [ix, iy, iz]
    (see grid_sample's _source_coords) and floors = their floors (bilinear) or nearest integers (nearest, half to
    even)."""
    N, C, D, H, W = ctx.input.shape
    cols = out[0].shape[1]
    sizes = (W, H, D)
    for a in range(3):
        g = c.slice(dim=1, start=a, end=3 * cols, step=3)
        _source_coords(out[a], g, sizes[a], ctx.align_corners, ctx.padding_mode, tmp)
        if ctx.mode == "nearest":
            # the fp32 -> int32 conversion rounds half to even, as torch's nearbyint
            nisa.tensor_copy(dst=tmp[0].view(nl.int32), src=out[a], engine=nisa.engine.vector)
            nisa.tensor_copy(dst=floors[a], src=tmp[0].view(nl.int32), engine=nisa.engine.vector)
        else:
            _floor(floors[a], out[a], tmp[0])


def _coords_sample_3d(
    cn: nl.NkiTensor,
    c3: nl.NkiTensor,
    fl3: nl.NkiTensor,
    tmp: tuple[nl.NkiTensor, nl.NkiTensor, nl.NkiTensor],
    ctx: _Ctx3d,
):
    """
    Sample layout: from interleaved (x, y, z) coordinates cn [parts, 3 cols], c3 = [ix | iy | iz] (each axis's source
    coordinate, as grid_sample's _source_coords computes it) and fl3 = their floors (trilinear) or nearest integers
    (nearest, half to even). Zeros and border padding take every step over the three axes in one instruction, the
    axes' sizes from ctx.consts: with align_corners, ATen's ((g + 1) / 2) (size - 1) is (g + 1) ((size - 1) / 2) with
    the same rounding (the halving is exact), else ((g + 1) size - 1) / 2; then the clamp. Reflection transforms the
    three axes at once when their sizes are equal, else one axis at a time. tmp: three [parts, 3 cols] working tiles.
    """
    N, C, D, H, W = ctx.input.shape
    parts = c3.shape[0]
    cols = c3.shape[1] // 3
    sizes = (W, H, D)
    if ctx.padding_mode == "reflection":
        if W == H and H == D:
            _source_coords(
                c3.reshape_dim(1, (3, cols)),
                cn.reshape_dim(1, (cols, 3)).permute((0, 2, 1)),
                W,
                ctx.align_corners,
                ctx.padding_mode,
                (tmp[0].reshape_dim(1, (3, cols)), tmp[1].reshape_dim(1, (3, cols)), tmp[2].reshape_dim(1, (3, cols))),
            )
        else:
            for a in range(3):
                _source_coords(
                    c3[0:parts, a * cols : (a + 1) * cols],
                    cn.slice(dim=1, start=a, end=3 * cols, step=3),
                    sizes[a],
                    ctx.align_corners,
                    ctx.padding_mode,
                    (tmp[0][0:parts, 0:cols], tmp[1][0:parts, 0:cols], tmp[2][0:parts, 0:cols]),
                )
    else:
        scale, hi = ctx.consts
        nisa.scalar_tensor_tensor(
            dst=c3.reshape_dim(1, (3, cols)),
            data=cn.reshape_dim(1, (cols, 3)).permute((0, 2, 1)),
            op0=nl.add,
            operand0=1.0,
            op1=nl.multiply,
            operand1=scale[0:parts, 0 : 3 * cols].reshape_dim(1, (3, cols)),
        )
        if not ctx.align_corners:
            nisa.tensor_scalar(dst=c3, data=c3, op0=nl.subtract, operand0=1.0, op1=nl.multiply, operand1=0.5)
        lo = 0.0
        if ctx.padding_mode == "zeros":
            lo = -1.0
        nisa.scalar_tensor_tensor(
            dst=c3, data=c3, op0=nl.maximum, operand0=lo, op1=nl.minimum, operand1=hi[0:parts, 0 : 3 * cols]
        )
    if ctx.mode == "nearest":
        # the fp32 -> int32 conversion on the Vector Engine rounds half to even, as torch's nearbyint
        nisa.tensor_copy(dst=tmp[0].view(nl.int32), src=c3, engine=nisa.engine.vector)
        nisa.tensor_copy(dst=fl3, src=tmp[0].view(nl.int32), engine=nisa.engine.vector)
    else:
        _floor(fl3, c3, tmp[0])


def _tap_offset_3d(plan: _Plan3d, k: int) -> float:
    """Scratch entries between tap k = 4 dz + 2 dy + dx of a plain trilinear sample and its tap (0, 0, 0)."""
    return float(((k // 4) * plan.hs + (k // 2) % 2) * plan.ws + k % 2)


def _stage3_a(ctx: _Ctx3d, seg: tuple, t: dict, pos: tuple):
    """
    Stage A of the chunk at counter f (_stage3_a_sample for sample-layout plans): its coordinates in the index layout
    (voxel m * parts + p on partition m), their scratch entries (oct and nearest: ((z0 + 1) hs + y0 + 1) ws + x0 + 1;
    plain trilinear: that plus (dz hs + dy) ws + dx per tap), transposed into gather order on the Tensor Engine, the
    gathers; and, trilinear, the weights from the coordinates in the sample layout (voxel r * cols + j on partition
    r). pos: the chunk's first voxel, (static, dynamic or None).
    """
    if ctx.plan.sample:
        _stage3_a_sample(ctx, seg, t, pos)
        return
    start, dyn = pos
    n, parts, cols, _ = seg
    plan = ctx.plan
    N = ctx.input.shape[0]
    T = ctx.T
    taps = plan.taps
    grid3 = ctx.grid.reshape((N * T, 3))
    cx = _load_coords(
        t["cx"][0:cols, 0 : 3 * parts],
        t["cx16"],
        grid3.ap(pattern=[[3 * parts, cols], [1, 3 * parts]], offset=(n * T + start) * 3, scalar_offset=dyn),
    )
    ti = []
    for i in range(10):
        ti.append(t["ti"][0:cols, i * _P_MAX : i * _P_MAX + parts])
    ix, iy, iz, x0, y0, z0, tmp, t2, t3, i0 = ti
    _coords_3d(cx, [ix, iy, iz], [x0, y0, z0], (tmp, t2, t3), ctx)
    nisa.scalar_tensor_tensor(dst=i0, data=z0, op0=nl.multiply, operand0=float(plan.hs), op1=nl.add, operand1=y0)
    nisa.scalar_tensor_tensor(dst=i0, data=i0, op0=nl.multiply, operand0=float(plan.ws), op1=nl.add, operand1=x0)
    idx = t["idx"]
    nisa.tensor_scalar(dst=idx[0:cols, 0:parts], data=i0, op0=nl.add, operand0=float((plan.hs + 1) * plan.ws + 1))
    for k in range(1, taps):
        nisa.tensor_scalar(
            dst=idx[0:cols, k * parts : (k + 1) * parts],
            data=idx[0:cols, 0:parts],
            op0=nl.add,
            operand0=_tap_offset_3d(plan, k),
        )
    vidx = t["vidx"]
    for k in range(taps):
        ps = nl.ndarray((_P_MAX, _P_MAX), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_transpose(
            dst=ps[0:parts, 0:cols], data=idx[0:cols, k * parts : (k + 1) * parts], engine=nisa.engine.tensor
        )
        nisa.tensor_copy(
            dst=vidx[0:parts, k * cols : (k + 1) * cols], src=ps[0:parts, 0:cols], engine=nisa.engine.scalar
        )
    _gather_3d(ctx, n, t, parts, cols)
    if ctx.mode == "bilinear":
        cn = _load_coords(
            t["cn"][0:parts, 0 : 3 * cols],
            t["cn16"],
            grid3.ap(pattern=[[3 * cols, parts], [1, 3 * cols]], offset=(n * T + start) * 3, scalar_offset=dyn),
        )
        c3, fl3, wxy, tmp3, _ = _sample_tiles_3d(t["ts"], parts, cols)
        _coords_sample_3d(cn, c3, fl3, tmp3, ctx)
        _weights_3d(t, c3, fl3, wxy, parts, cols)


def _stage3_a_sample(ctx: _Ctx3d, seg: tuple, t: dict, pos: tuple):
    """
    _stage3_a for chunks of 128 partitions holding q = 128 / cols rows of cols voxels (cols a multiple of 32): every
    step in the sample layout (voxel r * cols + j on partition r), as grid_sample's _stage_a_sample_layout. The
    scratch entry of voxel r * cols + j is X[r, j], placed q times side by side, so the gather order's index of voxel
    m * parts + h * cols + j (sample position [m q + h, j]) is X^T[h cols + j, m q + h]: one Tensor Engine transpose and
    q strided copies (Scalar) replace the index layout's coordinate pass; plain trilinear chunks add each tap's offset
    to the transposed entries. Then the gathers and the weights (trilinear).
    """
    start, dyn = pos
    n, parts, cols, _ = seg
    plan = ctx.plan
    N = ctx.input.shape[0]
    T = ctx.T
    q = parts // cols
    grid3 = ctx.grid.reshape((N * T, 3))
    cn = _load_coords(
        t["cn"][0:parts, 0 : 3 * cols],
        t["cn16"],
        grid3.ap(pattern=[[3 * cols, parts], [1, 3 * cols]], offset=(n * T + start) * 3, scalar_offset=dyn),
    )
    c3, fl3, wxy, tmp, ia = _sample_tiles_3d(t["ts"], parts, cols)
    _coords_sample_3d(cn, c3, fl3, tmp, ctx)
    # tap (0, 0, 0)'s scratch entry ((z0 + 1) hs + y0 + 1) ws + x0 + 1, exact in fp32, q times side by side
    x0 = fl3[0:parts, 0:cols]
    y0 = fl3[0:parts, cols : 2 * cols]
    z0 = fl3[0:parts, 2 * cols : 3 * cols]
    nisa.scalar_tensor_tensor(dst=ia, data=z0, op0=nl.multiply, operand0=float(plan.hs), op1=nl.add, operand1=y0)
    nisa.scalar_tensor_tensor(dst=ia, data=ia, op0=nl.multiply, operand0=float(plan.ws), op1=nl.add, operand1=x0)
    X = t["idx"]
    nisa.tensor_scalar(
        dst=X[0:parts, 0:parts].reshape_dim(1, (q, cols)),
        data=ia.expand_dim(1).broadcast(1, q),
        op0=nl.add,
        operand0=float((plan.hs + 1) * plan.ws + 1),
        engine=nisa.engine.vector,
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
    for k in range(1, plan.taps):
        nisa.tensor_scalar(
            dst=vidx[0:parts, k * cols : (k + 1) * cols],
            data=vidx[0:parts, 0:cols],
            op0=nl.add,
            operand0=_tap_offset_3d(plan, k),
        )
    _gather_3d(ctx, n, t, parts, cols)
    if ctx.mode == "bilinear":
        _weights_3d(t, c3, fl3, wxy, parts, cols)


def _gather_3d(ctx: _Ctx3d, n: int, t: dict, parts: int, cols: int):
    """The chunk's batched indirect gathers, one per tap, from batch n's scratch at the entries t["vidx"]: the rows land
    in the sample layout (voxel r * cols + j on partition r)."""
    plan = ctx.plan
    row = plan.row
    rows = t["rows"]
    vidx = t["vidx"]
    for k in range(plan.taps):
        nisa.dma_copy(
            dst=rows[0:parts, k * cols * row : (k + 1) * cols * row],
            src=ctx.scratch.ap(
                pattern=[[row, parts * cols], [1, row]],
                offset=n * plan.ds * plan.hs * plan.ws * row,
                vector_offset=vidx[0:parts, k * cols : (k + 1) * cols],
                indirect_dim=0,
            ),
            dge_mode=nisa.dge_mode.swdge,
        )


def _weights_3d(t: dict, c3: nl.NkiTensor, fl3: nl.NkiTensor, wxy: nl.NkiTensor, parts: int, cols: int):
    """
    The eight trilinear weights t["wts"] [parts, 8 cols] (tap k = 4 dz + 2 dy + dx at columns k cols ..) from the
    sample layout's coordinates c3 and floors fl3 (adjacent in t["ts"], see _sample_tiles_3d), in four instructions
    over all axes and taps: F = coordinate - floor (the upper tap's weight) in place of the floors, G = 1 - F (the
    lower tap's) in place of the coordinates (ATen's ix - x0 and (x0 + 1) - ix, the same values where a tap can hold
    a nonzero value), then w[dz, dy, dx] = (wx wy) wz, wx = (dx ? F : G)_x etc., in ATen's order.
    """
    nisa.tensor_tensor(dst=fl3, data1=c3, data2=fl3, op=nl.subtract)
    nisa.tensor_scalar(dst=c3, data=fl3, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0)
    ax = t["ts"][0:parts, 0 : 6 * cols].reshape_dim(1, (2, 3, cols))
    wx = ax.slice(dim=2, start=0, end=1, step=1).permute((0, 2, 1, 3)).broadcast(1, 2)
    wy = ax.slice(dim=2, start=1, end=2, step=1).broadcast(2, 2)
    nisa.tensor_tensor(dst=wxy.reshape_dim(1, (2, 2, cols)), data1=wx, data2=wy, op=nl.multiply)
    w4 = wxy.reshape_dim(1, (4, cols)).expand_dim(1).broadcast(1, 2)
    wz = ax.slice(dim=2, start=2, end=3, step=1).broadcast(2, 4)
    nisa.tensor_tensor(
        dst=t["wts"][0:parts, 0 : 8 * cols].reshape_dim(1, (2, 4, cols)), data1=w4, data2=wz, op=nl.multiply
    )


def _stage3_b(ctx: _Ctx3d, seg: tuple, t: dict, pos: tuple):
    """Stage B of the chunk at pos (its first voxel, (static, dynamic or None)): blend the gathered taps (trilinear)
    channel-planar in ATen's order, store (channel-major through the Tensor Engine with plan.tstore, else straight
    from the sample layout)."""
    start, dyn = pos
    n, parts, cols, dst = seg
    plan = ctx.plan
    C = ctx.input.shape[1]
    row = plan.row
    rows = t["rows"]
    res = None
    if ctx.mode == "nearest":
        if C == 1:
            # one channel: the gathered rows are already channel-planar
            res = rows[0:parts, 0:cols]
        elif not plan.tstore:
            res = t["res"][0:parts, 0 : C * cols]
            nisa.tensor_copy(
                dst=res.reshape_dim(1, (C, cols)),
                src=rows[0:parts, 0 : cols * C].reshape_dim(1, (cols, C)).permute((0, 2, 1)),
                engine=nisa.engine.vector,
            )
    else:
        nel = C * cols
        acc = t["acc"][0:parts, 0:nel]
        acc3 = acc.reshape_dim(1, (C, cols))
        wts = t["wts"]
        # the tile the blend's last add writes: the stored 16-bit tile (the add's own rounding is the cast), else acc
        last = acc
        if ctx.input.dtype != nl.float32 and not plan.tstore:
            last = t["res"][0:parts, 0:nel]
        if plan.blend8:
            # the eight tap products in one instruction (taps [k, c, j] times the weights broadcast over c), then the
            # seven adds in ATen's order: ((p0 + p1) + p2) + ... + p7
            if plan.oct:
                tap8 = rows[0:parts, 0 : cols * row].reshape_dim(1, (cols, 8, C)).permute((0, 2, 3, 1))
            else:
                tap8 = rows[0:parts, 0 : 8 * cols * row].reshape_dim(1, (8, cols, C)).permute((0, 1, 3, 2))
            w8 = wts[0:parts, 0 : 8 * cols].reshape_dim(1, (8, cols)).expand_dim(2).broadcast(2, C)
            p8 = t["prod"]
            nisa.tensor_tensor(
                dst=p8[0:parts, 0 : 8 * nel].reshape_dim(1, (8, C, cols)), data1=tap8, data2=w8, op=nl.multiply
            )
            for k in range(1, 8):
                a = acc
                if k == 1:
                    a = p8[0:parts, 0:nel]
                out = acc
                if k == 7:
                    out = last
                nisa.tensor_tensor(dst=out, data1=a, data2=p8[0:parts, k * nel : (k + 1) * nel], op=nl.add)
        else:
            prod3 = t["prod"][0:parts, 0:nel].reshape_dim(1, (C, cols))
            for k in range(8):
                if plan.oct:
                    tap = rows[0:parts, 0 : cols * row].reshape_dim(1, (cols, 8 * C))
                    tap = tap.slice(dim=2, start=k * C, end=(k + 1) * C, step=1).permute((0, 2, 1))
                else:
                    tap = (
                        rows[0:parts, k * cols * row : (k + 1) * cols * row]
                        .reshape_dim(1, (cols, C))
                        .permute((0, 2, 1))
                    )
                w = wts[0:parts, k * cols : (k + 1) * cols].expand_dim(1).broadcast(1, C)
                if k == 0:
                    nisa.tensor_tensor(dst=acc3, data1=tap, data2=w, op=nl.multiply)
                else:
                    nisa.tensor_tensor(dst=prod3, data1=tap, data2=w, op=nl.multiply)
                    out3 = acc3
                    if k == 7:
                        out3 = last.reshape_dim(1, (C, cols))
                    nisa.tensor_tensor(dst=out3, data1=acc3, data2=prod3, op=nl.add)
        res = last
    if plan.tstore:
        at = _StoreTarget(dst.t, dst.base + start, dst.stride)
        if res is None:
            _store_channel_major(ctx, t, rows[0:parts, 0 : cols * C], True, parts, cols, (dyn,), at)
        else:
            _store_channel_major(ctx, t, res, False, parts, cols, (dyn,), at)
    else:
        nisa.dma_copy(
            dst=dst.t.ap(
                pattern=[[cols, parts], [dst.stride, C], [1, cols]], offset=dst.base + start, scalar_offset=dyn
            ),
            src=res,
            dge_mode=nisa.dge_mode.hwdge,
        )
