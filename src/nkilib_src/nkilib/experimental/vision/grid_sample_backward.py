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
Grid sample backward (aten.grid_sampler_2d_backward, 4-D input) on trn2: input gradients by deduplicated DMA
read-modify-writes into grid_sample's scratch layouts, grid gradients by its batched indirect DMA gathers.
"""

from typing import Optional

import nki
import nki.isa as nisa
import nki.language as nl

from ...core.utils.allocator import sizeinbytes
from ...core.utils.kernel_assert import kernel_assert
from ...core.utils.kernel_helpers import div_ceil, get_verified_program_sharding_info
from .grid_sample import (
    _DTYPE_BYTES,
    _GRID_SAMPLE_NKI_SUPPORTED,
    _MAX_DEPTH,
    _MAX_EXACT,
    _MAX_PIXELS,
    _MAX_RUN_BYTES,
    _MODES,
    _P_MAX,
    _PADDING_MODES,
    _PSUM_BANK_BYTES,
    _SBUF_SHARE,
    _SUPPORTED_TARGETS,
    _TRN2_SBUF_BYTES,
    _UNROLL_CHUNKS,
    _advance,
    _build_scratch,
    _coords,
    _floor,
    _grid_sample_build_bytes,
    _grid_sample_chunks,
    _grid_sample_loop,
    _grid_sample_sample_layout,
    _GridSamplePlan,
    _load_coords,
    _plan_grid_sample,
    _scratch_indices,
    _segment_consts,
    _source_coords,
    _target_supported,
    _work_tiles,
)

_MAX_COLS = 32  # output pixels per partition of a backward chunk, at most
# SBUF bytes per partition of one chunk's widest fp32 tile (its taps' rows, the scatter rows and their sums)
_TILE_BYTES = 12 * 1024
_ACC_BUFS = 2  # accumulation buffers per core: consecutive read-modify-writes alternate between them
# Added to the keys a group's comparison must not match: exact in fp32 for every key below 2^24, and negative, so
# that it equals no key (see _dedup_group)
_KEY_OFF = -float(1 << 24)
_MM_COLS = 512  # fp32 PSUM columns of one matmul (a bank)
_UNBUILD_ELEMS = 2048  # fp32 elements per partition of one buffer's fold load tile (two buffers), at most
_WIDE_FOLD_CHANNELS = 16  # from this many channels the fold is pixel-major (_unbuild_wide)
_FOLD_ROWS = 8  # input rows per pixel-major fold tile, at most
_ZERO_COLS = 2048  # columns of the zero tile the accumulation buffers are cleared from


@nki.jit
def grid_sample_backward(
    grad_output: nl.NkiTensor,
    input: nl.NkiTensor,
    grid: nl.NkiTensor,
    mode: str = "bilinear",
    padding_mode: str = "zeros",
    align_corners: bool = False,
    input_grad: bool = True,
    grid_grad: bool = True,
):
    """
    Gradients of grid_sample (aten.grid_sampler_2d_backward for 4-D input) with respect to its input and its grid.

    grid_sample (experimental/vision) samples a scratch copy of the input in which entry (y, x) holds the 2 x 2
    neighbourhood of padded pixel (y, x) (the quad layout, 4 C elements) or that pixel alone (the plain layout). The
    input gradient is the transpose: every output pixel adds w_tap * grad_output to the entry its forward sample
    read, in an fp32 accumulation buffer of the same layout, and the buffer is then folded back into the input's
    shape (for quads, the sum of the four shifted copies of each pixel). Each add is a row of a DMA read-modify-write
    (nisa.dma_compute) of 128 rows, one per partition. A read-modify-write must not repeat a row, so the 128 samples
    of each are first deduplicated on the Tensor Engine: their keys (scratch rows) are compared in a 128 x 128
    equality matrix, masked to its upper triangle, whose matmul with the samples' rows gives the last sample of
    every key the sum of all of them; the other samples' rows go to entries of the scratch's last row or column,
    which the fold never reads (no entry is indexed out of bounds: the Neuron runtime 2.32 hung on such skipped rows
    while 2.35 skipped them). Consecutive read-modify-writes alternate between two accumulation buffers so that they
    overlap. The grid gradient gathers the forward's taps (batched indirect DMA gathers from the forward's scratch),
    multiplies them by grad_output, sums over channels and applies the derivative of the bilinear weights and of the
    coordinate transform (ATen's grid_sampler_compute_source_index_set_grad); nearest sampling has a zero grid
    gradient.

    Chunks are grid_sample's (128 partitions of up to 32 output pixels), software-pipelined over up to 8 tile sets;
    their coordinates follow ATen's fp32 operation order. With LNC=2 each program takes half of every segment's
    chunks, accumulates into its own two buffers and builds its own forward scratch; after a core barrier each
    program folds half of the input rows from all four buffers.

    Dimensions:
        N: Batch size
        C: Channels
        H, W: Input height and width
        Ho, Wo: Output height and width (the grid's)

    Args:
        grad_output (nl.NkiTensor): [N, C, Ho, Wo], the gradient of grid_sample's output, in input's dtype.
        input (nl.NkiTensor): [N, C, H, W], float32, bfloat16 or float16 (read only for the grid gradient).
        grid (nl.NkiTensor): [N, Ho, Wo, 2], normalized (x, y) sample coordinates, the dtype of input.
        mode (str): "bilinear" or "nearest".
        padding_mode (str): "zeros", "border" or "reflection".
        align_corners (bool): As torch.nn.functional.grid_sample.
        input_grad (bool): Compute the input gradient (output_mask[0]).
        grid_grad (bool): Compute the grid gradient (output_mask[1]).

    Returns:
        grad_input [N, C, H, W] (input's dtype) and grad_grid [N, Ho, Wo, 2] (grid's dtype): the tuple
        (grad_input, grad_grid) when both are requested, else the requested one.

    Notes:
        - The input gradient accumulates in fp32 and is rounded once; deduplicated groups are summed on the Tensor
          Engine in fp32.
        - Scratch entries are indexed in fp32: a batch's scratch must stay below 2^24 entries (inputs up to 4K
          frames in the quad layout).
        - Zeros padding clamps coordinates to [-1, size] as grid_sample does; where it moves a coordinate from
          below -1, the grid gradient of that axis is zero, as ATen's (every tap it reads is outside the input).

    Pseudocode:
        acc[0..1] = 0                                     # fp32, grid_sample's scratch layout
        for chunk of output pixels:
            ix, iy, d ix / d gx, d iy / d gy = unnormalize(grid[chunk]); padding transform
            taps = gather(scratch(input), entry(ix, iy))  # grid gradient only
            gg[chunk] = (d out / d ix, d out / d iy) = sum over C of grad_out * d taps-blend, times the transform's
            for group of 128 samples:                     # input gradient only
                rows = w_tap * grad_out (4 C per sample for quads); key = entry(ix, iy)
                E = (key == key^T) on the upper triangle; sums = E^T @ rows   # Tensor Engine
                acc[group % 2][key where last of its key] += sums         # DMA read-modify-write
        grad_input = sum over taps of the shifted copies of acc[0] + acc[1]
    """
    _validate_grid_sample_backward_inputs(grad_output, input, grid, mode, padding_mode, input_grad, grid_grad)
    N, C, H, W = input.shape
    Ho = grid.shape[1]
    Wo = grid.shape[2]
    T = Ho * Wo
    dt = input.dtype
    elem_bytes = sizeinbytes(dt)
    budget = nl.tile_size.sbuf_fmax_bytes
    plan = _plan_grid_sample_backward(N, C, H, W, Ho, Wo, mode, elem_bytes, input_grad, grid_grad, budget)
    fwd = plan.fwd
    kernel_assert(
        not fwd.exact and fwd.hs * fwd.ws < _MAX_EXACT,
        f"grid_sample_backward: input {H} x {W}: a scratch of {fwd.hs} x {fwd.ws} entries per batch is past fp32 "
        "index arithmetic (2^24 entries)",
    )
    kernel_assert(T < _MAX_PIXELS, f"grid_sample_backward: output {Ho} x {Wo} has 2^31 pixels or more")
    kernel_assert(
        _bwd_sbuf_bytes(plan, C, elem_bytes) <= _SBUF_SHARE * budget,
        f"grid_sample_backward: C = {C} channels do not fit in SBUF",
    )
    gi, gg = _backward_run(
        grad_output,
        input,
        grid,
        None,
        plan,
        mode,
        padding_mode,
        align_corners,
        input_grad,
        grid_grad,
        T,
        "grid_sample_backward",
    )
    if input_grad and grid_grad:
        return gi, gg
    if input_grad:
        return gi
    return gg


def _backward_run(
    values: nl.NkiTensor,
    input: nl.NkiTensor,
    grid: nl.NkiTensor | None,
    flow: nl.NkiTensor | None,
    plan: "_BwdPlan",
    mode: str,
    padding_mode: str,
    align_corners: bool,
    input_grad: bool,
    grid_grad: bool,
    T: int,
    name: str,
):
    """
    The body of grid_sample_backward (values: grad_output, coordinates from grid) and of bilinear_splat (values: the
    splatted input, coordinates from flow): returns (grad_input or None, grad_grid or None).
    """
    N, C, H, W = input.shape
    dt = input.dtype
    elem_bytes = sizeinbytes(dt)
    fwd = plan.fwd
    grad_output = values
    _, n_prgs, prg_id = get_verified_program_sharding_info(name, (0, 1))
    gi = None
    gg = None
    if input_grad:
        gi = nl.ndarray((N, C, H, W), dtype=dt, buffer=nl.shared_hbm)
    if grid_grad:
        gg = nl.ndarray((N, grid.shape[1], grid.shape[2], 2), dtype=grid.dtype, buffer=nl.shared_hbm)
    if grid_grad and not plan.gather:
        # nearest: the grid gradient is zero
        _zero_rows(gg.reshape((N * T * 2, 1)), N * T * 2, grid.dtype, n_prgs, prg_id)
    if input_grad or plan.gather:
        scratch = None
        if plan.gather:
            scratch = nl.ndarray((N * fwd.hs * fwd.ws, fwd.row), dtype=dt, buffer=nl.private_hbm)
            _build_scratch(input, scratch, fwd, 0, N)
        accs = []
        rows_total = N * fwd.hs * fwd.ws
        if input_grad:
            for c in range(n_prgs):
                per = []
                for b in range(plan.n_acc):
                    kind = nl.private_hbm
                    if n_prgs > 1:
                        kind = nl.shared_hbm
                    per.append(nl.ndarray((rows_total, fwd.row), dtype=nl.float32, buffer=kind, name=f"gsb_acc{c}_{b}"))
                accs.append(per)
            for b in range(plan.n_acc):
                _zero_rows(accs[prg_id][b].reshape((rows_total * fwd.row, 1)), rows_total * fwd.row, nl.float32, 1, 0)
        ctx = _BwdContext(
            grad_output, input, grid, scratch, plan, mode, padding_mode, align_corners, elem_bytes, gg, flow, T
        )
        consts = _bwd_consts(fwd)
        work = _grid_sample_backward_work(plan, T, n_prgs, prg_id)
        total = 0
        for si in range(len(work)):
            total = total + work[si][7]
        for si in range(len(work)):
            n0, n1, parts, cols, n_full, tail, first, count, last_start, last_skip, first_skip = work[si]
            S = (n1 - n0) * T
            go = _StoreSource(grad_output.reshape((N * C * T, 1)), n0 * C * T, T)
            if n1 - n0 > 1 and C > 1:
                stage = nl.ndarray((C * S, 1), dtype=dt, buffer=nl.private_hbm)
                _stage_planes(grad_output.reshape((N, C, T)), stage, n0, n1, S, elem_bytes)
                go = _StoreSource(stage, 0, S)
            fl = None
            if flow is not None:
                fl = _StoreSource(flow.reshape((N * 2 * T, 1)), n0 * 2 * T, T)
                if n1 - n0 > 1:
                    fstage = nl.ndarray((2 * S, 1), dtype=flow.dtype, buffer=nl.private_hbm)
                    _stage_planes(flow.reshape((N, 2, T)), fstage, n0, n1, S, sizeinbytes(flow.dtype))
                    fl = _StoreSource(fstage, 0, S)
            my_accs = None
            if input_grad:
                my_accs = accs[prg_id]
            seg_work = (n0, n1, parts, cols, first, count, last_start, last_skip, first_skip)
            _bwd_segment(ctx, seg_work, go, fl, my_accs, consts, total <= _UNROLL_CHUNKS)
        if input_grad:
            if n_prgs > 1:
                for c in range(n_prgs):
                    for b in range(plan.n_acc):
                        nisa.core_barrier(accs[c][b], (0, 1))
            all_accs = []
            for c in range(n_prgs):
                for b in range(plan.n_acc):
                    all_accs.append(accs[c][b])
            _unbuild(gi, all_accs, fwd, n_prgs, prg_id)
    return gi, gg


def grid_sample_backward_supported(
    input_shape: tuple[int, ...],
    grid_shape: tuple[int, ...],
    dtype: str,
    mode: str,
    padding_mode: str,
    platform_target: str,
    grid_dtype: Optional[str] = None,
    input_grad: bool = True,
    grid_grad: bool = True,
) -> bool:
    """
    Whether grid_sample_backward accepts a call, decided on the host without tracing the kernel: the checks it makes
    while tracing, so that a caller (torch-neuronx's grid_sampler_2d_backward decomposition, which autograd records
    apart from the forward) can route the call to the kernel or keep its own decomposition. True does not say that
    the kernel is the faster choice.

    True when the platform is trn2, the installed nki is 0.7.0 or later, input is [N, C, H, W] and grid
    [N, Ho, Wo, 2] with no empty dimension, mode, padding_mode and the dtype are ones the kernel supports, the grid
    has the input's dtype, at least one gradient is requested, and the call fits the kernel's limits: scratch
    entries indexed in fp32 (fewer than 2^24 per batch), fewer than 2^31 output pixels per batch, and its tiles in
    SBUF. grad_output has the forward output's shape, [N, C, Ho, Wo], and the input's dtype.

    Args:
        input_shape (tuple[int, ...]): The forward input's shape, [N, C, H, W].
        grid_shape (tuple[int, ...]): The grid's shape, [N, Ho, Wo, 2].
        dtype (str): The input's dtype name: "float32", "bfloat16" or "float16".
        mode (str): "bilinear" or "nearest".
        padding_mode (str): "zeros", "border" or "reflection".
        platform_target (str): The Neuron platform the call compiles for, as torch-neuronx's get_platform_target()
            names it ("trn1", "trn2", "trn3"). The kernel compiles for trn2 and trn3 and has run on trn2 only:
            only trn2 is reported (grid_sample's _SUPPORTED_TARGETS).
        grid_dtype (Optional[str]): The grid's dtype name. None means the input's.
        input_grad (bool): The input gradient is requested (output_mask[0]).
        grid_grad (bool): The grid gradient is requested (output_mask[1]).

    Returns:
        bool: Whether grid_sample_backward accepts the call.
    """
    if platform_target not in _SUPPORTED_TARGETS or not _GRID_SAMPLE_NKI_SUPPORTED or not (input_grad or grid_grad):
        return False
    if mode not in _MODES or padding_mode not in _PADDING_MODES:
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
    plan = _plan_grid_sample_backward(N, C, H, W, Ho, Wo, mode, elem_bytes, input_grad, grid_grad, _TRN2_SBUF_BYTES)
    return (
        not plan.fwd.exact
        and plan.fwd.hs * plan.fwd.ws < _MAX_EXACT
        and Ho * Wo < _MAX_PIXELS
        and _bwd_sbuf_bytes(plan, C, elem_bytes) <= _SBUF_SHARE * _TRN2_SBUF_BYTES
    )


@nki.jit
def bilinear_splat(input: nl.NkiTensor, flow: nl.NkiTensor) -> nl.NkiTensor:
    """
    Forward (summation) splatting, as softmax splatting's "summation" mode: every source pixel (y, x) adds its values,
    bilinearly weighted, to the four output pixels around (x + flow[n, 0, y, x], y + flow[n, 1, y, x]); taps outside
    the image add nothing. Average, linear and softmax splatting are summation splats of [input * m, m] (m = 1, a
    metric, or exp(metric)) followed by the division of the first C channels by the last.

    It is grid_sample_backward's input gradient with the source pixels as the samples: the same scratch layouts,
    deduplicated read-modify-writes and fold. The target coordinates are the pixel positions plus the flow, in fp32
    as softmax splatting's kernel forms them (no normalization), so any flow is exact: there is no displacement bound.

    Dimensions:
        N: Batch size
        C: Channels
        H, W: Height and width of the input, the flow and the output

    Args:
        input (nl.NkiTensor): [N, C, H, W], float32, bfloat16 or float16: the values to splat.
        flow (nl.NkiTensor): [N, 2, H, W], each source pixel's displacement in pixels (x, then y), float32 or the
            input's dtype.

    Returns:
        output (nl.NkiTensor): [N, C, H, W] in input's dtype, accumulated in fp32 and rounded once.

    Pseudocode:
        out = 0
        for n, y, x:
            tx, ty = x + flow[n, 0, y, x], y + flow[n, 1, y, x]
            for (dy, dx) in 2 x 2 taps around (floor(tx), floor(ty)) inside the image:
                out[n, :, floor(ty) + dy, floor(tx) + dx] += w_tap(tx, ty) * input[n, :, y, x]
    """
    _validate_splat_inputs(input, flow)
    N, C, H, W = input.shape
    elem_bytes = sizeinbytes(input.dtype)
    budget = nl.tile_size.sbuf_fmax_bytes
    plan = _plan_grid_sample_backward(N, C, H, W, H, W, "bilinear", elem_bytes, True, False, budget)
    kernel_assert(
        plan.fwd.hs * plan.fwd.ws < _MAX_EXACT and not plan.fwd.exact,
        f"bilinear_splat: image {H} x {W}: a scratch of {plan.fwd.hs} x {plan.fwd.ws} entries per batch is past fp32 "
        "index arithmetic (2^24 entries)",
    )
    kernel_assert(
        _bwd_sbuf_bytes(plan, C, elem_bytes) <= _SBUF_SHARE * budget,
        f"bilinear_splat: C = {C} channels do not fit in SBUF",
    )
    out, _ = _backward_run(
        input, input, None, flow, plan, "bilinear", "zeros", True, True, False, H * W, "bilinear_splat"
    )
    return out


def bilinear_splat_supported(
    input_shape: tuple[int, ...],
    flow_shape: tuple[int, ...],
    dtype: str,
    platform_target: str,
    flow_dtype: Optional[str] = None,
) -> bool:
    """
    Whether bilinear_splat accepts a call, decided on the host without tracing the kernel (its checks while tracing).

    Args:
        input_shape (tuple[int, ...]): [N, C, H, W].
        flow_shape (tuple[int, ...]): [N, 2, H, W].
        dtype (str): The input's dtype name: "float32", "bfloat16" or "float16".
        platform_target (str): The Neuron platform, as torch-neuronx's get_platform_target() names it; trn2 only
            (grid_sample's _SUPPORTED_TARGETS).
        flow_dtype (Optional[str]): The flow's dtype name ("float32" or the input's); None means the input's.

    Returns:
        bool: Whether bilinear_splat accepts the call.
    """
    if platform_target not in _SUPPORTED_TARGETS or not _GRID_SAMPLE_NKI_SUPPORTED or dtype not in _DTYPE_BYTES:
        return False
    fdt = dtype if flow_dtype is None else flow_dtype
    if fdt != dtype and fdt != "float32":
        return False
    if len(input_shape) != 4 or len(flow_shape) != 4:
        return False
    N, C, H, W = (int(d) for d in input_shape)
    if tuple(int(d) for d in flow_shape) != (N, 2, H, W) or min(N, C, H, W) < 1:
        return False
    elem_bytes = _DTYPE_BYTES[dtype]
    plan = _plan_grid_sample_backward(N, C, H, W, H, W, "bilinear", elem_bytes, True, False, _TRN2_SBUF_BYTES)
    return (
        not plan.fwd.exact
        and plan.fwd.hs * plan.fwd.ws < _MAX_EXACT
        and _bwd_sbuf_bytes(plan, C, elem_bytes) <= _SBUF_SHARE * _TRN2_SBUF_BYTES
    )


class _BwdPlan(nl.NKIObject):
    """Chunking and buffers of one grid_sample_backward call (see _plan_grid_sample_backward)."""

    def __init__(
        self,
        fwd: _GridSamplePlan,
        cols: int,
        depth: int,
        input_grad: bool,
        grid_grad: bool,
        bilinear: bool,
        tload: bool,
    ):
        # the forward's plan: scratch layout (quad or plain; never the direct read), its build, and the segments
        self.fwd = fwd
        self.cols = cols  # output pixels per partition of a chunk, at most
        self.depth = depth  # chunks in flight (tile sets)
        self.input_grad = input_grad
        self.grid_grad = grid_grad
        self.bilinear = bilinear
        # True: the grid gradient gathers the forward's taps (bilinear; nearest's is zero)
        self.gather = grid_grad and bilinear
        # True: grad_output loads channel-major and is transposed into the sample layout on the Tensor Engine
        self.tload = tload
        self.n_acc = _ACC_BUFS


def _plan_grid_sample_backward(
    N: int,
    C: int,
    H: int,
    W: int,
    Ho: int,
    Wo: int,
    mode: str,
    elem_bytes: int,
    input_grad: bool,
    grid_grad: bool,
    sbuf_bytes: int = _TRN2_SBUF_BYTES,
) -> _BwdPlan:
    """
    The scratch layout is grid_sample's (_plan_grid_sample without the direct read: the accumulation needs a
    scratch), so that a sample's scatter rows are the rows its forward gathered. Chunks hold up to _MAX_COLS pixels
    per partition, fewer when a chunk's widest fp32 tile (taps x pixels x row) would pass _TILE_BYTES; grad_output
    loads channel-major when a chunk has more channels than scatter rows per partition (as grid_sample's store).
    Chunks then take fewer pixels per partition while two tile sets do not fit SBUF: fewer channels allow more pixels
    per partition, and the channel-major load's tile, which holds whole blocks of 128 channels, grows with them.
    Then as many tile sets as fit SBUF.
    """
    fwd = _plan_grid_sample(N, C, H, W, Ho, Wo, mode, elem_bytes, sbuf_bytes, allow_direct=False)
    taps, row = fwd.taps, fwd.row
    cols = max(1, min(_MAX_COLS, _TILE_BYTES // (taps * row * 4)))
    plan = _BwdPlan(fwd, cols, 2, input_grad, grid_grad, mode == "bilinear", C > taps * cols)
    while plan.cols > 1 and _bwd_sbuf_bytes(plan, C, elem_bytes) > _SBUF_SHARE * sbuf_bytes:
        plan.cols = plan.cols - 1
        plan.tload = C > taps * plan.cols
    depth = 2
    for d in range(3, _MAX_DEPTH + 1):
        plan.depth = d
        if depth == d - 1 and _bwd_sbuf_bytes(plan, C, elem_bytes) <= _SBUF_SHARE * sbuf_bytes:
            depth = d
    plan.depth = depth
    return plan


def _bwd_sbuf_bytes(plan: _BwdPlan, C: int, elem_bytes: int) -> int:
    """
    Estimated SBUF bytes per partition of grid_sample_backward: plan.depth sets of chunk tiles (coordinates and their
    working tiles, grad_output, and per gradient the gathered taps and the index layout's tiles, or the keys, weights,
    scatter rows, their sums and the deduplication's transient tiles), the constants, and the larger of the forward
    scratch's build tiles and the fold's tiles (they do not overlap in time, but are counted apart from the chunks').
    """
    fwd = plan.fwd
    cols, taps, row = plan.cols, fwd.taps, fwd.row
    one = 2 * cols * 4 + 10 * cols * 4 + C * cols * elem_bytes
    if elem_bytes < 4:
        one = one + 2 * cols * elem_bytes
    if plan.tload:
        one = one + div_ceil(C, _P_MAX) * _P_MAX * cols * elem_bytes
    if plan.gather:
        one = one + taps * cols * row * elem_bytes + taps * cols * 4 + 4 * cols * 4 + 2 * cols * 4 + 2 * cols * 4
        one = one + taps * cols * row * 4  # products (shared with the scatter rows)
        if elem_bytes < 4:
            one = one + 2 * cols * elem_bytes
        # the index layout's coordinate tiles (grid_sample's _stage_a)
        one = one + 2 * _P_MAX * 4 + taps * _P_MAX * 4 + 8 * _P_MAX * 4
        if elem_bytes < 4:
            one = one + 2 * _P_MAX * elem_bytes
    if plan.input_grad:
        one = one + 3 * taps * cols * 4 + 4 * cols * 4 + taps * cols * row * 4
        if not plan.gather:
            one = one + taps * cols * row * 4
        one = one + 3 * _P_MAX * 4  # a group's broadcast keys and equality matrix, double-buffered
    consts = 2 * _P_MAX * 4 + cols * 4 + 16
    build = 0
    if plan.gather:
        build = _grid_sample_build_bytes(fwd, C, elem_bytes)
    fold = 0
    if plan.input_grad:
        # two shifted loads of every buffer (2 x 2 x _UNBUILD_ELEMS in all), two partial sums and the output
        fold = 4 * _UNBUILD_ELEMS * 4 + 3 * _UNBUILD_ELEMS * 4 + _ZERO_COLS * 4
    return plan.depth * one + consts + max(build, fold)


def _grid_sample_backward_work(plan: _BwdPlan, T: int, n_prgs: int, prg_id: int):
    """
    The share of program prg_id (of n_prgs) in each segment of plan.fwd, for T output pixels per batch: [(first
    batch, end batch, partitions per chunk, pixels per partition, full chunks, tail start or -1, first chunk, chunk
    count, start of the last chunk, pixels of the last chunk that do not scatter, whether the first chunk scatters
    nothing)]. As grid_sample's split, each program takes the same number of consecutive chunks of every segment (one
    control flow), the last program's range ending at the segment's last chunk, so that only a program's last chunk
    can be the tail (which ends at the segment's end and starts at a static pixel). No pixel is scattered twice: the
    tail skips the pixels of the chunk before it, and a program's first chunk that the previous program's range also
    holds scatters nothing (its grid gradient stores the same values again).
    """
    work = []
    for si in range(len(plan.fwd.segments)):
        n0, n1 = plan.fwd.segments[si]
        S = (n1 - n0) * T
        parts, cols, n_full, tail = _grid_sample_chunks(S, plan.cols)
        chunk = parts * cols
        n_chunks = n_full
        if tail >= 0:
            n_chunks = n_full + 1
        count = div_ceil(n_chunks, n_prgs)
        first = min(count * prg_id, n_chunks - count)
        first_skip = first < count * prg_id
        last = first + count - 1
        last_start = last * chunk
        skip = 0
        if last == n_full:
            last_start = tail
            skip = n_full * chunk - tail
        if count == 1 and first_skip:
            skip = chunk
        work.append((n0, n1, parts, cols, n_full, tail, first, count, last_start, skip, first_skip))
    return work


class _StoreSource(nl.NKIObject):
    """Where a segment's chunks load grad_output from: tensor t viewed as [-1, 1], channel c's pixel p of the segment
    at element base + c * stride + p."""

    def __init__(self, t: nl.NkiTensor, base: int, stride: int):
        self.t = t
        self.base = base
        self.stride = stride


class _BwdContext(nl.NKIObject):
    """The tensors and options every chunk of a call shares."""

    def __init__(
        self,
        grad_output: nl.NkiTensor,
        input: nl.NkiTensor,
        grid: nl.NkiTensor,
        scratch: nl.NkiTensor | None,
        plan: _BwdPlan,
        mode: str,
        padding_mode: str,
        align_corners: bool,
        elem_bytes: int,
        grad_grid: nl.NkiTensor | None,
        flow: nl.NkiTensor | None = None,
        T: int = 0,
    ):
        self.grad_output = grad_output
        self.input = input
        self.grid = grid
        self.scratch = scratch
        self.plan = plan
        self.mode = mode
        self.padding_mode = padding_mode
        self.align_corners = align_corners
        self.elem_bytes = elem_bytes
        self.grad_grid = grad_grid
        # bilinear_splat: the pixel flow [N, 2, H, W] whose source pixels splat (else None: coordinates from grid)
        self.flow = flow
        self.T = T  # samples (output pixels, or splatted source pixels) per batch
        if flow is not None:
            self.coord_dtype = flow.dtype
        else:
            self.coord_dtype = grid.dtype


def _validate_grid_sample_backward_inputs(
    grad_output: nl.NkiTensor,
    input: nl.NkiTensor,
    grid: nl.NkiTensor,
    mode: str,
    padding_mode: str,
    input_grad: bool,
    grid_grad: bool,
):
    """Validate shapes, dtypes and options of grid_sample_backward."""
    kernel_assert(_target_supported(), "grid_sample_backward supports trn2 and trn3 (NeuronCore-v3 and v4) only")
    kernel_assert(
        _GRID_SAMPLE_NKI_SUPPORTED,
        f"grid_sample_backward needs nki 0.7.0 or later (Neuron SDK 2.33), got {nki.__version__}: earlier releases "
        "reject its batched indirect DMA gathers",
    )
    kernel_assert(input_grad or grid_grad, "grid_sample_backward: request at least one of input_grad and grid_grad")
    kernel_assert(len(input.shape) == 4, f"input must be [N, C, H, W], got {input.shape}")
    kernel_assert(len(grid.shape) == 4 and grid.shape[3] == 2, f"grid must be [N, Ho, Wo, 2], got {grid.shape}")
    kernel_assert(grid.shape[0] == input.shape[0], f"batch mismatch: input {input.shape} vs grid {grid.shape}")
    out_shape = (input.shape[0], input.shape[1], grid.shape[1], grid.shape[2])
    kernel_assert(
        tuple(grad_output.shape) == out_shape,
        f"grad_output must be [N, C, Ho, Wo] = {out_shape}, got {grad_output.shape}",
    )
    kernel_assert(mode in _MODES, f"mode must be one of {_MODES}, got {mode}")
    kernel_assert(padding_mode in _PADDING_MODES, f"padding_mode must be one of {_PADDING_MODES}, got {padding_mode}")
    kernel_assert(
        input.dtype == nl.float32 or input.dtype == nl.bfloat16 or input.dtype == nl.float16,
        f"input dtype must be float32, bfloat16 or float16, got {input.dtype}",
    )
    kernel_assert(grid.dtype == input.dtype, f"grid dtype {grid.dtype} must match input dtype {input.dtype}")
    kernel_assert(
        grad_output.dtype == input.dtype,
        f"grad_output dtype {grad_output.dtype} must match input dtype {input.dtype}",
    )


def _validate_splat_inputs(input: nl.NkiTensor, flow: nl.NkiTensor):
    """Validate shapes and dtypes of bilinear_splat."""
    kernel_assert(_target_supported(), "bilinear_splat supports trn2 and trn3 (NeuronCore-v3 and v4) only")
    kernel_assert(
        _GRID_SAMPLE_NKI_SUPPORTED,
        f"bilinear_splat needs nki 0.7.0 or later (Neuron SDK 2.33), got {nki.__version__}",
    )
    kernel_assert(len(input.shape) == 4, f"input must be [N, C, H, W], got {input.shape}")
    N, C, H, W = input.shape
    kernel_assert(tuple(flow.shape) == (N, 2, H, W), f"flow must be [N, 2, H, W] = {(N, 2, H, W)}, got {flow.shape}")
    kernel_assert(
        input.dtype == nl.float32 or input.dtype == nl.bfloat16 or input.dtype == nl.float16,
        f"input dtype must be float32, bfloat16 or float16, got {input.dtype}",
    )
    kernel_assert(
        flow.dtype == nl.float32 or flow.dtype == input.dtype,
        f"flow dtype must be float32 or the input's {input.dtype}, got {flow.dtype}",
    )


def _zero_rows(t: nl.NkiTensor, n: int, dt: nki.dtype, n_prgs: int, prg_id: int):
    """Zero the n elements of t (viewed [n, 1]) with large DMAs from one zeroed SBUF tile; with n_prgs programs, this
    program's share of them."""
    zero = nl.ndarray((_P_MAX, _ZERO_COLS), dtype=dt, buffer=nl.sbuf)
    nisa.memset(dst=zero, value=0.0)
    per = div_ceil(n, n_prgs)
    e0 = min(n, per * prg_id)
    e1 = min(n, e0 + per)
    block = _P_MAX * _ZERO_COLS
    base = e0
    while base + block <= e1:
        nisa.dma_copy(dst=t.ap(pattern=[[_ZERO_COLS, _P_MAX], [1, _ZERO_COLS]], offset=base), src=zero)
        base = base + block
    rows = (e1 - base) // _ZERO_COLS
    if rows > 0:
        nisa.dma_copy(dst=t.ap(pattern=[[_ZERO_COLS, rows], [1, _ZERO_COLS]], offset=base), src=zero[0:rows, :])
        base = base + rows * _ZERO_COLS
    if e1 > base:
        nisa.dma_copy(dst=t.ap(pattern=[[e1 - base, 1], [1, e1 - base]], offset=base), src=zero[0:1, 0 : e1 - base])


def _stage_planes(src: nl.NkiTensor, stage: nl.NkiTensor, n0: int, n1: int, S: int, elem_bytes: int):
    """
    stage[c, (n - n0) T + t] = src[n, c, t] for the batches [n0, n1) of a multi-batch segment of S pixels (src
    [N, P, T]: grad_output's channels, or a flow's two planes), whose chunks span batches (grid_sample's _unstage, the
    other way): contiguous runs of at most _MAX_RUN_BYTES.
    """
    N, P, T = src.shape
    flat = src.reshape((N * P * T, 1))
    k = _MAX_RUN_BYTES // elem_bytes
    full, rem = divmod(T, k)
    if full > 0:
        nisa.dma_copy(
            dst=stage.ap(pattern=[[k, full], [T, n1 - n0], [S, P], [1, k]], offset=0),
            src=flat.ap(pattern=[[k, full], [P * T, n1 - n0], [T, P], [1, k]], offset=n0 * P * T),
        )
    if rem > 0:
        nisa.dma_copy(
            dst=stage.ap(pattern=[[T, n1 - n0], [S, P], [1, rem]], offset=full * k),
            src=flat.ap(pattern=[[P * T, n1 - n0], [T, P], [1, rem]], offset=n0 * P * T + full * k),
        )


def _bwd_consts(fwd: _GridSamplePlan):
    """
    Constants of every chunk: off[a, b] = _KEY_OFF where a < b, else 0 (fp32), added to a group's keys before their
    transpose (see _dedup_group); and dummy [128, 1] (fp32), the scatter row of partition p for a sample that does not
    write its group's sum: entries of the scratch's last row (or last column, if longer), which the fold never reads,
    p modulo their number (several partitions may share one; whatever they add there is never read).
    """
    d = nl.ndarray((_P_MAX, _P_MAX), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=d, pattern=[[1, _P_MAX]], offset=0, channel_multiplier=-1)
    df = nl.ndarray((_P_MAX, _P_MAX), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=df, src=d, engine=nisa.engine.vector)
    off = nl.ndarray((_P_MAX, _P_MAX), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=off, data=df, op0=nl.greater, operand0=0.0, op1=nl.multiply, operand1=_KEY_OFF)
    base, step, m = (fwd.hs - 1) * fwd.ws, 1, fwd.ws
    if fwd.hs > fwd.ws:
        base, step, m = fwd.ws - 1, fwd.ws, fwd.hs
    pi = nl.ndarray((_P_MAX, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=pi, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    pf = nl.ndarray((_P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=pf, src=pi, engine=nisa.engine.vector)
    q = nl.ndarray((_P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    tmp = nl.ndarray((_P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=q, data=pf, op0=nl.add, operand0=0.5, op1=nl.multiply, operand1=1.0 / m)
    _floor(q, q, tmp)
    nisa.scalar_tensor_tensor(dst=pf, data=q, op0=nl.multiply, operand0=-float(m), op1=nl.add, operand1=pf)
    dummy = nl.ndarray((_P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=dummy, data=pf, op0=nl.multiply, operand0=float(step), op1=nl.add, operand1=float(base))
    return {"off": off, "dummy": dummy}


def _bwd_buffers(plan: _BwdPlan, C: int, dt: nki.dtype, cdt: nki.dtype) -> dict:
    """One set of per-chunk tiles (dt: the values' dtype, cdt: the coordinates')."""
    fwd = plan.fwd
    cols, taps, row = plan.cols, fwd.taps, fwd.row
    t = {}
    t["cn"] = nl.ndarray((_P_MAX, 2 * cols), dtype=nl.float32, buffer=nl.sbuf)
    t["cn16"] = None
    if cdt != nl.float32:
        t["cn16"] = nl.ndarray((_P_MAX, 2 * cols), dtype=cdt, buffer=nl.sbuf)
    # sample-layout work: [G_x | G_y | F_x | F_y | tmp | t2 | t3 | gm_x | gm_y | t4], cols columns each: the source
    # coordinates (later 1 - the fractions), their floors (later the fractions), coordinate gradients
    t["ts"] = nl.ndarray((_P_MAX, 10 * cols), dtype=nl.float32, buffer=nl.sbuf)
    t["g"] = nl.ndarray((_P_MAX, C * cols), dtype=dt, buffer=nl.sbuf)
    t["gt"] = None
    if plan.tload:
        t["gt"] = nl.ndarray((_P_MAX, div_ceil(C, _P_MAX) * _P_MAX * cols), dtype=dt, buffer=nl.sbuf)
    t["pv"] = None
    if plan.gather or plan.input_grad:
        t["pv"] = nl.ndarray((_P_MAX, taps * cols * row), dtype=nl.float32, buffer=nl.sbuf)
    t["key"] = None
    if plan.input_grad or (plan.gather and fwd.quad):
        t["key"] = nl.ndarray((_P_MAX, taps * cols), dtype=nl.float32, buffer=nl.sbuf)
    if plan.input_grad:
        t["cnt"] = nl.ndarray((_P_MAX, taps * cols), dtype=nl.float32, buffer=nl.sbuf)
        t["ridx"] = nl.ndarray((_P_MAX, taps * cols), dtype=nl.uint32, buffer=nl.sbuf)
        t["sums"] = nl.ndarray((_P_MAX, taps * cols * row), dtype=nl.float32, buffer=nl.sbuf)
        t["wts"] = nl.ndarray((_P_MAX, 4 * cols), dtype=nl.float32, buffer=nl.sbuf)
    if plan.gather:
        t["cx"] = nl.ndarray((_P_MAX, 2 * _P_MAX), dtype=nl.float32, buffer=nl.sbuf)
        t["cx16"] = None
        if dt != nl.float32:
            t["cx16"] = nl.ndarray((_P_MAX, 2 * _P_MAX), dtype=dt, buffer=nl.sbuf)
        t["idx"] = nl.ndarray((_P_MAX, taps * _P_MAX), dtype=nl.float32, buffer=nl.sbuf)
        t["vidx"] = nl.ndarray((_P_MAX, taps * cols), dtype=nl.uint32, buffer=nl.sbuf)
        t["ti"] = nl.ndarray((_P_MAX, 8 * _P_MAX), dtype=nl.float32, buffer=nl.sbuf)
        t["rows"] = nl.ndarray((_P_MAX, taps * cols * row), dtype=dt, buffer=nl.sbuf)
        t["D"] = nl.ndarray((_P_MAX, 4 * cols), dtype=nl.float32, buffer=nl.sbuf)
        t["dd"] = nl.ndarray((_P_MAX, 4 * cols), dtype=nl.float32, buffer=nl.sbuf)
        t["gg"] = nl.ndarray((_P_MAX, 2 * cols), dtype=dt, buffer=nl.sbuf)
    return t


def _bwd_segment(ctx: _BwdContext, seg_work: tuple, go: _StoreSource, fl, accs, consts: dict, unroll: bool):
    """
    The chunks first .. first + count - 1 of batches [n0, n1), as grid_sample's _sample_segment schedules them: stage
    A (coordinates, keys, weights, grad_output, the gather) runs D - 1 chunks ahead of stage B (grid gradient, the
    deduplication and read-modify-writes) over D tile sets, through chunk counters; the last chunk starts at the
    static pixel last_start and does not scatter its first last_skip pixels (see _grid_sample_backward_work).
    """
    n0, n1, parts, cols, first, count, last_start, last_skip, first_skip = seg_work
    plan = ctx.plan
    chunk = parts * cols
    D = min(plan.depth, count)
    bufs = []
    for s in range(D):
        bufs.append(_bwd_buffers(plan, ctx.input.shape[1], ctx.input.dtype, ctx.coord_dtype))
    pix_i = None
    pix_s = None
    if n1 - n0 > 1 or ctx.flow is not None:
        if n1 - n0 > 1:
            pix_i = _segment_consts(n0, n1, parts, cols)
        # the sample layout's pixel within the chunk: pix_s[r, j] = r * cols + j
        pix_si = nl.ndarray((_P_MAX, cols), dtype=nl.int32, buffer=nl.sbuf)
        nisa.iota(dst=pix_si[0:parts, 0:cols], pattern=[[1, cols]], offset=0, channel_multiplier=cols)
        pix_s = nl.ndarray((_P_MAX, cols), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=pix_s[0:parts, 0:cols], src=pix_si[0:parts, 0:cols], engine=nisa.engine.vector)
    mask = None
    first_mask = None
    if plan.input_grad:
        if last_skip > 0:
            mask = _skip_mask(parts, cols, last_skip)
        if first_skip and count > 1:
            first_mask = _skip_mask(parts, cols, parts * cols)
    cnt = []
    for s in range(2):
        f_i = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        f_f = nl.ndarray((_P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=f_i, value=first * chunk)
        nisa.memset(dst=f_f, value=float(first * chunk))
        cnt.append((f_i, f_f))
    seg = (n0, n1, parts, cols, pix_i, pix_s, go, accs, consts, fl)
    for j in range(D - 1):
        m = None
        if j == count - 1:
            m = mask
        elif j == 0:
            m = first_mask
        _bwd_stage_at(True, ctx, seg, bufs[j % D], cnt[0], chunk, j == count - 1, last_start, m)
    per_it, n_loop = _grid_sample_loop(count, D, unroll)
    if n_loop > 0:

        def body(_):
            for r in range(per_it):
                _bwd_stage_a(ctx, seg, bufs[(r + D - 1) % D], cnt[0], chunk, None)
                _bwd_stage_b(ctx, seg, bufs[r % D], cnt[1], chunk)

        nl.fori_loop(0, n_loop, body)
    for i in range(n_loop * per_it, count):
        j = i + D - 1
        if j < count:
            m = None
            if j == count - 1:
                m = mask
            elif j == 0:
                m = first_mask
            _bwd_stage_at(True, ctx, seg, bufs[j % D], cnt[0], chunk, j == count - 1, last_start, m)
        _bwd_stage_at(False, ctx, seg, bufs[i % D], cnt[1], chunk, i == count - 1, last_start, None)


def _skip_mask(parts: int, cols: int, skip: int) -> nl.NkiTensor:
    """[parts, cols] fp32: 1 for the chunk's pixels r * cols + j >= skip, which scatter, else 0."""
    mi = nl.ndarray((_P_MAX, cols), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=mi[0:parts, 0:cols], pattern=[[1, cols]], offset=-skip, channel_multiplier=cols)
    mf = nl.ndarray((_P_MAX, cols), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=mf[0:parts, 0:cols], src=mi[0:parts, 0:cols], engine=nisa.engine.vector)
    mask = nl.ndarray((_P_MAX, cols), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=mask[0:parts, 0:cols], data=mf[0:parts, 0:cols], op0=nl.greater_equal, operand0=0.0)
    return mask


def _bwd_stage_at(
    is_a: bool,
    ctx: _BwdContext,
    seg: tuple,
    t: dict,
    f: tuple[nl.NkiTensor, nl.NkiTensor],
    chunk: int,
    static: bool,
    start: int,
    mask: nl.NkiTensor | None,
):
    """Stage A (is_a) or B of a chunk at the counters f; the last chunk (static) first moves them to its static pixel
    start. Stage A applies the scatter mask (None: every pixel scatters)."""
    if static:
        nisa.memset(dst=f[0], value=start)
        nisa.memset(dst=f[1], value=float(start))
    if is_a:
        _bwd_stage_a(ctx, seg, t, f, chunk, mask)
    else:
        _bwd_stage_b(ctx, seg, t, f, chunk)


def _bwd_stage_a(
    ctx: _BwdContext,
    seg: tuple,
    t: dict,
    f: tuple[nl.NkiTensor, nl.NkiTensor],
    chunk: int,
    mask: nl.NkiTensor | None,
):
    """
    Stage A of the chunk at counters f, in the sample layout (partition r holds the chunk's pixels r * cols + j): the
    source coordinates and their gradients, their floors (nearest: nearest integers), the fractions; the scatter keys
    and weights (masked by mask, the last chunk's); grad_output; and, for the grid gradient, the forward's gather
    (indices from the keys in grid_sample's sample layout, else from its index layout). Then advances f.
    """
    n0, n1, parts, cols, pix_i, pix_s, go, _, _, fl = seg
    plan = ctx.plan
    fwd = plan.fwd
    N, C, H, W = ctx.input.shape
    T = ctx.T
    ts = t["ts"]
    sl = []
    for i in range(10):
        sl.append(ts[0:parts, i * cols : (i + 1) * cols])
    gx, gy, fx, fy, tmp, t2, t3, gmx, gmy, t4 = sl
    sc = (tmp, t2, t3)
    if ctx.flow is not None:
        _splat_coords(ctx, t, fl, f, parts, cols, pix_s, n1 - n0 > 1, sl)
    else:
        grid2 = ctx.grid.reshape((N * T, 2))
        cn = _load_coords(
            t["cn"][0:parts, 0 : 2 * cols],
            t["cn16"],
            grid2.ap(pattern=[[2 * cols, parts], [1, 2 * cols]], offset=n0 * T * 2, scalar_offset=f[0], indirect_dim=0),
        )
        gms = (None, None)
        if plan.gather:
            gms = (gmx, gmy)
        gxs = cn.slice(dim=1, start=0, end=2 * cols, step=2)
        gys = cn.slice(dim=1, start=1, end=2 * cols, step=2)
        _source_coords(gx, gxs, W, ctx.align_corners, ctx.padding_mode, sc, gms[0])
        _source_coords(gy, gys, H, ctx.align_corners, ctx.padding_mode, sc, gms[1])
    # floors (nearest integers for nearest) into the F slots
    if plan.bilinear:
        _floor(fx, gx, tmp)
        _floor(fy, gy, tmp)
    else:
        for src, dst in ((gx, fx), (gy, fy)):
            nisa.tensor_copy(dst=tmp.view(nl.int32), src=src, engine=nisa.engine.vector)
            nisa.tensor_copy(dst=dst, src=tmp.view(nl.int32), engine=nisa.engine.vector)
    key = t["key"]
    if key is not None:
        # quad / nearest: the scatter row (y0 + 1) ws + x0 + 1; plain bilinear: the same plus dy ws + dx per tap
        k0 = key[0:parts, 0:cols]
        nisa.tensor_scalar(
            dst=k0, data=fy, op0=nl.multiply, operand0=float(fwd.ws), op1=nl.add, operand1=float(fwd.ws + 1)
        )
        nisa.tensor_tensor(dst=k0, data1=k0, data2=fx, op=nl.add)
        if n1 - n0 > 1:
            # + batch * entries per batch: the batch of pixel f + pix is floor((f + pix + 0.5) / T)
            nisa.tensor_scalar(dst=t2, data=pix_s[0:parts, 0:cols], op0=nl.add, operand0=f[1][0:parts, 0:1])
            nisa.tensor_scalar(dst=t2, data=t2, op0=nl.add, operand0=0.5, op1=nl.multiply, operand1=1.0 / T)
            _floor(t2, t2, tmp)
            nisa.scalar_tensor_tensor(
                dst=k0, data=t2, op0=nl.multiply, operand0=float(fwd.hs * fwd.ws), op1=nl.add, operand1=k0
            )
        if plan.input_grad and fwd.taps == 4:
            for k in range(1, 4):
                nisa.tensor_scalar(
                    dst=key[0:parts, k * cols : (k + 1) * cols],
                    data=k0,
                    op0=nl.add,
                    operand0=float((k // 2) * fwd.ws + k % 2),
                )
    if plan.bilinear:
        # F = [fx | fy] in place of the floors, G = [1 - fx | 1 - fy] in place of the coordinates
        coord2 = ts[0:parts, 0 : 2 * cols]
        frac2 = ts[0:parts, 2 * cols : 4 * cols]
        nisa.tensor_tensor(dst=frac2, data1=coord2, data2=frac2, op=nl.subtract)
        nisa.tensor_scalar(dst=coord2, data=frac2, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0)
        if plan.input_grad:
            # w[dy, dx] = (dx ? F : G)_x * (dy ? F : G)_y
            w4 = ts[0:parts, 0 : 4 * cols].reshape_dim(1, (2, 2, cols))
            wx = w4.slice(dim=2, start=0, end=1, step=1).permute((0, 2, 1, 3)).broadcast(1, 2)
            wy = w4.slice(dim=2, start=1, end=2, step=1).broadcast(2, 2)
            wts = t["wts"][0:parts, 0 : 4 * cols]
            nisa.tensor_tensor(dst=wts.reshape_dim(1, (2, 2, cols)), data1=wx, data2=wy, op=nl.multiply)
            if mask is not None:
                nisa.tensor_tensor(
                    dst=wts.reshape_dim(1, (4, cols)),
                    data1=wts.reshape_dim(1, (4, cols)),
                    data2=mask[0:parts, 0:cols].expand_dim(1).broadcast(1, 4),
                    op=nl.multiply,
                )
    _load_grad_output(ctx, t, go, parts, cols, f)
    if mask is not None and not plan.bilinear:
        g3 = t["g"][0:parts, 0 : C * cols].reshape_dim(1, (C, cols))
        nisa.tensor_tensor(dst=g3, data1=g3, data2=mask[0:parts, 0:cols].expand_dim(1).broadcast(1, C), op=nl.multiply)
    if plan.gather:
        _bwd_gather(ctx, seg, t, f, parts, cols)
    _advance(f, chunk)


def _splat_coords(ctx: _BwdContext, t: dict, fl: _StoreSource, f: tuple, parts: int, cols: int, pix_s, multi: bool, sl):
    """
    bilinear_splat's target coordinates of the chunk's source pixels (sample layout) in the G slots of sl: x + flow_x
    and y + flow_y for source pixel t of its batch, (y, x) = divmod(t, W) (an fp32 estimate within one of y, then
    corrected; exact below 2^24 pixels), as softmax splatting's kernel forms them in fp32, clamped to [-1, W] x
    [-1, H] (a coordinate outside the image splats nowhere, as at -1 or the size).
    """
    N, C, H, W = ctx.input.shape
    T = ctx.T
    gx, gy, fx, fy, tmp, t2, t3, gmx, gmy, t4 = sl
    cn = _load_coords(
        t["cn"][0:parts, 0 : 2 * cols],
        t["cn16"],
        fl.t.ap(pattern=[[cols, parts], [fl.stride, 2], [1, cols]], offset=fl.base, scalar_offset=f[0], indirect_dim=0),
    )
    nisa.tensor_scalar(dst=t2, data=pix_s[0:parts, 0:cols], op0=nl.add, operand0=f[1][0:parts, 0:1])
    if multi:
        # the pixel within its batch: the batch is floor((p + 0.5) / T), exact (segments of at most 2^21 pixels)
        nisa.tensor_scalar(dst=t3, data=t2, op0=nl.add, operand0=0.5, op1=nl.multiply, operand1=1.0 / T)
        _floor(t3, t3, tmp)
        nisa.scalar_tensor_tensor(dst=t2, data=t3, op0=nl.multiply, operand0=-float(T), op1=nl.add, operand1=t2)
    nisa.tensor_scalar(dst=gy, data=t2, op0=nl.add, operand0=0.5, op1=nl.multiply, operand1=1.0 / W)
    _floor(gy, gy, tmp)
    nisa.scalar_tensor_tensor(dst=gx, data=gy, op0=nl.multiply, operand0=-float(W), op1=nl.add, operand1=t2)
    for i in range(2):
        # i = 0: x < 0 -> y - 1, x + W; i = 1: x >= W -> y + 1, x - W
        if i == 0:
            nisa.tensor_scalar(dst=t3, data=gx, op0=nl.less, operand0=0.0)
            sign = -1.0
        else:
            nisa.tensor_scalar(dst=t3, data=gx, op0=nl.greater_equal, operand0=float(W))
            sign = 1.0
        nisa.scalar_tensor_tensor(dst=gy, data=t3, op0=nl.multiply, operand0=sign, op1=nl.add, operand1=gy)
        nisa.scalar_tensor_tensor(dst=gx, data=t3, op0=nl.multiply, operand0=-sign * W, op1=nl.add, operand1=gx)
    nisa.tensor_tensor(dst=gx, data1=gx, data2=cn.slice(dim=1, start=0, end=cols, step=1), op=nl.add)
    nisa.tensor_tensor(dst=gy, data1=gy, data2=cn.slice(dim=1, start=cols, end=2 * cols, step=1), op=nl.add)
    nisa.tensor_scalar(dst=gx, data=gx, op0=nl.maximum, operand0=-1.0, op1=nl.minimum, operand1=float(W))
    nisa.tensor_scalar(dst=gy, data=gy, op0=nl.maximum, operand0=-1.0, op1=nl.minimum, operand1=float(H))


def _load_grad_output(ctx: _BwdContext, t: dict, go: _StoreSource, parts: int, cols: int, f: tuple):
    """
    t["g"] [parts, C cols] = the chunk's grad_output, channel-planar (pixel j of channel c at c * cols + j). Without
    plan.tload partition r reads its run of cols pixels per channel; with it, every block of up to 128 channels loads
    its parts * cols contiguous pixels per channel (one descriptor each) and the Tensor Engine transposes each pixel
    column j into the sample layout (grid_sample's _store_channel_major, the other way; bit-exact).
    """
    plan = ctx.plan
    C = ctx.input.shape[1]
    g = t["g"]
    chunk = parts * cols
    if not plan.tload:
        nisa.dma_copy(
            dst=g[0:parts, 0 : C * cols],
            src=go.t.ap(
                pattern=[[cols, parts], [go.stride, C], [1, chunk // parts]],
                offset=go.base,
                scalar_offset=f[0],
                indirect_dim=0,
            ),
            dge_mode=nisa.dge_mode.hwdge,
        )
        return
    dt = ctx.input.dtype
    gt = t["gt"]
    g3 = g[0:parts, 0 : C * cols].reshape_dim(1, (C, cols))
    per_bank = max(1, _PSUM_BANK_BYTES // (sizeinbytes(dt) * _P_MAX))
    for bi in range(div_ceil(C, _P_MAX)):
        c0 = bi * _P_MAX
        cb = min(_P_MAX, C - c0)
        r0 = bi * _P_MAX * cols
        nisa.dma_copy(
            dst=gt[0:cb, r0 : r0 + chunk],
            src=go.t.ap(
                pattern=[[go.stride, cb], [1, chunk]],
                offset=go.base + c0 * go.stride,
                scalar_offset=f[0],
                indirect_dim=0,
            ),
            dge_mode=nisa.dge_mode.hwdge,
        )
        for j0 in range(0, cols, per_bank):
            nj = min(per_bank, cols - j0)
            ps = nl.ndarray((_P_MAX, per_bank * _P_MAX), dtype=dt, buffer=nl.psum)
            for jl in range(nj):
                j = j0 + jl
                nisa.nc_transpose(
                    dst=ps[0:parts, jl * cb : (jl + 1) * cb],
                    data=gt[0:cb, r0 + j : r0 + chunk].slice(dim=1, start=0, end=chunk - j, step=cols),
                    engine=nisa.engine.tensor,
                )
            nisa.tensor_copy(
                dst=g3.slice(dim=1, start=c0, end=c0 + cb, step=1)
                .slice(dim=2, start=j0, end=j0 + nj, step=1)
                .permute((0, 2, 1)),
                src=ps[0:parts, 0 : nj * cb].reshape_dim(1, (nj, cb)),
                engine=nisa.engine.scalar,
            )


def _bwd_gather(ctx: _BwdContext, seg: tuple, t: dict, f: tuple, parts: int, cols: int):
    """
    The forward's gather of the chunk's taps into t["rows"]: indices in gather order from the sample layout's keys
    (one-batch quad chunks whose partitions hold whole rows, as grid_sample's _stage_a_sample_layout), else from
    grid_sample's index layout (coordinates loaded again with pixel m * parts + p on partition m, and transposed).
    """
    n0, n1, _, _, pix_i, _, _, _, _, _ = seg
    plan = ctx.plan
    fwd = plan.fwd
    N, C, H, W = ctx.input.shape
    T = ctx.T
    taps, row = fwd.taps, fwd.row
    vidx = t["vidx"]
    X = t["idx"]
    if _grid_sample_sample_layout(fwd, n1 - n0, parts, cols):
        q = parts // cols
        xa = t["key"][0:parts, 0:cols]
        for h in range(q):
            nisa.tensor_copy(dst=X[0:parts, h * cols : (h + 1) * cols], src=xa, engine=nisa.engine.scalar)
        ps = nl.ndarray((_P_MAX, _P_MAX), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_transpose(dst=ps[0:parts, 0:parts], data=X[0:parts, 0:parts], engine=nisa.engine.tensor)
        for h in range(q):
            nisa.tensor_copy(
                dst=vidx[h * cols : (h + 1) * cols, 0:cols],
                src=ps[h * cols : (h + 1) * cols, 0:parts].slice(dim=1, start=h, end=parts, step=q),
                engine=nisa.engine.scalar,
            )
    else:
        grid2 = ctx.grid.reshape((N * T, 2))
        cx = _load_coords(
            t["cx"][0:cols, 0 : 2 * parts],
            t["cx16"],
            grid2.ap(
                pattern=[[2 * parts, cols], [1, 2 * parts]], offset=n0 * T * 2, scalar_offset=f[0], indirect_dim=0
            ),
        )
        ix, iy, x0, y0, tmp, t2, t3, tb = _work_tiles(t["ti"], cols, parts, _P_MAX)
        _coords(cx, ix, iy, x0, y0, tmp, t2, t3, W, H, ctx)
        _scratch_indices(X, x0, y0, (tmp, tb), pix_i, f, n1 - n0 > 1, parts, cols, fwd, T)
        for k in range(taps):
            ps = nl.ndarray((_P_MAX, _P_MAX), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_transpose(
                dst=ps[0:parts, 0:cols], data=X[0:cols, k * parts : (k + 1) * parts], engine=nisa.engine.tensor
            )
            nisa.tensor_copy(
                dst=vidx[0:parts, k * cols : (k + 1) * cols], src=ps[0:parts, 0:cols], engine=nisa.engine.scalar
            )
    rows = t["rows"]
    for k in range(taps):
        nisa.dma_copy(
            dst=rows[0:parts, k * cols * row : (k + 1) * cols * row],
            src=ctx.scratch.ap(
                pattern=[[row, parts * cols], [1, row]],
                offset=n0 * fwd.hs * fwd.ws * row,
                vector_offset=vidx[0:parts, k * cols : (k + 1) * cols],
                indirect_dim=0,
            ),
            dge_mode=nisa.dge_mode.swdge,
        )


def _bwd_stage_b(ctx: _BwdContext, seg: tuple, t: dict, f: tuple, chunk: int):
    """Stage B of the chunk at counters f: the grid gradient (then stored), and the input gradient's scatter rows,
    their deduplication and read-modify-writes. Then advances f."""
    plan = ctx.plan
    if plan.gather:
        _grid_gradient(ctx, seg, t, f)
    if plan.input_grad:
        _scatter(ctx, seg, t)
    _advance(f, chunk)


def _grid_gradient(ctx: _BwdContext, seg: tuple, t: dict, f: tuple):
    """
    grad_grid of the chunk: D[k] = sum over c of tap k times grad_output (k = 2 dy + dx), then
    d out / d ix = (1 - fy) (D[0, 1] - D[0, 0]) + fy (D[1, 1] - D[1, 0]) and
    d out / d iy = (1 - fx) (D[1, 0] - D[0, 0]) + fx (D[1, 1] - D[0, 1]), times the coordinate gradients.
    """
    n0, _, parts, cols, _, _, _, _, _, _ = seg
    plan = ctx.plan
    fwd = plan.fwd
    N, C, H, W = ctx.input.shape
    T = ctx.T
    rows = t["rows"]
    if fwd.quad:
        taps4 = rows[0:parts, 0 : cols * fwd.row].reshape_dim(1, (cols, 4, C)).permute((0, 2, 1, 3))
    else:
        taps4 = rows[0:parts, 0 : 4 * cols * C].reshape_dim(1, (4, cols, C))
    g4 = t["g"][0:parts, 0 : C * cols].reshape_dim(1, (C, cols)).permute((0, 2, 1)).expand_dim(1).broadcast(1, 4)
    prod = t["pv"][0:parts, 0 : 4 * cols * C]
    nisa.tensor_tensor(dst=prod.reshape_dim(1, (4, cols, C)), data1=taps4, data2=g4, op=nl.multiply)
    D = t["D"][0:parts, 0 : 4 * cols]
    nisa.tensor_reduce(
        dst=D.reshape_dim(1, (4 * cols, 1)), op=nl.add, data=prod.reshape_dim(1, (4 * cols, C)), axis=2, keepdims=True
    )
    D4 = D.reshape_dim(1, (2, 2, cols))
    dd = t["dd"][0:parts, 0 : 4 * cols]
    # dd = [dX0 | dX1 | dY0 | dY1]: dX[dy] = D[dy, 1] - D[dy, 0], dY[dx] = D[1, dx] - D[0, dx]
    dX = dd[0:parts, 0 : 2 * cols].reshape_dim(1, (2, 1, cols))
    nisa.tensor_tensor(
        dst=dX,
        data1=D4.slice(dim=2, start=1, end=2, step=1),
        data2=D4.slice(dim=2, start=0, end=1, step=1),
        op=nl.subtract,
    )
    dY = dd[0:parts, 2 * cols : 4 * cols].reshape_dim(1, (1, 2, cols))
    nisa.tensor_tensor(
        dst=dY,
        data1=D4.slice(dim=1, start=1, end=2, step=1),
        data2=D4.slice(dim=1, start=0, end=1, step=1),
        op=nl.subtract,
    )
    ts = t["ts"]
    fx = ts[0:parts, 2 * cols : 3 * cols]
    fy = ts[0:parts, 3 * cols : 4 * cols]
    gmx = ts[0:parts, 7 * cols : 8 * cols]
    gmy = ts[0:parts, 8 * cols : 9 * cols]
    tmp = ts[0:parts, 4 * cols : 5 * cols]
    gg = t["gg"][0:parts, 0 : 2 * cols]
    for axis in range(2):
        d0 = dd[0:parts, (2 * axis) * cols : (2 * axis + 1) * cols]
        d1 = dd[0:parts, (2 * axis + 1) * cols : (2 * axis + 2) * cols]
        frac = fy
        gm = gmx
        if axis == 1:
            frac = fx
            gm = gmy
        nisa.tensor_tensor(dst=tmp, data1=d1, data2=d0, op=nl.subtract)
        nisa.tensor_tensor(dst=tmp, data1=tmp, data2=frac, op=nl.multiply)
        nisa.tensor_tensor(dst=tmp, data1=tmp, data2=d0, op=nl.add)
        nisa.tensor_tensor(dst=gg.slice(dim=1, start=axis, end=2 * cols, step=2), data1=tmp, data2=gm, op=nl.multiply)
    gflat = ctx.grad_grid.reshape((N * T, 2))
    nisa.dma_copy(
        dst=gflat.ap(pattern=[[2 * cols, parts], [1, 2 * cols]], offset=n0 * T * 2, scalar_offset=f[0], indirect_dim=0),
        src=gg,
        dge_mode=nisa.dge_mode.hwdge,
    )


def _scatter(ctx: _BwdContext, seg: tuple, t: dict):
    """
    The chunk's input-gradient read-modify-writes: scatter rows w_tap * grad_output (quads: the 4 taps of a sample,
    tap-major, 4 C elements; plain bilinear: one row of C per tap; nearest: grad_output), one group of 128 samples
    (one per partition) per pixel column j and tap, deduplicated (_dedup_group), then one read-modify-write per
    group, alternating between the accumulation buffers.
    """
    n0, _, parts, cols, _, _, _, accs, consts, _ = seg
    plan = ctx.plan
    fwd = plan.fwd
    C = ctx.input.shape[1]
    row = fwd.row
    taps = fwd.taps
    g3 = t["g"][0:parts, 0 : C * cols].reshape_dim(1, (C, cols)).permute((0, 2, 1))
    vals = t["pv"]
    if not plan.bilinear:
        nisa.tensor_copy(dst=vals[0:parts, 0 : cols * C].reshape_dim(1, (cols, C)), src=g3, engine=nisa.engine.vector)
    elif fwd.quad:
        # vals[j, k, c] = w[k, j] * g[c, j]
        wk = t["wts"][0:parts, 0 : 4 * cols].reshape_dim(1, (4, cols)).permute((0, 2, 1)).expand_dim(3).broadcast(3, C)
        nisa.tensor_tensor(
            dst=vals[0:parts, 0 : cols * 4 * C].reshape_dim(1, (cols, 4, C)),
            data1=g3.expand_dim(2).broadcast(2, 4),
            data2=wk,
            op=nl.multiply,
        )
    else:
        # vals[k, j, c] = w[k, j] * g[c, j]
        wk = t["wts"][0:parts, 0 : 4 * cols].reshape_dim(1, (4, cols)).expand_dim(3).broadcast(3, C)
        nisa.tensor_tensor(
            dst=vals[0:parts, 0 : 4 * cols * C].reshape_dim(1, (4, cols, C)),
            data1=g3.expand_dim(1).broadcast(1, 4),
            data2=wk,
            op=nl.multiply,
        )
    key = t["key"]
    cnt = t["cnt"]
    sums = t["sums"]
    n_groups = taps * cols
    for gi in range(n_groups):
        _dedup_group(key[0:parts, gi : gi + 1], cnt[0:parts, gi : gi + 1], vals, sums, gi * row, row, parts, consts)
    # rows: the key where a group's sample is the last of its key, else its partition's dummy row
    ridx = t["ridx"]
    dummy = consts["dummy"]
    pr = parts
    if parts == 1:
        # a read-modify-write needs two partitions or more: partition 1 adds an unset row to its dummy row (its only
        # sample, partition 0's, is the last of its key)
        pr = 2
        nisa.memset(dst=ridx[0:2, 0:n_groups], value=0)
        nisa.tensor_scalar(dst=ridx[0:2, 0:n_groups], data=ridx[0:2, 0:n_groups], op0=nl.add, operand0=dummy[0:2, 0:1])
        nisa.tensor_copy(dst=ridx[0:1, 0:n_groups], src=key[0:1, 0:n_groups], engine=nisa.engine.vector)
    else:
        d = t["ts"][0:parts, 9 * cols : 10 * cols]
        for k in range(taps):
            c0 = k * cols
            c1 = (k + 1) * cols
            nisa.tensor_scalar(dst=d, data=key[0:parts, c0:c1], op0=nl.subtract, operand0=dummy[0:parts, 0:1])
            nisa.scalar_tensor_tensor(
                dst=d, data=cnt[0:parts, c0:c1], op0=nl.equal, operand0=1.0, op1=nl.multiply, operand1=d
            )
            nisa.tensor_scalar(dst=ridx[0:parts, c0:c1], data=d, op0=nl.add, operand0=dummy[0:parts, 0:1])
    base = n0 * fwd.hs * fwd.ws * row
    for gi in range(n_groups):
        acc = accs[gi % len(accs)]
        ap = acc.ap(pattern=[[row, pr], [1, row]], offset=base, vector_offset=ridx[0:pr, gi : gi + 1], indirect_dim=0)
        nisa.dma_compute(
            dst=ap, srcs=[ap, sums[0:pr, gi * row : (gi + 1) * row]], reduce_op=nl.add, unique_indices=True
        )


def _dedup_group(
    key: nl.NkiTensor,
    cnt: nl.NkiTensor,
    vals: nl.NkiTensor,
    sums: nl.NkiTensor,
    c0: int,
    row: int,
    parts: int,
    consts: dict,
):
    """
    One group of parts samples (one per partition) with keys key [parts, 1] and rows vals[:, c0 : c0 + row]: sums
    [:, c0 : c0 + row] gets, for the last sample of each key, the sum of the rows of every sample with that key, and
    cnt the number of samples at or after each sample's partition with its key (1 for the last).
    The keys plus off (_KEY_OFF above the diagonal, where a < b) are transposed (bit-exact), so R[p, q] = key[q], plus
    _KEY_OFF for q < p; E[p, q] = (R[p, q] == key[p]) holds exactly for the samples q >= p with p's key (_KEY_OFF keeps
    R negative below the diagonal, and exact for keys below 2^24), and its row sums are cnt. As the stationary
    operand, E gives sums[m] = sum over k <= m of E[k, m] vals[k].
    """
    b1 = nl.ndarray((_P_MAX, _P_MAX), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=b1[0:parts, 0:parts], op=nl.copy, data=consts["off"][0:parts, 0:parts], bias=key)
    r1 = nl.ndarray((_P_MAX, _P_MAX), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_transpose(dst=r1[0:parts, 0:parts], data=b1[0:parts, 0:parts], engine=nisa.engine.tensor)
    e = nl.ndarray((_P_MAX, _P_MAX), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar_reduce(
        dst=e[0:parts, 0:parts], data=r1[0:parts, 0:parts], op0=nl.equal, operand0=key, reduce_op=nl.add, reduce_res=cnt
    )
    for o in range(0, row, _MM_COLS):
        w = min(_MM_COLS, row - o)
        ps = nl.ndarray((_P_MAX, _MM_COLS), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=ps[0:parts, 0:w], stationary=e[0:parts, 0:parts], moving=vals[0:parts, c0 + o : c0 + o + w])
        nisa.tensor_copy(dst=sums[0:parts, c0 + o : c0 + o + w], src=ps[0:parts, 0:w], engine=nisa.engine.scalar)


def _unbuild(gi: nl.NkiTensor, accs: list, fwd: _GridSamplePlan, n_prgs: int, prg_id: int):
    """
    grad_input from the accumulation buffers (loaded with plain DMAs and added in fp32 on the Vector and GpSimd
    engines): quads hold tap (dy, dx) of pixel (y, x) at entry (y + 1 - dy, x + 1 - dx), so a pixel is the sum of
    four shifted copies; the plain layouts hold pixel (y, x) at entry (y + 1, x + 1). Tiles of up to 128 rows by seg
    columns, of bk batches side by side while a batch's row fits one tile; with n_prgs programs, this program's share
    of the tiles. From _WIDE_FOLD_CHANNELS channels on, the fold is pixel-major (_unbuild_wide).
    """
    N, C, H, W = gi.shape
    if C >= _WIDE_FOLD_CHANNELS:
        _unbuild_wide(gi, accs, fwd, n_prgs, prg_id)
        return
    row = fwd.row
    # each buffer's tile at most _UNBUILD_ELEMS fp32 per partition with two buffers, half that with four
    elems = max(2 * row, 2 * _UNBUILD_ELEMS // len(accs))
    seg = max(1, min(W, elems // row - 1))
    bk = 1
    if seg == W:
        bk = max(1, min(N, elems // ((W + 1) * row)))
    tiles = []
    for n in range(0, N, bk):
        nbk = min(bk, N - n)
        for y0 in range(0, H, _P_MAX):
            for x0 in range(0, W, seg):
                tiles.append((n, nbk, y0, x0))
    per = div_ceil(len(tiles), n_prgs)
    lo = min(len(tiles), per * prg_id)
    hi = min(len(tiles), lo + per)
    for i in range(lo, hi):
        n, nbk, y0, x0 = tiles[i]
        _unbuild_tile(gi, accs, fwd, n, nbk, y0, x0, seg)


def _unbuild_wide(gi: nl.NkiTensor, accs: list, fwd: _GridSamplePlan, n_prgs: int, prg_id: int):
    """
    _unbuild for _WIDE_FOLD_CHANNELS channels or more, pixel-major: a tile holds up to 128 consecutive pixels of a row
    (one per partition) of up to _FOLD_ROWS rows, channels along the free axis. Each tap of each buffer is one load
    (the quad taps' shifts are offsets of the load: tap (dy, dx) of pixel (y, x) at entry (y + 1 - dy, x + 1 - dx)),
    the loads are added in fp32, and the Tensor Engine transposes every row's blocks of up to 128 channels, so that
    each channel stores its pixels of a row as one run (the row-tile fold stores runs of a few pixels per channel).
    """
    N, C, H, W = gi.shape
    hs, ws, row = fwd.hs, fwd.ws, fwd.row
    taps = 1
    if fwd.quad:
        taps = 4
    R = max(1, min(H, _FOLD_ROWS, _UNBUILD_ELEMS // C))
    rows_per_bank = max(1, _PSUM_BANK_BYTES // (4 * _P_MAX))
    tiles = []
    for n in range(N):
        for y0 in range(0, H, R):
            for x0 in range(0, W, _P_MAX):
                tiles.append((n, y0, x0))
    per = div_ceil(len(tiles), n_prgs)
    lo = min(len(tiles), per * prg_id)
    hi = min(len(tiles), lo + per)
    flat = []
    for a in accs:
        flat.append(a.reshape((N * hs * ws * row, 1)))
    for i in range(lo, hi):
        n, y0, x0 = tiles[i]
        rr = min(R, H - y0)
        px = min(_P_MAX, W - x0)
        acc = nl.ndarray((_P_MAX, R * C), dtype=nl.float32, buffer=nl.sbuf)
        acc3 = acc[0:px, 0 : rr * C].reshape_dim(1, (rr, C))
        first = True
        li = 0
        for a in flat:
            for k in range(taps):
                ent = (y0 + 1) * ws + x0 + 1
                if fwd.quad:
                    ent = (y0 + 1 - k // 2) * ws + x0 + 1 - k % 2
                src = a.ap(
                    pattern=[[row, px], [ws * row, rr], [1, C]], offset=(n * hs * ws + ent) * row + k * (row // taps)
                )
                if first:
                    nisa.dma_copy(dst=acc3, src=src)
                    first = False
                else:
                    tmp = nl.ndarray((_P_MAX, R * C), dtype=nl.float32, buffer=nl.sbuf)
                    tmp3 = tmp[0:px, 0 : rr * C].reshape_dim(1, (rr, C))
                    nisa.dma_copy(dst=tmp3, src=src)
                    eng = nisa.engine.vector
                    if li % 2 == 1:
                        eng = nisa.engine.gpsimd
                    nisa.tensor_tensor(dst=acc3, data1=acc3, data2=tmp3, op=nl.add, engine=eng)
                    li = li + 1
        for c0 in range(0, C, _P_MAX):
            cb = min(_P_MAX, C - c0)
            outt = nl.ndarray((_P_MAX, R * _P_MAX), dtype=gi.dtype, buffer=nl.sbuf)
            for r0 in range(0, rr, rows_per_bank):
                nr = min(rows_per_bank, rr - r0)
                ps = nl.ndarray((_P_MAX, rows_per_bank * _P_MAX), dtype=nl.float32, buffer=nl.psum)
                for r in range(nr):
                    nisa.nc_transpose(
                        dst=ps[0:cb, r * px : (r + 1) * px],
                        data=acc[0:px, (r0 + r) * C + c0 : (r0 + r) * C + c0 + cb],
                        engine=nisa.engine.tensor,
                    )
                nisa.tensor_copy(
                    dst=outt[0:cb, r0 * px : (r0 + nr) * px], src=ps[0:cb, 0 : nr * px], engine=nisa.engine.scalar
                )
            nisa.dma_copy(
                dst=gi.reshape((N * C * H * W, 1)).ap(
                    pattern=[[H * W, cb], [W, rr], [1, px]], offset=((n * C + c0) * H + y0) * W + x0
                ),
                src=outt[0:cb, 0 : rr * px].reshape_dim(1, (rr, px)),
            )


def _unbuild_tile(gi: nl.NkiTensor, accs: list, fwd: _GridSamplePlan, n: int, nbk: int, y0: int, x0: int, seg: int):
    """
    One tile of _unbuild: rows y0 .. y0 + r - 1, columns x0 .. x0 + wseg - 1 of batches n .. n + nbk - 1. Each
    buffer's entries load with a plain DMA, and the buffers are added on the Vector and GpSimd engines in fp32.
    """
    N, C, H, W = gi.shape
    hs, ws, row = fwd.hs, fwd.ws, fwd.row
    r = min(_P_MAX, H - y0)
    wseg = min(seg, W - x0)
    out = nl.ndarray((_P_MAX, nbk * C * wseg), dtype=gi.dtype, buffer=nl.sbuf)
    out4 = out[0:r, 0 : nbk * C * wseg].reshape_dim(1, (nbk, C, wseg))
    if fwd.quad:
        ld = []
        for dy in range(2):
            n_el = nbk * (wseg + 1) * row
            off = n * hs * ws * row + ((y0 + 1 - dy) * ws + x0) * row
            tl = _load_sum(accs, fwd, N, r, nbk, (wseg + 1) * row, off, n_el, dy)
            ld.append(tl[0:r, 0:n_el].reshape_dim(1, (nbk, wseg + 1, 4, C)))
        # tap (dy, dx) of pixel x sits at entry x + 1 - dx, i.e. tile entry x - x0 + 1 - dx
        acc = []
        for dy in range(2):
            a0 = ld[dy].slice(dim=2, start=1, end=wseg + 1, step=1).select(3, 2 * dy).permute((0, 1, 3, 2))
            a1 = ld[dy].slice(dim=2, start=0, end=wseg, step=1).select(3, 2 * dy + 1).permute((0, 1, 3, 2))
            s = nl.ndarray((_P_MAX, nbk * C * wseg), dtype=nl.float32, buffer=nl.sbuf)
            s4 = s[0:r, 0 : nbk * C * wseg].reshape_dim(1, (nbk, C, wseg))
            eng = nisa.engine.vector
            if dy == 1:
                eng = nisa.engine.gpsimd
            nisa.tensor_tensor(dst=s4, data1=a0, data2=a1, op=nl.add, engine=eng)
            acc.append(s4)
        nisa.tensor_tensor(dst=out4, data1=acc[0], data2=acc[1], op=nl.add)
    else:
        n_el = nbk * wseg * row
        off = n * hs * ws * row + ((y0 + 1) * ws + x0 + 1) * row
        tl = _load_sum(accs, fwd, N, r, nbk, wseg * row, off, n_el, 0)
        nisa.tensor_copy(
            dst=out4,
            src=tl[0:r, 0:n_el].reshape_dim(1, (nbk, wseg, C)).permute((0, 1, 3, 2)),
            engine=nisa.engine.vector,
        )
    nisa.dma_copy(
        dst=gi.reshape((N, C * H * W)).ap(
            pattern=[[W, r], [C * H * W, nbk], [H * W, C], [1, wseg]], offset=n * C * H * W + y0 * W + x0
        ),
        src=out4,
    )


def _load_sum(accs: list, fwd: _GridSamplePlan, N: int, r: int, nbk: int, run: int, off: int, n_el: int, k: int):
    """
    A [r, nbk * run] fp32 tile of the sum of the accumulation buffers accs at the access pattern of rows r (ws entries
    apart), batches nbk and run contiguous elements at offset off: plain loads, added in turn (alternately on the
    Vector and GpSimd engines, starting with k's parity).
    """
    hs, ws, row = fwd.hs, fwd.ws, fwd.row
    tiles = []
    for a in accs:
        tl = nl.ndarray((_P_MAX, n_el), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=tl[0:r, 0:n_el].reshape_dim(1, (nbk, run)),
            src=a.reshape((N, hs * ws * row)).ap(pattern=[[ws * row, r], [hs * ws * row, nbk], [1, run]], offset=off),
        )
        tiles.append(tl)
    for i in range(1, len(tiles)):
        eng = nisa.engine.vector
        if (i + k) % 2 == 1:
            eng = nisa.engine.gpsimd
        nisa.tensor_tensor(
            dst=tiles[0][0:r, 0:n_el], data1=tiles[0][0:r, 0:n_el], data2=tiles[i][0:r, 0:n_el], op=nl.add, engine=eng
        )
    return tiles[0]
