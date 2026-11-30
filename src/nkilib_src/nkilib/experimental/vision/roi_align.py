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

"""RoI Align (torchvision.ops.roi_align, torchvision::roi_align) on trn2: each region's bilinear samples gathered with
batched indirect DMA from a channels-last scratch whose entries hold a pixel and its right neighbour, averaged per
bin."""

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
    _MAX_EXACT,
    _MAX_PIXELS,
    _MAX_SCRATCH_BYTES,
    _P_MAX,
    _SBUF_SHARE,
    _SUPPORTED_TARGETS,
    _TRN2_SBUF_BYTES,
    _floor,
    _load_coords,
    _target_supported,
)

_BUILD_PX = 512  # pixels per scratch-build unit: four Tensor Engine transposes of 128 pixels per block of 128 channels
_BUILD_UNROLL = 8  # build units per batch (and program) that run unrolled; beyond, a device loop over pairs of them
_UNROLL_GROUPS = 4  # groups of 128 regions per program that run unrolled; beyond, a device loop over them
_STAGE_BYTES = 51200  # SBUF bytes per partition of the two output staging tiles, at most (more rows store in parts)
_MAX_DEPTH = 4  # gather tile sets in flight, at most
# sampling ratios: a bin's 2 S^2 entries are a power of two, so that a gather's entries per partition divide 128
_SAMPLING_RATIOS = (1, 2, 4)
# gathered entries per partition of one unit, at most: a batched gather moves at most 8192 rows (64 per partition)
_MAX_UNIT_ENTRIES = 64
# the engines of the blend's multiply and tap adds, unit by unit in turn (the Vector Engine bounds the sampling; the
# GpSimd Engine builds the gathers' descriptors)
_BLEND_ENGINES = (nisa.engine.vector,)


@nki.jit
def roi_align(
    input: nl.NkiTensor,
    rois: nl.NkiTensor,
    spatial_scale: float,
    pooled_height: int,
    pooled_width: int,
    sampling_ratio: int,
    aligned: bool = False,
) -> nl.NkiTensor:
    """
    RoI Align as torchvision.ops.roi_align (torchvision::roi_align) for a fixed sampling ratio: each region's output
    bins average sampling_ratio x sampling_ratio bilinear samples of the input.

    The input is first rewritten into an HBM scratch, channels last, whose entry for pixel (n, y, x) holds that pixel
    and the next one in its row (2 C elements; the Tensor Engine transposes blocks of 128 pixels by 128 channels). The
    regions go 128 at a time, one per partition: their sample coordinates follow torchvision's float32 arithmetic
    (box * spatial_scale - offset, the bin sizes, start + ph * bin + (iy + 0.5) * bin / ratio), except that the
    divisions are multiplies by the reciprocals (the engines have no fp32 divide); a sample outside [-1, size] on
    either axis adds zero and the others are clamped to [0, size - 1]. Each bin's 2 ratio^2 scratch entries are
    fetched with one batched indirect DMA gather, multiplied by their weights hy hx, hy lx, ly hx, ly lx (with the
    samples' validity) and added as torchvision adds them (w1 v1 + w2 v2 + w3 v3 + w4 v4 per sample, the samples in
    order, times 1 / ratio^2). The bins of a group are staged channel-planar per region, so the output stores move
    contiguous runs. The input must have fewer than 2^24 pixels in all (the scratch entries are indexed in fp32).

    The scratch build and the gathers are pipelined (two build tile sets; up to four gather tile sets). Past 4 groups
    per program a device loop runs them. With LNC=2 both programs build halves of one shared scratch and meet at a
    core barrier, then each takes half of the groups (with a single group, half of its blocks of 128 channels).

    Dimensions:
        N: Batch size
        C: Channels
        H, W: Input height and width
        K: Regions
        PH, PW: pooled_height, pooled_width

    Args:
        input (nl.NkiTensor): [N, C, H, W], float32, bfloat16 or float16.
        rois (nl.NkiTensor): [K, 5], each (batch index, x1, y1, x2, y2) in box coordinates (input pixels times
            1 / spatial_scale), float32 or the input's dtype.
        spatial_scale (float): Scale from box coordinates to input pixels.
        pooled_height (int): Output bins per region along y.
        pooled_width (int): Output bins per region along x.
        sampling_ratio (int): Samples per bin along each axis: 1, 2 or 4 (torchvision's adaptive 0 is not
            supported).
        aligned (bool): True shifts the boxes by -0.5 pixel (torchvision's aligned=True); False also makes each box
            at least 1 x 1 pixel.

    Returns:
        output (nl.NkiTensor): [K, C, PH, PW] in input's dtype.

    Pseudocode:
        scratch[n, y, x] = (input[n, :, y, x], input[n, :, y, x + 1]), channels last
        for group of 128 regions (one per partition):
            y[ph, iy], x[pw, ix] = sample coordinates; valid = inside [-1, size]; clamp to [0, size - 1]
            for bin (ph, pw):
                rows = gather(scratch, (n, y_low or y_high, x_low) for every sample)  # 2 ratio^2 entries
                out[:, :, ph, pw] = sum over samples of (w1 v1 + w2 v2 + w3 v3 + w4 v4) / ratio^2
    """
    _validate_roi_align_inputs(input, rois, pooled_height, pooled_width, sampling_ratio)
    N, C, H, W = input.shape
    K = rois.shape[0]
    PH, PW, S = pooled_height, pooled_width, sampling_ratio
    dt = input.dtype
    eb = sizeinbytes(dt)
    budget = nl.tile_size.sbuf_fmax_bytes
    plan = _plan_roi_align(C, PH, PW, S, eb, sizeinbytes(rois.dtype), budget)
    kernel_assert(
        N * H * W < _MAX_EXACT,
        f"roi_align: input {N} x {H} x {W}: a scratch of {N * H * W} entries is past fp32 index arithmetic (2^24)",
    )
    kernel_assert(
        N * H * W * 2 * C * eb <= _MAX_SCRATCH_BYTES and N * C * H * W < _MAX_PIXELS,
        f"roi_align: input {N} x {C} x {H} x {W}: its scratch would pass 2 GiB",
    )
    kernel_assert(K * C * PH * PW < _MAX_PIXELS, f"roi_align: output {K} x {C} x {PH} x {PW} has 2^31 elements or more")
    kernel_assert(
        plan.depth >= 2 and _roi_align_sbuf_bytes(plan, C, eb) <= _SBUF_SHARE * budget,
        f"roi_align: C = {C} channels at sampling_ratio {S} do not fit in SBUF",
    )
    output = nl.ndarray((K, C, PH, PW), dtype=dt, buffer=nl.shared_hbm)
    _, n_prgs, prg_id = get_verified_program_sharding_info("roi_align", (0, 1))
    kind = nl.private_hbm
    if n_prgs > 1:
        kind = nl.shared_hbm
    # one scratch per block of 128 channels: entry (n, y, x) holds the block's channels of the pixel and of the next one
    scratches = []
    for c0 in range(0, C, _P_MAX):
        cb = min(_P_MAX, C - c0)
        scratches.append(nl.ndarray((N * H * W, 2 * cb), dtype=dt, buffer=kind, name=f"roi_align_scratch{c0}"))
    _build_roi(input, scratches, n_prgs, prg_id)
    if n_prgs > 1:
        for sc in scratches:
            nisa.core_barrier(sc, (0, 1))
    ctx = _CtxRoi(input, rois, scratches, output, plan, float(spatial_scale), aligned)
    n_groups = div_ceil(K, _P_MAX)
    # the programs split the groups, or with fewer groups than programs, every group's channel blocks
    cnt = div_ceil(n_groups, n_prgs)
    first = min(cnt * prg_id, n_groups - cnt)
    j0, j1 = 0, plan.nblk
    if n_prgs > 1 and n_groups < n_prgs and plan.nblk >= n_prgs:
        cnt, first = n_groups, 0
        cb_cnt = div_ceil(plan.nblk, n_prgs)
        j0 = min(cb_cnt * prg_id, plan.nblk - cb_cnt)
        j1 = j0 + cb_cnt
    ctx.blocks = (j0, j1)
    gsets = []
    for s in range(plan.gsets):
        gsets.append(_group_tiles(plan, rois.dtype))
    usets = []
    for d in range(plan.depth):
        usets.append(_unit_tiles(plan, dt))
    stages = []
    for s in range(2):
        stages.append(nl.ndarray((_P_MAX, plan.cbk * plan.stage_rows * PW), dtype=dt, buffer=nl.sbuf))
    tiles = (gsets, usets, stages)
    n_loop = 0
    if cnt > _UNROLL_GROUPS:
        n_loop = cnt - 1
    if n_loop > 0:

        def body(i):
            _roi_group(ctx, tiles, gsets[0], _P_MAX * first, (i * (_P_MAX * 5), i * (_P_MAX * C * PH * PW)))

        nl.fori_loop(0, n_loop, body)
    for g in range(first + n_loop, first + cnt):
        _roi_group(ctx, tiles, gsets[g % plan.gsets], max(0, min(_P_MAX * g, K - _P_MAX)), None)
    return output


def roi_align_supported(
    input_shape: tuple[int, ...],
    rois_shape: tuple[int, ...],
    dtype: str,
    pooled_height: int,
    pooled_width: int,
    sampling_ratio: int,
    platform_target: str,
    rois_dtype: Optional[str] = None,
) -> bool:
    """
    Whether roi_align accepts a call, decided on the host without tracing the kernel: the checks it makes while
    tracing, so that a caller can route torchvision::roi_align calls to the kernel or keep its own implementation.
    True does not say that the kernel is the faster choice.

    True when the platform is trn2, the installed nki is 0.7.0 or later, input is [N, C, H, W] and rois [K, 5] with no
    empty dimension, the dtype is float32, bfloat16 or float16, the rois are float32 or the input's dtype, the output
    size is positive, sampling_ratio is 1, 2 or 4, and the call fits the kernel's limits: fewer than 2^24 input
    pixels, a scratch of at most 2 GiB, fewer than 2^31 output elements, and its tiles in SBUF.

    Args:
        input_shape (tuple[int, ...]): The input's shape, [N, C, H, W].
        rois_shape (tuple[int, ...]): The regions' shape, [K, 5].
        dtype (str): The input's dtype name: "float32", "bfloat16" or "float16".
        pooled_height (int): Output bins per region along y.
        pooled_width (int): Output bins per region along x.
        sampling_ratio (int): Samples per bin along each axis: 1, 2 or 4 (0, torchvision's adaptive sampling, is not
            supported).
        platform_target (str): The Neuron platform the call compiles for ("trn1", "trn2", "trn3"). roi_align compiles
            for trn2 and trn3 and has run on trn2 only: only trn2 is reported (grid_sample's _SUPPORTED_TARGETS).
        rois_dtype (Optional[str]): The regions' dtype name. None means the input's.

    Returns:
        bool: Whether roi_align accepts the call.
    """
    if platform_target not in _SUPPORTED_TARGETS or not _GRID_SAMPLE_NKI_SUPPORTED:
        return False
    if dtype not in _DTYPE_BYTES:
        return False
    rdt = dtype if rois_dtype is None else rois_dtype
    if rdt != dtype and rdt != "float32":
        return False
    if len(input_shape) != 4 or len(rois_shape) != 2 or rois_shape[1] != 5:
        return False
    N, C, H, W = (int(d) for d in input_shape)
    K = int(rois_shape[0])
    PH, PW, S = int(pooled_height), int(pooled_width), int(sampling_ratio)
    if min(N, C, H, W, K, PH, PW) < 1 or S not in _SAMPLING_RATIOS:
        return False
    eb = _DTYPE_BYTES[dtype]
    plan = _plan_roi_align(C, PH, PW, S, eb, _DTYPE_BYTES[rdt], _TRN2_SBUF_BYTES)
    return (
        N * H * W < _MAX_EXACT
        and N * H * W * 2 * C * eb <= _MAX_SCRATCH_BYTES
        and N * C * H * W < _MAX_PIXELS
        and K * C * PH * PW < _MAX_PIXELS
        and plan.depth >= 2
        and _roi_align_sbuf_bytes(plan, C, eb) <= _SBUF_SHARE * _TRN2_SBUF_BYTES
    )


class _PlanRoi(nl.NKIObject):
    """Tiling of one roi_align call (see _plan_roi_align)."""

    def __init__(self, C: int, PH: int, PW: int, S: int, nb: int, stage_rows: int, rois_bytes: int):
        self.C = C
        self.cbk = min(C, _P_MAX)  # channels per block: the scratch and the sampling go one block at a time
        self.nblk = (C + _P_MAX - 1) // _P_MAX
        self.PH = PH
        self.PW = PW
        self.S = S
        self.ns = 2 * S * S  # scratch entries per bin: tap rows y_low and y_high of each of its S x S samples
        self.nb = nb  # bins per gather unit, a power of two (consecutive in row-major order, one staging block)
        self.nu = nb * self.ns  # gathered entries per partition of a unit, a power of two that divides 128
        self.stage_rows = stage_rows  # output rows per staging tile
        # the staging blocks' first bins, bins and first unit; the units pad each block to a multiple of nb bins
        self.blocks = []
        u = 0
        for ph0 in range(0, PH, stage_rows):
            nbin = min(stage_rows, PH - ph0) * PW
            self.blocks.append((ph0 * PW, nbin, u))
            u = u + (nbin + nb - 1) // nb
        self.units = u  # gather units of one channel block
        self.rois_bytes = rois_bytes  # bytes per element of the regions
        self.gsets = 2  # sets of group tiles: 2 overlap a group's coordinates with the previous group's gathers
        self.depth = 2  # gather tile sets in flight


def _plan_roi_align(C: int, PH: int, PW: int, S: int, eb: int, rois_bytes: int, sbuf_bytes: int) -> _PlanRoi:
    """
    Tiling of roi_align, per block of up to 128 channels: two output staging tiles of as many whole output rows as
    fit _STAGE_BYTES together, gathers of the most consecutive bins of a staging block, a power of two of at least
    32 / (2 S^2), that fit _GATHER_BYTES with their fp32 products and _MAX_UNIT_ENTRIES entries per partition (2 S^2
    per bin), then as many gather tile sets in flight as fit SBUF (up to _MAX_DEPTH) with two sets of group tiles, or
    else one, the staging rows halved while fewer than two fit (depth 1: the call does not fit).
    """
    ns = 2 * S * S
    cbk = min(C, _P_MAX)
    bin_bytes = ns * 2 * cbk * eb
    if eb < 4:
        bin_bytes = bin_bytes + ns * 2 * cbk * 4  # the fp32 products of 16-bit rows
    rows0 = max(1, min(PH, _STAGE_BYTES // (2 * cbk * PW * eb)))
    plan = None
    for stage_rows in (rows0, max(1, rows0 // 2), max(1, rows0 // 4), 1):
        for gsets in (2, 1):
            if plan is None or plan.depth < 2:
                # at least 32 entries per partition: the index permutation's partition blocks start on multiples of 32
                nb = max(1, 32 // ns)
                while (
                    2 * nb * bin_bytes <= _GATHER_BYTES
                    and 2 * nb * ns <= _MAX_UNIT_ENTRIES
                    and 2 * nb <= stage_rows * PW
                ):
                    nb = 2 * nb
                plan = _PlanRoi(C, PH, PW, S, nb, stage_rows, rois_bytes)
                plan.gsets = gsets
                _plan_roi_depth(plan, C, eb, sbuf_bytes)
    return plan


def _plan_roi_depth(plan: _PlanRoi, C: int, eb: int, sbuf_bytes: int):
    """Set plan.depth to the most gather tile sets that fit SBUF (2 .. _MAX_DEPTH), or 1 if two do not."""
    depth = 1
    for d in range(2, _MAX_DEPTH + 1):
        plan.depth = d
        if depth == d - 1 and _roi_align_sbuf_bytes(plan, C, eb) <= _SBUF_SHARE * sbuf_bytes:
            depth = d
    plan.depth = depth


def _roi_align_sbuf_bytes(plan: _PlanRoi, C: int, eb: int) -> int:
    """
    Estimated SBUF bytes per partition of roi_align: plan.gsets sets of group tiles (the regions, their coordinates, the
    gather indices and weights of every bin), plan.depth gather tile sets (the gathered rows, their fp32 products for
    16-bit inputs, the per-sample sums and the bin sums), the two output staging tiles, and the scratch build's two
    tile sets (a block of 128 channels loaded and transposed) and zero row.
    """
    PH, PW, S, ns, nb, cbk = plan.PH, plan.PW, plan.S, plan.ns, plan.nb, plan.cbk
    cols = plan.units * plan.nu
    group = (8 + 16) * 4 + 8 * plan.rois_bytes + (_axis_cols(PH, S) + _axis_cols(PW, S)) * 4
    # the entries (fp32 and uint32) and weights of every unit, and the permutation's tile of 4 units
    group = group + cols * 4 * 2 + cols * 2 * 4 + 4 * _P_MAX * 4
    unit = nb * ns * 2 * cbk * eb + nb * S * S * cbk * 4 + nb * cbk * 4
    if eb < 4:
        unit = unit + nb * ns * 2 * cbk * 4
    stage = 2 * cbk * plan.stage_rows * PW * eb
    build = 2 * (_BUILD_PX + (_BUILD_PX // _P_MAX) * _P_MAX) * eb + _P_MAX * eb
    return plan.gsets * group + plan.depth * unit + stage + build


class _CtxRoi(nl.NKIObject):
    """The tensors and options every group of a call shares."""

    def __init__(
        self,
        input: nl.NkiTensor,
        rois: nl.NkiTensor,
        scratches: list,
        output: nl.NkiTensor,
        plan: _PlanRoi,
        spatial_scale: float,
        aligned: bool,
    ):
        self.input = input
        self.rois = rois
        self.scratches = scratches  # one per block of 128 channels, [N H W, 2 x the block's channels]
        self.output = output
        self.plan = plan
        self.spatial_scale = spatial_scale
        self.aligned = aligned
        self.blocks = (0, plan.nblk)  # the channel blocks this program samples


def _validate_roi_align_inputs(
    input: nl.NkiTensor, rois: nl.NkiTensor, pooled_height: int, pooled_width: int, sampling_ratio: int
):
    """Validate shapes, dtypes and options of roi_align."""
    kernel_assert(_target_supported(), "roi_align supports trn2 and trn3 (NeuronCore-v3 and v4) only")
    kernel_assert(
        _GRID_SAMPLE_NKI_SUPPORTED,
        f"roi_align needs nki 0.7.0 or later (Neuron SDK 2.33), got {nki.__version__}: earlier releases reject its "
        "batched indirect DMA gathers",
    )
    kernel_assert(len(input.shape) == 4, f"input must be [N, C, H, W], got {input.shape}")
    kernel_assert(len(rois.shape) == 2 and rois.shape[1] == 5, f"rois must be [K, 5], got {rois.shape}")
    kernel_assert(
        input.dtype == nl.float32 or input.dtype == nl.bfloat16 or input.dtype == nl.float16,
        f"input dtype must be float32, bfloat16 or float16, got {input.dtype}",
    )
    kernel_assert(
        rois.dtype == nl.float32 or rois.dtype == input.dtype,
        f"rois dtype {rois.dtype} must be float32 or the input's dtype {input.dtype}",
    )
    kernel_assert(
        pooled_height >= 1 and pooled_width >= 1,
        f"output size must be positive, got {pooled_height} x {pooled_width}",
    )
    kernel_assert(
        sampling_ratio in _SAMPLING_RATIOS,
        f"sampling_ratio must be one of {_SAMPLING_RATIOS} (adaptive sampling is not supported), got {sampling_ratio}",
    )


def _build_roi(input: nl.NkiTensor, scratches: list, n_prgs: int, prg_id: int):
    """
    The scratches, one per block of 128 channels: entry (n, y, x) holds the block's channels of input[n, :, y, x] in
    its first half and of the next pixel of the batch (the right neighbour, or the next row's first pixel, which takes
    a zero weight) in its second; the last pixel's neighbour is zero. Units of _BUILD_PX consecutive pixels of a
    batch: per channel block one load, four Tensor Engine transposes into one PSUM bank, one copy into an entries tile
    and two stores (_build_roi_unit): the block's pixels as the first halves of their own entries and the second
    halves of the previous ones. The units are split between the n_prgs programs (the scratches are shared; the caller
    places a core barrier) and, past _BUILD_UNROLL per batch and program, run in a device loop of two units per
    iteration with the loop index as their DMAs' scalar offset; every program builds the partial last unit of each
    batch.
    """
    N, C, H, W = input.shape
    dt = input.dtype
    HW = H * W
    flat = []
    for j in range(len(scratches)):
        cb = min(_P_MAX, C - j * _P_MAX)
        flat.append(scratches[j].reshape((N * HW * 2 * cb, 1)))
    bc = (input.reshape((N * C * HW, 1)), flat, C, HW)
    sets = []
    for s in range(2):
        ld = nl.ndarray((_P_MAX, _BUILD_PX), dtype=dt, buffer=nl.sbuf)
        ent = nl.ndarray((_P_MAX, (_BUILD_PX // _P_MAX) * _P_MAX), dtype=dt, buffer=nl.sbuf)
        sets.append((ld, ent))
    zero = nl.ndarray((1, _P_MAX), dtype=dt, buffer=nl.sbuf)
    nisa.memset(dst=zero, value=0.0)
    n_full = HW // _BUILD_PX
    tail = HW - n_full * _BUILD_PX
    cnt = div_ceil(n_full, n_prgs)
    first = min(cnt * prg_id, n_full - cnt)
    n_pairs = 0
    if cnt > _BUILD_UNROLL:
        n_pairs = (cnt - 1) // 2
    for n in range(N):
        if cnt > 0:
            _build_roi_unit(bc, sets, n, first * _BUILD_PX, _BUILD_PX, None)
        if n_pairs > 0:

            def body(i):
                d = i * (2 * _BUILD_PX)
                for j in range(2):
                    _build_roi_unit(bc, sets, n, (first + 1 + j) * _BUILD_PX, _BUILD_PX, d)

            nl.fori_loop(0, n_pairs, body)
        for u in range(first + 1 + 2 * n_pairs, first + cnt):
            _build_roi_unit(bc, sets, n, u * _BUILD_PX, _BUILD_PX, None)
        if tail > 0:
            _build_roi_unit(bc, sets, n, n_full * _BUILD_PX, tail, None)
        for j in range(len(flat)):
            cb = min(_P_MAX, C - j * _P_MAX)
            nisa.dma_copy(
                dst=flat[j].ap(pattern=[[2 * cb, 1], [1, cb]], offset=(n * HW + HW - 1) * 2 * cb + cb),
                src=zero[0:1, 0:cb],
                dge_mode=nisa.dge_mode.hwdge,
            )


def _build_roi_unit(bc: tuple, sets: list, n: int, p0: int, npx: int, dyn):
    """
    Build unit of pixels p0 .. p0 + npx - 1 of batch n (plus dyn, the device loop's pixel offset, an NkiScalar, or
    None), one block of 128 channels at a time over the two tile sets: load the block (one run of npx pixels per
    channel), transpose its 128-pixel blocks into one PSUM bank, copy them into the entries tile [128 pixels, blocks,
    128 channels] (the Scalar and Vector engines in turn), and store them into the channels' places in the first
    halves of entries p0 .. and the second halves of entries p0 - 1 .. (from pixel p0 + 1 on for the batch's first
    unit).
    """
    inp, flat, C, HW = bc
    nbk = div_ceil(npx, _P_MAX)
    whole = npx == nbk * _P_MAX
    for j in range(len(flat)):
        ld, ent = sets[j % 2]
        sc = flat[j]
        c0 = j * _P_MAX
        cb = min(_P_MAX, C - c0)
        d_in = None
        d_sc = None
        if dyn is not None:
            d_in = dyn
            d_sc = dyn * (2 * cb)
        base = (n * HW + p0) * 2 * cb
        nisa.dma_copy(
            dst=ld[0:cb, 0:npx],
            src=inp.ap(pattern=[[HW, cb], [1, npx]], offset=(n * C + c0) * HW + p0, scalar_offset=d_in),
            dge_mode=nisa.dge_mode.hwdge,
            engine=nisa.engine.sync,
        )
        entv = ent[0:_P_MAX, 0 : nbk * cb].reshape_dim(1, (nbk, cb))
        ps = nl.ndarray((_P_MAX, (_BUILD_PX // _P_MAX) * _P_MAX), dtype=ld.dtype, buffer=nl.psum)
        for b in range(nbk):
            nb = min(_P_MAX, npx - b * _P_MAX)
            nisa.nc_transpose(
                dst=ps[0:nb, b * cb : (b + 1) * cb],
                data=ld[0:cb, b * _P_MAX : b * _P_MAX + nb],
                engine=nisa.engine.tensor,
            )
        rows = min(_P_MAX, npx)
        nisa.tensor_copy(
            dst=entv[0:rows, 0:nbk, 0:cb],
            src=ps[0:rows, 0 : nbk * cb].reshape_dim(1, (nbk, cb)),
            engine=(nisa.engine.scalar, nisa.engine.vector)[j % 2],
        )
        row = 2 * cb
        if whole:
            nisa.dma_copy(
                dst=sc.ap(pattern=[[row, _P_MAX], [_P_MAX * row, nbk], [1, cb]], offset=base, scalar_offset=d_sc),
                src=entv,
                dge_mode=nisa.dge_mode.hwdge,
                engine=nisa.engine.scalar,
            )
        else:
            for b in range(nbk):
                nb = min(_P_MAX, npx - b * _P_MAX)
                nisa.dma_copy(
                    dst=sc.ap(pattern=[[row, nb], [1, cb]], offset=base + b * _P_MAX * row, scalar_offset=d_sc),
                    src=entv[0:nb, b, 0:cb],
                    dge_mode=nisa.dge_mode.hwdge,
                    engine=nisa.engine.scalar,
                )
        # second halves: pixel p of the unit is the neighbour of entry p - 1
        if whole and (p0 > 0 or dyn is not None):
            nisa.dma_copy(
                dst=sc.ap(pattern=[[row, _P_MAX], [_P_MAX * row, nbk], [1, cb]], offset=base - cb, scalar_offset=d_sc),
                src=entv,
                dge_mode=nisa.dge_mode.hwdge,
                engine=nisa.engine.sync,
            )
        else:
            for b in range(nbk):
                nb = min(_P_MAX, npx - b * _P_MAX)
                s0 = 0
                if p0 + b * _P_MAX == 0 and dyn is None:
                    s0 = 1
                if s0 < nb:
                    nisa.dma_copy(
                        dst=sc.ap(
                            pattern=[[row, nb - s0], [1, cb]],
                            offset=base + (b * _P_MAX + s0 - 1) * row + cb,
                            scalar_offset=d_sc,
                        ),
                        src=entv[s0:nb, b, 0:cb],
                        dge_mode=nisa.dge_mode.hwdge,
                        engine=nisa.engine.sync,
                    )


def _group_tiles(plan: _PlanRoi, rois_dt: nki.dtype) -> dict:
    """One set of a group's tiles: the regions, per-region scalars, the sample coordinates of both axes and their
    working tiles, and every bin's gather indices (uint32) and weights."""
    PH, PW, S = plan.PH, plan.PW, plan.S
    g = {}
    g["roi"] = nl.ndarray((_P_MAX, 8), dtype=nl.float32, buffer=nl.sbuf)
    g["roi16"] = None
    if rois_dt != nl.float32:
        g["roi16"] = nl.ndarray((_P_MAX, 8), dtype=rois_dt, buffer=nl.sbuf)
    g["sc"] = nl.ndarray((_P_MAX, 16), dtype=nl.float32, buffer=nl.sbuf)
    for a, n in (("y", PH), ("x", PW)):
        g[a] = nl.ndarray((_P_MAX, _axis_cols(n, S)), dtype=nl.float32, buffer=nl.sbuf)
    cols = plan.units * plan.nu
    # every unit's entries in gather order (idx: [unit, region's entries], fp32; vidx: permuted, see _roi_vidx)
    # and weights; the padding bins of a staging block's last unit keep entry 0 and weight 0
    g["idx"] = nl.ndarray((_P_MAX, cols), dtype=nl.float32, buffer=nl.sbuf)
    g["vidx"] = nl.ndarray((_P_MAX, cols), dtype=nl.uint32, buffer=nl.sbuf)
    g["w"] = nl.ndarray((_P_MAX, cols * 2), dtype=nl.float32, buffer=nl.sbuf)
    g["xq"] = nl.ndarray((_P_MAX, 4 * _P_MAX), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=g["idx"], value=0.0)
    nisa.memset(dst=g["w"], value=0.0)
    return g


def _unit_tiles(plan: _PlanRoi, dt: nki.dtype) -> dict:
    """One gather tile set, for a block of up to 128 channels (cb): the gathered rows (nb bins of 2 S^2 entries of
    2 cb elements), their fp32 products (16-bit inputs; fp32 rows are multiplied in place), the per-sample sums
    [nb, S, S, cb] and the bin sums [nb, cb]."""
    nb, ns, cb = plan.nb, plan.ns, plan.cbk
    u = {}
    u["rows"] = nl.ndarray((_P_MAX, nb * ns * 2 * cb), dtype=dt, buffer=nl.sbuf)
    u["prod"] = u["rows"]
    if dt != nl.float32:
        u["prod"] = nl.ndarray((_P_MAX, nb * ns * 2 * cb), dtype=nl.float32, buffer=nl.sbuf)
    u["s"] = nl.ndarray((_P_MAX, nb * plan.S * plan.S * cb), dtype=nl.float32, buffer=nl.sbuf)
    u["acc"] = nl.ndarray((_P_MAX, nb * cb), dtype=nl.float32, buffer=nl.sbuf)
    return u


def _roi_axis(g: dict, a: str, n: int, S: int, size: int, start: nl.NkiTensor, binsz: nl.NkiTensor):
    """
    One axis of a group's samples (a: "y" over PH bins and H rows, "x" over PW bins and W columns), into g[a]: the
    coordinates start + i * bin + ((s + 0.5) * bin) / S for bin i and sample s (torchvision's float32 operations),
    their validity (inside [-1, size]), clamped to [0, size - 1], their floors and fractions, and the weights
    [n S, 2] = (1 - fraction, fraction) times the validity.
    """
    c, v, lo, f, tmp, w, e, ia, ib, pa, pb = _axis_views(g[a], n, S)
    for i in range(n):
        nisa.memset(dst=ia[0:_P_MAX, i : i + 1], value=float(i))
    for s in range(S):
        nisa.memset(dst=ib[0:_P_MAX, s : s + 1], value=s + 0.5)
    nisa.tensor_scalar(dst=pa, data=ia, op0=nl.multiply, operand0=binsz, op1=nl.add, operand1=start)
    nisa.tensor_scalar(dst=pb, data=ib, op0=nl.multiply, operand0=binsz, op1=nl.multiply, operand1=1.0 / S)
    nisa.tensor_tensor(
        dst=c.reshape_dim(1, (n, S)),
        data1=pa.expand_dim(2).broadcast(2, S),
        data2=pb.expand_dim(1).broadcast(1, n),
        op=nl.add,
    )
    nisa.tensor_scalar(dst=v, data=c, op0=nl.greater_equal, operand0=-1.0)
    nisa.scalar_tensor_tensor(dst=v, data=c, op0=nl.less_equal, operand0=float(size), op1=nl.multiply, operand1=v)
    nisa.tensor_scalar(dst=c, data=c, op0=nl.maximum, operand0=0.0, op1=nl.minimum, operand1=float(size - 1))
    _floor(lo, c, tmp)
    nisa.tensor_tensor(dst=f, data1=c, data2=lo, op=nl.subtract)
    nisa.tensor_scalar(dst=tmp, data=f, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0)
    nisa.tensor_tensor(dst=w.select(2, 0), data1=tmp, data2=v, op=nl.multiply)
    nisa.tensor_tensor(dst=w.select(2, 1), data1=f, data2=v, op=nl.multiply)


def _axis_cols(n: int, S: int) -> int:
    """fp32 columns of one axis's group tile (see _axis_views): n bins of S samples."""
    return 9 * n * S + 2 * n + 2 * S


def _axis_views(t: nl.NkiTensor, n: int, S: int) -> tuple:
    """
    Views of one axis's group tile [128, _axis_cols(n, S)] for its L = n S samples: coordinates, validity, floors,
    fractions, a working tile (L each), the weights [L, 2] and the entries [L, 2] (y: the rows of y_low and y_high
    with the batch offset; x: the floor in column 0), the bin and sample counters (n, S) and their products (n, S).
    """
    L = n * S
    c = t[0:_P_MAX, 0:L]
    v = t[0:_P_MAX, L : 2 * L]
    lo = t[0:_P_MAX, 2 * L : 3 * L]
    f = t[0:_P_MAX, 3 * L : 4 * L]
    tmp = t[0:_P_MAX, 4 * L : 5 * L]
    w = t[0:_P_MAX, 5 * L : 7 * L].reshape_dim(1, (L, 2))
    e = t[0:_P_MAX, 7 * L : 9 * L].reshape_dim(1, (L, 2))
    o = 9 * L
    ia = t[0:_P_MAX, o : o + n]
    ib = t[0:_P_MAX, o + n : o + n + S]
    pa = t[0:_P_MAX, o + n + S : o + 2 * n + S]
    pb = t[0:_P_MAX, o + 2 * n + S : o + 2 * n + 2 * S]
    return c, v, lo, f, tmp, w, e, ia, ib, pa, pb


def _roi_group_coords(ctx: _CtxRoi, g: dict, k0: int, dyn):
    """
    A group's tiles: load regions k0 .. k0 + 127 (plus dyn[0], the device loop's element offset; fewer than 128
    regions fill the other partitions with an empty box of batch 0), their scaled boxes, sizes, bin sizes and batch
    offsets, both axes' samples (_roi_axis), and per bin its 2 S^2 scratch entries (batch offset + y_low or y_high
    row, plus x_low) and their weights w[dy, dx] = wy[dy] wx[dx], in the order (iy, dy, ix, dx) the gathered rows have.
    """
    plan = ctx.plan
    N, C, H, W = ctx.input.shape
    K = ctx.rois.shape[0]
    PH, PW, S, ns = plan.PH, plan.PW, plan.S, plan.ns
    P = min(_P_MAX, K)
    # 16-bit regions load as they are (the hardware DGE does not cast); every engine reads them as fp32, exactly
    held = g["roi"]
    stage16 = None
    if g["roi16"] is not None:
        held = g["roi16"]
        stage16 = g["roi16"][0:P, 0:5]
    if P < _P_MAX:
        nisa.memset(dst=held[0:_P_MAX, 0:5], value=0.0)
    d = None
    if dyn is not None:
        d = dyn[0]
    rois_flat = ctx.rois.reshape((K * 5, 1))
    _load_coords(g["roi"][0:P, 0:5], stage16, rois_flat.ap(pattern=[[5, P], [1, 5]], offset=k0 * 5, scalar_offset=d))
    r = held[0:_P_MAX, 0:5]
    sc = g["sc"]
    offset = 0.0
    if ctx.aligned:
        offset = 0.5
    nisa.tensor_scalar(
        dst=sc[0:_P_MAX, 0:4],
        data=r[0:_P_MAX, 1:5],
        op0=nl.multiply,
        operand0=ctx.spatial_scale,
        op1=nl.subtract,
        operand1=offset,
    )
    nisa.tensor_tensor(dst=sc[0:_P_MAX, 4:6], data1=sc[0:_P_MAX, 2:4], data2=sc[0:_P_MAX, 0:2], op=nl.subtract)
    if not ctx.aligned:
        nisa.tensor_scalar(dst=sc[0:_P_MAX, 4:6], data=sc[0:_P_MAX, 4:6], op0=nl.maximum, operand0=1.0)
    # the bin sizes: the engines have no fp32 divide, so the sizes are multiplied by 1 / PW and 1 / PH
    nisa.memset(dst=sc[0:_P_MAX, 10:11], value=1.0 / PW)
    nisa.memset(dst=sc[0:_P_MAX, 11:12], value=1.0 / PH)
    nisa.tensor_tensor(dst=sc[0:_P_MAX, 6:8], data1=sc[0:_P_MAX, 4:6], data2=sc[0:_P_MAX, 10:12], op=nl.multiply)
    nisa.tensor_scalar(dst=sc[0:_P_MAX, 8:9], data=r[0:_P_MAX, 0:1], op0=nl.multiply, operand0=float(H * W))
    _roi_axis(g, "y", PH, S, H, sc[0:_P_MAX, 1:2], sc[0:_P_MAX, 7:8])
    _roi_axis(g, "x", PW, S, W, sc[0:_P_MAX, 0:1], sc[0:_P_MAX, 6:7])
    _, _, ylo, _, ytmp, _, ey, _, _, _, _ = _axis_views(g["y"], PH, S)
    _, _, xlo, _, _, _, _, _, _, _, _ = _axis_views(g["x"], PW, S)
    nisa.tensor_scalar(
        dst=ey.select(2, 0), data=ylo, op0=nl.multiply, operand0=float(W), op1=nl.add, operand1=sc[0:_P_MAX, 8:9]
    )
    nisa.tensor_scalar(dst=ytmp, data=ylo, op0=nl.add, operand0=1.0, op1=nl.minimum, operand1=float(H - 1))
    nisa.tensor_scalar(
        dst=ey.select(2, 1), data=ytmp, op0=nl.multiply, operand0=float(W), op1=nl.add, operand1=sc[0:_P_MAX, 8:9]
    )
    # the [lattice, 2] columns of each axis tile as [bins, 2 S] (y: (iy, dy); x: (ix, dx))
    Ly = PH * S
    Lx = PW * S
    eyf = g["y"][0:_P_MAX, 7 * Ly : 9 * Ly].reshape_dim(1, (PH, 2 * S))
    wyf = g["y"][0:_P_MAX, 5 * Ly : 7 * Ly].reshape_dim(1, (PH, 2 * S))
    xv = xlo.reshape_dim(1, (PW, S))
    wxv = g["x"][0:_P_MAX, 5 * Lx : 7 * Lx].reshape_dim(1, (PW, 2 * S))
    for ph in range(PH):
        col = _roi_bin_col(plan, ph * PW)
        nisa.tensor_tensor(
            dst=g["idx"][0:_P_MAX, col : col + PW * ns].reshape_dim(1, (PW, 2 * S, S)),
            data1=eyf.select(1, ph).expand_dim(1).expand_dim(3).broadcast(1, PW).broadcast(3, S),
            data2=xv.expand_dim(2).broadcast(2, 2 * S),
            op=nl.add,
        )
        nisa.tensor_tensor(
            dst=g["w"][0:_P_MAX, 2 * col : 2 * (col + PW * ns)].reshape_dim(1, (PW, 2 * S, 2 * S)),
            data1=wyf.select(1, ph).expand_dim(1).expand_dim(3).broadcast(1, PW).broadcast(3, 2 * S),
            data2=wxv.expand_dim(2).broadcast(2, 2 * S),
            op=nl.multiply,
        )
    _roi_vidx(plan, g)


def _roi_bin_col(plan: _PlanRoi, b: int) -> int:
    """The first column of bin b's entries in the group's unit-padded entry tile."""
    for b0, nbin, u0 in plan.blocks:
        if b0 <= b < b0 + nbin:
            return u0 * plan.nu + (b - b0) * plan.ns
    return -1


def _roi_vidx(plan: _PlanRoi, g: dict):
    """
    Put every unit's entries into the batched gather's index order. A gather of n = plan.nu entries per partition
    takes its index number v from vidx[v mod 128, v div 128] and lands it on partition v div n, slot v mod n, so
    vidx[h n + j, m] must be the entry j of region m q + h (q = 128 / n): the unit's entries [128, n] placed q times
    side by side ([128, 128]), transposed bit-exactly on the Tensor Engine, and read with a stride of q from column
    h for each h (as grid_sample_3d's _stage3_a_sample). Four units per PSUM bank.
    """
    n = plan.nu
    q = _P_MAX // n
    for u0 in range(0, plan.units, 4):
        nu4 = min(4, plan.units - u0)
        src = g["idx"][0:_P_MAX, u0 * n : (u0 + nu4) * n].reshape_dim(1, (nu4, n))
        xq = g["xq"][0:_P_MAX, 0 : nu4 * _P_MAX]
        nisa.tensor_copy(
            dst=xq.reshape_dim(1, (nu4, q, n)), src=src.expand_dim(2).broadcast(2, q), engine=nisa.engine.vector
        )
        ps = nl.ndarray((_P_MAX, 4 * _P_MAX), dtype=nl.float32, buffer=nl.psum)
        for k in range(nu4):
            nisa.nc_transpose(
                dst=ps[0:_P_MAX, k * _P_MAX : (k + 1) * _P_MAX],
                data=xq[0:_P_MAX, k * _P_MAX : (k + 1) * _P_MAX],
                engine=nisa.engine.tensor,
            )
        for h in range(q):
            nisa.tensor_copy(
                dst=g["vidx"][h * n : (h + 1) * n, u0 * n : (u0 + nu4) * n].reshape_dim(1, (nu4, n)),
                src=ps[h * n : (h + 1) * n, 0 : nu4 * _P_MAX]
                .reshape_dim(1, (nu4, _P_MAX))
                .slice(dim=2, start=h, end=_P_MAX, step=q),
                engine=nisa.engine.scalar,
            )


def _roi_units(plan: _PlanRoi, j0: int, j1: int) -> list:
    """A group's gather units in order, per block of up to 128 channels from j0 to j1: (channel block, unit (its
    entries' columns), first bin, real bins, first output row of its staging block, rows of the staging block,
    whether it is the staging block's last unit)."""
    units = []
    PW = plan.PW
    for j in range(j0, j1):
        for b0, nbin, u0 in plan.blocks:
            ph0 = b0 // PW
            n_u = (nbin + plan.nb - 1) // plan.nb
            for k in range(n_u):
                b = b0 + k * plan.nb
                units.append((j, u0 + k, b, min(plan.nb, b0 + nbin - b), ph0, nbin // PW, k == n_u - 1))
    return units


def _roi_gather(ctx: _CtxRoi, g: dict, u: dict, unit: tuple):
    """A unit's batched indirect gather from its channel block's scratch: its bins' entries (2 S^2 per bin and
    partition, 2 cb elements each)."""
    plan = ctx.plan
    j, k = unit[0], unit[1]
    cb = min(_P_MAX, plan.C - j * _P_MAX)
    n = plan.nu
    nisa.dma_copy(
        dst=u["rows"][0:_P_MAX, 0 : n * 2 * cb],
        src=ctx.scratches[j].ap(
            pattern=[[2 * cb, _P_MAX * n], [1, 2 * cb]],
            offset=0,
            vector_offset=g["vidx"][0:_P_MAX, k * n : (k + 1) * n],
            indirect_dim=0,
        ),
        dge_mode=nisa.dge_mode.swdge,
    )


def _roi_blend(ctx: _CtxRoi, g: dict, u: dict, unit: tuple, stage: nl.NkiTensor):
    """
    A unit's bins: the gathered taps times their weights (one multiply, the weights broadcast over the channels),
    each sample's four products added as torchvision adds them (w1 v1 + w2 v2 + w3 v3 + w4 v4: three adds over all the
    unit's samples), the samples added in (iy, ix) order, and the sum divided by S^2 into the staging tile
    [cb, block rows x PW] (cast to the output dtype).
    """
    plan = ctx.plan
    S, ns = plan.S, plan.ns
    j, k_u, b0, nb, ph0, rows, _ = unit
    C = min(_P_MAX, plan.C - j * _P_MAX)
    PW = plan.PW
    ne = nb * ns * 2
    prod = u["prod"][0:_P_MAX, 0 : ne * C]
    w0 = k_u * plan.nu * 2
    eng = _BLEND_ENGINES[k_u % len(_BLEND_ENGINES)]
    nisa.tensor_tensor(
        dst=prod.reshape_dim(1, (ne, C)),
        data1=u["rows"][0:_P_MAX, 0 : ne * C].reshape_dim(1, (ne, C)),
        data2=g["w"][0:_P_MAX, w0 : w0 + ne].expand_dim(2).broadcast(2, C),
        op=nl.multiply,
        engine=eng,
    )
    # [bin, iy] merged, dy, ix, dx, c
    pv = prod.reshape_dim(1, (nb * S, 2, S, 2, C))
    s = u["s"][0:_P_MAX, 0 : nb * S * S * C]
    sv = s.reshape_dim(1, (nb * S, S, C))
    nisa.tensor_tensor(
        dst=sv, data1=pv.select(2, 0).select(3, 0), data2=pv.select(2, 0).select(3, 1), op=nl.add, engine=eng
    )
    nisa.tensor_tensor(dst=sv, data1=sv, data2=pv.select(2, 1).select(3, 0), op=nl.add, engine=eng)
    nisa.tensor_tensor(dst=sv, data1=sv, data2=pv.select(2, 1).select(3, 1), op=nl.add, engine=eng)
    per = s.reshape_dim(1, (nb, S, S, C))
    last = per.select(2, 0).select(2, 0)
    acc = u["acc"][0:_P_MAX, 0 : nb * C].reshape_dim(1, (nb, C))
    for k in range(1, S * S):
        nisa.tensor_tensor(dst=acc, data1=last, data2=per.select(2, k // S).select(2, k % S), op=nl.add)
        last = acc
    lb = b0 - ph0 * PW
    dst = (
        stage[0:_P_MAX, 0 : C * rows * PW]
        .reshape_dim(1, (C, rows * PW))
        .slice(dim=2, start=lb, end=lb + nb, step=1)
        .permute((0, 2, 1))
    )
    nisa.tensor_scalar(dst=dst, data=last, op0=nl.multiply, operand0=1.0 / (S * S))


def _roi_store(ctx: _CtxRoi, stage: nl.NkiTensor, k0: int, unit: tuple, dyn):
    """Store a staging block (the channel block's output rows ph0 .. ph0 + rows - 1 of the group's regions): per
    region cb runs of rows x PW elements."""
    plan = ctx.plan
    K, C = ctx.output.shape[0], ctx.output.shape[1]
    PH, PW = plan.PH, plan.PW
    P = min(_P_MAX, K)
    j, _, _, _, ph0, rows, _ = unit
    c0 = j * _P_MAX
    cb = min(_P_MAX, C - c0)
    out = ctx.output.reshape((K * C * PH * PW, 1))
    d = None
    if dyn is not None:
        d = dyn[1]
    nisa.dma_copy(
        dst=out.ap(
            pattern=[[C * PH * PW, P], [PH * PW, cb], [1, rows * PW]],
            offset=(k0 * C + c0) * PH * PW + ph0 * PW,
            scalar_offset=d,
        ),
        src=stage[0:P, 0 : cb * rows * PW].reshape_dim(1, (cb, rows * PW)),
        dge_mode=nisa.dge_mode.hwdge,
    )


def _roi_group(ctx: _CtxRoi, tiles: tuple, g: dict, k0: int, dyn):
    """
    One group of 128 regions from k0 (plus the device loop's offsets dyn): its tiles (_roi_group_coords), then its
    units software-pipelined over the gather tile sets: unit j + depth - 1's gather is issued before unit j's blend,
    and each staging block is stored after its last unit (the staging blocks alternate between two tiles).
    """
    gsets, usets, stages = tiles
    plan = ctx.plan
    D = plan.depth
    units = _roi_units(plan, ctx.blocks[0], ctx.blocks[1])
    _roi_group_coords(ctx, g, k0, dyn)
    n = len(units)
    blk = 0
    for j in range(min(D - 1, n)):
        _roi_gather(ctx, g, usets[j % D], units[j])
    for j in range(n):
        if j + D - 1 < n:
            _roi_gather(ctx, g, usets[(j + D - 1) % D], units[j + D - 1])
        _roi_blend(ctx, g, usets[j % D], units[j], stages[blk % 2])
        if units[j][6]:
            _roi_store(ctx, stages[blk % 2], k0, units[j], dyn)
            blk = blk + 1
