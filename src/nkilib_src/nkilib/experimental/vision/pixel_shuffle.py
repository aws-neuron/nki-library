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

"""torch.nn.functional.pixel_shuffle and pixel_unshuffle on trn2: whole-row DMAs and strided on-chip copies."""

import nki
import nki.isa as nisa
import nki.language as nl

from ...core.utils.kernel_assert import kernel_assert
from ...core.utils.kernel_helpers import div_ceil, get_verified_program_sharding_info
from ._pixel_shuffle_planner import (
    DTYPE_BYTES,
    P_MAX,
    ShufflePlan,
    Tile,
    dtype_name,
    plan_call,
    support,
)

# ScalarE's time per element of a copy relative to VectorE's: fp32 and 16-bit
_SCALAR_COST = {4: 1.0, 2: 2.5}
# interleaving copies per step, at least (so that both engines get a share in proportion to their speeds)
_MIN_PIECES = 6


@nki.jit
def pixel_shuffle(input: nl.NkiTensor, upscale_factor: int) -> nl.NkiTensor:
    """
    Rearrange [*, C r^2, H, W] into [*, C, H r, W r] as torch.nn.functional.pixel_shuffle:
    out[..., c, h r + i, w r + j] = input[..., c r^2 + i r + j, h, w], bit-exact.

    Supported range: any leading dimensions, C, H and W; factors 1 to 64; fewer than 2^31 elements; at most 2048
    unrolled steps per program. trn2 only.

    The permutation is static, so the kernel needs no gathers and no index tensors. A partition holds one unit: a
    block of G consecutive input rows of one output channel by a chunk of columns, on both sides. Each unit is one
    DMA of r^2 runs of whole rows in (G rows of each of the r^2 input channels are consecutive in HBM) and one DMA of
    G r consecutive output rows out. In between, r copies on the Vector and Scalar Engines (split by their speeds)
    interleave the channels: copy i writes output rows h r + i, reading channels i r .. i r + r - 1 through a
    permuted view so that their columns land at w r + j. The planner picks G and the column chunk with a time model
    of the DMA bytes and the engine copies; tiles stack 128 units, block-major (planes on partitions) or
    plane-major (blocks of few planes on partitions), whichever needs fewer DMAs. With LNC=2 the two programs take
    halves of the steps.

    Dimensions:
        C: Output channels
        H, W: Input height and width
        r: upscale_factor

    Args:
        input (nl.NkiTensor): [*, C r^2, H, W], float32, bfloat16 or float16.
        upscale_factor (int): r.

    Returns:
        output (nl.NkiTensor): [*, C, H r, W r] in input's dtype.

    Pseudocode:
        for step (tile of 128 (plane, row block) units, column chunk) of this program:
            low[p, k, g, w] = input[plane, k, row block, chunk]                       # one DMA: r^2 row runs
            for i in range(r): high[p, g, i, w, j] = low[p, i r + j, g, w]            # strided copies
            output[plane, row block * r .. , chunk * r] = high                         # one DMA: G r rows
    """
    return _entry(input, upscale_factor, True, "pixel_shuffle")


@nki.jit
def pixel_unshuffle(input: nl.NkiTensor, downscale_factor: int) -> nl.NkiTensor:
    """
    Rearrange [*, C, H r, W r] into [*, C r^2, H, W] as torch.nn.functional.pixel_unshuffle:
    out[..., c r^2 + i r + j, h, w] = input[..., c, h r + i, w r + j], bit-exact.

    Supported range: as pixel_shuffle (H r and W r divisible by r).

    The inverse of pixel_shuffle on the same tiles: each unit is one DMA of G r consecutive input rows in, r strided
    copies that de-interleave each row's columns into the r^2 output channels, and one DMA of r^2 runs of G output
    rows out.

    Dimensions:
        C: Channels
        H, W: Output height and width
        r: downscale_factor

    Args:
        input (nl.NkiTensor): [*, C, H r, W r], float32, bfloat16 or float16.
        downscale_factor (int): r.

    Returns:
        output (nl.NkiTensor): [*, C r^2, H, W] in input's dtype.

    Pseudocode:
        for step (tile of 128 (plane, row block) units, column chunk) of this program:
            high[p, g, i, w, j] = input[plane, row block * r .., chunk * r]           # one DMA: G r rows
            for i in range(r): low[p, i r + j, g, w] = high[p, g, i, w, j]            # strided copies
            output[plane, k, row block, chunk] = low                                   # one DMA: r^2 row runs
    """
    return _entry(input, downscale_factor, False, "pixel_unshuffle")


def pixel_shuffle_supported(
    input_shape: tuple[int, ...],
    upscale_factor: int,
    dtype: str = "float32",
    platform: str = "trn2",
    lnc: int = 2,
) -> tuple[bool, str]:
    """
    Whether pixel_shuffle accepts a call, decided on the host without tracing the kernel (the checks the kernel makes
    while tracing), so that a framework can route the call to the kernel or keep its own lowering.

    Args:
        input_shape (tuple[int, ...]): [*, C r^2, H, W].
        upscale_factor (int): As F.pixel_shuffle.
        dtype (str): The input's dtype name: "float32", "bfloat16" or "float16".
        platform (str): The Neuron platform ("trn1", "trn2", "trn3"); trn2 only.
        lnc (int): Programs the call is split between (1 or 2); the unroll budget is per program.

    Returns:
        tuple[bool, str]: (supported, the reason when not).
    """
    return support(input_shape, upscale_factor, True, dtype, platform, lnc)


def pixel_unshuffle_supported(
    input_shape: tuple[int, ...],
    downscale_factor: int,
    dtype: str = "float32",
    platform: str = "trn2",
    lnc: int = 2,
) -> tuple[bool, str]:
    """
    Whether pixel_unshuffle accepts a call, decided on the host without tracing (see pixel_shuffle_supported).

    Args:
        input_shape (tuple[int, ...]): [*, C, H r, W r].
        downscale_factor (int): As F.pixel_unshuffle.
        dtype (str): The input's dtype name: "float32", "bfloat16" or "float16".
        platform (str): The Neuron platform; trn2 only.
        lnc (int): Programs the call is split between (1 or 2).

    Returns:
        tuple[bool, str]: (supported, the reason when not).
    """
    return support(input_shape, downscale_factor, False, dtype, platform, lnc)


# ----------------------------------------------------------------------------------------------------------------
# device code


def _entry(input: nl.NkiTensor, factor: int, shuffle: bool, name: str) -> nl.NkiTensor:
    """Both kernels: checks, plan, output allocation and the steps of this program."""
    kernel_assert(nisa.get_nc_version() == nisa.nc_version.gen3, f"{name} supports trn2 (NeuronCore-v3) only")
    dt_name = dtype_name(input.dtype)
    kernel_assert(dt_name != "", f"input dtype must be float32, bfloat16 or float16, got {input.dtype}")
    _, n_prgs, prg_id = get_verified_program_sharding_info(name, (0, 1))
    plan, out_shape, reason = plan_call(
        tuple(input.shape), factor, shuffle, DTYPE_BYTES[dt_name], nl.tile_size.sbuf_fmax_bytes, n_prgs
    )
    kernel_assert(plan is not None, f"{name}: {reason}")
    output = nl.ndarray(out_shape, dtype=input.dtype, buffer=nl.shared_hbm)
    total = 1
    for d in out_shape:
        total = total * d
    x = input.reshape((total,))
    y = output.reshape((total,))
    if plan.copy:
        rows = plan.M * plan.H
        flat_x = x.reshape((rows, plan.W))
        flat_y = y.reshape((rows, plan.W))
        per = div_ceil(rows, n_prgs)
        row_start = min(rows, per * prg_id)
        row_end = min(rows, row_start + per)
        if row_start < row_end:
            nisa.dma_copy(
                dst=flat_y[row_start:row_end, 0 : plan.W],
                src=flat_x[row_start:row_end, 0 : plan.W],
                dge_mode=nisa.dge_mode.hwdge,
            )
        return output
    _run_plan(x, y, plan, n_prgs, prg_id, input.dtype)
    return output


def _run_plan(x: nl.NkiTensor, y: nl.NkiTensor, plan: ShufflePlan, n_prgs: int, prg_id: int, dt: nki.dtype):
    """This program's contiguous, balanced range of the (tile, column chunk) steps, through rotating buffer sets."""
    r = plan.r
    total = len(plan.tiles) * len(plan.chunks)
    per = div_ceil(total, n_prgs)
    step_start = min(total, per * prg_id)
    step_end = min(total, step_start + per)
    lows = []
    highs = []
    for _ in range(plan.nbuf):
        lows.append(nl.ndarray((P_MAX, r * r, plan.G, plan.Wc), dtype=dt, buffer=nl.sbuf))
        highs.append(nl.ndarray((P_MAX, plan.G, r, plan.Wc * r), dtype=dt, buffer=nl.sbuf))
    for step in range(step_start, step_end):
        tile_idx, chunk_idx = divmod(step, len(plan.chunks))
        tile = plan.tiles[tile_idx]
        col_start, cols = plan.chunks[chunk_idx]
        low = lows[(step - step_start) % plan.nbuf]
        high = highs[(step - step_start) % plan.nbuf]
        if plan.shuffle:
            _move_low(x, low, plan, tile, col_start, cols, True)
            _interleave(plan, tile.parts, low, high, cols, True)
            _move_high(y, high, plan, tile, col_start, cols, False)
        else:
            _move_high(x, high, plan, tile, col_start, cols, True)
            _interleave(plan, tile.parts, low, high, cols, False)
            _move_low(y, low, plan, tile, col_start, cols, False)


def _dma(plan: ShufflePlan, dst: nl.NkiTensor, src: nl.NkiTensor):
    """A DMA with hardware-DGE descriptors (block-major tiles) or static ones (plane-major); never GpSimd-built."""
    if plan.hwdge:
        nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.hwdge)
    else:
        nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.none)


def _move_low(t: nl.NkiTensor, low: nl.NkiTensor, plan: ShufflePlan, tile: Tile, col_start: int, cols: int, load: bool):
    """
    One DMA per group between the low-resolution side t (flat [M, r^2, H, W]) and low [P, r^2, G, Wc]: per
    partition r^2 runs of rows consecutive rows of cols columns. The partition stride steps planes or row blocks,
    which a tensor view cannot express, hence .ap().
    """
    r2 = plan.r * plan.r
    H, W = plan.H, plan.W
    for group_idx in range(len(tile.groups)):
        g = tile.groups[group_idx]
        part_stride = g.plane_step * r2 * H * W + g.row_step * W
        hbm = t.ap(
            pattern=[[part_stride, g.part_count], [H * W, r2], [W, g.rows], [1, cols]],
            offset=g.plane_start * r2 * H * W + g.row_start * W + col_start,
        )
        sb = low[g.part_start : g.part_start + g.part_count, 0:r2, 0 : g.rows, 0:cols]
        if load:
            _dma(plan, dst=sb, src=hbm)
        else:
            _dma(plan, dst=hbm, src=sb)


def _move_high(
    t: nl.NkiTensor, high: nl.NkiTensor, plan: ShufflePlan, tile: Tile, col_start: int, cols: int, load: bool
):
    """
    One DMA per group between the high-resolution side t (flat [M, H r, W r]) and high [P, G, r, Wc r]: per
    partition rows r consecutive rows (one contiguous run when the chunk is the whole width).
    """
    r = plan.r
    H, W = plan.H, plan.W
    row_len = W * r
    for group_idx in range(len(tile.groups)):
        g = tile.groups[group_idx]
        part_stride = g.plane_step * H * r * row_len + g.row_step * r * row_len
        hbm = t.ap(
            pattern=[[part_stride, g.part_count], [row_len, g.rows * r], [1, cols * r]],
            offset=g.plane_start * H * r * row_len + g.row_start * r * row_len + col_start * r,
        )
        sb = high[g.part_start : g.part_start + g.part_count, 0 : g.rows, 0:r, 0 : cols * r].flatten_dims(1, 2)
        if load:
            _dma(plan, dst=sb, src=hbm)
        else:
            _dma(plan, dst=hbm, src=sb)


def _interleave(plan: ShufflePlan, parts: int, low: nl.NkiTensor, high: nl.NkiTensor, cols: int, shuffle: bool):
    """
    high[p, g, i, w, j] = low[p, i r + j, g, w] (shuffle) or the reverse, for every partition: per output sub-row i,
    copies of row ranges (or column ranges, when a block has fewer rows than pieces), at least _MIN_PIECES copies in
    all, each placed on the engine that finishes it first (the Vector or Scalar Engine; GpSimd stays idle). The low
    side is read or written through a permuted view (its channel index innermost), the high side contiguously.
    """
    r = plan.r
    G = plan.G
    copies = r
    if plan.write_contiguous:
        copies = r * r
    pieces = div_ceil(_MIN_PIECES, copies)
    row_cuts = [0, G]
    col_cuts = [0, cols]
    if pieces > 1 and G >= pieces:
        row_cuts = _cuts(G, pieces)
    elif pieces > 1:
        col_cuts = _cuts(cols, min(pieces, cols))
    eng = _CopyEngines(plan.elem_bytes)
    if plan.write_contiguous:
        _interleave_by_channel(plan, parts, low, high, cols, shuffle, row_cuts, col_cuts, eng)
        return
    for i in range(r):
        for row_idx in range(len(row_cuts) - 1):
            g0 = row_cuts[row_idx]
            g1 = row_cuts[row_idx + 1]
            for col_idx in range(len(col_cuts) - 1):
                w0 = col_cuts[col_idx]
                w1 = col_cuts[col_idx + 1]
                n = (g1 - g0) * (w1 - w0) * r
                low_view = low[0:parts, i * r : i * r + r, g0:g1, w0:w1].permute((0, 2, 3, 1))
                high_view = high[0:parts, g0:g1, 0:r, w0 * r : w1 * r].select(2, i).reshape_dim(2, (w1 - w0, r))
                dst = high_view
                src = low_view
                if not shuffle:
                    dst = low_view
                    src = high_view
                eng.copy(dst, src, n)


class _CopyEngines(nl.NKIObject):
    """Element loads of the Vector and Scalar Engines in one step, for placing copies (GpSimd stays idle)."""

    def __init__(self, elem_bytes: int):
        self.vec = 0.0
        self.act = 0.0
        self.act_cost = _SCALAR_COST[elem_bytes]

    def copy(self, dst: nl.NkiTensor, src: nl.NkiTensor, n: int):
        """A copy of n elements per partition on the engine that finishes it first."""
        if self.act + self.act_cost * n < self.vec + n:
            self.act = self.act + self.act_cost * n
            nisa.tensor_copy(dst=dst, src=src, engine=nisa.engine.scalar)
        else:
            self.vec = self.vec + n
            nisa.tensor_copy(dst=dst, src=src, engine=nisa.engine.vector)


def _interleave_by_channel(
    plan: ShufflePlan,
    parts: int,
    low: nl.NkiTensor,
    high: nl.NkiTensor,
    cols: int,
    shuffle: bool,
    row_cuts: list,
    col_cuts: list,
    eng: _CopyEngines,
):
    """
    The interleave as one copy per channel k = i r + j (and row or column range): the low side's channel plane is
    contiguous, the high side's sub-row i is read or written at stride r from column j.
    """
    r = plan.r
    for k in range(r * r):
        i, j = divmod(k, r)
        for row_idx in range(len(row_cuts) - 1):
            g0 = row_cuts[row_idx]
            g1 = row_cuts[row_idx + 1]
            for col_idx in range(len(col_cuts) - 1):
                w0 = col_cuts[col_idx]
                w1 = col_cuts[col_idx + 1]
                low_view = low[0:parts, k, g0:g1, w0:w1]
                high_view = (
                    high[0:parts, g0:g1, 0:r, w0 * r : w1 * r]
                    .select(2, i)
                    .slice(dim=2, start=j, end=(w1 - w0 - 1) * r + j + 1, step=r)
                )
                if shuffle:
                    eng.copy(high_view, low_view, (g1 - g0) * (w1 - w0))
                else:
                    eng.copy(low_view, high_view, (g1 - g0) * (w1 - w0))


def _cuts(n: int, pieces: int) -> list:
    """[0, .., n]: n cut into pieces near-equal ranges."""
    cuts = [0]
    for piece in range(1, pieces):
        cuts.append(n * piece // pieces)
    cuts.append(n)
    return cuts
