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

"""Kernel choice and launch parameters of the grouped_mm kernels, from the shapes, element size, logical core count
and target only, never the values in ``offs``, so a new routing reuses the compiled kernel. ``plan_2d_3d`` and
``plan_2d_2d`` return ``(None, reason)`` for a call that no kernel takes."""

from collections.abc import Callable
from dataclasses import dataclass

import nki.language as nl

from ...core.utils.kernel_helpers import _NKI_DMA_TRANSPOSE_AS_PE_TRANSPOSE, _psum_num_banks, div_ceil

# Partitions, the token and contraction tile.
TILE = nl.tile_size.pmax
LOG_TILE = TILE.bit_length() - 1
# Moving-operand free-dim limit on the Tensor Engine.
MOVING_FMAX = nl.tile_size.gemm_moving_fmax
# Usable SBUF bytes per partition, ``nl.tile_size.sbuf_fmax_bytes`` of each target. The kernels read the device's
# value when tracing; the host checks, which run without a device, read this table.
SBUF_FMAX_BYTES = {"trn2": 212984, "trn3": 245752}
# Per-partition SBUF the plans leave free: compiled plans peak at most 24 B above their estimate, and the SBUF
# allocator starts spilling when the peak comes within 4 KiB of the usable size.
SBUF_RESERVE = 8 * 1024
# Per-partition SBUF the plans size their loop iterations for (items, tiles, weight and output chunks), counted as
# when they were tuned on trn3 (``exact=False``). Larger plans ran up to 3.4x slower there; the device's budget
# decides only which calls fit, with exact counts.
PLAN_SIZE_BUDGET = 160 * 1024
# Largest element count of one access-pattern dimension (the instructions' uint16 count field).
COUNT_MAX = 65535
# Largest free size of a 2Dx2D output chunk's tiles: chunks with wider tiles are slower on trn2 and trn3 (512 x 4096
# against 1024 x 2048 at (16384, 2048) x (16384, 4096), 16 experts).
FLAT_CHUNK_COUNT_MAX = 32767
# The flat 2Dx3D kernel loads an expert's last rows with a count-limited DMA, which moves each row of ``a`` as one
# descriptor element of at most this many bytes.
DMA_ROW_BYTES_MAX = 64 * 1024
# The kernels step between experts' matrices with an int32 access-pattern coefficient, so one expert's matrix
# (2Dx3D weights, 2Dx2D output) must hold fewer elements.
EXPERT_ELEMS_MAX = (1 << 31) - 1
# The per-expert 2Dx2D kernel holds four (partition-block, ceil(t/128)) int32 schedule tables in SBUF.
SCHED_TABLES = 4
# Loose upper bound on the per-expert int32 bookkeeping vectors of the per-expert kernels.
SCHED_VECS = 8
# Token-tile and chunk unroll factors of the per-expert kernels: powers of two.
U_SAFE = 4
U_WG = 4
# Whether DMA transposes compile as DMA transposes: False when the compiler lowers them to PE transposes.
DMA_TRANSPOSE = not _NKI_DMA_TRANSPOSE_AS_PE_TRANSPOSE
# Usable PSUM banks per partition: 2 KiB each, one (128, 512) float32 accumulator.
PSUM_BANKS = _psum_num_banks()
# A DMA transpose moves its source in groups of 16 rows.
DMA_TRANSPOSE_ROWS = 16

# A flat-kernel block or group is FLAT_U tiles.
FLAT_U = 8
FLAT_ROWS = FLAT_U * TILE
FLAT_RUN = FLAT_ROWS // 2
# Contraction widths up to this load a whole block of rows in one DMA; wider ones load one tile per DMA.
FLAT_BLOCK_MAX_D = 1024
# The schedule build holds a few float32 values per expert on every partition.
FLAT_MAX_EXPERTS = 1024
# The schedule build computes rows in float32, which is exact below this.
FLAT_MAX_ROWS = 1 << 23
# Calls with at most this many output columns give each core its own work items.
FLAT_SPLIT_MAX_N = 1024
# Most work items per loop iteration: block items, tile items, split tile items, groups.
FLAT_PB_MAX = 4
FLAT_PT_MAX = 4
FLAT_PT_SPLIT_MAX = 8
FLAT_PG_MAX = 4
# Fewest block items per row for two full block-table rows per loop iteration before trn3.
FLAT_U2_BLOCKS = 3
# Each item in a loop iteration holds one register per run or tile and one for its expert.
FLAT_REGISTERS = 32
# The zero fill of unassigned rows computes row counts in float32, which is exact below this.
MAX_ROWS_2D_3D = 1 << 24
# Caps on unrolled rows and their PE instructions, which bound compile time.
FLAT_UNROLL_ROWS = 64
FLAT_UNROLL_PE = 8192
FLAT_UNROLL_ROW_PE = 512


@dataclass(frozen=True)
class Target:
    """What the plan needs to know about the launch.

    Args:
        lnc (int): Logical NeuronCores, which is the launch grid size.
        trn3 (bool): The target is trn3 or later.
        dma_transpose (bool): The kernels may use DMA transposes; False when they are lowered to PE transposes.
        sbuf_bytes (int | None): Usable SBUF bytes per partition; None takes the target's ``SBUF_FMAX_BYTES``.
        psum_banks (int): Usable PSUM banks per partition.
    """

    lnc: int
    trn3: bool
    dma_transpose: bool = DMA_TRANSPOSE
    sbuf_bytes: int | None = None
    psum_banks: int = PSUM_BANKS

    @property
    def sbuf_budget(self) -> int:
        """Per-partition SBUF bytes a plan may fill."""
        usable = self.sbuf_bytes if self.sbuf_bytes is not None else SBUF_FMAX_BYTES["trn3" if self.trn3 else "trn2"]
        return usable - SBUF_RESERVE

    @property
    def plans(self) -> tuple[tuple[int, bool], ...]:
        """``(budget, exact)`` for each planning attempt, in order: sized with the tuned counts at the plan-size cap,
        then with exact counts at the cap, then at the device's budget. A call takes the first attempt whose plan
        fits the device's budget exactly."""
        size = min(self.sbuf_budget, PLAN_SIZE_BUDGET)
        return (size, False), (size, True), (self.sbuf_budget, True)


@dataclass(frozen=True)
class Plan2d3d:
    """How ``grouped_mm_2d_3d`` runs. ``kernel`` is ``"flat"`` or ``"ragged"``; the rest are flat-kernel
    arguments (see ``_flat.grouped_mm_flat_2d_3d``)."""

    kernel: str
    use_block: bool = False
    ut: int = 0
    p_block: int = 0
    p_tile: int = 0
    split: bool = False
    k_block: int = 0
    k_tile: int = 0
    col_chunk: int = 0
    a_t: bool = False
    x2: bool = False
    u2_block: bool = False
    u2_tile: bool = False
    hw_rows: bool = False


@dataclass(frozen=True)
class Plan2d2d:
    """How ``grouped_mm_2d_2d`` runs. ``kernel`` is ``"flat"`` or ``"ragged"``; the rest are flat-kernel
    arguments (see ``_flat.grouped_mm_flat_2d_2d``)."""

    kernel: str
    p_group: int = 0
    k_group: int = 0
    row_chunk: int = 0
    col_chunk: int = 0
    store_rows: int = 0
    psum_banks: int = 0


def shards_d1(d1: int, lnc: int) -> bool:
    """Whether a 2Dx2D kernel that may shard its output rows across the cores does: each core then takes whole
    128-row tiles of ``d1``. Otherwise each core takes ``1 / lnc`` of the output columns."""
    return d1 % (lnc * TILE) == 0 and d1 // lnc >= TILE


def ragged_2d3d_fits(d1: int, d2: int, g: int, lnc: int, itemsize: int, budget: int) -> bool:
    """Whether the per-expert 2Dx3D kernel fits per-core SBUF: d2 / lnc weight columns per core, and
    U_SAFE live token-tile slots."""
    contraction_tiles = div_ceil(d1, TILE)
    cols_per_core = d2 // lnc
    if d1 > COUNT_MAX or contraction_tiles * cols_per_core > COUNT_MAX:
        return False
    token_tile_bytes = itemsize * (2 * contraction_tiles * TILE + min(cols_per_core, MOVING_FMAX))
    resident = itemsize * contraction_tiles * cols_per_core
    resident += U_SAFE * token_tile_bytes
    resident += SCHED_VECS * g * 4
    return resident <= budget


def ragged_2d2d_fits(d1: int, d2: int, chunks: int, g: int, lnc: int, itemsize: int, budget: int) -> bool:
    """Whether the per-expert 2Dx2D kernel fits per-core SBUF: d2 / lnc output columns per core. ``chunks`` is
    ``ceil(t / 128)``."""
    if d2 % lnc != 0:
        return False
    tiles = div_ceil(d1, TILE)
    if chunks > COUNT_MAX or tiles * TILE > COUNT_MAX or tiles * (d2 // lnc) > COUNT_MAX:
        return False
    cols_per_core = d2 // lnc
    row_tiles = tiles
    token_block_bytes = itemsize * (row_tiles * TILE + cols_per_core)
    resident = row_tiles * cols_per_core * 4
    resident += U_WG * token_block_bytes
    resident += itemsize * min(cols_per_core, MOVING_FMAX)
    resident += (SCHED_TABLES * chunks + SCHED_VECS * g) * 4
    return resident <= budget


def _flat_item_bytes(d: int, cols: int, tiles: int, itemsize: int, a_t: bool = False, lone_x2: bool = False) -> int:
    """Per-partition SBUF bytes of one 2Dx3D work item of ``tiles`` token tiles: per tile the token rows (none with
    ``a_t``, whose tiles arrive transposed), their transpose and the output row, and the expert's weights. With
    ``lone_x2``, the item is a row's only one and its tiles split over the two buffer sets, each with its own weights.
    """
    contraction_tiles = div_ceil(d, TILE)
    width = min(cols, MOVING_FMAX)
    out_tiles = div_ceil(cols, width)
    token = contraction_tiles * TILE if a_t else d + contraction_tiles * TILE
    rows = tiles * (token + out_tiles * width)
    return itemsize * (rows + (2 if lone_x2 else 1) * contraction_tiles * cols)


def _flat_chunk_bytes(d: int, chunk: int, tiles: int, itemsize: int) -> int:
    """Per-partition SBUF bytes of a 2Dx3D item of ``tiles`` token tiles that loads its expert's weights ``chunk``
    columns at a time: per tile the token rows, their transpose and one output tile, and one weight chunk."""
    contraction_tiles = div_ceil(d, TILE)
    tile = d + contraction_tiles * TILE + min(chunk, MOVING_FMAX)
    return itemsize * (tiles * tile + contraction_tiles * chunk)


def _flat_a_t(itemsize: int, target: Target) -> bool:
    """Whether tile items load their token tiles by DMA transpose: only on trn3 and later, where it is faster than
    the PE transposes."""
    return itemsize == 2 and target.dma_transpose and target.trn3


def _flat_tile_bytes(d: int, cols: int, tiles: int, p: int, itemsize: int, target: Target, exact: bool = True) -> int:
    """Per-partition SBUF bytes of a tile-table row of ``p`` items of ``tiles`` tiles; the flat kernel runs two
    buffer sets (``x2``) on trn3 and later. Without ``exact``, the count the plan sizes were tuned with: every tile
    holds its token rows, and an item holds one copy of the weights."""
    if not exact:
        return p * _flat_item_bytes(d, cols, tiles, itemsize)
    lone_x2 = target.trn3 and p == 1
    return p * _flat_item_bytes(d, cols, tiles, itemsize, _flat_a_t(itemsize, target), lone_x2)


def _flat_2d3d_config(
    d: int, d2: int, itemsize: int, target: Target, block: bool, budget: int, exact: bool
) -> tuple[int, int, int, bool]:
    """Return ``(p_block, p_tile, ut, split)``: each loop iteration runs the most items that fit in ``budget``,
    and a tile item has the size that gives the most tiles per iteration (the smaller one on a tie)."""
    lnc = target.lnc
    split = lnc > 1 and d2 <= FLAT_SPLIT_MAX_N
    split = split and _flat_tile_bytes(d, d2, FLAT_U, 1, itemsize, target, exact) <= budget
    split = split and not (block and _flat_item_bytes(d, d2, FLAT_U, itemsize) > budget)
    cols = d2 if split else d2 // lnc

    def most(size: Callable[[int], int], limit: int, registers: int) -> int:
        limit = min(limit, FLAT_REGISTERS // registers)
        return max([0] + [p for p in range(1, limit + 1) if size(p) <= budget])

    def tile_items(ut: int) -> int:
        return most(lambda p: _flat_tile_bytes(d, cols, ut, p, itemsize, target, exact), limit, ut + 1)

    p_block = max(1, most(lambda p: p * _flat_item_bytes(d, cols, FLAT_U, itemsize), FLAT_PB_MAX, 3))
    limit = FLAT_PT_SPLIT_MAX if split else FLAT_PT_MAX
    p_tile, ut = max(((tile_items(ut), ut) for ut in (FLAT_U // 2, FLAT_U)), key=lambda c: (c[0] * c[1], -c[1]))
    return p_block, p_tile, ut, split


def _flat_unroll(rows: int, pe: int) -> int:
    """Unrolled rows: at most ``rows``, and none if a row has more than FLAT_UNROLL_ROW_PE PE instructions."""
    if pe > FLAT_UNROLL_ROW_PE:
        return 0
    return min(rows, FLAT_UNROLL_ROWS, FLAT_UNROLL_PE // pe)


def _flat_unroll_2d3d(
    r: int, g: int, block: bool, ut: int, s: int, p_block: int, p_tile: int, d: int, cols: int
) -> tuple[int, int]:
    """Rows of the block and the tile table that every routing of ``r`` rows fills: ``(k_block, k_tile)``.
    A tile table split across the cores (``s > 1``) is not unrolled."""
    pe_per_tile = div_ceil(d, TILE) * (1 + div_ceil(cols, MOVING_FMAX))
    if block:
        rows = max(0, r - g * (FLAT_RUN - 1)) // FLAT_ROWS // (s * p_block)
        return _flat_unroll(rows, p_block * FLAT_U * pe_per_tile), 0
    if s > 1:
        return 0, 0
    rows = max(0, r - g * (TILE - 1)) // (ut * TILE) // (s * p_tile)
    return 0, _flat_unroll(rows, p_tile * ut * pe_per_tile)


def _flat_2d3d_chunks(d: int, d2: int, lnc: int, itemsize: int, budget: int) -> tuple[int, int] | None:
    """Return ``(ut, cols)`` for a 2Dx3D call whose expert weights do not fit in SBUF: the most tiles per
    item, then the widest weight-column chunk that divides the core's columns. ``None`` if none fits."""
    cols = d2 // lnc
    if div_ceil(d, TILE) * TILE > COUNT_MAX:
        return None
    step = DMA_TRANSPOSE_ROWS if cols % DMA_TRANSPOSE_ROWS == 0 else 1
    chunks = [c for c in range(cols, 0, -step) if cols % c == 0 and (c <= MOVING_FMAX or c % MOVING_FMAX == 0)]
    for ut in (FLAT_U, FLAT_U // 2, 2, 1):
        for cc in chunks:
            if _flat_chunk_bytes(d, cc, ut, itemsize) <= budget:
                return ut, cc
    return None


def _flat_2d3d_variant(
    r: int, d: int, d2: int, g: int, itemsize: int, target: Target, ragged_ok: bool, budget: int, exact: bool
) -> str | None:
    """``"block"``, ``"tile"`` or ``"chunked"`` for a 2Dx3D call the flat kernel takes in ``budget``, else ``None``.

    ``ragged_ok`` says the per-expert kernel takes the call in ``budget``; only then does it win over the slower flat
    plans.
    """
    if r < TILE or not 0 < g <= FLAT_MAX_EXPERTS or max(r, d) >= FLAT_MAX_ROWS or d * itemsize > DMA_ROW_BYTES_MAX:
        return None
    lnc = target.lnc
    cols = d2 // lnc

    def tile_fits(tiles: int) -> bool:
        return _flat_tile_bytes(d, cols, tiles, 1, itemsize, target, exact) <= budget

    # A block's runs are static-size DMAs, so ``a`` must hold one run. The block kernel runs a tile table too.
    if d <= FLAT_BLOCK_MAX_D and r >= FLAT_ROWS // 2:
        if _flat_item_bytes(d, cols, FLAT_U, itemsize) <= budget and tile_fits(FLAT_U // 2):
            return "block"
    elif tile_fits(FLAT_U):
        return "tile"
    # The per-expert kernel is faster where it fits.
    if ragged_ok:
        return None
    if tile_fits(FLAT_U // 2):
        return "tile"
    return "chunked" if _flat_2d3d_chunks(d, d2, lnc, itemsize, budget) else None


def transposing_weight_load_ok(d2: int, itemsize: int, target: Target) -> bool:
    """Whether the flat 2Dx3D kernel can read a weight stored as ``(E, D2, D1)`` by DMA transpose."""
    return itemsize == 2 and target.dma_transpose and d2 % (DMA_TRANSPOSE_ROWS * target.lnc) == 0


def plan_2d_3d(
    r: int, d: int, d2: int, g: int, itemsize: int, target: Target, b_transposed: bool = False
) -> tuple[Plan2d3d | None, str]:
    """Plan ``a (r, d) @ b (g, d, d2) -> (r, d2)``, with ``b`` stored as ``(g, d2, d)`` if ``b_transposed``.

    Args:
        r (int): Token rows.
        d (int): Contraction width.
        d2 (int): Output columns.
        g (int): Experts.
        itemsize (int): Bytes per element of ``a`` and ``b``: 2 (bf16, fp16) or 4 (fp32).
        target (Target): Launch grid and target.
        b_transposed (bool): ``b`` holds each expert as ``(d2, d)``.

    Returns:
        tuple[Plan2d3d | None, str]: (the plan, "") or (None, why no kernel takes the call).
    """
    lnc = target.lnc
    if itemsize not in (2, 4):
        return None, f"element size {itemsize} is not 2 (bf16, fp16) or 4 (fp32)"
    if not 0 < g <= COUNT_MAX:
        return None, f"{g} experts is outside [1, {COUNT_MAX}]"
    if d2 % lnc:
        return None, f"{d2} output columns are not divisible by the {lnc} programs"
    if not 0 < r < MAX_ROWS_2D_3D:
        return None, f"{r} rows is outside [1, {MAX_ROWS_2D_3D})"
    if d * d2 > EXPERT_ELEMS_MAX:
        return None, f"an expert's {d} x {d2} weights exceed {EXPERT_ELEMS_MAX} elements"
    plan = None
    for budget, exact in target.plans:
        plan = _plan_2d_3d_in(r, d, d2, g, itemsize, target, b_transposed, budget, exact)
        if plan is not None and (
            plan.kernel == "ragged" or _flat_2d3d_bytes(d, d2, itemsize, target, plan) <= target.sbuf_budget
        ):
            break
        plan = None
    if plan is None:
        if r < TILE:
            return (
                None,
                f"{r} rows is fewer than {TILE}, which needs the per-expert kernel: two or more experts, weights not transposed",
            )
        if d * itemsize > DMA_ROW_BYTES_MAX:
            return None, f"a row of {d} {itemsize}-byte elements exceeds {DMA_ROW_BYTES_MAX} bytes"
        return None, "no kernel fits these widths and expert count in SBUF" + (
            " with transposed weights" if b_transposed else ""
        )
    if plan.kernel == "flat" and b_transposed and not transposing_weight_load_ok(d2, itemsize, target):
        return None, (
            f"transposed weights need 2-byte elements, DMA transposes and {d2} output columns divisible by "
            f"{DMA_TRANSPOSE_ROWS * lnc}"
        )
    return plan, ""


def _flat_2d3d_bytes(d: int, d2: int, itemsize: int, target: Target, plan: Plan2d3d) -> int:
    """Per-partition SBUF bytes of the loops of a flat 2Dx3D plan, counted exactly."""
    if plan.col_chunk:
        return _flat_chunk_bytes(d, plan.col_chunk, plan.ut, itemsize)
    cols = d2 if plan.split else d2 // target.lnc
    tiles = _flat_tile_bytes(d, cols, plan.ut, plan.p_tile, itemsize, target)
    blocks = plan.p_block * _flat_item_bytes(d, cols, FLAT_U, itemsize) if plan.use_block else 0
    return max(tiles, blocks)


def _plan_2d_3d_in(
    r: int, d: int, d2: int, g: int, itemsize: int, target: Target, b_transposed: bool, budget: int, exact: bool
) -> Plan2d3d | None:
    """The plan of a 2Dx3D call sized for ``budget`` (counted exactly if ``exact``), or None if no kernel fits it."""
    lnc = target.lnc
    # The per-expert kernel needs two experts and reads ``b`` in its (d, d2) layout.
    ragged_ok = g >= 2 and not b_transposed and ragged_2d3d_fits(d, d2, g, lnc, itemsize, budget)
    variant = _flat_2d3d_variant(r, d, d2, g, itemsize, target, ragged_ok, budget, exact)
    if variant is None:
        return Plan2d3d(kernel="ragged") if ragged_ok else None
    block = variant == "block"
    if variant == "chunked":
        chunks = _flat_2d3d_chunks(d, d2, lnc, itemsize, budget)
        if chunks is None:
            return None
        ut, col_chunk = chunks
        p_block, p_tile, split = 1, 1, False
        k_block, k_tile = 0, 0
    else:
        col_chunk = 0
        p_block, p_tile, ut, split = _flat_2d3d_config(d, d2, itemsize, target, block, budget, exact)
        s = lnc if split else 1
        cols = d2 if split else d2 // lnc
        k_block, k_tile = _flat_unroll_2d3d(r, g, block, ut, s, p_block, p_tile, d, cols)
    if target.trn3:
        u2_block, u2_tile = False, False
    elif block:
        u2_block = u2_tile = p_block >= FLAT_U2_BLOCKS
    else:
        u2_block, u2_tile = False, True
    return Plan2d3d(
        kernel="flat",
        use_block=block,
        ut=ut,
        p_block=p_block,
        p_tile=p_tile,
        split=split,
        k_block=k_block,
        k_tile=k_tile,
        col_chunk=col_chunk,
        a_t=_flat_a_t(itemsize, target),
        x2=target.trn3,
        u2_block=u2_block,
        u2_tile=u2_tile,
        hw_rows=not target.trn3,
    )


def _flat_2d2d_shard(d1: int, d2: int, lnc: int) -> tuple[int, int]:
    """Per-core output ``(rows, cols)`` of the 2Dx2D flat kernel."""
    if shards_d1(d1, lnc):
        return d1 // lnc, d2
    return d1, d2 // lnc


def _flat_2d2d_bytes(rows: int, cols: int, itemsize: int, store_rows: int, groups: int = 1) -> int:
    """Per-partition SBUF bytes of the 2Dx2D flat kernel computing ``rows`` x ``cols`` output per core: the float32
    accumulator, and per group of a loop iteration its token rows of both operands and the cast output staged for a
    store, ``store_rows`` row tiles at a time or one 512-column tile."""
    staged = store_rows * cols if store_rows else min(cols, MOVING_FMAX)
    return 4 * div_ceil(rows, TILE) * cols + groups * itemsize * (FLAT_U * (rows + cols) + staged)


def _flat_2d2d_counts_ok(rows: int, cols: int, limit: int = COUNT_MAX) -> bool:
    """Whether the 2Dx2D flat kernel's tiles of ``rows`` x ``cols`` output per core stay within ``limit`` elements."""
    return max(FLAT_U * rows, FLAT_U * cols, div_ceil(rows, TILE) * cols) <= limit


def _flat_2d2d_whole(rows: int, cols: int, itemsize: int, store_rows: int, budget: int) -> bool:
    """Whether the 2Dx2D flat kernel computes the core's ``rows`` x ``cols`` output in one pass in ``budget``."""
    return _flat_2d2d_bytes(rows, cols, itemsize, store_rows) <= budget and _flat_2d2d_counts_ok(rows, cols)


def _flat_2d2d_groups(rows: int, cols: int, itemsize: int, store_rows: int, budget: int) -> int:
    """Groups in one 2Dx2D loop iteration: the most that fit in SBUF."""
    fits = [p for p in range(1, FLAT_PG_MAX + 1) if _flat_2d2d_bytes(rows, cols, itemsize, store_rows, p) <= budget]
    return max([1] + fits)


def _flat_unroll_2d2d(t: int, p: int, d1: int, d2: int, lnc: int) -> int:
    """Rows of the 2Dx2D first loop that every routing of ``t`` rows fills."""
    rows, cols = _flat_2d2d_shard(d1, d2, lnc)
    pe = p * FLAT_U * div_ceil(rows, TILE) * div_ceil(cols, MOVING_FMAX)
    return _flat_unroll(t // FLAT_ROWS // p, pe)


def _flat_2d2d_store_rows(rows: int, cols: int, target: Target) -> int:
    """Output row tiles accumulated and stored at a time: the most whole row tiles whose 512-column tiles fit in the
    PSUM banks. 0 (store each 512-column tile on its own) on trn3 and later."""
    if target.trn3:
        return 0
    return min(div_ceil(rows, TILE), target.psum_banks // div_ceil(cols, MOVING_FMAX))


def _flat_2d2d_chunks(d1: int, d2: int, lnc: int, itemsize: int, budget: int) -> tuple[int, int] | None:
    """Output ``(rows, cols)`` per pass of a 2Dx2D call the flat kernel does not compute in one pass: the fewest
    passes, then the widest columns. ``None`` if no chunk fits."""
    rows, cols = _flat_2d2d_shard(d1, d2, lnc)
    best = None
    for nr in range(1, div_ceil(rows, TILE) + 1):
        rc = min(rows, TILE * div_ceil(rows, nr * TILE))
        for nc in range(1, cols // 2 + 1):
            cc = 2 * div_ceil(cols, 2 * nc)
            fits = _flat_2d2d_bytes(rc, cc, itemsize, 0) <= budget
            if fits and _flat_2d2d_counts_ok(rc, cc, FLAT_CHUNK_COUNT_MAX):
                key = (div_ceil(rows, rc) * div_ceil(cols, cc), -cc)
                if best is None or key < best[0]:
                    best = (key, rc, cc)
                break
    return None if best is None else best[1:]


def _flat_2d2d_ok(t: int, d1: int, d2: int, g: int, itemsize: int, lnc: int, store_rows: int, budget: int) -> bool:
    """Whether the flat 2Dx2D kernel takes ``a (t, d1), b (t, d2)``, in one pass or in output chunks."""
    if itemsize != 2 or not 0 < g <= FLAT_MAX_EXPERTS or max(t, d1, d2) >= FLAT_MAX_ROWS or t < FLAT_ROWS:
        return False
    rows, cols = _flat_2d2d_shard(d1, d2, lnc)
    # The kernel masks rows in 32-bit words, so each core's widths must be even.
    if rows % 2 or cols % 2 or (not shards_d1(d1, lnc) and d2 % lnc):
        return False
    whole = _flat_2d2d_whole(rows, cols, itemsize, store_rows, budget)
    return whole or _flat_2d2d_chunks(d1, d2, lnc, itemsize, budget) is not None


def plan_2d_2d(t: int, d1: int, d2: int, g: int, itemsize: int, target: Target) -> tuple[Plan2d2d | None, str]:
    """Plan ``a (t, d1), b (t, d2) -> out (g, d1, d2)`` with ``out[e] = a_e^T @ b_e`` over expert e's rows.

    Args:
        t (int): Token rows, the contraction.
        d1 (int): Output rows.
        d2 (int): Output columns.
        g (int): Experts.
        itemsize (int): Bytes per element of ``a`` and ``b``: 2 (bf16, fp16) or 4 (fp32).
        target (Target): Launch grid and target.

    Returns:
        tuple[Plan2d2d | None, str]: (the plan, "") or (None, why no kernel takes the call).
    """
    lnc = target.lnc
    if itemsize not in (2, 4):
        return None, f"element size {itemsize} is not 2 (bf16, fp16) or 4 (fp32)"
    if not 0 < g <= COUNT_MAX:
        return None, f"{g} experts is outside [1, {COUNT_MAX}]"
    if t < TILE:
        return None, f"{t} token rows is fewer than {TILE}"
    if d1 * d2 > EXPERT_ELEMS_MAX:
        return None, f"an expert's {d1} x {d2} result exceeds {EXPERT_ELEMS_MAX} elements"
    rows, cols = _flat_2d2d_shard(d1, d2, lnc)
    store_rows = _flat_2d2d_store_rows(rows, cols, target)
    for budget, exact in target.plans:
        # Without ``exact``, the staged output counts one 512-column tile, as when the plans were tuned.
        counted = store_rows if exact else 0
        if _flat_2d2d_ok(t, d1, d2, g, itemsize, lnc, counted, budget):
            if not _flat_2d2d_whole(rows, cols, itemsize, counted, budget):
                row_chunk, col_chunk = _flat_2d2d_chunks(d1, d2, lnc, itemsize, budget)
                plan = Plan2d2d(
                    kernel="flat", p_group=1, row_chunk=row_chunk, col_chunk=col_chunk, psum_banks=target.psum_banks
                )
                return plan, ""
            p = _flat_2d2d_groups(rows, cols, itemsize, counted, budget)
            if _flat_2d2d_bytes(rows, cols, itemsize, store_rows, p) <= target.sbuf_budget:
                plan = Plan2d2d(
                    kernel="flat",
                    p_group=p,
                    k_group=_flat_unroll_2d2d(t, p, d1, d2, lnc),
                    store_rows=store_rows,
                    psum_banks=target.psum_banks,
                )
                return plan, ""
            continue
        # The per-expert kernel needs two experts; it reads ``a`` in its (t, d1) layout.
        if g >= 2 and ragged_2d2d_fits(d1, d2, div_ceil(t, TILE), g, lnc, itemsize, budget):
            return Plan2d2d(kernel="ragged"), ""
    if g < 2:
        return None, "one expert needs the flat kernel, which does not take these shapes"
    return None, "no kernel fits these widths and token count in SBUF"
