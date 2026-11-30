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
Host and trace-time planner of pixel_shuffle and pixel_unshuffle (pure Python: also runs while the kernels are
traced). Both ops move the same data between two layouts of M = N * C planes:

    low-resolution side   L [M, r * r, H, W]       (pixel_shuffle's input, pixel_unshuffle's output)
    high-resolution side  S [M, H, r, W, r]        (viewed [M, H r, W r]: pixel_shuffle's output, the unshuffle input)

with S[m, h, i, w, j] = L[m, i r + j, h, w]. A unit is one plane's block of G consecutive low-resolution rows h, by a
chunk of Wc columns w. Each partition of a tile holds one unit on both sides: L as [r r, G, Wc], S as [G, r, Wc, r].
"""

import nki.language as nl

from ...core.utils.kernel_helpers import div_ceil

P_MAX = nl.tile_size.pmax
DTYPE_BYTES = {"float32": 4, "bfloat16": 2, "float16": 2}  # dtypes by name (see pixel_shuffle_supported)
TRN2_SBUF_BYTES = 212984  # nl.tile_size.sbuf_fmax_bytes on trn2: the planner's default outside a kernel
SBUF_SHARE = 0.85  # share of SBUF the buffer sets may fill
MAX_FACTOR = 64  # upscale / downscale factor, at most (r r copies per step stay a small unroll)
MAX_STEPS = 2048  # unrolled (tile, column chunk) steps per program, at most
_MAX_ROWS = 1 << 31  # elements of either side, below this (int32 DMA offsets)
_MAX_FREE = 32767  # elements of one SBUF tile dimension, at most
_MIN_BUFFER_SETS = 2  # buffer sets a blocking must fit: one loading while another computes
_MAX_BUFFER_SETS = 4  # buffer sets in rotation, at most

# Blocking rule (trn2, fitted to device profiles of 30 blockings of four calls): a DMA run (contiguous bytes in HBM)
# shorter than _MIN_RUN_BYTES costs up to 4x more per byte (unshuffle (1,64,256,256) x2: 0.257 ms with 512-byte runs,
# 0.114 ms with 2 KiB ones), and a program with fewer than _MIN_STEPS steps loses its load / copy / store overlap
# (shuffle (1,256,180,320) x2: 0.32 ms with 90 steps, 0.67 ms with 6; unshuffle (1,16,128,128) x2: 0.021 ms with 4
# steps of 512-byte runs, 0.046 ms with 2 of 1 KiB runs). Fewer steps outweigh shorter runs
_MIN_RUN_BYTES = 2048
_MIN_STEPS = 8


class Group(nl.NKIObject):
    """
    Partitions part_start .. + part_count - 1 of a tile: partition part_start + i holds plane plane_start +
    i * plane_step, low-resolution rows row_start + i * row_step .. + rows - 1.
    """

    def __init__(
        self,
        part_start: int,
        part_count: int,
        plane_start: int,
        plane_step: int,
        row_start: int,
        row_step: int,
        rows: int,
    ):
        self.part_start = part_start
        self.part_count = part_count
        self.plane_start = plane_start
        self.plane_step = plane_step
        self.row_start = row_start
        self.row_step = row_step
        self.rows = rows


class Tile(nl.NKIObject):
    """The partitions [0, parts) of one step, as groups."""

    def __init__(self, parts: int, groups: list):
        self.parts = parts
        self.groups = groups


class ShufflePlan(nl.NKIObject):
    """
    One call: M planes of H x W on the low-resolution side and factor r; G rows per partition, column chunks
    [(first column, columns)], tiles, buffer sets and DMA descriptors. shuffle: L -> S (pixel_shuffle), else S -> L.
    """

    def __init__(self, M: int, H: int, W: int, r: int, elem_bytes: int, shuffle: bool, n_prgs: int):
        self.M = M
        self.H = H
        self.W = W
        self.r = r
        self.elem_bytes = elem_bytes
        self.shuffle = shuffle
        self.n_prgs = n_prgs
        self.copy = r == 1  # a factor of 1 is a copy
        self.G = 1
        self.Wc = W
        self.chunks = []
        self.tiles = []
        self.block_major = True
        self.hwdge = True
        self.nbuf = 1
        # interleaving copies: one per channel (the low side contiguous, the high side at stride r) for
        # pixel_unshuffle, one per sub-row (the high side contiguous, the low side through a permuted view) for
        # pixel_shuffle; each writes its destination with the longer contiguous runs (measured: bf16 unshuffle
        # (1,3,640,640) x2 0.039 -> 0.028 ms, (1,64,256,256) x2 0.092 -> 0.074 ms; shuffles within 2% either way)
        self.write_contiguous = not shuffle

    def set_bytes(self, G: int, Wc: int) -> int:
        """SBUF bytes per partition of one buffer set: both sides of a unit."""
        return 2 * self.r * self.r * G * Wc * self.elem_bytes


def _block_major(M: int, blocks: int) -> bool:
    """
    Whether tiles lay units out block-major (partition = block-local index * planes + plane: one group per block)
    rather than plane-major (consecutive blocks of a plane: one group per plane of a tile): the fewer groups.
    """
    planes_per_tile = min(M, P_MAX)
    groups_bm = div_ceil(M, planes_per_tile) * blocks
    groups_pm = M + div_ceil(M * blocks, P_MAX)
    return groups_bm <= groups_pm


def plan_tiles(M: int, H: int, G: int) -> list:
    """Tiles of the units (plane m < M, block b of G rows), block-major or plane-major (see _block_major)."""
    blocks = div_ceil(H, G)
    tiles = []
    if _block_major(M, blocks):
        planes_per_tile = min(M, P_MAX)
        blocks_per_tile = max(1, min(blocks, P_MAX // planes_per_tile))
        for plane_start in range(0, M, planes_per_tile):
            plane_count = min(planes_per_tile, M - plane_start)
            for block_start in range(0, blocks, blocks_per_tile):
                block_count = min(blocks_per_tile, blocks - block_start)
                groups = []
                for block_idx in range(block_count):
                    row_start = (block_start + block_idx) * G
                    groups.append(
                        Group(block_idx * plane_count, plane_count, plane_start, 1, row_start, 0, min(G, H - row_start))
                    )
                tiles.append(Tile(block_count * plane_count, groups))
        return tiles
    units = M * blocks
    for unit_start in range(0, units, P_MAX):
        unit_end = min(units, unit_start + P_MAX)
        groups = []
        plane = unit_start // blocks
        for _ in range(P_MAX + 1):
            lo = max(unit_start, plane * blocks)
            hi = min(unit_end, (plane + 1) * blocks)
            if lo < hi:
                block_lo = lo - plane * blocks
                block_hi = hi - plane * blocks
                # the plane's last block may be partial: a group of its own
                full_hi = block_hi
                if block_hi == blocks and H % G != 0:
                    full_hi = block_hi - 1
                if block_lo < full_hi:
                    groups.append(Group(lo - unit_start, full_hi - block_lo, plane, 0, block_lo * G, G, G))
                if full_hi < block_hi:
                    groups.append(
                        Group(lo - unit_start + full_hi - block_lo, 1, plane, 0, full_hi * G, G, H - full_hi * G)
                    )
            plane = plane + 1
        tiles.append(Tile(unit_end - unit_start, groups))
    return tiles


def _steps(plan: ShufflePlan, G: int, n_chunks: int) -> int:
    """Steps of a blocking over all programs: tiles (see plan_tiles) times column chunks."""
    M = plan.M
    blocks = div_ceil(plan.H, G)
    if _block_major(M, blocks):
        planes_per_tile = min(M, P_MAX)
        blocks_per_tile = max(1, min(blocks, P_MAX // planes_per_tile))
        tiles = div_ceil(M, planes_per_tile) * div_ceil(blocks, blocks_per_tile)
    else:
        tiles = div_ceil(M * blocks, P_MAX)
    return tiles * n_chunks


def plan_shuffle(M: int, H: int, W: int, r: int, elem_bytes: int, shuffle: bool, sbuf_bytes: int, n_prgs: int):
    """
    (ShufflePlan, "") or (None, reason). Column chunk: whole rows while one row block fits two buffer sets, else
    halvings. Rows per partition G: the fewest that make each low-side DMA run (G whole rows of one channel, or one
    chunk's columns) at least _MIN_RUN_BYTES, reduced to fit two buffer sets and to keep at least _MIN_STEPS steps per
    program (or all the steps G = 1 gives, if fewer: no program left idle). The high side's runs are r^2 times longer.
    """
    plan = ShufflePlan(M, H, W, r, elem_bytes, shuffle, n_prgs)
    if plan.copy:
        return plan, ""
    budget = SBUF_SHARE * sbuf_bytes
    wc = W
    for _ in range(32):
        if wc > 1 and (_MIN_BUFFER_SETS * plan.set_bytes(1, wc) > budget or wc * r > _MAX_FREE):
            wc = div_ceil(wc, 2)
    if _MIN_BUFFER_SETS * plan.set_bytes(1, wc) > budget or r * r > _MAX_FREE:
        return None, (
            f"one row at factor {r} does not fit {_MIN_BUFFER_SETS} buffer sets in {int(budget)} bytes of SBUF per "
            "partition"
        )
    n_chunks = div_ceil(W, wc)
    G = 1
    if wc == W:
        G = div_ceil(_MIN_RUN_BYTES, W * elem_bytes)
    if G > H:
        G = H
    want_steps = min(_MIN_STEPS * n_prgs, _steps(plan, 1, n_chunks))
    for _ in range(H):
        if G > 1:
            too_big = _MIN_BUFFER_SETS * plan.set_bytes(G, wc) > budget or G * r > _MAX_FREE
            if too_big or _steps(plan, G, n_chunks) < want_steps:
                G = G - 1
    plan.G = G
    plan.Wc = wc
    plan.chunks = []
    for chunk_start in range(0, W, wc):
        plan.chunks.append((chunk_start, min(wc, W - chunk_start)))
    plan.tiles = plan_tiles(M, H, G)
    plan.block_major = _block_major(M, div_ceil(H, G))
    # descriptors: built by the hardware DGE for block-major tiles, static for plane-major ones (as interpolate)
    plan.hwdge = plan.block_major
    steps = div_ceil(len(plan.tiles) * len(plan.chunks), n_prgs)
    if steps > MAX_STEPS:
        return None, f"{steps} steps per program pass the unroll budget of {MAX_STEPS}"
    nbuf = 1
    for set_count in range(2, _MAX_BUFFER_SETS + 1):
        if set_count <= steps and set_count * plan.set_bytes(G, wc) <= budget:
            nbuf = set_count
    plan.nbuf = nbuf
    return plan, ""


def plan_call(shape: tuple, factor: int, shuffle: bool, elem_bytes: int, sbuf_bytes: int, n_prgs: int):
    """
    (ShufflePlan, out_shape, "") or (None, None, reason): torch's checks of pixel_shuffle (shuffle) or
    pixel_unshuffle of input shape (*, C, H, W) and the plan.
    """
    shape = tuple(shape)
    name = "pixel_shuffle" if shuffle else "pixel_unshuffle"
    if type(factor) is not int:  # noqa: E721
        return None, None, f"{name} factor must be an int, got {factor}"
    if len(shape) < 3:
        return None, None, f"{name} needs input of at least 3 dimensions, got {len(shape)}-D {shape}"
    r = factor
    if r < 1 or r > MAX_FACTOR:
        return None, None, f"{name} factor must be in 1 .. {MAX_FACTOR}, got {r}"
    for d in shape:
        if d < 1:
            return None, None, f"input shape {shape} has an empty dimension"
    N = 1
    for d_idx in range(len(shape) - 3):
        N = N * shape[d_idx]
    C, Hi, Wi = shape[-3], shape[-2], shape[-1]
    lead = shape[0 : len(shape) - 3]
    if shuffle:
        if C % (r * r) != 0:
            return None, None, f"pixel_shuffle: channels {C} must be divisible by the factor squared {r * r}"
        M, H, W = N * (C // (r * r)), Hi, Wi
        out_shape = lead + (C // (r * r), Hi * r, Wi * r)
    else:
        if Hi % r != 0 or Wi % r != 0:
            return None, None, f"pixel_unshuffle: height {Hi} and width {Wi} must be divisible by the factor {r}"
        M, H, W = N * C, Hi // r, Wi // r
        out_shape = lead + (C * r * r, Hi // r, Wi // r)
    if M * r * r * H * W >= _MAX_ROWS:
        return None, None, f"{M * r * r * H * W} elements reach 2^31"
    plan, reason = plan_shuffle(M, H, W, r, elem_bytes, shuffle, sbuf_bytes, n_prgs)
    if plan is None:
        return None, None, reason
    return plan, out_shape, ""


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


def support(input_shape: tuple, factor: int, shuffle: bool, dtype: str, platform: str, lnc: int) -> tuple[bool, str]:
    """The host support check of either op (see pixel_shuffle_supported)."""
    if platform != "trn2":
        return False, f"platform {platform} is not supported (trn2 only)"
    if dtype not in DTYPE_BYTES:
        return False, f"dtype {dtype} is not supported (float32, bfloat16, float16)"
    plan, _, reason = plan_call(
        tuple(int(d) for d in input_shape), factor, shuffle, DTYPE_BYTES[dtype], TRN2_SBUF_BYTES, max(1, int(lnc))
    )
    return plan is not None, reason
