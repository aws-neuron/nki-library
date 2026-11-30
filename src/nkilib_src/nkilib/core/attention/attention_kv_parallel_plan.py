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
"""Trace-time plan of the KV-parallel walk for interleaved KV (plain Python, no device code).

It routes each call to the walk or to the chunked path and sets the walk's shape constants (see KvpWalkPlan).
"""

import functools
from dataclasses import dataclass

from ..utils.kernel_helpers import div_ceil, get_ceil_aligned_size, get_floor_aligned_size

_K_TILE = 512  # keys per K tile of the inner attention kernel
_Q_GROUP_SIZE = 128  # rows per Q group of the inner attention kernel
_O_ACC_LIMIT = 64 * 1024  # fp32 o accumulator bytes per partition for one superchunk

# Per-partition SBUF the kernel may claim: the total minus the 8 KiB compiler reserve.
_SBUF_BUDGET = {"trn2": 212_984 - 8_192, "trn3": 245_752 - 8_192}
# Scratch one inner attention pass needs above the resident buffers (measured at head_dim 128 with
# 128 Q groups): passes of up to 4 K tiles, and of 8 K tiles. Wider passes and heads go to the chunked path.
_PASS_SCRATCH_NARROW = 49_300
_PASS_SCRATCH_WIDE = 82_132
_MAX_PASS_TILES = 8
_MAX_HEAD_DIM = 128
_SCALAR_BYTES = 2_048


@dataclass(frozen=True)
class KvpWalkPlan:
    """Trace-time constants of one walk call.

    Rank r holds the global KV blocks r, r + G, r + 2G, ..., so its local key l sits at global position
    gpos_r(l) = ((l // bs) * G + r) * bs + l % bs, and a Q row at global position q sees exactly the local
    keys [0, N_r(q + 1)), where N_r(x) counts the local keys at positions below x (_visible_local_keys).

    The walk covers the Q rows in superchunks of R rows. Superchunk sc starts at position
    p0 = kvp_q_offset + sc * R and attends, per head:
        band      B_t K tiles [D, T), masked, ending at the right-aligned frontier T (_superchunk_frontier);
        main      a trips of seg keys over [0, a * seg), no mask;
        tail      b (0 or 1) trips of seg / 2 keys, no mask;
        junction  j trips of one masked K tile over [lo_j, D).
    Every key below lo_j is visible to every row of the superchunk and every key at or above T to none, so
    only the junction and band tiles need a mask. All scalars come from kvp_q_offset and kvp_rank_id at run
    time; the plan holds what is known at trace time.

    Band shape constants, the same on every rank and for every offset. D is block aligned, so row i sees
    band key D + j iff thr(j) <= i + adj with thr(j) = (j // bs) * G * bs + j % bs and adj = p0 - gpos_r(D).
    Let n = N_r(p0): local key n is the first at or after p0, and F = n + R / G. T >= F gives D + delta >= n
    with delta = 512 * B_t - R / G (a multiple of bs), so gpos_r(D) + G * delta = gpos_r(D + delta) >= p0 and
    adj <= G * delta = skip_adj. T < F + 512 gives D <= n + 511, so gpos_r(D) <= gpos_r(n - 1) + 512 * G
    < p0 + 512 * G (n = 0 gives D = 0 and adj = p0 - r * bs), and adj > -512 * G > vis_adj.
    Hence band tile k is hidden for every row of Q group g if thr(512 k) > 128 g + 127 + skip_adj, and
    visible to every row of g if thr(512 k + 511) <= 128 g + vis_adj.
    """

    group_size: int  # G (== kvp_group_size)
    block_size: int  # bs
    seq_len: int  # S, Q rows per rank after the all-gather
    head_dim: int
    seg_size: int  # seg
    local_kv_len: int  # Lkv = num_blocks * block_size
    heads_per_nc: int
    rows: int  # R, superchunk rows
    num_superchunks: int  # S // R
    band_tiles: int  # B_t = ceil(R / G / 512)
    skip_adj: int  # 512 * G * B_t - R: kvp_skip_adj of the band passes
    vis_adj: int  # -(512 * G + G * bs): kvp_vis_adj of the band passes
    emit_main: bool  # some valid input gives the main loop a trip
    emit_tail: bool
    emit_junction: bool
    resident_window: bool  # all local K/V resident in SBUF, two static superchunks (G * Lkv == S)
    sbuf_estimate_bytes: int


def _visible_local_keys(x: int, rank: int, group_size: int, block_size: int, local_kv_len: int):
    """Local keys of `rank` at global positions below x, capped to [0, local_kv_len].

    A Q row at global position x - 1 sees exactly these keys.
    """
    stride = group_size * block_size
    full_strides, in_stride = divmod(x, stride)
    keys = block_size * full_strides + min(max(in_stride - rank * block_size, 0), block_size)
    return min(max(keys, 0), local_kv_len)


def _frontier(
    q0: int,
    sc: int,
    rank: int,
    group_size: int,
    block_size: int,
    local_kv_len: int,
    seg_size: int,
    rows: int,
    band_tiles: int,
):
    p0 = q0 + sc * rows
    every = _visible_local_keys(
        x=p0 + 1, rank=rank, group_size=group_size, block_size=block_size, local_kv_len=local_kv_len
    )
    last = _visible_local_keys(
        x=p0 + rows, rank=rank, group_size=group_size, block_size=block_size, local_kv_len=local_kv_len
    )
    top = min(get_ceil_aligned_size(last, _K_TILE), get_ceil_aligned_size(local_kv_len, _K_TILE))
    band = top - _K_TILE * band_tiles
    deep = get_floor_aligned_size(min(band, every), _K_TILE)
    main, main_rem = divmod(deep, seg_size)
    tail = main_rem // (seg_size // 2)
    lo_j = main * seg_size + tail * (seg_size // 2)
    return p0, every, last, top, band, deep, main, tail, lo_j, (band - lo_j) // _K_TILE


def _superchunk_frontier(q0: int, sc: int, rank: int, plan: KvpWalkPlan):
    """Host mirror of the walk's per-superchunk register arithmetic; the device computes the same values.

    Args:
        q0: kvp_q_offset, the global position of Q row 0.
        sc: superchunk index.
        rank: kvp_rank_id.
        plan: KvpWalkPlan of the call.

    Returns:
        dict with p0 (position of the superchunk's first row), E (keys every row sees), F (keys the last
        row sees), T (frontier, a K tile edge), D (band start), Dv (top of the unmasked deep keys), a and b
        (main and tail trips), lo_j and j (junction start and trips).
    """
    values = _frontier(
        q0=q0,
        sc=sc,
        rank=rank,
        group_size=plan.group_size,
        block_size=plan.block_size,
        local_kv_len=plan.local_kv_len,
        seg_size=plan.seg_size,
        rows=plan.rows,
        band_tiles=plan.band_tiles,
    )
    return dict(zip(("p0", "E", "F", "T", "D", "Dv", "a", "b", "lo_j", "j"), values))


@functools.lru_cache(maxsize=None)
def _deep_loops(
    group_size: int, block_size: int, seq_len: int, seg_size: int, local_kv_len: int, rows: int, band_tiles: int
):
    """(main, tail, junction): whether some valid kvp_q_offset and rank give that loop a trip.

    The valid offsets are 0 <= q0 <= G * Lkv - S, where the cache holds every key the last row sees.
    Adding G * seg to q0 adds one main trip and keeps the tail and junction trips, and the main trips
    never decrease with q0, so the last G * seg valid offsets give every case.
    """
    last_q0 = group_size * local_kv_len - seq_len
    main = tail = junction = False
    for q0 in range(max(0, last_q0 - group_size * seg_size + 1), last_q0 + 1):
        for rank in range(group_size):
            for sc in range(seq_len // rows):
                f = _frontier(
                    q0=q0,
                    sc=sc,
                    rank=rank,
                    group_size=group_size,
                    block_size=block_size,
                    local_kv_len=local_kv_len,
                    seg_size=seg_size,
                    rows=rows,
                    band_tiles=band_tiles,
                )
                main, tail, junction = main or f[6] > 0, tail or f[7] > 0, junction or f[9] > 0
                if main and tail and junction:
                    return True, True, True
    return main, tail, junction


def _kv_sbuf_bytes(keys: int, head_dim: int):
    # bf16 K as [min(D, 128), keys] per 128-wide d tile plus V as [128 keys, D] tiles, per partition.
    return 2 * keys * div_ceil(head_dim, 128) + 2 * keys * head_dim // 128


def _sbuf_estimate(
    rows: int, head_dim: int, band_tiles: int, deep_tiles: int, local_kv_len: int, resident_window: bool
):
    """Per-partition SBUF bytes of the walk: resident buffers plus the widest pass's scratch."""
    groups = rows // _Q_GROUP_SIZE
    if resident_window:
        # The whole cache stays in SBUF; superchunk 1 reads superchunk 0's band as its older keys.
        kv = _kv_sbuf_bytes(local_kv_len, head_dim)
    else:
        kv = _kv_sbuf_bytes(_K_TILE * band_tiles, head_dim) + _kv_sbuf_bytes(_K_TILE * deep_tiles, head_dim)
    # o accumulator; running max, sum and 1 / sum; three per-row mask bound vectors
    state = groups * head_dim * 4 + 6 * groups * 4
    scratch = _PASS_SCRATCH_WIDE if max(band_tiles, deep_tiles) > 4 else _PASS_SCRATCH_NARROW
    return kv + state + _SCALAR_BYTES + scratch


def plan_kvp_walk(
    group_size: int,
    kvp_group_size: int,
    block_size: int,
    seq_len: int,
    head_dim: int,
    seg_size: int,
    local_kv_len: int,
    heads_per_nc: int,
    sliding_window: int,
    num_kv_heads: int,
    platform: str,
) -> tuple[KvpWalkPlan | None, str]:
    """Route one KV-parallel call and plan its walk.

    Returns (plan, "") when the walk runs, else (None, reason) for the chunked path. The walk needs
    interleaved KV (the driver asserts kvp_group_size == group_size) without a sliding window, head_dim
    at most 128, power-of-two group and block sizes (block_size dividing 512), seg_size 512 times a power
    of two (so a tail trip of seg_size / 2 keys is whole K tiles), every head of a core on one KV head, a
    cache that holds G * Lkv >= S keys, R = min(S, G * seg) (halved while the fp32 o of one superchunk
    exceeds 64 KiB per partition) dividing S and a multiple of G * block_size and of 256, passes of at
    most 8 K tiles, and an SBUF estimate within the budget of platform ("trn2" or "trn3"; others use the
    trn2 budget). Packed FP8 and the LNC degree do not change the plan: the estimate counts bf16 K/V,
    and both cores of a rank take the same trips.
    """
    if kvp_group_size == 0:
        return None, "contiguous KV"
    if sliding_window > 0:
        return None, f"sliding window {sliding_window}"
    if head_dim > _MAX_HEAD_DIM:
        return None, f"head_dim {head_dim} is above {_MAX_HEAD_DIM}"
    if group_size & (group_size - 1) or block_size & (block_size - 1) or _K_TILE % block_size:
        return None, f"group_size {group_size} or block_size {block_size} is not a power of two up to 512"
    seg_tiles, seg_rem = divmod(seg_size, _K_TILE)
    if seg_rem or seg_size & (seg_size - 1):
        return None, f"seg_size {seg_size} is not {_K_TILE} times a power of two"
    if len({h * num_kv_heads // heads_per_nc for h in range(heads_per_nc)}) > 1:
        return None, "the heads of one core read different KV heads"
    if group_size * local_kv_len < seq_len:
        return None, f"KV cache of {group_size * local_kv_len} keys is shorter than seq_len {seq_len}"

    stride = group_size * block_size
    rows = min(seq_len, group_size * seg_size)
    while rows > _Q_GROUP_SIZE and (rows // _Q_GROUP_SIZE) * head_dim * 4 > _O_ACC_LIMIT:
        rows //= 2
    # Each half of a superchunk goes to one part of the exchange buffers, in whole Q groups.
    num_superchunks, sc_rem = divmod(seq_len, rows)
    if sc_rem or rows % stride or rows % (2 * _Q_GROUP_SIZE):
        return None, f"superchunk of {rows} rows must divide seq_len {seq_len} and be a multiple of {stride} and 256"

    band_tiles = div_ceil(rows // group_size, _K_TILE)
    deep_loops = _deep_loops(
        group_size=group_size,
        block_size=block_size,
        seq_len=seq_len,
        seg_size=seg_size,
        local_kv_len=local_kv_len,
        rows=rows,
        band_tiles=band_tiles,
    )
    # All local K/V stay resident when the cache holds only the call's own keys, in two superchunks of whole K tiles.
    resident_window = (
        group_size * local_kv_len == seq_len and num_superchunks == 2 and (rows // group_size) % _K_TILE == 0
    )
    # The deep buffer holds the widest emitted deep trip; a resident window has none.
    deep_tiles = 0 if resident_window else max(seg_tiles * deep_loops[0], seg_tiles // 2 * deep_loops[1], deep_loops[2])
    widest = max(band_tiles, deep_tiles)
    if widest > _MAX_PASS_TILES:
        return None, f"a pass of {widest} K tiles is wider than the {_MAX_PASS_TILES} the SBUF estimate covers"
    sbuf = _sbuf_estimate(
        rows=rows,
        head_dim=head_dim,
        band_tiles=band_tiles,
        deep_tiles=deep_tiles,
        local_kv_len=local_kv_len,
        resident_window=resident_window,
    )
    budget = _SBUF_BUDGET.get(platform, _SBUF_BUDGET["trn2"])
    if sbuf > budget:
        return None, f"SBUF estimate {sbuf} B exceeds the {budget} B budget"

    plan = KvpWalkPlan(
        group_size=group_size,
        block_size=block_size,
        seq_len=seq_len,
        head_dim=head_dim,
        seg_size=seg_size,
        local_kv_len=local_kv_len,
        heads_per_nc=heads_per_nc,
        rows=rows,
        num_superchunks=num_superchunks,
        band_tiles=band_tiles,
        skip_adj=_K_TILE * group_size * band_tiles - rows,
        vis_adj=-(_K_TILE * group_size + stride),
        emit_main=deep_loops[0],
        emit_tail=deep_loops[1],
        emit_junction=deep_loops[2],
        resident_window=resident_window,
        sbuf_estimate_bytes=sbuf,
    )
    return plan, ""


def _band_tile_mode(plan: KvpWalkPlan, group: int, tile: int):
    """Trace-time class of band K tile `tile` for Q group `group`: "skip", "plain" (no mask) or "mask".

    The inner kernel decides the same from kvp_skip_adj and kvp_vis_adj; it never skips a pass's first tile.
    """
    stride = plan.group_size * plan.block_size

    def thr(j: int):
        block_idx, offset = divmod(j, plan.block_size)
        return block_idx * stride + offset

    if tile > 0 and thr(_K_TILE * tile) > _Q_GROUP_SIZE * group + _Q_GROUP_SIZE - 1 + plan.skip_adj:
        return "skip"
    if thr(_K_TILE * tile + _K_TILE - 1) <= _Q_GROUP_SIZE * group + plan.vis_adj:
        return "plain"
    return "mask"
