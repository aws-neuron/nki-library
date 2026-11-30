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

"""Two-node LNC2 decode MoE: the dense two-level exchange over whole experts.

Every rank gathers every row, so no row needs routing to reach its experts. Each rank holds
``E / world`` whole routed experts, expert ``e`` on global rank ``e * world / E``: two over the 128 rows
of the CP8 world. The CP4 pair doubles the rows, to 256.

===  ===========================================  =============================================
#    dispatch                                     combine (reverse order)
===  ===========================================  =============================================
1    inter-node AllGather, one rank per node      inter-node ReduceScatter
2    intra-node AllGather over the node           intra-node ReduceScatter over the node
3    this rank's experts over every row, as one   --
     128-row tile on the checkpoint's block-FP8
     weights (rows not routed to an expert have
     affinity 0)
===  ===========================================  =============================================

Over 256 rows (two experts) the pass is compacted instead: the rows routed to either local expert run
first, as one 128-row tile, and the second tile runs in a runtime loop only when more than 128 rows are
routed (:func:`_compacted_tiles_lnc2`).

The shared expert keeps its chip TP4 split, with its own chip AllGather and ReduceScatter issued
around it so that both overlap the routed collectives and compute. Both experts run on the
checkpoint's own 128x128 block-FP8 weights (:mod:`.moe_expert`).
"""

import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl
from nki.collectives import ReplicaGroup

from ...core.utils.kernel_assert import kernel_assert
from ...core.utils.trace_names import unique_name
from . import moe_exchange as hx
from .moe_expert import COMPACT_PREFETCH_CHUNKS, LOOP_WEIGHT_DMA, expert_lnc2, prefetch_expert_lnc2
from .moe_router import (
    _AFFINITY_EP_RELAY_PIPE_ID,
    _HIDDEN_EP_RELAY_PIPE_ID,
    _HIDDEN_TP_RELAY_PIPE_ID,
    _INPUT_PUBLICATION_RELAY_PIPE_ID,
    _LNC_CORES,
    _OUTPUT_PUBLICATION_RELAY_PIPE_ID,
    _SHARED_RS_SOURCE_RELAY_PIPE_ID,
    _glm53_router_topk_program0,
    load_router_weights_sbuf,
)
from .residual_stream import load_lane_residual_lnc2, load_lane_residual_sum_lnc2, rmsnorm_residual, store_rows

_ERROR_PREFIX = "[GLM5.3 hierarchical MoE decode layer]"
_P_MAX = 128
# The compacted pass: two local experts over two 128-row tiles (the CP4 pair).
_COMPACT_LOCAL_EXPERTS = 2
# The dense pass's collective destinations rotate over this many kernel-lifetime buffers per call site (see
# ``HierarchicalMoeExchange.cc_dst``).
_CC_DST_RING = 2
_COMPACT_ROWS = 2 * _P_MAX


class HierarchicalMoeExchange:
    """Kernel-lifetime state of the dense two-level MoE: replica groups and every peer-written buffer.

    Build it once per kernel, before the first layer, on both programs in the same order.

    Args:
        world (int): LNC2 ranks in the launch.
        t_shard (int): Token rows per rank.
        hidden (int): Hidden width.
        experts (int): Routed experts, whole on every rank; every row is AllGathered to every rank (see the
            module docstring).

    Attributes:
        compact (bool): The pass runs compacted (:func:`_compacted_tiles_lnc2`).
        trip_register: The compacted pass's loop trip count, one register for every layer.
    """

    def cc_dst(self, name: str, shape: tuple, dtype=nl.bfloat16) -> nl.NkiTensor:
        """Shared-HBM destination of collective call site ``name``: the next of its ``_CC_DST_RING`` kernel-lifetime
        buffers.

        A per-layer allocation shares its addresses with other layers' tensors; a destination only its own call
        site occupies does not, which lets the compiler drop the runtime handshake on collectives that read it.
        Reusing a buffer two layers later is safe: by then every collective of the layer that read it has run.
        """
        uses, slots = self._cc_ring.setdefault(name, [0, []])
        if len(slots) < _CC_DST_RING:
            slots.append(_shared(shape, dtype, f"{name}_ring{len(slots)}"))
        self._cc_ring[name][0] = uses + 1
        return slots[uses % _CC_DST_RING]

    def __init__(self, world: int, t_shard: int, hidden: int, experts: int):
        self.nodes = world // hx.NODE_RANKS
        self.inter_group, self.chip_group = hx.hierarchical_replica_groups(world)
        self.t_shard = t_shard
        self.hidden = hidden
        self.experts = experts
        kernel_assert(
            experts % world == 0 and self.nodes > 1,
            f"{_ERROR_PREFIX} the dense two-level MoE holds whole experts on every rank across nodes: "
            f"{experts} experts, world {world}",
        )
        self.node_group = ReplicaGroup(
            [list(range(node * hx.NODE_RANKS, (node + 1) * hx.NODE_RANKS)) for node in range(self.nodes)]
        )
        self.rows = world * t_shard
        self.compact = experts // world == _COMPACT_LOCAL_EXPERTS and self.rows == _COMPACT_ROWS
        self._cc_ring = {}
        if self.compact:
            self.trip_register = nisa.register_alloc()


def _shared(shape: tuple, dtype, name: str) -> nl.NkiTensor:
    return nl.ndarray(shape, dtype=dtype, buffer=nl.shared_hbm, name=unique_name(name))


def _write_rows_lnc2(out_sb: nl.NkiTensor, segments: list, dst: nl.NkiTensor, pipe_id: int) -> None:
    """Write both programs' SBUF output halves into the rows of program 0's shared-HBM ``dst``.

    Program 1 relays its half to program 0, which writes the two halves straight into their final
    rows; nothing round-trips through HBM.

    Args:
        out_sb (nl.NkiTensor): This program's ``[rows, H/2]`` row-major output half, rows <= 128.
        segments (list): ``(first out_sb row, row count, first dst row)`` triples.
        dst (nl.NkiTensor): ``[R, H]`` shared HBM, the collective source program 0 issues.
        pipe_id (int): Relay pipe.
    """
    pid = nl.program_id(0)
    rows, lane = out_sb.shape
    peer_sb = nl.ndarray((rows, lane), dtype=out_sb.dtype, buffer=nl.sbuf)
    nisa.sendrecv(src=out_sb, dst=peer_sb, send_to_rank=1 - pid, recv_from_rank=1 - pid, pipe_id=pipe_id)
    if pid == 0:
        for src_row, count, dst_row in segments:
            src_rows, dst_rows = slice(src_row, src_row + count), slice(dst_row, dst_row + count)
            nisa.dma_copy(dst=dst[dst_rows, 0:lane], src=out_sb[src_rows, 0:lane])
            nisa.dma_copy(dst=dst[dst_rows, lane : 2 * lane], src=peer_sb[src_rows, 0:lane])


def _rows_half_lnc2(src: nl.NkiTensor, count: int, hidden: int, pipe_id: int) -> nl.NkiTensor:
    """This program's hidden half of the first ``count`` rows of ``src``, ``[count, H/2]`` bf16 SBUF.

    Program 1 cannot read program 0's collective outputs, so program 0 loads both halves and relays
    half 1 to program 1.
    """
    pid = nl.program_id(0)
    lane = hidden // len(_LNC_CORES)
    own = nl.ndarray((count, lane), dtype=nl.bfloat16, buffer=nl.sbuf)
    relayed = nl.ndarray((count, lane), dtype=nl.bfloat16, buffer=nl.sbuf)
    if pid == 0:
        nisa.dma_copy(dst=own, src=src[0:count, 0:lane])
        nisa.dma_copy(dst=relayed, src=src[0:count, lane:hidden])
    relayed = relay_from_program0(relayed, pipe_id, after=src[0:1, 0:1])
    return own if pid == 0 else relayed


def relay_from_program0(tile: nl.NkiTensor, pipe_id: int, after: nl.NkiTensor) -> nl.NkiTensor:
    """Program 0's SBUF ``tile``, on both programs, moved as one flat ``[partitions, free]`` block.

    Both programs must issue their sends and receives in the same order. What program 1 sends is
    never read, so its tile is anchored on ``after``, one element it already holds or can read at this
    point, or the scheduler may hoist the send past an earlier barrier that program 0's send waits
    behind.
    """
    pid = nl.program_id(0)
    partitions = tile.shape[0]
    free = 1
    for size in tile.shape[1:]:
        free *= size
    peer = nl.ndarray((partitions, free), dtype=tile.dtype, buffer=nl.sbuf)
    if pid == 1:
        anchor = tile.reshape((partitions, free))[0:1, 0:1]
        if after.buffer == nl.sbuf:
            nisa.tensor_copy(dst=anchor, src=after)
        else:
            nisa.dma_copy(dst=anchor, src=after)
    nisa.sendrecv(
        src=tile.reshape((partitions, free)), dst=peer, send_to_rank=1 - pid, recv_from_rank=1 - pid, pipe_id=pipe_id
    )
    return tile if pid == 0 else peer.reshape(tile.shape)


def _gather_tile_rows(src: nl.NkiTensor, columns: int, column_offset: int, tile_rows: nl.NkiTensor, dst) -> None:
    """Gather ``columns`` from ``column_offset`` of the ``src`` rows named by ``tile_rows`` into ``dst``.

    ``dst`` is [128, columns] SBUF, zeroed by the caller; -1 rows are skipped.
    """
    nisa.dma_copy(
        dst=dst,
        src=src.ap(
            pattern=[[src.shape[1], _P_MAX], [1, columns]],
            offset=column_offset,
            vector_offset=tile_rows.ap(pattern=[[1, _P_MAX], [1, 1]], offset=0),
            indirect_dim=0,
        ),
        oob_mode=nisa.oob_mode.skip,
        dge_mode=nisa.dge_mode.swdge,
    )


def _dense_tile_lnc2(
    chip_gathered: nl.NkiTensor,
    weights: tuple,
    partials: nl.NkiTensor,
    hidden: int,
    prefetched: tuple,
    column: nl.NkiTensor | None,
) -> None:
    """This rank's experts over EVERY gathered row, one 128-row tile, written straight into ``partials``.

    CP8 runs its 128 rows through two experts, whose outputs sum before the write. A pass over every
    row needs no routed-row list, no index gathers, no zeroed ``partials`` and no scatter. A row not
    routed to an expert has affinity 0 there and contributes exactly 0.
    Program 0 loads the rows and this rank's affinity columns and relays hidden half 1 with them; each
    program writes its own output half of every row. The caller's core barrier orders those writes
    before the ReduceScatter. ``prefetched`` (:func:`moe_expert.prefetch_expert_lnc2`) and ``column``
    (program 0's first affinity column, None on program 1) are issued ahead of the dispatch collectives.
    """
    pid = nl.program_id(0)
    rows, width = chip_gathered.shape
    lane = hidden // len(_LNC_CORES)
    local_experts = weights[0].shape[0]
    kernel_assert(rows == _P_MAX, f"{_ERROR_PREFIX} the dense pass runs one 128-row tile, not {rows} rows")
    relayed = nl.ndarray((_P_MAX, lane + local_experts), dtype=nl.bfloat16, buffer=nl.sbuf)
    own = None
    if pid == 0:
        own = nl.ndarray((_P_MAX, lane), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=own, src=chip_gathered[0:_P_MAX, 0:lane], dge_mode=nisa.dge_mode.none)
        nisa.dma_copy(
            dst=relayed[0:_P_MAX, 0:lane],
            src=chip_gathered[0:_P_MAX, lane:hidden],
            dge_mode=nisa.dge_mode.none,
        )
        nisa.dma_copy(
            dst=relayed[0:_P_MAX, lane : lane + local_experts],
            src=chip_gathered.ap(
                pattern=[[width, _P_MAX], [1, local_experts]],
                offset=hidden,
                scalar_offset=column,
                indirect_dim=1,
            ),
        )
    relayed = relay_from_program0(relayed, _HIDDEN_EP_RELAY_PIPE_ID, after=chip_gathered[0:1, 0:1])
    row_half = own if pid == 0 else relayed[0:_P_MAX, 0:lane]
    affinity = nl.ndarray((_P_MAX, local_experts), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=affinity, src=relayed[0:_P_MAX, lane : lane + local_experts])
    out_half = expert_lnc2(row_half, affinity, *weights, prefetched=prefetched)
    nisa.dma_copy(dst=partials[0:_P_MAX, pid * lane : (pid + 1) * lane], src=out_half, dge_mode=nisa.dge_mode.none)


def _compaction_order_lnc2(affinities_sb: nl.NkiTensor) -> tuple:
    """Every gathered row, the ones routed to a local expert first, and the loop's trip count.

    One ``nonzero_with_count`` over ``[routed | not routed]``, two 0/1 masks laid end to end, returns
    position ``s * R + row`` for each row, the routed rows first and each segment in ascending order;
    ``& (R - 1)`` keeps the row. Every slot holds a real row, so no gather or scatter is out of range,
    and a slot's row that is not routed has affinity 0 for both experts.

    Args:
        affinities_sb (nl.NkiTensor): ``[128, R / 128, E_L]`` bf16 SBUF, row ``t * 128 + p`` at ``[p, t]``.

    Returns:
        tuple: Per 128-slot tile, its rows as a [128, 1] int32 SBUF column; and the [1, 1] int32 SBUF
        trip count of the second tile, 1 when more than 128 rows are routed.
    """
    _, n_t, _ = affinities_sb.shape
    rows = n_t * _P_MAX
    kernel_assert(rows & (rows - 1) == 0, f"{_ERROR_PREFIX} the compaction order needs a power-of-two row count")
    routed = nl.ndarray((_P_MAX, n_t), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=routed, data=affinities_sb, op=nl.max, axis=2)
    masks = nl.ndarray((_P_MAX, 2, n_t), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=masks[0:_P_MAX, 0, 0:n_t], data=routed, op0=nl.not_equal, operand0=0.0)
    nisa.tensor_scalar(dst=masks[0:_P_MAX, 1, 0:n_t], data=routed, op0=nl.equal, operand0=0.0)
    # nonzero_with_count reads its input from partition 0 as one [1, 2R] row: one fp32 PSUM bank.
    row_psum = nl.ndarray((1, 2 * rows), dtype=nl.float32, buffer=nl.psum)
    for seg in range(2):
        for t in range(n_t):
            c0 = (seg * n_t + t) * _P_MAX
            nisa.nc_transpose(data=masks[0:_P_MAX, seg, t : t + 1], dst=row_psum[0:1, c0 : c0 + _P_MAX])
    row_sb = nl.ndarray((_P_MAX, 2 * rows), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=row_sb[0:1, 0 : 2 * rows], src=row_psum)
    positions = nl.ndarray((_P_MAX, 2 * rows + 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.nonzero_with_count(src=row_sb, dst=positions, padding_val=-1)
    order = nl.ndarray((1, rows), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=order, data=positions[0:1, 0:rows], op0=nl.bitwise_and, operand0=rows - 1)
    # Row ids are below 256, exact in any float the PE transposes.
    order_f = nl.ndarray((1, rows), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=order_f, src=order)
    tile_rows = []
    for t in range(n_t):
        column_psum = nl.ndarray((_P_MAX, 1), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_transpose(data=order_f[0:1, t * _P_MAX : (t + 1) * _P_MAX], dst=column_psum)
        column = nl.ndarray((_P_MAX, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=column, src=column_psum)
        tile_rows.append(column)
    routed_count = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=routed_count, data=row_sb[0:1, 0:rows], op=nl.add, axis=1)
    trips_f = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=trips_f, data=routed_count, op0=nl.greater, operand0=float(_P_MAX))
    trips = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=trips, src=trips_f)
    return tile_rows, trips


def _scatter_rows_half(src: nl.NkiTensor, tile_rows: nl.NkiTensor, dst: nl.NkiTensor, hidden: int) -> None:
    """Write this program's [128, H/2] ``src`` half into the ``dst`` rows named by ``tile_rows``.

    Both programs write their own half of the ReduceScatter source, as the dense pass does; the
    caller's core barrier orders both before program 0 issues the collective.
    """
    lane = hidden // len(_LNC_CORES)
    nisa.dma_copy(
        dst=dst.ap(
            pattern=[[hidden, _P_MAX], [1, lane]],
            offset=nl.program_id(0) * lane,
            vector_offset=tile_rows.ap(pattern=[[1, _P_MAX], [1, 1]], offset=0),
            indirect_dim=0,
        ),
        src=src,
        dge_mode=nisa.dge_mode.swdge,
    )


def _rank_column_mask(rank_id: nl.NkiTensor, experts: int, local_experts: int) -> nl.NkiTensor:
    """[128, E_L, E] fp32 one-hot of this rank's affinity columns ``rank * E_L + e``, on every partition."""
    rank_sb = nl.ndarray((1, 1), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.dma_copy(dst=rank_sb, src=rank_id[0:1, 0:1], dge_mode=nisa.dge_mode.none)
    base = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=base, data=rank_sb, op0=nl.multiply, operand0=float(local_experts))
    # cols[e, c] = c - e: one-hot where c - e == rank * E_L.
    cols = nl.ndarray((1, local_experts, experts), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(dst=cols, pattern=[[-1, local_experts], [1, experts]], offset=0, channel_multiplier=0)
    row = nl.ndarray((1, local_experts * experts), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=row,
        data=cols.reshape((1, local_experts * experts)),
        op0=nl.subtract,
        operand0=base,
        op1=nl.equal,
        operand1=0.0,
    )
    ones = nl.ndarray((1, _P_MAX), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(ones, 1.0)
    bcast = nl.ndarray((_P_MAX, local_experts * experts), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=bcast, stationary=ones, moving=row)
    mask = nl.ndarray((_P_MAX, local_experts, experts), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=mask.reshape((_P_MAX, local_experts * experts)), src=bcast)
    return mask


def _select_rank_columns(block: nl.NkiTensor, mask: nl.NkiTensor, dst: nl.NkiTensor) -> None:
    """``dst[:, e] = sum_c block[:, c] * mask[:, e, c]``: this rank's affinities, exact (one nonzero term)."""
    _, local_experts, experts = mask.shape
    for e in range(local_experts):
        prod = nl.ndarray((_P_MAX, experts), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=prod, data1=block, data2=mask[0:_P_MAX, e, 0:experts], op=nl.multiply)
        nisa.tensor_reduce(dst=dst[0:_P_MAX, e : e + 1], data=prod, op=nl.add, axis=1)


def _rank_affinities_lnc2(gathered: nl.NkiTensor, hidden: int, mask: nl.NkiTensor, pipe_id: int) -> nl.NkiTensor:
    """This rank's affinities of every gathered row, ``[128, R / 128, E_L]`` fp32 SBUF, on both programs.

    Program 0 loads every row's ``E`` affinities with one static DMA and picks the rank's columns on chip;
    then it relays them. Row ``t * 128 + p`` is at ``[p, t]``.
    """
    rows, width = gathered.shape
    experts = width - hidden
    tiles = rows // _P_MAX
    local_experts = mask.shape[1]
    affinities_sb = nl.ndarray((_P_MAX, tiles, local_experts), dtype=nl.float32, buffer=nl.sbuf)
    if nl.program_id(0) == 0:
        every = nl.ndarray((_P_MAX, tiles, experts), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=every,
            src=gathered.ap(pattern=[[width, _P_MAX], [_P_MAX * width, tiles], [1, experts]], offset=hidden),
            dge_mode=nisa.dge_mode.none,
        )
        for t in range(tiles):
            _select_rank_columns(every[0:_P_MAX, t, 0:experts], mask, affinities_sb[0:_P_MAX, t, 0:local_experts])
    return relay_from_program0(affinities_sb, pipe_id, after=gathered[0:1, 0:1])


def _compacted_tile_lnc2(
    gathered: nl.NkiTensor,
    tile_rows: nl.NkiTensor,
    weights: tuple,
    partials: nl.NkiTensor,
    hidden: int,
    prefetched: tuple,
    mask: nl.NkiTensor,
    in_loop: bool,
) -> nl.NkiTensor:
    """This rank's experts over the 128 gathered rows named by ``tile_rows``, scattered into ``partials``.

    Program 0 gathers the ``[128, H + E]`` rows named by ``tile_rows`` with one software-DGE DMA and relays
    hidden half 1 with every affinity in one block. Each program picks the rank's columns with ``mask``
    (:func:`_rank_column_mask`). Returns this program's ``[128, H/2]`` output half.
    """
    pid = nl.program_id(0)
    width = gathered.shape[1]
    lane = hidden // len(_LNC_CORES)
    local_experts = weights[0].shape[0]
    block = width - lane
    full = None
    if pid == 0:
        full = nl.ndarray((_P_MAX, width), dtype=nl.bfloat16, buffer=nl.sbuf)
        _gather_tile_rows(gathered, width, 0, tile_rows, full)
        send = full[0:_P_MAX, lane:width]
    else:
        send = nl.ndarray((_P_MAX, block), dtype=nl.bfloat16, buffer=nl.sbuf)
        # What program 1 sends is never read. In a loop body it writes the tile whole, so that the send
        # reads nothing from an earlier trip; the anchor holds the send behind this tile's rows.
        if in_loop:
            nisa.memset(send, 0)
        nisa.tensor_copy(dst=send[0:1, 0:1], src=tile_rows[0:1, 0:1])
    peer = nl.ndarray((_P_MAX, block), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.sendrecv(src=send, dst=peer, send_to_rank=1 - pid, recv_from_rank=1 - pid, pipe_id=_HIDDEN_EP_RELAY_PIPE_ID)
    x_rows = full[0:_P_MAX, 0:lane] if pid == 0 else peer[0:_P_MAX, 0:lane]
    every = full[0:_P_MAX, hidden:width] if pid == 0 else peer[0:_P_MAX, lane:block]
    affinity = nl.ndarray((_P_MAX, local_experts), dtype=nl.float32, buffer=nl.sbuf)
    _select_rank_columns(every, mask, affinity)
    out_half = expert_lnc2(
        x_rows,
        affinity,
        *weights,
        prefetched=prefetched,
        weight_dma=LOOP_WEIGHT_DMA if in_loop else None,
    )
    _scatter_rows_half(out_half, tile_rows, partials, hidden)
    return out_half


def _compacted_tiles_lnc2(
    gathered: nl.NkiTensor,
    rank_id: nl.NkiTensor,
    weights: tuple,
    partials: nl.NkiTensor,
    hidden: int,
    prefetched: tuple,
    trip_register,
) -> None:
    """:func:`_dense_tile_lnc2` over 256 rows, computing the second 128-row tile only when it holds a routed row.

    With top-8 of 256 experts a rank's two experts see ~16 of 256 rows, but a hot expert can take
    most of them, so the second tile stays, in a runtime loop of zero or one trip. Slot ``s`` of
    :func:`_compaction_order_lnc2` holds every row exactly once, the routed rows first: the first tile
    always runs; the second tile's rows are written as zeros, and when it holds a routed row it runs
    too and overwrites them. A row's output is the dense pass's: the PE computes
    each stationary row on its own, whatever tile it sits in.

    Args:
        gathered (nl.NkiTensor): ``[R, H + E]`` shared HBM gathered rows; program 0.
        rank_id (nl.NkiTensor): [1, 1] uint32 global rank.
        weights (tuple): This rank's ``(gate_up, gate_up_scale, down, down_scale)``.
        partials (nl.NkiTensor): ``[R, H]`` shared HBM, the node ReduceScatter source.
        prefetched (tuple): :func:`moe_expert.prefetch_expert_lnc2`'s result.
        trip_register: The kernel-lifetime register the loop's trip count loads into.
    """
    lane = hidden // len(_LNC_CORES)
    local_experts = weights[0].shape[0]
    mask = _rank_column_mask(rank_id, gathered.shape[1] - hidden, local_experts)
    affinities_sb = _rank_affinities_lnc2(gathered, hidden, mask, _AFFINITY_EP_RELAY_PIPE_ID)
    tile_rows, trips = _compaction_order_lnc2(affinities_sb)
    kernel_assert(len(tile_rows) == 2, f"{_ERROR_PREFIX} the compacted pass runs two 128-row tiles")
    # The second tile's rows are zeroed before the first tile runs, off the pass's tail. Its loop stays
    # after the first tile: the loop's branch waits for every engine, and ahead of the first tile it
    # held the first gate/up matmul back ~22 us, against ~8 us at the tail.
    zeros = nl.ndarray((_P_MAX, lane), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.memset(zeros, 0)
    _scatter_rows_half(zeros, tile_rows[1], partials, hidden)
    out0 = _compacted_tile_lnc2(gathered, tile_rows[0], weights, partials, hidden, prefetched, mask, in_loop=False)
    # The trip count also reads the first tile's output (+0), so the register load, which every
    # engine waits for, cannot be hoisted ahead of the first tile to the end of the order.
    word = nl.ndarray((1, 1), dtype=nl.int16, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=word, data=out0.view(nl.int16)[0:1, 0:1], op0=nl.bitwise_and, operand0=0)
    late = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=late, data1=trips, data2=word, op=nl.add)
    trips = late
    nisa.register_load(src=trips, dst=trip_register)
    tables = prefetched[0]

    def second_tile(_):
        _compacted_tile_lnc2(gathered, tile_rows[1], weights, partials, hidden, (tables, []), mask, in_loop=True)

    nl.fori_loop(0, trip_register, second_tile)


def _add_lane_owned_hidden_anchored_lnc2(routed: nl.NkiTensor, shared: nl.NkiTensor, out: nl.NkiTensor) -> None:
    """``out = routed + shared`` from program 0's collective results, one half per program.

    Program 0 computes both halves and relays the second; program 1's unread send is anchored on
    ``routed`` (see :func:`relay_from_program0`).
    """
    pid = nl.program_id(0)
    rows, hidden = out.shape
    lane = hidden // len(_LNC_CORES)
    left_sb = nl.ndarray((rows, lane), dtype=out.dtype, buffer=nl.sbuf)
    right_sb = nl.ndarray((rows, lane), dtype=out.dtype, buffer=nl.sbuf)
    peer_sb = nl.ndarray((rows, lane), dtype=out.dtype, buffer=nl.sbuf)
    if pid == 0:
        for dst_sb, cols in ((left_sb, slice(0, lane)), (right_sb, slice(lane, hidden))):
            nisa.dma_compute(dst=dst_sb, srcs=[routed[:, cols], shared[:, cols]], scales=[1.0, 1.0], reduce_op=nl.add)
    else:
        nisa.dma_copy(dst=right_sb[0:1, 0:1], src=routed[0:1, 0:1])
    nisa.sendrecv(
        src=right_sb,
        dst=peer_sb,
        send_to_rank=1 - pid,
        recv_from_rank=1 - pid,
        pipe_id=_OUTPUT_PUBLICATION_RELAY_PIPE_ID,
    )
    if pid == 0:
        nisa.dma_copy(dst=out[:, 0:lane], src=left_sb)
    else:
        nisa.dma_copy(dst=out[:, lane:hidden], src=peer_sb)
    nisa.core_barrier(data=out, cores=_LNC_CORES)


def _add_lane_owned_hidden_tile_lnc2(
    routed: nl.NkiTensor,
    shared: nl.NkiTensor,
    out: nl.NkiTensor,
    residual: nl.NkiTensor,
    residual_tile: nl.NkiTensor,
) -> nl.NkiTensor:
    """``out = routed + shared + residual``, one half per program, also returned as the residual tile both
    programs hold.

    The sums run in ``residual_stream``'s tile layout, where program ``p``'s half of the columns is
    partitions ``[p * 64, (p + 1) * 64)``. ``residual_tile`` holds ``residual`` on both programs, so program 0
    forms every element as ``(routed + shared) + residual``, program 1's lanes too, and one relay hands
    program 1 the whole tile. Each program writes its own half of ``out``, the lane-owned rows the next
    layer's MoE reads back, and the next layer's norm starts from the tile: no HBM write and read-back on
    its path.

    Returns:
        nl.NkiTensor: ``[P_MAX, T, H / P_MAX]`` bf16 SBUF, ``out``'s rows, identical on both programs.
    """
    pid = nl.program_id(0)
    rows, hidden = out.shape
    h1 = hidden // _P_MAX
    half = _P_MAX // 2
    pattern = [[h1, half], [hidden, rows], [1, h1]]
    own = pid * half
    # 3-D tiles: a DMA's access patterns must have equal ranks, and the HBM side is [lanes, rows, H1].
    flat = nl.ndarray((_P_MAX, rows, h1), dtype=out.dtype, buffer=nl.sbuf)
    send_sb = nl.ndarray((_P_MAX, rows, h1), dtype=out.dtype, buffer=nl.sbuf)
    lanes = slice(half, _P_MAX)

    def add_rows(dst: nl.NkiTensor, parts: slice, hbm: list, offset: int) -> None:
        # One sum per row: a DMA-compute's inputs must each be contiguous on a partition.
        for r in range(rows):
            srcs = [t.ap(pattern=[[h1, half], [hidden, 1], [1, h1]], offset=offset + r * hidden) for t in hbm]
            nisa.dma_compute(dst=dst[parts, r : r + 1, 0:h1], srcs=srcs, scales=[1.0] * len(srcs), reduce_op=nl.add)

    if pid == 0:
        add_rows(flat, slice(0, half), [routed, shared, residual], 0)
        add_rows(send_sb, lanes, [routed, shared], half * h1)
        for r in range(rows):
            nisa.dma_compute(
                dst=flat[lanes, r : r + 1, 0:h1],
                srcs=[send_sb[lanes, r : r + 1, 0:h1], residual_tile[lanes, r : r + 1, 0:h1]],
                scales=[1.0, 1.0],
                reduce_op=nl.add,
            )
    whole = relay_from_program0(flat, _OUTPUT_PUBLICATION_RELAY_PIPE_ID, after=routed[0:1, 0:1])
    whole = whole.reshape((_P_MAX, rows, h1))
    nisa.dma_copy(
        dst=out.ap(pattern=pattern, offset=own * h1),
        src=whole[own : own + half, 0:rows, 0:h1],
        dge_mode=nisa.dge_mode.none,
    )
    nisa.core_barrier(data=out, cores=_LNC_CORES)
    return whole


def _reduce_scatter_ring_lnc2(
    partial: nl.NkiTensor, output_rows: int, replica_group: ReplicaGroup, exchange: "HierarchicalMoeExchange", name: str
) -> nl.NkiTensor:
    """:func:`_reduce_scatter_moe_output_lnc2` into ``exchange``'s ring destination ``name``."""
    input_rows, hidden = partial.shape
    group_size = len(replica_group._value[0])
    kernel_assert(
        input_rows == output_rows * group_size, f"{_ERROR_PREFIX} {name} rows must be output rows * group size"
    )
    reduced = exchange.cc_dst(name, (1, output_rows * hidden))
    ncc.reduce_scatter(
        srcs=[partial.reshape((group_size, output_rows * hidden))],
        dsts=[reduced],
        op=nl.add,
        replica_group=replica_group,
        collective_dim=0,
    )
    nisa.core_barrier(data=reduced, cores=_LNC_CORES)
    return reduced.reshape((output_rows, hidden))


def _validate_block_fp8_expert(
    kind: str, gate_up: nl.NkiTensor, gate_up_scale: nl.NkiTensor, down: nl.NkiTensor, down_scale: nl.NkiTensor
) -> None:
    """Assert ``kind``'s expert weights are the checkpoint's block FP8: E4M3 payloads, 128x128 fp32 scales."""
    E, H, _, I = gate_up.shape
    kernel_assert(
        tuple(gate_up.shape) == (E, H, 2, I) and tuple(down.shape) == (E, I, H),
        f"{_ERROR_PREFIX} {kind} payloads must be [E, H, 2, I] and [E, I, H]",
    )
    kernel_assert(
        tuple(gate_up_scale.shape) == (E, 2, I // _P_MAX, H // _P_MAX)
        and tuple(down_scale.shape) == (E, H // _P_MAX, I // _P_MAX),
        f"{_ERROR_PREFIX} {kind} block scales must be [E, 2, I/128, H/128] and [E, H/128, I/128]",
    )


def _dense_two_level_lnc2(
    x_shard: nl.NkiTensor,
    gamma: nl.NkiTensor,
    router_weights: nl.NkiTensor,
    router_bias: nl.NkiTensor,
    routed_weights: tuple,
    shared_weights: tuple,
    rank_id: nl.NkiTensor,
    exchange: HierarchicalMoeExchange,
    top_k: int,
    eps: float,
    routed_scaling_factor: float,
    attn_delta: nl.NkiTensor | None = None,
) -> nl.NkiTensor | tuple[nl.NkiTensor, nl.NkiTensor]:
    """The body of :func:`glm53_moe_decode_layer_hierarchical_lnc2`.

    Gathered row ``(l * nodes + n) * T + r`` is row ``r`` of local rank ``l`` on node ``n``: the node
    AllGather concatenates the inter-node AllGathers in local-rank order, so the node ReduceScatter
    hands rank ``l`` exactly the rows it gathered across nodes, and the inter-node ReduceScatter hands
    each of them back to its own node.
    """
    T, H = x_shard.shape
    E = router_weights.shape[-1]
    W = H + E
    nodes = exchange.nodes
    rows = exchange.rows
    pid = nl.program_id(0)
    kernel_assert(
        rows == _P_MAX or (rows == _COMPACT_ROWS and exchange.compact),
        f"{_ERROR_PREFIX} the dense two-level MoE runs 128 rows (CP8) or 256 (the CP4 pair), not {rows}",
    )
    for kind, weights in (("routed", routed_weights), ("shared", shared_weights)):
        _validate_block_fp8_expert(kind, *weights)

    gate_up, gate_up_scale, _, down_scale = routed_weights

    # Norm and router on the 128-partition residual tile: on the T row lanes each elementwise op walks
    # the whole row on one partition. The router weights load ahead of the norm, off its chain.
    normed = _shared((T, H), x_shard.dtype, "d2l_normed")
    own_rows = _shared((T, W), nl.bfloat16, "d2l_own_rows")
    residual = None
    if attn_delta is None:
        x_tile = load_lane_residual_lnc2(x_shard, _INPUT_PUBLICATION_RELAY_PIPE_ID)
    else:
        # The attention residual is added here, on chip; its sum is the residual the exit adds back.
        residual = _shared((T, H), x_shard.dtype, "d2l_attn_residual")
        x_tile = load_lane_residual_sum_lnc2(x_shard, attn_delta, residual, _INPUT_PUBLICATION_RELAY_PIPE_ID)
    if pid == 0:
        router_weights_sb = load_router_weights_sbuf(router_weights)
        normed_tile = rmsnorm_residual(x_tile, gamma, eps)
        store_rows(own_rows, normed_tile)
        store_rows(normed, normed_tile)
        affinities_sb = _glm53_router_topk_program0(
            normed=normed_tile,
            router_weights=router_weights,
            router_bias=router_bias,
            top_k=top_k,
            routed_scaling_factor=routed_scaling_factor,
            router_weights_sbuf=router_weights_sb,
        )
        nisa.dma_copy(dst=own_rows[0:T, H:W], src=affinities_sb, dge_mode=nisa.dge_mode.none)

    # The shared expert's rows, then every row on every rank.
    shared_gathered = exchange.cc_dst("d2l_shared_gathered", (hx.CHIP_RANKS * T, H))
    ncc.all_gather(srcs=[normed], dsts=[shared_gathered], replica_group=exchange.chip_group, collective_dim=0)
    nisa.core_barrier(data=shared_gathered, cores=_LNC_CORES)
    # No core barrier on these two: only program 0 reads them, and a barrier between the shared and
    # routed stages could be scheduled differently on the two programs.
    cross_rows = exchange.cc_dst("d2l_cross_rows", (nodes * T, W))
    ncc.all_gather(srcs=[own_rows], dsts=[cross_rows], replica_group=exchange.inter_group, collective_dim=0)
    gathered = exchange.cc_dst("d2l_gathered", (rows, W))
    ncc.all_gather(srcs=[cross_rows], dsts=[gathered], replica_group=exchange.node_group, collective_dim=0)
    # Program 0's affinity column goes out while the dispatch collectives are in flight.
    column = hx.rank_scalar(rank_id, 0, gate_up.shape[0]) if pid == 0 and not exchange.compact else None

    # Shared expert while the row gathers are in flight; its chip ReduceScatter is issued before the
    # routed pass so that it runs under it.
    shared_rows = hx.CHIP_RANKS * T
    shared_half = _rows_half_lnc2(shared_gathered, shared_rows, hidden=H, pipe_id=_HIDDEN_TP_RELAY_PIPE_ID)
    # The routed pass's scale tables and first gate/up chunk go out on static descriptors while the
    # dispatch collectives run (see moe_expert._PREFETCH_DMA). They, and the shared expert's tables, wait
    # for the shared rows: by then the MoE head's own DMAs are queued ahead of them.
    held = shared_half[0:1, 0:1]
    chunks = COMPACT_PREFETCH_CHUNKS if exchange.compact else None
    prefetched = (
        prefetch_expert_lnc2(gate_up, gate_up_scale, down_scale, anchor=held, chunks=chunks)
        if chunks
        else prefetch_expert_lnc2(gate_up, gate_up_scale, down_scale, anchor=held)
    )
    # So do the shared weights. Unheld, they land in the attention exit, whose output DMAs queue behind
    # them; held to the attention residual, the router and its row gather do. Here they load under the
    # dispatch collectives: two nodes, CP4 pair, -0.15 ms a round against unheld, -0.5 ms against the residual.
    shared_out = expert_lnc2(shared_half, None, *shared_weights, scale_anchor=held, weight_anchor=held)
    shared_partials = _shared((shared_rows, H), nl.bfloat16, "d2l_shared_partials")
    _write_rows_lnc2(shared_out, [(0, shared_rows, 0)], shared_partials, pipe_id=_SHARED_RS_SOURCE_RELAY_PIPE_ID)
    nisa.core_barrier(data=shared_partials, cores=_LNC_CORES)
    # No core barrier on the result: only program 0 reads it, in the final add. The routed pass is
    # ordered after the barrier above, not after this ReduceScatter, so it runs while it is in flight.
    shared_reduced = exchange.cc_dst("d2l_shared_reduced", (1, T * H))
    ncc.reduce_scatter(
        srcs=[shared_partials.reshape((hx.CHIP_RANKS, T * H))],
        dsts=[shared_reduced],
        op=nl.add,
        replica_group=exchange.chip_group,
        collective_dim=0,
    )
    shared_reduced = shared_reduced.reshape((T, H))

    # This rank's experts over every gathered row. It is not ordered after the shared expert, which is
    # done long before the routed ReduceScatter: waiting on its partials put its tail (~14 us p50 past
    # the node AllGather) in front of this pass.
    partials = _shared((rows, H), nl.bfloat16, "d2l_partials")
    if exchange.compact:
        _compacted_tiles_lnc2(
            gathered, rank_id, routed_weights, partials, H, prefetched, trip_register=exchange.trip_register
        )
    else:
        _dense_tile_lnc2(gathered, routed_weights, partials, hidden=H, prefetched=prefetched, column=column)
    nisa.core_barrier(data=partials, cores=_LNC_CORES)
    node_reduced = _reduce_scatter_ring_lnc2(partials, nodes * T, exchange.node_group, exchange, "d2l_node_reduced")
    routed = _reduce_scatter_ring_lnc2(node_reduced, T, exchange.inter_group, exchange, "d2l_routed")[0:T, 0:H]
    out = _shared((T, H), x_shard.dtype, "d2l_moe_out")
    if residual is None:
        _add_lane_owned_hidden_anchored_lnc2(routed=routed, shared=shared_reduced, out=out)
        return out
    return out, _add_lane_owned_hidden_tile_lnc2(
        routed=routed,
        shared=shared_reduced,
        out=out,
        residual=residual,
        residual_tile=x_tile,
    )


def glm53_moe_decode_layer_hierarchical_lnc2(
    x_shard: nl.NkiTensor,  # [T, H] bf16, lane-owned halves
    gamma: nl.NkiTensor,  # [1, H] bf16
    router_weights: nl.NkiTensor,  # [H, E] bf16
    router_bias: nl.NkiTensor,  # [1, E] fp32
    routed_gate_up_weights: nl.NkiTensor,  # [E_L, H, 2, I] float8_e4m3
    routed_gate_up_weights_scale: nl.NkiTensor,  # [E_L, 2, I/128, H/128] fp32
    routed_down_weights: nl.NkiTensor,  # [E_L, I, H] float8_e4m3
    routed_down_weights_scale: nl.NkiTensor,  # [E_L, H/128, I/128] fp32
    shared_gate_up_weights: nl.NkiTensor,  # [S, H, 2, I_sh/(4S)] float8_e4m3
    shared_gate_up_weights_scale: nl.NkiTensor,  # [S, 2, I_sh/(512S), H/128] fp32
    shared_down_weights: nl.NkiTensor,  # [S, I_sh/(4S), H] float8_e4m3
    shared_down_weights_scale: nl.NkiTensor,  # [S, H/128, I_sh/(512S)] fp32
    rank_id: nl.NkiTensor,  # [1, 1] uint32 global rank
    exchange: HierarchicalMoeExchange,
    top_k: int,
    eps: float,
    routed_scaling_factor: float,
    attn_delta: nl.NkiTensor | None = None,
) -> nl.NkiTensor | tuple[nl.NkiTensor, nl.NkiTensor]:
    """Run one rank of the two-node LNC2 GLM5.3 decode MoE block (dense two-level).

    Args:
        x_shard: This rank's ``T`` residual rows; program ``p`` owns hidden half ``p``.
        routed_*: This rank's ``E / world`` whole experts in the checkpoint's block FP8.
        shared_*: This rank's quarter of the shared expert, block FP8, as ``S`` sub-experts that each
            keep their own scales; they all see every chip row.
        rank_id: Global rank; selects its experts.
        exchange: The kernel's :class:`HierarchicalMoeExchange`.
        attn_delta: The layer's attention delta, lane-owned. ``x_shard`` is then the residual before the
            attention: the block adds the two on chip, adds the MoE result to that sum, and returns the new
            residual together with its residual tile both programs hold
            (:func:`_add_lane_owned_hidden_tile_lnc2`), for the next layer's attention norm. No attention
            residual round-trips through HBM ahead of the norm.

    Returns:
        nl.NkiTensor: ``[T, H]`` bf16 shared-HBM MoE delta, lane-owned halves; with ``attn_delta``, the
        new residual and its tile, ``(out, tile)``.
    """
    return _dense_two_level_lnc2(
        x_shard=x_shard,
        gamma=gamma,
        router_weights=router_weights,
        router_bias=router_bias,
        routed_weights=(
            routed_gate_up_weights,
            routed_gate_up_weights_scale,
            routed_down_weights,
            routed_down_weights_scale,
        ),
        shared_weights=(
            shared_gate_up_weights,
            shared_gate_up_weights_scale,
            shared_down_weights,
            shared_down_weights_scale,
        ),
        rank_id=rank_id,
        exchange=exchange,
        top_k=top_k,
        eps=eps,
        routed_scaling_factor=routed_scaling_factor,
        attn_delta=attn_delta,
    )
