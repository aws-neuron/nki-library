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

"""Whole experts on the checkpoint's own block-FP8 weights, over one tile of up to 128 rows.

The weights are the checkpoint's E4M3 payload with its 128x128 block scales. A block scale changes
every 128 rows of the contraction, so it cannot be applied once to a PSUM sum the way a per-column
scale can. Instead each streamed weight tile is dequantized on chip, ``payload * block scale`` rounded
to bf16 (Hugging Face's own bf16 weights), and the matmuls run in bf16 on bf16 activations with the
full contraction accumulated in PSUM. The weights stream once per call.

K layout. A contraction of ``B`` 128-row blocks is laid out in groups of ``r`` blocks (``r`` the
largest of 8, 4, 2, 1 dividing ``B``): slice ``s = g * r + t`` of partition ``p`` holds row
``g * r * 128 + p * r + t``. A partition's ``r`` slices of a group then sit in one block,
``g * r + p // (128 / r)``, so one dequantization instruction covers ``r`` slices x 128 columns with
a per-partition scale. Activations are transposed into the same layout.

LNC2 split: gate/up contract over this program's hidden half (each program a partial over the full
intermediate), the partials are exchanged and summed, and down produces this program's hidden half of
the output from the full intermediate. Sub-experts (the shared expert's TP8 shards) each keep their
own scales; their down outputs are summed in PSUM. Routed experts each weight their own down sum by
their affinities before the sum.
"""

import nki.isa as nisa
import nki.language as nl

from ...core.utils.kernel_assert import kernel_assert
from ...core.utils.trace_names import unique_name

_P = 128
_N = 512  # one fp32 PSUM bank of free size
_TRANSPOSES_PER_BANK = 8  # [128, 8 x 128] bf16 is one 2 KiB PSUM bank
# Pipes group sendrecvs that complete together; the MoE layer's other relays may share this one, which
# only orders them.
_GATE_UP_EXCHANGE_PIPE_ID = 0
# Streamed weight loads run on precomputed descriptors, so no engine generates them at run time:
# hardware-DGE generation held the in-order Sync queue for ~2.5 us per load, and the scheduler hoists
# the loads into the attention exit and the routing chain, whose own DMAs then waited behind them.
_WEIGHT_DMA = {"dge_mode": nisa.dge_mode.none}
# A runtime loop body can only load kernel inputs through DGE; the Sync queue's hardware DGE carries them.
LOOP_WEIGHT_DMA = {"dge_mode": nisa.dge_mode.hwdge, "engine": nisa.engine.sync}
# Prefetched loads also run on precomputed descriptors, issued at the head of the MoE layer so that the
# in-order queue triggering them reaches them before it waits on the dispatch collectives. On the Scalar
# queue's hardware DGE the first gate/up chunk took ~30 us of Scalar time to generate, and after the
# attention's overflow-loop branch, which stops anything from being hoisted above it, that landed on
# the attention exit.
_PREFETCH_DMA = _WEIGHT_DMA
# Dequantization rotates over the Scalar and Vector engines, three tiles in five on Vector: a Scalar
# activation takes ~1.2 us per [128, 8 x 128] tile against ~0.75 us on Vector, and the compacted pass
# was Scalar-bound at one in two. GpSimd scales a tile ~3x slower than either and issues the routing
# chain's software-DGE DMAs, so it takes none.
_DEQUANT_ENGINES = ("vector", "scalar", "vector", "scalar", "vector")
# At one row tile the routed pass also leaves Vector its exchange sums, gate/up casts, SiLU products and down
# weighting (~43 us a layer at two experts per rank), so its dequantization runs five tiles in nine on Vector:
# both engines then carry ~163 us of a pass, where three in five gave Vector ~174 and Scalar ~147 (two nodes,
# CP8, 1M: -0.5 ms a round).
_ROUTED_DEQUANT_ENGINES = ("vector", "scalar") * 4 + ("vector",)
# A gate/up chunk's add, SiLU and multiply wait for the peer program's partial (~10 us a 256 KB exchange). On
# the in-order Vector and Scalar queues a post that waits holds the dequantization queued behind it, and the
# Tensor Engine then idles: posts run two chunks after their exchange goes out, and the last expert's last
# posts after the first down steps' dequantization.
_POST_LAG = 2
_DOWN_POST_LEAD = 2
# The routed pass is bound by the DMA engines streaming its weights (~435 GB/s a rank: two nodes, CP8, it moves
# ~85 MB in ~210 us), while they sit mostly idle under the dispatch collectives. Every gate/up chunk prefetched
# there leaves the pass's stream: 1 -> 3 chunks, -0.6 ms a round at 1M and -0.5 at the 8K bucket; 4 was faster
# at 8K but slower at 1M, and 6 no longer fits SBUF.
_PREFETCH_CHUNKS = 3
# The two-node CP4 pair's compacted pass: its dispatch moves twice the rows, so one more chunk lands under it
# (-0.4 ms a round at 1M on every arm); 5 no longer fits SBUF there.
COMPACT_PREFETCH_CHUNKS = 4


def _group_rows(blocks: int) -> int:
    """Rows a partition holds per K group: the largest of 8, 4, 2, 1 dividing ``blocks``."""
    for rows in (8, 4, 2, 1):
        if blocks % rows == 0:
            return rows
    return 1


class _Dequant:
    """Rotates dequantization instructions over ``engines``."""

    def __init__(self, engines: tuple):
        self.engines = engines
        self.count = 0

    def __call__(self, dst: nl.NkiTensor, data: nl.NkiTensor, scale: nl.NkiTensor) -> None:
        engine = self.engines[self.count % len(self.engines)]
        self.count += 1
        if engine == "scalar":
            nisa.activation(dst=dst, op=nl.copy, data=data, scale=scale)
        else:
            nisa.tensor_scalar(dst=dst, data=data, op0=nl.multiply, operand0=scale, engine=nisa.vector_engine)


def _transpose_k_major(rows: nl.NkiTensor, blocks: int) -> nl.NkiTensor:
    """``rows`` [M, blocks * 128] bf16 as ``[128, blocks, M]`` in the K layout, on the PE.

    ``rows`` may be a column view of a wider tile: the access pattern steps rows by its storage stride.
    """
    m = rows.shape[0]
    row_stride = rows.strides[0]
    r = _group_rows(blocks)
    out = nl.ndarray((_P, blocks, m), dtype=nl.bfloat16, buffer=nl.sbuf)
    per_bank = _TRANSPOSES_PER_BANK * _P // m
    for s0 in range(0, blocks, per_bank):
        group = min(per_bank, blocks - s0)
        transposed = nl.ndarray((_P, group * m), dtype=nl.bfloat16, buffer=nl.psum)
        for j in range(group):
            g, t = divmod(s0 + j, r)
            nisa.nc_transpose(
                dst=transposed[0:_P, j * m : (j + 1) * m],
                data=rows.ap(pattern=[[row_stride, m], [r, _P]], offset=g * r * _P + t),
            )
        nisa.tensor_copy(dst=out[0:_P, s0 : s0 + group, 0:m], src=transposed.reshape((_P, group, m)))
    return out


def _hold_until(dst: nl.NkiTensor, anchor: nl.NkiTensor | None) -> None:
    """Write zero from ``anchor`` into ``dst``, one element, so that a DMA filling ``dst`` waits for ``anchor``."""
    if anchor is not None:
        nisa.tensor_scalar(dst=dst, data=anchor, op0=nl.multiply, operand0=0.0)


def _load_k_major(
    src: nl.NkiTensor,
    row0: int,
    row_stride: int,
    col0: int,
    blocks: int,
    width: int,
    dma: dict,
    anchor: nl.NkiTensor | None = None,
):
    """FP8 rows ``[row0, row0 + blocks * 128)`` x columns ``[col0, col0 + width)`` of ``src`` in the K layout.

    ``src`` is any HBM tensor whose rows are ``row_stride`` elements apart; ``row0`` and ``col0`` are
    element offsets of the first row and column. ``anchor``, a ``[1, 1]`` tile, holds the load until it
    is written.
    """
    r = _group_rows(blocks)
    tile = nl.ndarray((_P, blocks, width), dtype=nl.float8_e4m3, buffer=nl.sbuf)
    _hold_until(tile[0:1, 0, 0:1], anchor)
    nisa.dma_copy(
        dst=tile.reshape((_P, blocks // r, r, width)),
        src=src.ap(
            pattern=[[r * row_stride, _P], [r * _P * row_stride, blocks // r], [row_stride, r], [1, width]],
            offset=row0 * row_stride + col0,
        ),
        **dma,
    )
    return tile


def _dequantize(tile: nl.NkiTensor, table: nl.NkiTensor, column, dequant: _Dequant) -> list:
    """``tile`` [128, B, width] FP8 times its block scales, as bf16: one ``[128, r, width]`` tile per K group.

    ``column(g, q)`` names the ``table`` column holding the scale of K group ``g`` and 128-column
    block ``q`` of the tile, one value per partition. A tile per group lets each be released as soon
    as its matmuls have run, which keeps the pass's SBUF footprint small.
    """
    _, blocks, width = tile.shape
    r = _group_rows(blocks)
    out = []
    for g in range(blocks // r):
        group = nl.ndarray((_P, r, width), dtype=nl.bfloat16, buffer=nl.sbuf)
        for q in range(width // _P):
            c = column(g, q)
            dequant(
                dst=group[0:_P, 0:r, q * _P : (q + 1) * _P],
                data=tile[0:_P, g * r : (g + 1) * r, q * _P : (q + 1) * _P],
                scale=table[0:_P, c : c + 1],
            )
        out.append(group)
    return out


def _k_slice(groups: list, s: int, columns: int) -> nl.NkiTensor:
    """K slice ``s`` of :func:`_dequantize`'s per-group tiles, ``[128, columns]``."""
    r = groups[0].shape[1]
    return groups[s // r][0:_P, s % r, 0:columns]


def _load_scale_table(
    scale: nl.NkiTensor,
    rows: int,
    row_stride: int,
    offset: int,
    blocks: int,
    dma: dict,
    anchor: nl.NkiTensor | None = None,
) -> nl.NkiTensor:
    """Per-partition block scales, ``[128, groups * rows]``: column ``g * rows + c`` of partition ``p`` is the
    scale of grid row ``c`` at the block partition ``p`` holds in K group ``g``, ``g * r + p // (128 / r)``.

    ``scale`` is the fp32 HBM grid: ``rows`` rows ``row_stride`` elements apart, each holding the
    ``blocks`` contraction blocks contiguously from ``offset``. The rows load as one ``[rows, blocks]``
    tile in a few contiguous runs and transpose on the Vector engine (exact) into a 4 KiB HBM scratch,
    from which each block's row is broadcast to the partitions that hold that block: a gather straight
    from the grid would move every scale as its own 4-byte descriptor, ~10^4 per layer on the queues
    the attention shares. One broadcast covers the same partition range of every group, so a table
    takes ``r`` of them rather than one per block: at 2 nodes the 80 per layer held program 1's
    prefetch queue ~50 us past the attention exit.

    ``anchor``, a ``[1, 1]`` tile, holds the chain until it is written. Nothing else orders the chain,
    so the scheduler hoists it into the attention exit, and on the in-order queue that carries it each
    wait between its steps also holds the exit's own DMAs.
    """
    r = _group_rows(blocks)
    per_block = _P // r
    groups = blocks // r
    kernel_assert(rows <= 32 and blocks <= 32, "a scale grid tile transposes as one 32 x 32 block")
    grid = nl.ndarray((rows, blocks), dtype=nl.float32, buffer=nl.sbuf)
    _hold_until(grid[0:1, 0:1], anchor)
    nisa.dma_copy(dst=grid, src=scale.ap(pattern=[[row_stride, rows], [1, blocks]], offset=offset), **dma)
    grid_t = nl.ndarray((blocks, rows), dtype=nl.float32, buffer=nl.sbuf)
    nisa.nc_transpose(dst=grid_t, data=grid, engine=nisa.vector_engine)
    grid_t_hbm = nl.ndarray((blocks, rows), dtype=nl.float32, buffer=nl.private_hbm, name=unique_name("d2l_scales_t"))
    nisa.dma_copy(dst=grid_t_hbm, src=grid_t, **dma)
    table = nl.ndarray((_P, groups, rows), dtype=nl.float32, buffer=nl.sbuf)
    for a in range(r):
        # Partitions [a * per_block, (a + 1) * per_block) hold block g * r + a of every group g.
        nisa.dma_copy(
            dst=table[a * per_block : (a + 1) * per_block, 0:groups, 0:rows],
            src=grid_t_hbm.ap(pattern=[[0, per_block], [r * rows, groups], [1, rows]], offset=a * rows),
            **dma,
        )
    return table.reshape((_P, groups * rows))


def load_scales_lnc2(
    gate_up_scale: nl.NkiTensor, down_scale: nl.NkiTensor, hidden: int, dma: dict, anchor: nl.NkiTensor | None = None
) -> list:
    """This program's per-sub-expert ``(gate/up, down)`` scale tables.

    ``gate_up_scale`` is ``[E, 2, I/128, H/128]`` and ``down_scale`` ``[E, H/128, I/128]``, the
    checkpoint's orientation (output block, then contraction block). Gate/up table rows are
    ``gate_or_up * I/128 + i_block``; down table rows are this program's hidden blocks. ``anchor``
    holds every table's load (:func:`_load_scale_table`).
    """
    pid = nl.program_id(0)
    experts, _, i_blocks, h_blocks = gate_up_scale.shape
    lane_blocks = hidden // 2 // _P
    tables = []
    for e in range(experts):
        gate_up = _load_scale_table(
            gate_up_scale,
            rows=2 * i_blocks,
            row_stride=h_blocks,
            offset=e * 2 * i_blocks * h_blocks + pid * lane_blocks,
            blocks=lane_blocks,
            dma=dma,
            anchor=anchor,
        )
        down = _load_scale_table(
            down_scale,
            rows=lane_blocks,
            row_stride=i_blocks,
            offset=(e * h_blocks + pid * lane_blocks) * i_blocks,
            blocks=i_blocks,
            dma=dma,
            anchor=anchor,
        )
        tables.append((gate_up, down))
    return tables


def _anchored(table: nl.NkiTensor, x_t: nl.NkiTensor) -> nl.NkiTensor:
    """``table`` plus zero from ``x_t``: the same values, readable only once ``x_t`` is."""
    zero = nl.ndarray((_P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=zero, data=x_t[0:_P, 0, 0:1], op0=nl.multiply, operand0=0.0)
    out = nl.ndarray(table.shape, dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=out, data=table, op0=nl.add, operand0=zero)
    return out


def _gate_up_width(gate_up: nl.NkiTensor) -> int:
    return min(gate_up.shape[-1], _N)


def _load_gate_up_chunk(gate_up, e: int, j: int, dma: dict, anchor: nl.NkiTensor | None = None) -> list:
    """Sub-expert ``e``'s FP8 gate and up columns ``[j * w, (j + 1) * w)`` over this program's hidden half."""
    pid = nl.program_id(0)
    _, H, _, I = gate_up.shape
    lane = H // 2
    width = _gate_up_width(gate_up)
    return [
        _load_k_major(
            gate_up,
            row0=(e * H + pid * lane),
            row_stride=2 * I,
            col0=gate_or_up * I + j * width,
            blocks=lane // _P,
            width=width,
            dma=dma,
            anchor=anchor,
        )
        for gate_or_up in range(2)
    ]


def _dequantize_gate_up(chunk: list, gate_up: nl.NkiTensor, table: nl.NkiTensor, j: int, dequant: _Dequant) -> list:
    """Chunk ``j``'s FP8 gate and up tiles times their block scales, as bf16."""
    i_blocks = gate_up.shape[-1] // _P
    width = _gate_up_width(gate_up)
    return [
        _dequantize(tile, table, lambda g, q, gu=gu: (2 * g + gu) * i_blocks + j * width // _P + q, dequant)
        for gu, tile in enumerate(chunk)
    ]


def prefetch_expert_lnc2(
    gate_up: nl.NkiTensor,
    gate_up_scale: nl.NkiTensor,
    down_scale: nl.NkiTensor,
    anchor: nl.NkiTensor | None = None,
    chunks: int = _PREFETCH_CHUNKS,
) -> tuple:
    """Issue the scale tables and the first ``chunks`` gate/up weight chunks, in FP8, ahead of the rows.

    None of it depends on the rows, so a caller issues it at the head of its MoE layer, to land while
    the router and the dispatch collectives run. Their dequantization stays in the pass: hoisted there, it competed with the attention for the
    Scalar and Vector engines. ``anchor`` holds every load (:func:`_load_scale_table`).
    Pass the result to :func:`expert_lnc2`.
    """
    tables = load_scales_lnc2(gate_up_scale, down_scale, gate_up.shape[1], _PREFETCH_DMA, anchor)
    per_expert = gate_up.shape[-1] // _gate_up_width(gate_up)
    units = [(e, j) for e in range(gate_up.shape[0]) for j in range(per_expert)][:chunks]
    return tables, [_load_gate_up_chunk(gate_up, e, j, _PREFETCH_DMA, anchor) for e, j in units]


def expert_lnc2(
    rows: nl.NkiTensor,
    affinities: nl.NkiTensor | None,
    gate_up: nl.NkiTensor,
    gate_up_scale: nl.NkiTensor,
    down: nl.NkiTensor,
    down_scale: nl.NkiTensor,
    prefetched: tuple | None = None,
    weight_dma: dict | None = None,
    scale_anchor: nl.NkiTensor | None = None,
    weight_anchor: nl.NkiTensor | None = None,
) -> nl.NkiTensor:
    """This program's output half of ``E`` experts over the rows in ``rows``.

    Args:
        rows (nl.NkiTensor): [M, H/2] bf16 SBUF, M <= 128, this program's hidden half of the rows.
        affinities (nl.NkiTensor): The rows' [M, E] fp32 affinities to the ``E`` routed experts (0 for
            none), or None for the unweighted sub-experts of one expert (the shared one).
        gate_up (nl.NkiTensor): [E, H, 2, I] E4M3 block-quantized fused gate/up payload.
        gate_up_scale (nl.NkiTensor): [E, 2, I/128, H/128] fp32 block scales.
        down (nl.NkiTensor): [E, I, H] E4M3 block-quantized down payload.
        down_scale (nl.NkiTensor): [E, H/128, I/128] fp32 block scales.
        prefetched (tuple): :func:`prefetch_expert_lnc2`'s result, or None to load everything here.
        weight_dma (dict): DMA arguments of the streamed weight loads; :data:`LOOP_WEIGHT_DMA` in a runtime
            loop body. None is the static descriptors.
        scale_anchor (nl.NkiTensor): Without ``prefetched``, a ``[1, 1]`` tile that holds the scale
            tables' loads (:func:`_load_scale_table`).
        weight_anchor (nl.NkiTensor): For the unweighted sub-experts, a ``[1, 1]`` tile that holds the
            weight loads. Nothing else orders them, so the scheduler issues them into the attention exit,
            whose own output DMAs then wait behind them on the queues.

    Returns:
        nl.NkiTensor: This program's [M, H/2] bf16 output half, summed over the ``E`` experts.
    """
    h_blocks = gate_up.shape[1] // 2 // _P
    x_t = _transpose_k_major(rows, h_blocks)
    return _expert_k_major_lnc2(
        x_t, affinities, gate_up, gate_up_scale, down, down_scale, prefetched, weight_dma, scale_anchor, weight_anchor
    )


def _expert_k_major_lnc2(
    x_t: nl.NkiTensor,
    affinities: nl.NkiTensor | None,
    gate_up: nl.NkiTensor,
    gate_up_scale: nl.NkiTensor,
    down: nl.NkiTensor,
    down_scale: nl.NkiTensor,
    prefetched: tuple | None = None,
    weight_dma: dict | None = None,
    scale_anchor: nl.NkiTensor | None = None,
    weight_anchor: nl.NkiTensor | None = None,
) -> nl.NkiTensor:
    """:func:`expert_lnc2` on rows already in the K layout: ``x_t`` is ``[128, H/256, M]``."""
    pid = nl.program_id(0)
    experts, H, _, I = gate_up.shape
    m = x_t.shape[2]
    lane = H // 2
    i_blocks = I // _P
    width = _gate_up_width(gate_up)
    kernel_assert(
        m <= _P and H % (2 * _P) == 0 and I % _P == 0 and I % width == 0 and lane % _N == 0,
        "unsupported block-FP8 expert shape",
    )
    dequant = _Dequant(_ROUTED_DEQUANT_ENGINES if affinities is not None else _DEQUANT_ENGINES)
    dma = weight_dma if weight_dma is not None else _WEIGHT_DMA
    if prefetched is None:
        prefetched = (load_scales_lnc2(gate_up_scale, down_scale, H, dma, scale_anchor), [])
    tables, early = prefetched
    # Nothing in the dequantization depends on the rows, so the scheduler would hoist it into the
    # attention ahead of the dispatch, where its Scalar and Vector work slowed the attention by ~100 us
    # a layer. Adding zero from the rows ties every scale table, and with it every dequantization, to them.
    tables = [tuple(_anchored(table, x_t) for table in pair) for pair in tables]
    if affinities is not None:
        return _routed_pipelined_lnc2(x_t, affinities, gate_up, down, tables, early, dma, dequant)

    # ---- gate/up over this program's hidden half, pipelined by intermediate chunk ----
    # Chunk j is gate columns [j * w, (j + 1) * w) and the same up columns: as soon as both are
    # evicted, the chunk's partial is exchanged with the peer program, summed and activated, while the
    # Tensor Engine runs the next chunk.
    acts = []
    for e in range(experts):
        act = nl.ndarray((m, I), dtype=nl.bfloat16, buffer=nl.sbuf)
        for j in range(I // width):
            k = e * (I // width) + j
            raw = early[k] if k < len(early) else _load_gate_up_chunk(gate_up, e, j, dma, weight_anchor)
            chunk = _dequantize_gate_up(raw, gate_up, tables[e][0], j, dequant)
            part = nl.ndarray((m, 2 * width), dtype=nl.bfloat16, buffer=nl.sbuf)
            for gate_or_up in range(2):
                ps = nl.ndarray((m, width), dtype=nl.float32, buffer=nl.psum)
                for s in range(lane // _P):
                    nisa.nc_matmul(
                        dst=ps,
                        stationary=x_t[0:_P, s, 0:m],
                        moving=_k_slice(chunk[gate_or_up], s, width),
                        accumulate=s > 0,
                    )
                nisa.tensor_copy(dst=part[0:m, gate_or_up * width : (gate_or_up + 1) * width], src=ps)
            peer = nl.ndarray((m, 2 * width), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.sendrecv(
                src=part,
                dst=peer,
                send_to_rank=1 - pid,
                recv_from_rank=1 - pid,
                pipe_id=_GATE_UP_EXCHANGE_PIPE_ID,
            )
            gu = nl.ndarray((m, 2 * width), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=gu, data1=part, data2=peer, op=nl.add)
            gate = nl.ndarray((m, width), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=gate, op=nl.silu, data=gu[0:m, 0:width])
            nisa.tensor_tensor(
                dst=act[0:m, j * width : (j + 1) * width],
                data1=gate,
                data2=gu[0:m, width : 2 * width],
                op=nl.multiply,
            )
        acts.append(_transpose_k_major(act, i_blocks))

    # ---- down over the full intermediate for this program's hidden half; sub-experts sum in PSUM ----
    out = nl.ndarray((m, lane), dtype=nl.bfloat16, buffer=nl.sbuf)
    for n in range(lane // _N):
        weights = []
        for e in range(experts):
            tile = _load_k_major(
                down,
                row0=e * I,
                row_stride=H,
                col0=pid * lane + n * _N,
                blocks=i_blocks,
                width=_N,
                dma=dma,
                anchor=weight_anchor,
            )
            weights.append(_dequantize(tile, tables[e][1], lambda g, q: g * (lane // _P) + n * _N // _P + q, dequant))
        steps = [(e, s) for e in range(experts) for s in range(i_blocks)]
        ps = nl.ndarray((m, _N), dtype=nl.float32, buffer=nl.psum)
        for i, (e, s) in enumerate(steps):
            nisa.nc_matmul(
                dst=ps,
                stationary=acts[e][0:_P, s, 0:m],
                moving=_k_slice(weights[e], s, _N),
                accumulate=i > 0,
            )
        nisa.tensor_copy(dst=out[0:m, n * _N : (n + 1) * _N], src=ps)
    return out


def _routed_pipelined_lnc2(
    x_t: nl.NkiTensor,
    affinities: nl.NkiTensor,
    gate_up: nl.NkiTensor,
    down: nl.NkiTensor,
    tables: list,
    early: list,
    dma: dict,
    dequant,
) -> nl.NkiTensor:
    """The routed pass of :func:`_expert_k_major_lnc2`, emitted software-pipelined.

    Vector and Scalar run their queues in order. In program order a chunk's dequantization would sit
    behind the previous chunk's post-exchange add and SiLU, which wait for the peer program's partial, so
    the Tensor Engine would idle for the exchange every chunk and again at each expert and down boundary
    (-1.3 ms a round at 8 users per node, 1M). Here
    chunk ``k + 1``'s dequantization is emitted ahead of chunk ``k``'s casts, chunk ``k``'s add, SiLU and
    multiply one chunk later, and an expert's activation transposes one chunk after that. Down runs one
    expert's chunks after another, each step's dequantization ahead of the previous step's weighting.
    Every PSUM sum accumulates in program order, and each output chunk adds its experts' weighted sums
    in expert order, so the result is bit-identical to the unpipelined pass.
    """
    pid = nl.program_id(0)
    experts, H, _, I = gate_up.shape
    m = x_t.shape[2]
    lane = H // 2
    i_blocks = I // _P
    width = _gate_up_width(gate_up)
    units = [(e, j) for e in range(experts) for j in range(I // width)]

    def load_unit(k):
        e, j = units[k]
        return early[k] if k < len(early) else _load_gate_up_chunk(gate_up, e, j, dma)

    def dequant_half(k, raw, gate_or_up):
        e, j = units[k]
        column = lambda g, q, gu=gate_or_up: (2 * g + gu) * i_blocks + j * width // _P + q  # noqa: E731
        return _dequantize(raw[gate_or_up], tables[e][0], column, dequant)

    def dequant_down(e, n):
        tile = _load_k_major(
            down, row0=e * I, row_stride=H, col0=pid * lane + n * _N, blocks=i_blocks, width=_N, dma=dma
        )
        return _dequantize(tile, tables[e][1], lambda g, q: g * (lane // _P) + n * _N // _P + q, dequant)

    act = [nl.ndarray((m, I), dtype=nl.bfloat16, buffer=nl.sbuf) for _ in range(experts)]
    acts = [None] * experts

    def post(k, part, peer):
        e, j = units[k]
        gu = nl.ndarray((m, 2 * width), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=gu, data1=part, data2=peer, op=nl.add)
        gate = nl.ndarray((m, width), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=gate, op=nl.silu, data=gu[0:m, 0:width])
        nisa.tensor_tensor(
            dst=act[e][0:m, j * width : (j + 1) * width],
            data1=gate,
            data2=gu[0:m, width : 2 * width],
            op=nl.multiply,
        )

    def transpose_expert(e):
        acts[e] = _transpose_k_major(act[e], i_blocks)

    raw = load_unit(0)
    current = [dequant_half(0, raw, 0), dequant_half(0, raw, 1)]
    down_next = None
    pending = []  # (unit, part, peer), oldest first: each posts _POST_LAG units after its exchange goes out
    complete = []  # experts whose activations are written, transposed one chunk later
    for k, (e, j) in enumerate(units):
        raw_next = load_unit(k + 1) if k + 1 < len(units) else None
        upcoming = [None, None]
        part = nl.ndarray((m, 2 * width), dtype=nl.bfloat16, buffer=nl.sbuf)
        for gate_or_up in range(2):
            ps = nl.ndarray((m, width), dtype=nl.float32, buffer=nl.psum)
            for s in range(lane // _P):
                nisa.nc_matmul(
                    dst=ps,
                    stationary=x_t[0:_P, s, 0:m],
                    moving=_k_slice(current[gate_or_up], s, width),
                    accumulate=s > 0,
                )
            if raw_next is not None:
                upcoming[gate_or_up] = dequant_half(k + 1, raw_next, gate_or_up)
            elif gate_or_up == 0:
                down_next = dequant_down(0, 0)
            nisa.tensor_copy(dst=part[0:m, gate_or_up * width : (gate_or_up + 1) * width], src=ps)
        peer = nl.ndarray((m, 2 * width), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.sendrecv(
            src=part,
            dst=peer,
            send_to_rank=1 - pid,
            recv_from_rank=1 - pid,
            pipe_id=_GATE_UP_EXCHANGE_PIPE_ID,
        )
        for done in complete:
            transpose_expert(done)
        complete = []
        if len(pending) == _POST_LAG:
            k0, part0, peer0 = pending.pop(0)
            post(k0, part0, peer0)
            if units[k0][1] == I // width - 1:
                complete.append(units[k0][0])
        pending.append((k, part, peer))
        current = upcoming
    for done in complete:
        transpose_expert(done)

    def flush_posts():
        while pending:
            post(*pending.pop(0))

    # ---- down, one expert's chunks after another: the PE runs the first experts' sums while the last
    # one's activations finish (its last exchange, SiLU and transposes trail its last gate/up chunk by
    # ~10 us). Each output chunk's affinity-weighted sum still adds the experts in order. ----
    n_chunks = lane // _N
    steps = [(e, n) for e in range(experts) for n in range(n_chunks)]
    out = nl.ndarray((m, lane), dtype=nl.bfloat16, buffer=nl.sbuf)
    weighted = [None] * n_chunks
    for idx, (e, n) in enumerate(steps):
        if idx == _DOWN_POST_LEAD:
            flush_posts()
        weights = down_next
        if acts[e] is None:
            flush_posts()
            transpose_expert(e)
        ps = nl.ndarray((m, _N), dtype=nl.float32, buffer=nl.psum)
        for s in range(i_blocks):
            nisa.nc_matmul(
                dst=ps,
                stationary=acts[e][0:_P, s, 0:m],
                moving=_k_slice(weights, s, _N),
                accumulate=s > 0,
            )
        if idx + 1 < len(steps):
            down_next = dequant_down(*steps[idx + 1])
        last = e == experts - 1
        dst = out[0:m, n * _N : (n + 1) * _N] if last else nl.ndarray((m, _N), dtype=nl.float32, buffer=nl.sbuf)
        affinity = affinities[0:m, e : e + 1]
        if weighted[n] is None:
            nisa.tensor_scalar(dst=dst, data=ps, op0=nl.multiply, operand0=affinity, engine=nisa.vector_engine)
        else:
            nisa.scalar_tensor_tensor(
                dst=dst, data=ps, op0=nl.multiply, operand0=affinity, op1=nl.add, operand1=weighted[n]
            )
        weighted[n] = dst
    return out
