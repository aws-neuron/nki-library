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
Resolve GLOBAL selected key positions to LOCAL paged-cache rows, and gather them.

The selector runs before this kernel and picks the top-k over the WHOLE context, so the positions
arriving here are global. Under context parallelism this rank physically holds only every
``cp_degree``'th logical block, so most of those positions are not resident. This module turns a
global position into a local cache row, and marks the slots this rank cannot serve:

* the ROW is a real in-range one (a neighbouring owned block's for a non-resident slot, an
  iota-spread row for an empty one), so the gather always moves real, FINITE bytes, and
* the KEY POSITION is replaced by a huge sentinel, so the attention core's existing causal mask
  drops that slot's score to -MASK_BOUND and the row it fetched multiplies by exactly zero.

The position sentinel is what makes it correct; the row choice only makes it finite (and spreads it). Skipping the transfer
instead -- which would move no bytes for the ~7/8 of slots a CP rank does not own -- leaves the
destination UNTOUCHED, and the context matmul reads that tile directly as its moving operand where
``0 * NaN`` is NaN. See the clamp in _resolve_local_rows for the hardware measurement.
"""

import nki.isa as nisa
import nki.language as nl

from ...utils.kernel_assert import kernel_assert
from .mla_decode_constants import NON_RESIDENT_POS, P_MAX, MlaDecodeShape

_BLOCK_TABLE_RESIDENT_BUDGET = 4096
"""Max int32 columns of block table to hold resident per partition, which bounds the seq grouping."""

_HWDGE_2D_PDIM = 16
"""
Partition dim a hardware-DGE dma_transpose requires of a 2-D source, exactly.

nki only verifies this when ``dge_mode`` is passed explicitly; with the default the check is
skipped, an illegal shape is lowered to hwdge anyway, and the result is silently wrong.
"""

_DGE_DST_ALIGN_BYTES = 32
"""
Destination alignment a DGE crossbar transpose requires, per destination group.

Nothing in nki validates this. A violation surfaces as an opaque backend "exit code 70", so it is
easy to misread as an unrelated compiler problem. For a dst tile whose innermost extent is ``inner``
elements of a 2-byte dtype, consecutive groups start ``inner * 2`` bytes apart, so the rule is
``inner * 2 % 32 == 0``.
"""

_SPREAD_BIG = 1 << 23
"""Pushes an EMPTY slot's row below every real one in the spread select of _resolve_local_rows; the
cache must hold fewer rows than this so ``cache_row - _SPREAD_BIG`` stays exact through fp32."""


def build_prior_index(
    gather_indices: nl.NkiTensor,
    block_table: nl.NkiTensor,
    mla: MlaDecodeShape,
    current_positions: nl.NkiTensor,
    pos_offset: nl.NkiTensor = None,
    positions_km: nl.NkiTensor = None,
    tok_start: int = 0,
    tok_count: int = -1,
) -> tuple[nl.NkiTensor, nl.NkiTensor, nl.NkiTensor]:
    """
    Resolve a window of query tokens' selected global positions to local cache rows, key-major.

    Args:
        gather_indices (nl.NkiTensor): [num_seqs, spec, num_prior] int32 @ HBM, GLOBAL absolute
            positions chosen by the selector, one row per (sequence, speculative token) -- the
            reference's own [B, S, topk] shape. A negative entry means "not selected".
        block_table (nl.NkiTensor): [num_seqs, max_blocks] int32 @ HBM, this rank's LOCAL table:
            entry ``[s, i]`` is the physical block holding the sequence's ``i``'th LOCAL logical
            block, or negative if unallocated.
        mla (MlaDecodeShape): Shapes, plus the CP degree and this rank's index within its CP group.
        pos_offset (nl.NkiTensor): [1, 1] int32 @ HBM, or None. Added to every NON-NEGATIVE position
            before anything reads it (a -1 slot stays -1). This is the per-rank shift a caller would
            otherwise apply to ``gather_indices`` in a separate pass; folding it here keeps that pass
            off the selection's critical path.
        positions_km (nl.NkiTensor): [num_seqs * P_MAX, spec * num_prior_tiles] int32 @ HBM, or None.
            The SAME selection as ``gather_indices`` already key-major, one ``[P_MAX, spec, tiles]``
            block per sequence, as ``indexer_topk_merge(..., publish_key_major=True)`` emits it. When
            given, the positions load with one CONTIGUOUS DMA per sequence and ``gather_indices`` is
            not read (it still sizes the shapes). Its slot order may be any fixed permutation of
            ``gather_indices``'s: the tables below are consistent with each other by construction and
            every consumer treats the slots as an unordered set.
        current_positions (nl.NkiTensor): [num_tokens] int32 @ HBM, the query positions. Selected
            positions from this speculative step get the non-resident key-position sentinel and keep
            an in-range gather row, which the score mask drops. The caller supplies those rows from
            SBUF instead.
        tok_start (int): First query token to resolve.
        tok_count (int): Query tokens to resolve, or -1 for the rest of the step. The window must
            cover whole sequences or lie inside one sequence: a sequence's block-table row and base
            position are per sequence, and the iotas that address them can ramp but not divide. It
            lets the two programs of an LNC2 launch each resolve the tokens they score, since the
            snake build costs two DMA transposes per token and would otherwise run on both.

    Returns:
        Every table's token axis is WINDOW-LOCAL: row ``t`` holds global token ``tok_start + t``.

        snake_rows (nl.NkiTensor): [P_MAX, tok_count, num_prior_tiles] uint32 @ SBUF, local cache rows
            permuted into the order a batched indirect gather consumes them.
        key_pos_f (nl.NkiTensor): [P_MAX, tok_count, num_prior_tiles] fp32 @ SBUF, the absolute
            position of the key the gather places at ``[p, t]``, or NON_RESIDENT_POS. Partition-major,
            which is the layout the core's mask consumes, so the mask needs no transpose of its own.
        current_sib_i (nl.NkiTensor): [P_MAX, tok_count, num_prior_tiles] int32 @ SBUF, the
            current-step sibling index of the key at ``[p, t]`` or -1. This is the by-product of the sentinel
            classification, kept so the caller need not re-read ``gather_indices`` to recover it --
            ``key_pos_f`` cannot serve, because the sentinel it writes erases exactly this.
    """
    num_prior = mla.num_prior
    spec = mla.spec
    n_tiles = mla.num_prior_tiles
    if tok_count < 0:
        tok_count = mla.num_tokens - tok_start
    kernel_assert(
        0 <= tok_start and 0 < tok_count and tok_start + tok_count <= mla.num_tokens,
        f"token window [{tok_start}, {tok_start + tok_count}) must lie inside [0, {mla.num_tokens})",
    )
    # The window as (sequences) x (speculative tokens of each): whole sequences, or a run of one
    # sequence's speculative tokens.
    seq_lo, spec_lo = divmod(tok_start, spec)
    whole_seqs, spec_rem = divmod(tok_count, spec)
    if spec_lo == 0 and spec_rem == 0:
        num_seqs, spec_start, spec_count = whole_seqs, 0, spec
    else:
        kernel_assert(
            seq_lo == (tok_start + tok_count - 1) // spec,
            f"token window [{tok_start}, {tok_start + tok_count}) must cover whole sequences or lie inside "
            f"one sequence; spec={spec}",
        )
        num_seqs, spec_start, spec_count = 1, spec_lo, tok_count
    num_tokens = tok_count
    # Each pass holds seq_group sequences' block tables resident on every partition at once. The
    # group is counted in SEQUENCES, not tokens, because a block table row is per sequence and the
    # iota that addresses it can ramp but cannot divide -- so all of a sequence's speculative
    # siblings have to resolve in the same pass.
    seq_group = max(1, min(num_seqs, _BLOCK_TABLE_RESIDENT_BUDGET // mla.max_blocks))

    rows_i32 = nl.ndarray((P_MAX, num_seqs, spec_count, n_tiles), dtype=nl.int32, buffer=nl.sbuf)
    key_pos_f = nl.ndarray((P_MAX, num_seqs, spec_count, n_tiles), dtype=nl.float32, buffer=nl.sbuf)
    current_sib_i = nl.ndarray((P_MAX, num_seqs, spec_count, n_tiles), dtype=nl.int32, buffer=nl.sbuf)
    for seq_start in range(0, num_seqs, seq_group):
        seq_count = min(seq_group, num_seqs - seq_start)
        group_rows, group_pos, group_sib = _resolve_local_rows(
            gather_indices,
            block_table,
            mla,
            seq_lo + seq_start,
            seq_count,
            current_positions,
            pos_offset,
            positions_km,
            spec_start,
            spec_count,
        )
        nisa.tensor_copy(
            dst=rows_i32[0:P_MAX, seq_start : seq_start + seq_count, 0:spec_count, 0:n_tiles],
            src=group_rows[0:P_MAX, 0:seq_count, 0:spec_count, 0:n_tiles],
        )
        nisa.tensor_copy(
            dst=key_pos_f[0:P_MAX, seq_start : seq_start + seq_count, 0:spec_count, 0:n_tiles],
            src=group_pos[0:P_MAX, 0:seq_count, 0:spec_count, 0:n_tiles],
        )
        nisa.tensor_copy(
            dst=current_sib_i[0:P_MAX, seq_start : seq_start + seq_count, 0:spec_count, 0:n_tiles],
            src=group_sib[0:P_MAX, 0:seq_count, 0:spec_count, 0:n_tiles],
        )
    # (seq, spec) is the flat query-token axis from here on; the core indexes by token.
    rows_i32 = rows_i32.reshape((P_MAX, num_tokens, n_tiles))
    key_pos_f = key_pos_f.reshape((P_MAX, num_tokens, n_tiles))
    current_sib_i = current_sib_i.reshape((P_MAX, num_tokens, n_tiles))

    """
    SNAKE TABLE: the batched gather's index, built with a hardware transpose.

    The batched indirect gather consumes a 2-D vector_offset that the hardware flattens
    COLUMN-major while the SBUF destination is walked ROW-major, so the table must be pre-permuted:
    ``snake[p, t, i] == rows_flat[t * P_MAX * n_tiles + i * P_MAX + p]``. That is the flat
    [n_tiles, P_MAX] -> [P_MAX, n_tiles] transpose of each query token's index block.

    Staging is uint16 because nisa.dma_transpose requires a 2-byte dtype, and a cache row index does
    NOT fit in 16 bits at long context: 128K over CP8 with 16 sequences is 262,144 local rows. So the
    index is split into high and low halves, each transposed on its own, and recombined afterwards.
    That keeps the hardware transpose (the alternative is an HBM round-trip whose read-back scatters
    4 bytes per partition) at the cost of doubling the transpose count.

    A tempting shortcut does NOT work here: letting a negative index wrap to a large unsigned value.
    A dtype-changing tensor_copy goes through an fp32 intermediate whose integer cast SATURATES
    rather than wraps, so -1 becomes 0 -- physical cache row 0, whose live KV would then be gathered
    and scored. Every sentinel below is therefore written as an explicit positive value.
    """
    block = P_MAX * n_tiles
    snake_rows = nl.ndarray((P_MAX, num_tokens, n_tiles), dtype=nl.uint32, buffer=nl.sbuf)

    # TWO independent DGE rules must hold:
    #   (a) hwdge 2-D src: src.shape[0] == 16, so one transpose covers 16 / n_tiles tokens' blocks
    #   (b) DGE dst 32-byte alignment: each transpose's destination slice starts at a multiple of
    #       16 uint16 = 32 bytes, which (a) gives as long as n_tiles divides 16.
    # (b) has no trace-time check anywhere in nki, so it is asserted separately: a future edit that
    # relaxes (a) must not be able to break (b) silently.
    toks_per_transpose = _HWDGE_2D_PDIM // n_tiles if _HWDGE_2D_PDIM % n_tiles == 0 else 0
    if toks_per_transpose and num_tokens % toks_per_transpose == 0:
        kernel_assert(
            (toks_per_transpose * n_tiles * 2) % _DGE_DST_ALIGN_BYTES == 0,
            f"DGE transpose dst must be {_DGE_DST_ALIGN_BYTES}-byte aligned, but each transpose's slice "
            f"is {toks_per_transpose * n_tiles * 2} B (n_tiles={n_tiles} uint16)",
        )
        half_sb = []
        for half in range(2):
            # low half = row & 0xFFFF, high half = row >> 16. Both are nonnegative by construction:
            # every row this point sees has already been forced to [0, oob_row].
            part_i32 = nl.ndarray((P_MAX, num_tokens, n_tiles), dtype=nl.int32, buffer=nl.sbuf)
            if half == 0:
                nisa.tensor_scalar(
                    part_i32[0:P_MAX, 0:num_tokens, 0:n_tiles],
                    rows_i32[0:P_MAX, 0:num_tokens, 0:n_tiles],
                    op0=nl.bitwise_and,
                    operand0=0xFFFF,
                )
            else:
                nisa.tensor_scalar(
                    part_i32[0:P_MAX, 0:num_tokens, 0:n_tiles],
                    rows_i32[0:P_MAX, 0:num_tokens, 0:n_tiles],
                    op0=nl.right_shift,
                    operand0=16,
                )
            part_u16 = nl.ndarray((P_MAX, num_tokens, n_tiles), dtype=nl.uint16, buffer=nl.sbuf)
            nisa.tensor_copy(
                dst=part_u16[0:P_MAX, 0:num_tokens, 0:n_tiles],
                src=part_i32[0:P_MAX, 0:num_tokens, 0:n_tiles],
            )
            snake_hbm = nl.ndarray((num_tokens, n_tiles, P_MAX), dtype=nl.uint16, buffer=nl.private_hbm)
            nisa.dma_copy(
                dst=snake_hbm.reshape((num_tokens * block,)).ap(
                    pattern=[[n_tiles, P_MAX], [block, num_tokens], [1, n_tiles]], offset=0
                ),
                src=part_u16[0:P_MAX, 0:num_tokens, 0:n_tiles],
            )
            out_u16 = nl.ndarray((P_MAX, num_tokens, n_tiles), dtype=nl.uint16, buffer=nl.sbuf)
            out_flat = out_u16.reshape((P_MAX, num_tokens * n_tiles))
            snake_flat = snake_hbm.reshape((num_tokens * n_tiles, P_MAX))
            for c0 in range(0, num_tokens * n_tiles, _HWDGE_2D_PDIM):
                nisa.dma_transpose(
                    dst=out_flat[0:P_MAX, c0 : c0 + _HWDGE_2D_PDIM],
                    src=snake_flat[c0 : c0 + _HWDGE_2D_PDIM, 0:P_MAX],
                    dge_mode=nisa.dge_mode.hwdge,
                )
            out_i32 = nl.ndarray((P_MAX, num_tokens, n_tiles), dtype=nl.int32, buffer=nl.sbuf)
            nisa.tensor_copy(
                dst=out_i32[0:P_MAX, 0:num_tokens, 0:n_tiles],
                src=out_u16[0:P_MAX, 0:num_tokens, 0:n_tiles],
            )
            half_sb.append(out_i32)
        # recombine: row = high * 65536 + low
        combined = nl.ndarray((P_MAX, num_tokens, n_tiles), dtype=nl.int32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(
            dst=combined[0:P_MAX, 0:num_tokens, 0:n_tiles],
            data=half_sb[1][0:P_MAX, 0:num_tokens, 0:n_tiles],
            op0=nl.multiply,
            operand0=float(1 << 16),
            op1=nl.add,
            operand1=half_sb[0][0:P_MAX, 0:num_tokens, 0:n_tiles],
        )
        nisa.tensor_copy(
            dst=snake_rows[0:P_MAX, 0:num_tokens, 0:n_tiles],
            src=combined[0:P_MAX, 0:num_tokens, 0:n_tiles],
        )
    else:
        # Shape-agnostic fallback: stage int32 through HBM and read the permutation back. The
        # read-back scatters 4 bytes per partition, which is exactly what the fast path avoids, but
        # it is correct for any n_tiles.
        snake_hbm_i32 = nl.ndarray((num_tokens * block,), dtype=nl.int32, buffer=nl.private_hbm)
        nisa.dma_copy(
            dst=snake_hbm_i32.ap(pattern=[[n_tiles, P_MAX], [block, num_tokens], [1, n_tiles]], offset=0),
            src=rows_i32[0:P_MAX, 0:num_tokens, 0:n_tiles],
        )
        snake_i32 = nl.ndarray((P_MAX, num_tokens, n_tiles), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=snake_i32[0:P_MAX, 0:num_tokens, 0:n_tiles],
            src=snake_hbm_i32.ap(pattern=[[1, P_MAX], [block, num_tokens], [P_MAX, n_tiles]], offset=0),
        )
        nisa.tensor_copy(
            dst=snake_rows[0:P_MAX, 0:num_tokens, 0:n_tiles],
            src=snake_i32[0:P_MAX, 0:num_tokens, 0:n_tiles],
        )

    kernel_assert(num_prior == n_tiles * P_MAX, "num_prior must fill whole partition tiles")

    return snake_rows, key_pos_f, current_sib_i


def gather_prior_rows(
    rows_sb: nl.NkiTensor,
    slot: int,
    kv_cache: nl.NkiTensor,
    snake_rows: nl.NkiTensor,
    tok: int,
    mla: MlaDecodeShape,
) -> None:
    """
    Gather ONE QUERY TOKEN's selected prior rows into a caller-owned slot of ``rows_sb``.

    ONE batched indirect DMA moves all num_prior rows. The per-tile form this replaces issued
    num_prior_tiles separate DMAs, whose descriptor-issue overhead dominated the transfer.

    ``snake_rows`` MUST be the snake-permuted table: the hardware flattens the 2-D vector_offset
    COLUMN-major (partition fastest) while the SBUF destination is walked ROW-major per partition,
    and the snake permutation is exactly the pre-twist that cancels the mismatch. Passing the
    natural-order table instead lands key ``p * n_tiles + t`` where key ``t * P_MAX + p`` belongs.
    That failure is a PURE PERMUTATION of the key axis, and softmax plus the weighted sum are both
    permutation-invariant, so it stays IN RANGE and can pass a loose tolerance -- verify a change
    here by diffing against a known-good baseline, never by pass/fail.

    Every slot's row index is IN RANGE, including the non-resident ones, which are clamped to a real
    row that the score mask then discards. That is deliberate: skipping the transfer would leave the
    destination untouched, and the context matmul reads this tile directly as its moving operand
    where ``0 * NaN`` is NaN. See the clamp in _resolve_local_rows for the measurement.

    Args:
        rows_sb (nl.NkiTensor): [P_MAX, n_slots, num_key_tiles, kv_row_bytes] uint8 @ SBUF. MUTATED.
        slot (int): Which slot of ``rows_sb`` to fill.
        kv_cache (nl.NkiTensor): [num_blocks, 1, block_size, kv_row_bytes] uint8 @ HBM, this rank's
            local cache of PACKED rows.
        snake_rows (nl.NkiTensor): [P_MAX, num_tokens, num_prior_tiles] uint32 @ SBUF.
        tok (int): Which query token's selection to gather.
        mla (MlaDecodeShape): Shapes.
    """
    # The gather moves PACKED BYTES. Both sides are uint8, which the batched 2-D indirect form
    # requires -- it forbids any cast, so the row lands in SBUF in exactly the dtype it has in HBM.
    num_prior, kv_row = mla.num_prior, mla.kv_row_bytes
    n_tiles = mla.num_prior_tiles
    cache_rows = kv_cache.reshape((mla.num_cache_rows, kv_row))

    nisa.dma_copy(
        dst=rows_sb[0:P_MAX, slot, 0:n_tiles, 0:kv_row],
        src=cache_rows.ap(
            pattern=[[kv_row, num_prior], [1, kv_row]],
            offset=0,
            vector_offset=snake_rows[0:P_MAX, tok, 0:n_tiles],
            indirect_dim=0,
        ),
    )


def _resolve_local_rows(
    gather_indices: nl.NkiTensor,
    block_table: nl.NkiTensor,
    mla: MlaDecodeShape,
    seq_start: int,
    seq_count: int,
    current_positions: nl.NkiTensor,
    pos_offset: nl.NkiTensor = None,
    positions_km: nl.NkiTensor = None,
    spec_start: int = 0,
    spec_count: int = -1,
) -> tuple[nl.NkiTensor, nl.NkiTensor, nl.NkiTensor]:
    """
    Map a group of sequences' GLOBAL selected positions to local cache rows plus masked-out sentinels.

    Only speculative tokens ``[spec_start, spec_start + spec_count)`` of each sequence are resolved;
    ``spec_count`` of -1 means all of them.

    Returns ``(cache_row, key_pos, current_sib)``, all [P_MAX, seq_count, spec_count, num_prior_tiles]
    int32, key-major. ``current_sib`` is the slot's current-step sibling index or -1.
    """
    num_prior, block_size = mla.num_prior, mla.block_size
    max_blocks, block_shift = mla.max_blocks, mla.block_shift
    cp_degree, cp_rank = mla.cp_degree, mla.cp_rank
    cp_shift = _log2_int(cp_degree)
    n_tiles = mla.num_prior_tiles
    spec = mla.spec
    if spec_count < 0:
        spec_count = spec
    tok_count = seq_count * spec_count

    # ---- load this group's global positions, key-major ---- #
    pos = nl.ndarray((P_MAX, seq_count, spec_count, n_tiles), dtype=nl.int32, buffer=nl.sbuf)
    if positions_km is not None:
        # Already key-major, one [P_MAX, spec, n_tiles] block per sequence: a contiguous
        # spec_count * n_tiles run per partition per sequence.
        km = positions_km.reshape((mla.num_seqs, P_MAX, spec, n_tiles))
        for s in range(seq_count):
            nisa.dma_copy(
                dst=pos[0:P_MAX, s, 0:spec_count, 0:n_tiles],
                src=km[seq_start + s, 0:P_MAX, spec_start : spec_start + spec_count, 0:n_tiles],
            )
    else:
        # gather_indices is [num_seqs, spec, num_prior]. Key ``i * P_MAX + p`` lands on partition p:
        # a 4-byte read per partition per (token, tile).
        flat = gather_indices.reshape((mla.num_tokens * num_prior, 1))
        nisa.dma_copy(
            dst=pos[0:P_MAX, 0:seq_count, 0:spec_count, 0:n_tiles],
            src=flat.ap(
                pattern=[[1, P_MAX], [num_prior * spec, seq_count], [num_prior, spec_count], [P_MAX, n_tiles]],
                offset=(seq_start * spec + spec_start) * num_prior,
            ),
        )
    # Every op below is elementwise over the free axes, so they all work on the flat view.
    pos = pos.reshape((P_MAX, tok_count, n_tiles))

    if pos_offset is not None:
        # ---- the per-rank position shift, on LIVE slots only: pos += (pos >= 0) * offset ---- #
        # Folded here rather than as a pass over the token-major tensor before the load: it is two
        # Vector ops on the full 128-partition tile instead of an HBM round trip of the whole
        # selection plus ops on a T-partition one. A dead slot (-1) must stay -1, since every
        # validity test below reads it. This runs before anything else touches pos, so every
        # downstream table is bit-identical to being handed a pre-shifted gather_indices.
        # fp32 operand tile (tensor_scalar's per-partition operand dtype); the DMA converts the int32.
        off_sb = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=off_sb[0:P_MAX, 0:1], src=pos_offset[0:1, 0:1].broadcast(0, P_MAX), dge_mode=nisa.dge_mode.none
        )
        live = nl.ndarray((P_MAX, tok_count, n_tiles), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_scalar(
            live[0:P_MAX, 0:tok_count, 0:n_tiles],
            pos[0:P_MAX, 0:tok_count, 0:n_tiles],
            op0=nl.greater_equal,
            operand0=0,
        )
        nisa.tensor_scalar(
            live[0:P_MAX, 0:tok_count, 0:n_tiles],
            live[0:P_MAX, 0:tok_count, 0:n_tiles],
            op0=nl.multiply,
            operand0=off_sb[0:P_MAX, 0:1],
        )
        nisa.tensor_tensor(
            pos[0:P_MAX, 0:tok_count, 0:n_tiles],
            pos[0:P_MAX, 0:tok_count, 0:n_tiles],
            live[0:P_MAX, 0:tok_count, 0:n_tiles],
            nl.add,
        )

    # A sequence's current speculative rows occupy [base, base + spec). Replicate that base over
    # every selected slot belonging to the sequence, then classify current rows before any block
    # localization. This detects them from global positions and therefore also covers non-owning
    # and negative-slot cache-write rows safely.
    """
    The replication is split: the DMA reads ONE int32 per sequence, and the expansion over the
    spec and tile axes happens ON CHIP.

    A DMA access pattern with stride 0 on a FREE axis sets the innermost contiguous run to a
    single element, so the transfer cannot form large packets; on trn2 such a read dominates
    this kernel's DMA time. The seed read below keeps stride 0 only on the PARTITION axis, which
    is an ordinary replicated read (the block-table broadcast below uses the same shape), and the
    free axes become a stride-0 SBUF read that a compute engine does for free.

    The replicated value is the SEQUENCE's base, so the seed reads with stride ``spec`` and the
    spec axis is filled by the broadcast. Seeding ``seq_count * spec`` CONTIGUOUS positions
    instead would replicate each speculative token's OWN position and shift the window per token
    -- which no single-sequence shape can detect, because a one-sequence step has nothing to
    stride over, and a selection drawn from prior positions never reaches the window at all.
    """
    seed = nl.ndarray((P_MAX, seq_count), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=seed[0:P_MAX, 0:seq_count],
        src=current_positions.reshape((mla.num_tokens, 1)).ap(
            pattern=[[0, P_MAX], [spec, seq_count]],
            offset=seq_start * spec,
        ),
        dge_mode=nisa.dge_mode.none,
    )
    base = nl.ndarray((P_MAX, seq_count, spec_count, n_tiles), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(
        dst=base[0:P_MAX, 0:seq_count, 0:spec_count, 0:n_tiles],
        src=seed[0:P_MAX, 0:seq_count].reshape((P_MAX, seq_count, 1, 1)).broadcast(2, spec_count).broadcast(3, n_tiles),
    )
    base = base.reshape((P_MAX, tok_count, n_tiles))
    at_or_after = nl.ndarray((P_MAX, tok_count, n_tiles), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_tensor(
        dst=at_or_after[0:P_MAX, 0:tok_count, 0:n_tiles],
        data1=pos[0:P_MAX, 0:tok_count, 0:n_tiles],
        data2=base[0:P_MAX, 0:tok_count, 0:n_tiles],
        op=nl.greater_equal,
    )
    # ``pos - base`` is the slot's sibling index, so it is kept in its own tile rather than
    # overwritten by the range test. Returning it lets the caller answer "is sibling s selected"
    # with one compare against a constant, instead of re-reading gather_indices from HBM in the
    # [p, t] convention -- a read whose innermost stride is P_MAX, so it lands as one four-byte
    # descriptor per selected key.
    sib_idx = nl.ndarray((P_MAX, tok_count, n_tiles), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_tensor(
        dst=sib_idx[0:P_MAX, 0:tok_count, 0:n_tiles],
        data1=pos[0:P_MAX, 0:tok_count, 0:n_tiles],
        data2=base[0:P_MAX, 0:tok_count, 0:n_tiles],
        op=nl.subtract,
    )
    before_end = nl.ndarray((P_MAX, tok_count, n_tiles), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=before_end[0:P_MAX, 0:tok_count, 0:n_tiles],
        data=sib_idx[0:P_MAX, 0:tok_count, 0:n_tiles],
        op0=nl.less,
        operand0=spec,
    )
    current = nl.ndarray((P_MAX, tok_count, n_tiles), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_tensor(
        dst=current[0:P_MAX, 0:tok_count, 0:n_tiles],
        data1=at_or_after[0:P_MAX, 0:tok_count, 0:n_tiles],
        data2=before_end[0:P_MAX, 0:tok_count, 0:n_tiles],
        op=nl.multiply,
    )
    # ``current * (sib_idx + 1) - 1``: the sibling index on a current-step slot, -1 on every other
    # slot. -1 is a safe miss because a real sibling index is in [0, spec).
    current_sib = nl.ndarray((P_MAX, tok_count, n_tiles), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=current_sib[0:P_MAX, 0:tok_count, 0:n_tiles],
        data=sib_idx[0:P_MAX, 0:tok_count, 0:n_tiles],
        op0=nl.add,
        operand0=1,
    )
    nisa.tensor_tensor(
        dst=current_sib[0:P_MAX, 0:tok_count, 0:n_tiles],
        data1=current_sib[0:P_MAX, 0:tok_count, 0:n_tiles],
        data2=current[0:P_MAX, 0:tok_count, 0:n_tiles],
        op=nl.multiply,
    )
    nisa.tensor_scalar(
        dst=current_sib[0:P_MAX, 0:tok_count, 0:n_tiles],
        data=current_sib[0:P_MAX, 0:tok_count, 0:n_tiles],
        op0=nl.subtract,
        operand0=1,
    )

    # ---- global position -> global logical block, and the offset inside it ---- #
    block_g = nl.ndarray((P_MAX, tok_count, n_tiles), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        block_g[0:P_MAX, 0:tok_count, 0:n_tiles],
        pos[0:P_MAX, 0:tok_count, 0:n_tiles],
        op0=nl.right_shift,
        operand0=block_shift,
    )
    intra = nl.ndarray((P_MAX, tok_count, n_tiles), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        intra[0:P_MAX, 0:tok_count, 0:n_tiles],
        pos[0:P_MAX, 0:tok_count, 0:n_tiles],
        op0=nl.bitwise_and,
        operand0=block_size - 1,
    )

    """
    CP RESIDENCY. Blocks are dealt round-robin, so this rank owns global logical block g iff
    ``g % cp_degree == cp_rank``, and it stores that block at LOCAL logical index ``g / cp_degree``.

    Round-robin rather than a contiguous split, because the selector's choices are concentrated on
    recent positions: a contiguous split would put nearly every pick on the rank owning the newest
    chunk, so a fixed capacity would have to be sized for the whole top-k and the hot rank -- which
    sets the barrier -- would save nothing. A block spans block_size tokens while the recency skew
    varies over thousands, so adjacent blocks are near-equally likely and round-robin balances.

    Keeping the table LOCAL-width matters at long context: a global-width table would need
    ceil(global_context / block_size) columns resident on all P_MAX partitions, which collapses
    seq_group to 1 and turns the broadcast into tens of MB of SBUF writes.
    """
    owner = nl.ndarray((P_MAX, tok_count, n_tiles), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        owner[0:P_MAX, 0:tok_count, 0:n_tiles],
        block_g[0:P_MAX, 0:tok_count, 0:n_tiles],
        op0=nl.bitwise_and,
        operand0=cp_degree - 1,
    )
    block_l = nl.ndarray((P_MAX, tok_count, n_tiles), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        block_l[0:P_MAX, 0:tok_count, 0:n_tiles],
        block_g[0:P_MAX, 0:tok_count, 0:n_tiles],
        op0=nl.right_shift,
        operand0=cp_shift,
    )
    # Clamp the LOCAL slot into the table before the gather reads it. Out-of-window slots alias onto
    # the last column, which the residency and sign tests below then reject anyway.
    nisa.tensor_scalar(
        block_l[0:P_MAX, 0:tok_count, 0:n_tiles],
        block_l[0:P_MAX, 0:tok_count, 0:n_tiles],
        op0=nl.minimum,
        operand0=max_blocks - 1,
    )
    nisa.tensor_scalar(
        block_l[0:P_MAX, 0:tok_count, 0:n_tiles],
        block_l[0:P_MAX, 0:tok_count, 0:n_tiles],
        op0=nl.maximum,
        operand0=0,
    )

    # ---- local logical block -> physical block, via this rank's table ---- #
    # The table is tiny and every partition may index any of its entries, so it is broadcast once
    # (stride-0 on the partition axis) and looked up on chip. An indirect DMA per lookup would move
    # 4 bytes per descriptor, which is the traffic profile that dominates a gather.
    table_flat = block_table.reshape((mla.num_seqs * max_blocks, 1))
    group_width = seq_count * max_blocks
    table_sb = nl.ndarray((P_MAX, group_width), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=table_sb[0:P_MAX, 0:group_width],
        src=table_flat.ap(pattern=[[0, P_MAX], [1, group_width]], offset=seq_start * max_blocks),
        dge_mode=nisa.dge_mode.none,
    )
    # Each sequence indexes its own resident row: lookup = s * max_blocks + local_block. The ramp is
    # flat across the spec and tile axes, because a sequence's speculative tokens share one block
    # table row -- which is why the group had to be whole sequences.
    seq_offset_4d = nl.ndarray((P_MAX, seq_count, spec_count, n_tiles), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(
        seq_offset_4d[0:P_MAX, 0:seq_count, 0:spec_count, 0:n_tiles],
        pattern=[[max_blocks, seq_count], [0, spec_count], [0, n_tiles]],
        offset=0,
        channel_multiplier=0,
    )
    tok_offset = seq_offset_4d.reshape((P_MAX, tok_count, n_tiles))
    lookup = nl.ndarray((P_MAX, tok_count, n_tiles), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_tensor(
        lookup[0:P_MAX, 0:tok_count, 0:n_tiles],
        block_l[0:P_MAX, 0:tok_count, 0:n_tiles],
        tok_offset[0:P_MAX, 0:tok_count, 0:n_tiles],
        nl.add,
    )
    lookup_u32 = nl.ndarray((P_MAX, tok_count, n_tiles), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.tensor_copy(
        dst=lookup_u32[0:P_MAX, 0:tok_count, 0:n_tiles],
        src=lookup[0:P_MAX, 0:tok_count, 0:n_tiles],
    )
    block_id = nl.ndarray((P_MAX, tok_count, n_tiles), dtype=nl.int32, buffer=nl.sbuf)
    nisa.nc_n_gather(
        dst=block_id[0:P_MAX, 0:tok_count, 0:n_tiles],
        data=table_sb[0:P_MAX, 0:group_width],
        indices=lookup_u32[0:P_MAX, 0:tok_count, 0:n_tiles],
    )

    """
    VALIDITY. A slot is unusable if ANY of three things holds:
      * this rank does not own the block:   owner != cp_rank
      * the block is not allocated:         block_id < 0
      * the selector left the slot empty:   pos < 0

    All three are folded into one nonnegative ``bad`` count, then to a 0/1 flag. Testing ``pos``
    directly rather than the shifted block matters: a negative position's arithmetic shift is not
    something to rely on, and an empty slot must be rejected on its own evidence.
    """
    off_rank = nl.ndarray((P_MAX, tok_count, n_tiles), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        off_rank[0:P_MAX, 0:tok_count, 0:n_tiles],
        owner[0:P_MAX, 0:tok_count, 0:n_tiles],
        op0=nl.not_equal,
        operand0=cp_rank,
    )
    unallocated = nl.ndarray((P_MAX, tok_count, n_tiles), dtype=nl.int32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(
        dst=unallocated[0:P_MAX, 0:tok_count, 0:n_tiles],
        data=block_id[0:P_MAX, 0:tok_count, 0:n_tiles],
        op0=nl.minimum,
        operand0=0.0,
        op1=nl.minimum,
        operand1=pos[0:P_MAX, 0:tok_count, 0:n_tiles],
    )
    # unallocated < 0 iff (block_id < 0 or pos < 0); turn that into a 0/1 ``empty`` flag. It is kept
    # on its own because the row spread below keys on it, then OR'd with the owner test into invalid.
    empty = nl.ndarray((P_MAX, tok_count, n_tiles), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        empty[0:P_MAX, 0:tok_count, 0:n_tiles],
        unallocated[0:P_MAX, 0:tok_count, 0:n_tiles],
        op0=nl.less,
        operand0=0.0,
    )
    invalid = nl.ndarray((P_MAX, tok_count, n_tiles), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_tensor(
        invalid[0:P_MAX, 0:tok_count, 0:n_tiles],
        empty[0:P_MAX, 0:tok_count, 0:n_tiles],
        off_rank[0:P_MAX, 0:tok_count, 0:n_tiles],
        nl.maximum,
    )
    nisa.tensor_tensor(
        dst=invalid[0:P_MAX, 0:tok_count, 0:n_tiles],
        data1=invalid[0:P_MAX, 0:tok_count, 0:n_tiles],
        data2=current[0:P_MAX, 0:tok_count, 0:n_tiles],
        op=nl.maximum,
    )

    # ---- physical block + offset -> flat cache row ---- #
    cache_row = nl.ndarray((P_MAX, tok_count, n_tiles), dtype=nl.int32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(
        dst=cache_row[0:P_MAX, 0:tok_count, 0:n_tiles],
        data=block_id[0:P_MAX, 0:tok_count, 0:n_tiles],
        op0=nl.multiply,
        operand0=float(block_size),
        op1=nl.add,
        operand1=intra[0:P_MAX, 0:tok_count, 0:n_tiles],
    )
    nisa.tensor_scalar(
        cache_row[0:P_MAX, 0:tok_count, 0:n_tiles],
        cache_row[0:P_MAX, 0:tok_count, 0:n_tiles],
        op0=nl.minimum,
        operand0=mla.num_cache_rows - 1,
    )
    """
    Every slot gathers a REAL, IN-RANGE row -- never an out-of-bounds skip -- and EMPTY slots are
    SPREAD over the cache rather than piled onto one row.

    Out-of-bounds with ``oob_mode.skip`` would move no bytes, which is tempting -- at CP8 roughly
    seven eighths of the slots are non-resident. But a skipped indirect DMA leaves its destination
    UNTOUCHED, and the context matmul reads the gathered tile DIRECTLY as its moving operand, where
    ``0 * NaN`` is NaN no matter what the score mask says. Untouched SBUF is arbitrary bytes, and in
    ``float8_e4m3fn`` the two encodings 0x7F and 0xFF are NaN -- so 2 of every 256 arbitrary bytes
    poison a whole output dimension. On hardware this shows up as NaN at a run-varying set of latent
    dims, which accuracy checks can miss and the determinism checker catches. A one-time memset does
    not fix it either -- the gather's access pattern looks like a full write, so the
    memset is dead-store eliminable, and even where it survives a later group's slot holds the row
    that the token GROUP-earlier gathered there.

    So a discarded slot costs the DMA bytes of a real row, and the only question is WHICH row:

    * A NON-RESIDENT slot (another CP rank owns the block) needs nothing extra. ``block_l`` floors
      onto the local logical block of the nearest owned block below it, so the table hands back a
      real physical block and ``intra`` a real offset: its row follows the selector's distribution
      across this rank's whole cache.
    * An EMPTY slot (``pos < 0``, the selector had fewer than num_prior candidates -- every step
      before a sequence's 2048th token; or ``block_id < 0``, an unallocated table entry) has no such
      row. Clamping its negative arithmetic to 0 would send EVERY empty slot to physical row 0: up to
      num_prior descriptors per token reading the same 576 bytes, which serializes onto one HBM
      channel and bank instead of interleaving across all of them. Instead the slot's own index in
      the gather -- ``t * num_prior + i * P_MAX + p``, an iota -- becomes its row, clamped into the
      cache with ``min``, so the empty slots of a step read ``T * num_prior`` DISTINCT consecutive
      rows: the same bytes, spread over every channel like a real gather. The rows hold finite data
      like any other cache row (the cache is zero-filled at allocation and only ever written with
      finite packed values).

    Correctness is unaffected either way: the key_pos sentinel written below makes the mask drop the
    slot to -MASK_BOUND, so whatever real row it fetched multiplies by exactly 0. The sentinel is what
    makes it correct; the row choice is purely about where the DMA traffic lands.
    """
    # spread[p, t, i] = t * num_prior + i * P_MAX + p: the slot's flat key-major index, exactly what
    # the host mirror (build_prior_index_tables) computes as np.arange(tokens * num_prior). A partial
    # spec window starts at its first token's index, so it reads the rows the whole step would. The
    # min into the cache is only emitted when the step's slots outnumber the rows.
    spread = nl.ndarray((P_MAX, tok_count, n_tiles), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(
        spread[0:P_MAX, 0:tok_count, 0:n_tiles],
        pattern=[[P_MAX * n_tiles, tok_count], [P_MAX, n_tiles]],
        offset=spec_start * P_MAX * n_tiles,
        channel_multiplier=1,
    )
    if (spec_start + tok_count) * P_MAX * n_tiles > mla.num_cache_rows:
        nisa.tensor_scalar(
            spread[0:P_MAX, 0:tok_count, 0:n_tiles],
            spread[0:P_MAX, 0:tok_count, 0:n_tiles],
            op0=nl.minimum,
            operand0=mla.num_cache_rows - 1,
        )
    # The select is max(cache_row - BIG * empty, empty * spread): a non-empty slot compares its row
    # (>= 0 by construction: block_id >= 0, 0 <= intra < block_size, then the min above) against 0
    # and keeps it bit-exactly; an empty one compares a value pushed below every row against its
    # spread row and takes the spread. Written this way because only TWO instructions sit on the
    # dependent chain behind cache_row (the stt and the max; empty * spread needs neither), and
    # both are pinned to Vector: left to the balancer they land on GpSimd, behind the gathers'
    # descriptor generation, where each int32 op lengthens the critical path. Integer math
    # runs through fp32 here, so BIG must keep cache_row - BIG exact: 2**23 does for any cache under
    # 2**23 rows, asserted below.
    kernel_assert(
        mla.num_cache_rows <= _SPREAD_BIG,
        f"num_cache_rows={mla.num_cache_rows} must be <= {_SPREAD_BIG} for the empty-slot spread select",
    )
    empty_spread = nl.ndarray((P_MAX, tok_count, n_tiles), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_tensor(
        empty_spread[0:P_MAX, 0:tok_count, 0:n_tiles],
        empty[0:P_MAX, 0:tok_count, 0:n_tiles],
        spread[0:P_MAX, 0:tok_count, 0:n_tiles],
        nl.multiply,
        engine=nisa.vector_engine,
    )
    nisa.scalar_tensor_tensor(
        dst=cache_row[0:P_MAX, 0:tok_count, 0:n_tiles],
        data=empty[0:P_MAX, 0:tok_count, 0:n_tiles],
        op0=nl.multiply,
        operand0=-float(_SPREAD_BIG),
        op1=nl.add,
        operand1=cache_row[0:P_MAX, 0:tok_count, 0:n_tiles],
    )
    nisa.tensor_tensor(
        cache_row[0:P_MAX, 0:tok_count, 0:n_tiles],
        cache_row[0:P_MAX, 0:tok_count, 0:n_tiles],
        empty_spread[0:P_MAX, 0:tok_count, 0:n_tiles],
        nl.maximum,
        engine=nisa.vector_engine,
    )
    """
    A CURRENT-step slot keeps its in-range row like any other invalid slot: its own cache row, which
    holds finite bytes whether or not this step's write has landed (the zero fill or a finite packed
    row). ``invalid`` already holds it, so its key position is the sentinel and the mask drops it.

    Do NOT route it to an out-of-bounds row with ``oob_mode.skip``. The batched gather does not skip:
    on trn2 the DGE emitted a read for an index above its bound register, at ``view base + index *
    row bytes``. With the parent's row count as the index, that lands one whole stack past the view,
    and for an upper layer of a 3.27 GB stack it lands past the end of HBM. That read never
    completes and wedges its DMA engine, deadlocking the step.
    """

    # An invalid slot also gets a key position the mask cannot keep. A valid slot is untouched
    # bit-exactly: 0 * NON_RESIDENT_POS + pos == pos, and pos is well inside fp32's exact-integer
    # range, so a rank that owns everything produces byte-identical results to no localization.
    key_pos = nl.ndarray((P_MAX, tok_count, n_tiles), dtype=nl.int32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(
        dst=key_pos[0:P_MAX, 0:tok_count, 0:n_tiles],
        data=invalid[0:P_MAX, 0:tok_count, 0:n_tiles],
        op0=nl.multiply,
        operand0=float(NON_RESIDENT_POS),
        op1=nl.add,
        operand1=pos[0:P_MAX, 0:tok_count, 0:n_tiles],
    )

    return (
        cache_row.reshape((P_MAX, seq_count, spec_count, n_tiles)),
        key_pos.reshape((P_MAX, seq_count, spec_count, n_tiles)),
        current_sib.reshape((P_MAX, seq_count, spec_count, n_tiles)),
    )


def _log2_int(n: int) -> int:
    shift = 0
    while n > 1:
        n >>= 1
        shift += 1
    return shift
