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

"""The DSA indexer's RESIDENT select at LNC2, under the round-robin indexer key layout.

Under the round-robin key layout the indexer keys are dealt over the key group exactly as the latent rows
are over the CP group, so the keys a rank scores are the rows its MLA core can attend. The stock path still
moves every selected POSITION to every rank -- positions ride the candidate AllGather, the merge gathers
and publishes one per winner, the core resolves them to rows and masks the seven eighths it does not hold.
This path moves only VALUES:

1. The key group AllGathers each rank's local top-k values (bf16 [128, 128] per program, lane-local).
2. Every rank runs the stock merge's ``nisa.topk`` over them. A winner's snake index names its source rank
   (``index >> log2(topk)``), so each rank counts ``m``, the winners that came from it, and takes
   ``theta``, the smallest winner.
3. Each rank keeps its live candidates above ``theta`` (all winners) and as many of its candidates tied at
   ``theta`` as the merge took from it. The ranks keep exactly ``topk`` keys between them: a top-k of the
   whole context that differs from the stock merge's only in WHICH keys tied at ``theta`` it takes.

The MLA tables come from the rank's own candidates: ``build_prior_index`` resolves them (key-major, all
resident) while the AllGather and the merge run, and the keep tile then only drops the slots that lost --
key position ``NON_RESIDENT_POS``, no current-step sibling. That finish is handed to the attention core
through ``SelectionCarry.defer``, so it traces after the core's cache write, and the group's share layers
reuse the carry.

Scope: one sequence per CP group, ``spec * 16 == 128`` snake rows and ``topk == 16 * 128``. Both programs
hold the rank's identical candidates: when they score a key range each, they merge their halves' tops first
(``attention.merge_key_halves_lnc2``). Layout of every [128, 128] tile here: partition ``t * 16 + q`` of query token
``t``, column ``c``; its transpose is the core's natural order ``[c, t, q]`` (key ``q * 128 + c``).
"""

import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl
from nki.collectives import ReplicaGroup

from ...core.attention.indexer_tkg.indexer_constants import MASK_BOUND, SNAKE_PARTITIONS
from ...core.attention.mla_tkg.mla_decode_attention import SelectionCarry, selection_shape, store_selection
from ...core.attention.mla_tkg.mla_decode_constants import NON_RESIDENT_POS, P_MAX
from ...core.attention.mla_tkg.prior_index import build_prior_index
from ...core.utils.kernel_assert import kernel_assert
from ...core.utils.trace_names import unique_name

_ERROR_PREFIX = "[GLM5.3 DSA Resident Select Trn2]"


def _log2(n: int) -> int:
    kernel_assert(n > 0 and n & (n - 1) == 0, f"{_ERROR_PREFIX} {n} must be a power of two")
    return n.bit_length() - 1


def _group_consts(state) -> dict:
    """The keep's group-sum matrices, bf16 [128, 128] @ SBUF: ``bmask[k, c] = 1`` iff partitions ``k`` and ``c``
    hold the same token (``k >> 4 == c >> 4``), ``neg_lex[k, c] = -1`` iff also ``k % 16 < c % 16``.

    Built once per kernel and kept on ``state`` (the kernel's ``AttentionState``) when there is one."""
    cached = getattr(state, "resident_consts", None)
    if cached is not None:
        return cached
    P = P_MAX
    vec = nisa.engine.vector
    col = nl.ndarray((P, P), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(col[0:P, 0:P], pattern=[[1, P]], offset=0, channel_multiplier=0)
    part = nl.ndarray((P, P), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(part[0:P, 0:P], pattern=[[0, P]], offset=0, channel_multiplier=1)
    shift = _log2(SNAKE_PARTITIONS)
    col_g = nl.ndarray((P, P), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=col_g, data=col, op0=nl.right_shift, operand0=shift, engine=vec)
    part_g = nl.ndarray((P, P), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=part_g, data=part, op0=nl.right_shift, operand0=shift, engine=vec)
    same = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=same, data1=part_g, data2=col_g, op=nl.equal, engine=vec)
    col_q = nl.ndarray((P, P), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=col_q, data=col, op0=nl.bitwise_and, operand0=SNAKE_PARTITIONS - 1, engine=vec)
    part_q = nl.ndarray((P, P), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=part_q, data=part, op0=nl.bitwise_and, operand0=SNAKE_PARTITIONS - 1, engine=vec)
    earlier = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=earlier, data1=part_q, data2=col_q, op=nl.less, engine=vec)
    bmask = nl.ndarray((P, P), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=bmask, src=same, engine=vec)
    neg_lex = nl.ndarray((P, P), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=neg_lex, data=earlier, op0=nl.multiply, operand0=-1.0, op1=nl.multiply, operand1=same)
    consts = {"bmask": bmask, "neg_lex": neg_lex}
    if state is not None:
        state.resident_consts = consts
    return consts


class ResidentSelect:
    """One indexer layer's resident select: the value exchange, the deferred tables, the published share.

    Construct it right after the local top-k (it starts the exchange), then hand it the candidates'
    positions (``set_positions``) and the window (``defer_tables``); ``publish`` after the attention core.

    Args:
        values (nl.NkiTensor): [spec, 16, topk / 16] bf16 @ HBM, the local top-k's values (its snake).
        key_offset (nl.NkiTensor): [1, 1] int32 @ HBM, ``rank * block`` under the round-robin layout.
        key_replica_group (ReplicaGroup): The key group; position ``r`` holds key rank ``r``.
        key_size (int): Ranks in the key group.
        block (int): The round-robin block of the indexer key layout.
        spec (int): Query tokens.
        topk (int): Selection budget.
        state: The kernel's ``AttentionState`` (for the kernel-lifetime constants), or None.
        cap (int): Keys each rank offers and the MLA core scores per token, whole 128-key tiles; 0 is
            ``topk``. ``values`` is then [spec, 16, cap / 16].
    """

    def __init__(
        self,
        values: nl.NkiTensor,
        key_offset: nl.NkiTensor,
        key_replica_group: ReplicaGroup,
        key_size: int,
        block: int,
        spec: int,
        topk: int,
        state=None,
        cap: int = 0,
    ):
        P = P_MAX
        cap = cap or topk
        k_cols = cap // SNAKE_PARTITIONS
        kernel_assert(
            spec * SNAKE_PARTITIONS == P and topk // SNAKE_PARTITIONS == P and cap % P == 0 and cap <= topk,
            f"{_ERROR_PREFIX} needs spec * 16 == topk / 16 == {P} and a capacity of whole tiles, got spec={spec}, "
            f"topk={topk}, cap={cap}",
        )
        self.spec, self.topk, self.key_size, self.k_cols, self.cap = spec, topk, key_size, k_cols, cap
        self.n_tiles = cap // P
        self.global_positions = None
        self.positions_km = None
        self.keep_w = None
        self.spread_masks = None

        # The exchange first: it and the merge behind it are the select's critical path.
        self.val_sb = nl.ndarray((P, k_cols), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=self.val_sb, src=values.reshape((P, k_cols)))
        # Rank-major: rank r's values at columns [r * k_cols, (r + 1) * k_cols), the stock merge's snake.
        # Per layer, not a kernel-lifetime tile (see gather_key_candidates_lnc2).
        self.gathered = nl.ndarray((P, key_size * k_cols), dtype=nl.bfloat16, buffer=nl.sbuf)
        ncc.all_gather(srcs=[self.val_sb], dsts=[self.gathered], replica_group=key_replica_group, collective_dim=1)

        self.consts = _group_consts(state)
        # This rank's position in the key group.
        self.rank_f = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=self.rank_f[0:P, 0:1], src=key_offset[0:1, 0:1].broadcast(0, P))
        nisa.tensor_scalar(dst=self.rank_f, data=self.rank_f, op0=nl.multiply, operand0=1.0 / block)

    def set_positions(self, global_positions: nl.NkiTensor) -> None:
        """Take the candidates' GLOBAL positions, [128, topk / 16] fp32 @ SBUF in the values' layout, -1 where
        dead (``offset_live_positions`` of the local top-k's positions), and stage them key-major."""
        P, n_tiles = P_MAX, self.n_tiles
        self.global_positions = global_positions
        km_sb = nl.ndarray((P, self.spec, n_tiles), dtype=nl.int32, buffer=nl.sbuf)
        if self.cap != self.topk:
            nisa.tensor_copy(dst=km_sb, src=self._key_major(global_positions, 0, self.spec), engine=nisa.engine.vector)
        else:
            # [c, t, q] = slot (t * 16 + q, c): build_prior_index's positions_km.
            km_ps = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_transpose(km_ps[0:P, 0:P], global_positions[0:P, 0:P])
            nisa.tensor_copy(dst=km_sb.reshape((P, self.spec * n_tiles)), src=km_ps[0:P, 0:P])
        self.positions_km = nl.ndarray(
            (P, self.spec, n_tiles), dtype=nl.int32, buffer=nl.private_hbm, name=unique_name("trn2_resident_km")
        )
        nisa.dma_copy(dst=self.positions_km, src=km_sb)

    def _key_major(self, tile: nl.NkiTensor, tok_start: int, tok_count: int) -> nl.NkiTensor:
        """A ``[128, cap / 16]`` fp32 snake tile (partition ``t * 16 + q``, column ``c``, slot ``q * cap / 16 + c`` of
        token ``t``) in the tables' natural order ``[p, t, i]`` = slot ``i * 128 + p``, tokens
        ``[tok_start, tok_start + tok_count)``: [128, tok_count, cap / 128] fp32 @ SBUF.

        Slot ``i * 128 + p`` is row ``q = i * r + p // (cap / 16)`` of the token's 16, ``r = 128 / (cap / 16)``, so
        each row's columns are first spread to column block ``q % r`` of a [128, 128] tile (zero elsewhere), one
        PE transpose puts the slot's ``p`` on partitions, and the ``r`` rows of each tile add up (one of them
        nonzero, so the sum is exact). On chip: a private-HBM round trip moved these as 4-byte packets, ~115 us
        a layer."""
        P, k_cols, n_tiles = P_MAX, self.k_cols, self.n_tiles
        r = P // k_cols
        vec = nisa.engine.vector
        if self.spread_masks is None:
            # spread_masks[:, u] = 1.0 on the partitions whose row q has q % r == u.
            part = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
            nisa.iota(part[0:P, 0:1], pattern=[[0, 1]], offset=0, channel_multiplier=1)
            nisa.tensor_scalar(dst=part, data=part, op0=nl.bitwise_and, operand0=r - 1, engine=vec)
            self.spread_masks = nl.ndarray((P, r), dtype=nl.float32, buffer=nl.sbuf)
            for u in range(r):
                nisa.tensor_scalar(
                    dst=self.spread_masks[0:P, u : u + 1], data=part, op0=nl.equal, operand0=u, engine=vec
                )
        spread = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
        for u in range(r):
            nisa.tensor_scalar(
                dst=spread[0:P, u * k_cols : (u + 1) * k_cols],
                data=tile[0:P, 0:k_cols],
                op0=nl.multiply,
                operand0=self.spread_masks[0:P, u : u + 1],
                engine=vec,
            )
        spread_ps = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_transpose(spread_ps[0:P, 0:P], spread[0:P, 0:P])
        # [p, (t, i, u)]: row q = i * r + u of token t.
        rows = nl.ndarray((P, self.spec, n_tiles, r), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=rows.reshape((P, P)), src=spread_ps[0:P, 0:P], engine=vec)
        out = nl.ndarray((P, tok_count, n_tiles), dtype=nl.float32, buffer=nl.sbuf)
        tokens = slice(tok_start, tok_start + tok_count)
        nisa.tensor_copy(dst=out, src=rows[0:P, tokens, 0:n_tiles, 0], engine=vec)
        for u in range(1, r):
            nisa.tensor_tensor(dst=out, data1=out, data2=rows[0:P, tokens, 0:n_tiles, u], op=nl.add, engine=vec)
        return out

    def defer_tables(
        self,
        selection_carry: SelectionCarry,
        *,
        gather_indices: nl.NkiTensor,
        block_table: nl.NkiTensor,
        positions: nl.NkiTensor,
        pos_offset: nl.NkiTensor,
        kv_cache: nl.NkiTensor,
        kv_lora_rank: int,
        qk_rope_dim: int,
        num_heads: int,
        dtype: nl.DType,
        cp_degree: int,
        tok_start: int,
        tok_count: int,
    ) -> None:
        """Resolve the window's tables from this rank's candidates now, and defer the merge, the keep and the
        bias rows to the first attention core of the group (``SelectionCarry.defer``).

        ``gather_indices`` [1, spec, topk] only sizes the shapes. The resolve is ``build_prior_index``'s own:
        every candidate is resident, so it only shifts, looks up rows, classifies the current-step keys and
        writes the snake; dead candidates get the sentinel position and spread rows as empty slots do."""
        kernel_assert(tok_count > 0, f"{_ERROR_PREFIX} an empty token window has no attention core to finish it")
        kernel_assert(self.positions_km is not None, f"{_ERROR_PREFIX} set_positions comes before defer_tables")
        mla = selection_shape(
            positions,
            kv_cache,
            block_table,
            self.spec,
            kv_lora_rank,
            qk_rope_dim,
            num_heads,
            self.cap,
            dtype,
            cp_degree,
        )
        snake_rows, key_pos_f, current_sib_i = build_prior_index(
            gather_indices,
            block_table,
            mla,
            current_positions=positions,
            pos_offset=pos_offset,
            positions_km=self.positions_km,
            tok_start=tok_start,
            tok_count=tok_count,
        )

        def finish(carry: SelectionCarry) -> None:
            self.keep_w = self._keep()
            keep = self._window_keep(tok_start, tok_count)
            kept_pos, kept_sib = _drop_unkept(key_pos_f, current_sib_i, keep)
            store_selection(
                carry,
                mla,
                snake_rows,
                kept_pos,
                kept_sib,
                positions,
                tok_start,
                tok_count,
            )

        selection_carry.defer(tok_start, tok_count, finish)

    def _keep(self) -> nl.NkiTensor:
        """The merge over the gathered values, and this rank's keep: bf16 [128, topk / 16] 0/1, own layout.

        ``theta`` is the merge's smallest winner (per token, on all 16 partitions of its group), ``m`` the
        winners from this rank and ``a`` its live candidates above ``theta``. A live tie at ``theta`` is kept
        iff its running count along its row (partition, then column) is at most ``m - a`` less the ties on
        the group's earlier partitions. A partition's counts are integers of at most 128, exact in bf16, so
        the group sums run as bf16 matmuls into fp32, exactly. A dead candidate is never kept: ``theta`` is
        dead only when the merge ran short of live candidates, and then every live one is above it."""
        P, k_cols, topk = P_MAX, self.k_cols, self.topk
        m_cols = topk // SNAKE_PARTITIONS
        vec = nisa.engine.vector
        mval = nl.ndarray((P, topk), dtype=nl.bfloat16, buffer=nl.sbuf)
        midx = nl.ndarray((P, topk), dtype=nl.uint32, buffer=nl.sbuf)
        nisa.topk(val_dst=mval[:, 0:topk], idx_dst=midx[:, 0:topk], src=self.gathered, n=self.key_size * self.cap)
        # Both outputs through DMAs: a compute read of a GpSimd-written tile is unordered (see
        # snake_position_to_candidate).
        midx_i = nl.ndarray((P, m_cols), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=midx_i[0:P, 0:m_cols], src=midx[0:P, 0:m_cols], dge_mode=nisa.dge_mode.none)
        mval_c = nl.ndarray((P, m_cols), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=mval_c[0:P, 0:m_cols], src=mval[0:P, 0:m_cols], dge_mode=nisa.dge_mode.none)

        # m per partition: the winners whose snake index falls in this rank's block of the gathered tile.
        src_rank = nl.ndarray((P, m_cols), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=src_rank, data=midx_i, op0=nl.right_shift, operand0=_log2(self.cap), engine=vec)
        mine = nl.ndarray((P, m_cols), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=mine, data=src_rank, op0=nl.equal, operand0=self.rank_f[0:P, 0:1], engine=vec)
        cnt = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=cnt, op=nl.add, data=mine, axis=1)

        # theta: each partition's smallest winner, then the minimum over its group of 16 by an xor butterfly
        # (nc_stream_shuffle moves data within 32-partition quadrants, and xor 1..8 stays inside a group).
        theta = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=theta, op=nl.minimum, data=mval_c, axis=1)
        swap = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        for bit in range(_log2(SNAKE_PARTITIONS)):
            nisa.nc_stream_shuffle(
                dst=swap[0:P, 0:1], src=theta[0:P, 0:1], shuffle_mask=[i ^ (1 << bit) for i in range(32)]
            )
            nisa.tensor_tensor(dst=theta, data1=theta, data2=swap, op=nl.minimum, engine=vec)

        live = nl.ndarray((P, k_cols), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=live, data=self.val_sb, op0=nl.greater, operand0=-0.5 * MASK_BOUND, engine=vec)
        above = nl.ndarray((P, k_cols), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(
            dst=above, data=self.val_sb, op0=nl.greater, operand0=theta[0:P, 0:1], op1=nl.multiply, operand1=live
        )
        n_above = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=n_above, op=nl.add, data=above, axis=1)
        tie = nl.ndarray((P, k_cols), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(
            dst=tie, data=self.val_sb, op0=nl.equal, operand0=theta[0:P, 0:1], op1=nl.multiply, operand1=live
        )
        # The running count of live ties along each row; its last column is the row's total.
        tie_run = nl.ndarray((P, k_cols), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_scalar_cumulative(dst=tie_run, src=tie, op0=nl.add, op1=nl.add, imm0=0.0)

        # quota = sum over the group of (m - a), less the ties on the group's earlier partitions.
        diff = nl.ndarray((P, 1), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=diff, data1=cnt, data2=n_above, op=nl.subtract, engine=vec)
        quota_ps = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(
            dst=quota_ps[0:P, 0:1], stationary=self.consts["bmask"][0:P, 0:P], moving=diff[0:P, 0:1], accumulate=False
        )
        nisa.nc_matmul(
            dst=quota_ps[0:P, 0:1],
            stationary=self.consts["neg_lex"][0:P, 0:P],
            moving=tie_run[0:P, k_cols - 1 : k_cols],
            accumulate=True,
        )
        quota = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=quota, src=quota_ps, engine=vec)
        kept_tie = nl.ndarray((P, k_cols), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(
            dst=kept_tie, data=tie_run, op0=nl.less_equal, operand0=quota[0:P, 0:1], op1=nl.multiply, operand1=tie
        )
        keep_w = nl.ndarray((P, k_cols), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=keep_w, data1=kept_tie, data2=above, op=nl.add, engine=vec)
        return keep_w

    def _window_keep(self, tok_start: int, tok_count: int) -> nl.NkiTensor:
        """The keep in the tables' natural order for the window: fp32 [128, tok_count, topk / 128] @ SBUF."""
        P, n_tiles = P_MAX, self.n_tiles
        if self.cap != self.topk:
            keep_f = nl.ndarray((P, self.k_cols), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=keep_f, src=self.keep_w, engine=nisa.engine.vector)
            return self._key_major(keep_f, tok_start, tok_count)
        keep_ps = nl.ndarray((P, P), dtype=nl.bfloat16, buffer=nl.psum)
        nisa.nc_transpose(keep_ps[0:P, 0:P], self.keep_w[0:P, 0:P])
        keep = nl.ndarray((P, tok_count, n_tiles), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(
            dst=keep.reshape((P, tok_count * n_tiles)),
            src=keep_ps[0:P, tok_start * n_tiles : (tok_start + tok_count) * n_tiles],
            engine=nisa.engine.vector,
        )
        return keep

    def publish(self, gather_indices_out: nl.NkiTensor) -> None:
        """Write this rank's share of the selection to ``gather_indices_out`` [1, spec, topk]: the global
        position of every kept candidate, -1 elsewhere, slot ``q * 128 + c`` of token ``t`` = tile slot
        ``(t * 16 + q, c)``. ``build_prior_index`` on this rank resolves it to the attended set of the
        tables above, as it would the global selection; it is NOT the global selection."""
        P, k_cols = P_MAX, self.k_cols
        kernel_assert(self.keep_w is not None, f"{_ERROR_PREFIX} the selection is published after its attention core")
        share = nl.ndarray((P, k_cols), dtype=nl.int32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(
            dst=share,
            data=self.global_positions,
            op0=nl.add,
            operand0=1.0,
            op1=nl.multiply,
            operand1=self.keep_w,
        )
        nisa.tensor_scalar(dst=share, data=share, op0=nl.subtract, operand0=1, engine=nisa.engine.vector)
        if self.cap == self.topk:
            nisa.dma_copy(dst=gather_indices_out.reshape((P, k_cols)), src=share)
            return
        # Capped: each token's slots [0, cap) from its 16 partitions, the rest dead.
        dead = nl.ndarray((P, self.topk // SNAKE_PARTITIONS - k_cols), dtype=nl.int32, buffer=nl.sbuf)
        nisa.memset(dst=dead, value=-1)
        rows = gather_indices_out.reshape((self.spec, self.topk))
        for t in range(self.spec):
            parts = slice(t * SNAKE_PARTITIONS, (t + 1) * SNAKE_PARTITIONS)
            nisa.dma_copy(
                dst=rows.ap(pattern=[[k_cols, SNAKE_PARTITIONS], [1, k_cols]], offset=t * self.topk),
                src=share[parts],
                dge_mode=nisa.dge_mode.none,
            )
            rest = self.topk - self.cap
            nisa.dma_copy(
                dst=rows.ap(
                    pattern=[[rest // SNAKE_PARTITIONS, SNAKE_PARTITIONS], [1, rest // SNAKE_PARTITIONS]],
                    offset=t * self.topk + self.cap,
                ),
                src=dead[parts],
                dge_mode=nisa.dge_mode.none,
            )


def _drop_unkept(key_pos_f: nl.NkiTensor, current_sib_i: nl.NkiTensor, keep: nl.NkiTensor) -> tuple:
    """``build_prior_index``'s key positions and current-sibling table with every slot that lost the merge
    dropped: position at least ``NON_RESIDENT_POS`` (an invalid slot's ``NON_RESIDENT_POS + pos`` stays as it
    is), sibling index -1. All [128, tokens, tiles], the window's natural order."""
    vec = nisa.engine.vector
    drop = nl.ndarray(keep.shape, dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=drop,
        data=keep,
        op0=nl.multiply,
        operand0=-float(NON_RESIDENT_POS),
        op1=nl.add,
        operand1=float(NON_RESIDENT_POS),
        engine=vec,
    )
    kept_pos = nl.ndarray(keep.shape, dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=kept_pos, data1=key_pos_f, data2=drop, op=nl.maximum, engine=vec)
    if current_sib_i is None:
        return kept_pos, None
    # keep * (sib + 1) - 1
    kept_sib = nl.ndarray(keep.shape, dtype=nl.int32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(
        dst=kept_sib, data=current_sib_i, op0=nl.add, operand0=1.0, op1=nl.multiply, operand1=keep
    )
    nisa.tensor_scalar(dst=kept_sib, data=kept_sib, op0=nl.subtract, operand0=1, engine=vec)
    return kept_pos, kept_sib


__all__ = ["ResidentSelect"]
