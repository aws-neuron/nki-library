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
GLM5.3 MLA decode: the per-token score-bias rows and the in-band sibling append of
``mla_decode_attention``. The bias rows depend only on the selection tables and the query positions, so
an index-share group builds them once (see ``SelectionCarry``).
"""

import nki.isa as nisa
import nki.language as nl

from ...utils.tiled_range import TiledRange
from .mla_decode_constants import MASK_BOUND, P_MAX, MlaDecodeShape


def build_bias_rows(
    positions: nl.NkiTensor,
    key_pos_f: nl.NkiTensor,
    current_sib_i: nl.NkiTensor,
    mla: MlaDecodeShape,
    tok_start: int,
    T_own: int,
) -> nl.NkiTensor:
    """
    Return the window's score-bias rows, ``[T_own, Sk_full]`` bf16 @ private HBM: ``0`` for a kept key and
    ``-MASK_BOUND`` for a dropped one, prior tiles first and the sibling tile last.

    They depend on the selection tables and the query positions only, never on the layer's cache, so an
    index-share group builds them once (see ``SelectionCarry``).
    """
    T, spec = mla.num_tokens, mla.spec
    nS, n_prior_tiles = mla.num_key_tiles, mla.num_prior_tiles
    Sk_full = nS * P_MAX
    whole_seqs = tok_start % spec == 0 and T_own % spec == 0

    # Query positions replicated down all partitions (stride-0 partition pattern), so the key-major
    # keep test subtracts one without a per-token broadcast.
    pos_i = nl.ndarray((P_MAX, T_own), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=pos_i[0:P_MAX, 0:T_own],
        src=positions[0:T].reshape((1, T)).ap(pattern=[[0, P_MAX], [1, T_own]], offset=tok_start),
        dge_mode=nisa.dge_mode.none,
    )
    pos_f = nl.ndarray((P_MAX, T_own), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=pos_f[0:P_MAX, 0:T_own], src=pos_i[0:P_MAX, 0:T_own])

    """
    THE SIBLING KEEP, built once for the whole kernel.

    Two predicates, both applied to sibling key ``i`` of the sequence holding query token ``tok``.

    CAUSALITY. Sibling ``i`` carries position ``base + i`` and speculative token ``j = tok % spec`` is
    at ``base + j``, so ``key_pos <= pos`` reduces to ``i <= j`` -- lower triangular in (i, j) and
    independent of the sequence, the head and the base.

    CP OWNERSHIP, and this one is NOT optional. The siblings are appended in band on EVERY CP rank, so
    without a residency test each of them is scored by all ``cp_degree`` ranks. The CP combine sums the
    ranks' weighted partials, which is only the global softmax when the ranks' key sets are DISJOINT --
    an over-counted key is weighted ``cp_degree`` times and no post-hoc correction can undo a softmax.
    So sibling ``i`` is kept only by the rank that owns position ``base + i``, exactly as a gathered
    prior key is, which also puts each sibling's score on the same rank as its cache write.

    That makes the keep sequence-dependent, because sequences have different bases -- hence
    ``[spec, num_tokens]`` rather than the ``[spec, spec]`` the causal term alone would need. One iota
    with a partition ramp of +1 and a free ramp of -1 that restarts every ``spec`` gives ``i - j``
    directly, and adding the replicated query position turns it into ``base + i``. A window inside
    one sequence never wraps, so its ramp is a single run starting at ``-(tok_start % spec)``.
    """
    delta = nl.ndarray((P_MAX, T_own), dtype=nl.float32, buffer=nl.sbuf)
    if whole_seqs:
        n_seqs = T_own // spec
        nisa.iota(
            delta.reshape((P_MAX, n_seqs, spec))[0:spec, 0:n_seqs, 0:spec],
            pattern=[[0, n_seqs], [-1, spec]],
            offset=0,
            channel_multiplier=1,
        )
    else:
        nisa.iota(delta[0:spec, 0:T_own], pattern=[[-1, T_own]], offset=-(tok_start % spec), channel_multiplier=1)

    sib_keep = nl.ndarray((P_MAX, T_own), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=sib_keep[0:spec, 0:T_own], data=delta[0:spec, 0:T_own], op0=nl.less, operand0=0.5)

    # sib_pos = positions[tok] + (i - j) = base + i, since positions[tok] is base + j.
    sib_pos_f = nl.ndarray((P_MAX, T_own), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(
        dst=sib_pos_f[0:spec, 0:T_own], data1=pos_f[0:spec, 0:T_own], data2=delta[0:spec, 0:T_own], op=nl.add
    )
    sib_pos_i = nl.ndarray((P_MAX, T_own), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=sib_pos_i[0:spec, 0:T_own], src=sib_pos_f[0:spec, 0:T_own])

    # owner = (position >> block_shift) & (cp_degree - 1), the same round-robin rule the prior index
    # resolves gathered keys with -- so the two paths cannot disagree about who owns a position.
    owner_i = nl.ndarray((P_MAX, T_own), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=owner_i[0:spec, 0:T_own],
        data=sib_pos_i[0:spec, 0:T_own],
        op0=nl.right_shift,
        operand0=mla.block_shift,
        op1=nl.bitwise_and,
        operand1=mla.cp_degree - 1,
    )
    owner_f = nl.ndarray((P_MAX, T_own), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=owner_f[0:spec, 0:T_own], src=owner_i[0:spec, 0:T_own])
    own_keep = nl.ndarray((P_MAX, T_own), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=own_keep[0:spec, 0:T_own], data=owner_f[0:spec, 0:T_own], op0=nl.equal, operand0=float(mla.cp_rank)
    )

    nisa.tensor_tensor(
        dst=sib_keep[0:spec, 0:T_own], data1=sib_keep[0:spec, 0:T_own], data2=own_keep[0:spec, 0:T_own], op=nl.multiply
    )
    selected_current = _selected_current_keep(current_sib_i, mla, T_own)
    nisa.tensor_tensor(
        dst=sib_keep[0:spec, 0:T_own],
        data1=sib_keep[0:spec, 0:T_own],
        data2=selected_current[0:spec, 0:T_own],
        op=nl.multiply,
    )

    """
    THE ADDITIVE MASK, precomputed for every token as one bf16 ROW of ``Sk_full`` biases.

    In a key-major layout the per-key mask would be a per-PARTITION clamp bound, applied by one
    tensor_scalar per key tile with a strided write across the head axis, which is slow on Vector.
    Head-major puts keys on the FREE axis, where a per-key operand would need a full [Nh, keys] broadcast tile.

    So the mask rides the score's PSUM accumulation instead, at ZERO extra instructions: the rope
    matmul contracts over ``R + 1`` rows, the extra row being a ONE in the query (partition R of
    ``q_pe_sb``) against this token's bias row in the key buffer (partition R of ``kpe_res``) --
    ``0`` for a kept key and ``-MASK_BOUND`` for a dropped one. That matmul is issued FIRST for each
    key tile and at full P_MAX width, so the sibling tile's ragged tail is a defined ``-MASK_BOUND``
    (its rope rows there are zero, see the buffer memset); the latent chunks then accumulate on top.

    Additive rather than clamped is safe here because every score is finite and bounded (fp8 keys,
    bf16 queries, a 576-long contraction), so ``score + (-1e30)`` is ``-1e30`` exactly in fp32 and its
    exp is exactly 0 -- a dropped key contributes nothing to the max, the sum, or the LSE. The bias is
    bf16 (0 is exact and -MASK_BOUND only has to be enormous) because an fp32 matmul runs the array in
    a multi-pass mode at twice the cost.

    The rows depend only on ``key_pos``, ``positions`` and the sibling keep -- nothing gathered -- so
    they are built here, once: the keep test key-major per token, one bf16 conversion, then the flip to
    row order through PE transposes (128 (tok, tile) columns at a time) and a plain row copy to HBM.
    Each token's row comes back as ONE contiguous 2 * Sk_full byte DMA.
    """
    keep_km = nl.ndarray((P_MAX, T_own, nS), dtype=nl.float32, buffer=nl.sbuf)
    for tok in range(T_own):
        # keep = (key_pos <= positions[tok]) for the prior tiles. Non-resident and unselected slots
        # carry NON_RESIDENT_POS, so they always fail; integers are exact in fp32 at these magnitudes,
        # so ``diff < 0.5`` is the reference's non-strict ``<=``.
        nisa.tensor_scalar(
            dst=keep_km[0:P_MAX, tok, 0:n_prior_tiles],
            data=key_pos_f[0:P_MAX, tok, 0:n_prior_tiles],
            op0=nl.subtract,
            operand0=pos_f[0:P_MAX, tok : tok + 1],
            op1=nl.less,
            operand1=0.5,
        )
    # The sibling column: this token's sibling keep on partitions [0, spec), zero past it so the ragged
    # tail of that tile is dropped.
    nisa.memset(dst=keep_km[0:P_MAX, 0:T_own, n_prior_tiles:nS], value=0.0)
    nisa.tensor_copy(
        dst=keep_km[0:spec, 0:T_own, n_prior_tiles:nS], src=sib_keep[0:spec, 0:T_own].reshape((spec, T_own, 1))
    )
    # keep * MASK_BOUND - MASK_BOUND is exactly 0 for a kept key and -MASK_BOUND (rounded to bf16, still
    # ~1e30) otherwise; the arithmetic runs in fp32 and only the result is narrowed.
    bias_km = nl.ndarray((P_MAX, T_own * nS), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=bias_km[0:P_MAX, 0 : T_own * nS],
        data=keep_km.reshape((P_MAX, T_own * nS))[0:P_MAX, 0 : T_own * nS],
        op0=nl.multiply,
        operand0=MASK_BOUND,
        op1=nl.subtract,
        operand1=MASK_BOUND,
    )
    # Flip to row order, (tok, tile) on partitions, 128 columns per transpose; then plain row copies to
    # HBM in the layout ``bias_rows[tok, si, p]`` so a token's Sk_full biases are contiguous.
    bias_rows = nl.ndarray((T_own * nS, P_MAX), dtype=nl.bfloat16, buffer=nl.private_hbm)
    for ch in TiledRange(T_own * nS, P_MAX):
        cs, ce, csz = ch.start_offset, ch.end_offset, ch.size
        bT_psum = nl.ndarray((P_MAX, P_MAX), dtype=nl.bfloat16, buffer=nl.psum)
        nisa.nc_transpose(bT_psum[0:csz, 0:P_MAX], bias_km[0:P_MAX, cs:ce])
        bT_sb = nl.ndarray((P_MAX, P_MAX), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=bT_sb[0:csz, 0:P_MAX], src=bT_psum[0:csz, 0:P_MAX], engine=nisa.engine.scalar)
        nisa.dma_copy(dst=bias_rows[cs:ce, 0:P_MAX], src=bT_sb[0:csz, 0:P_MAX])
    return bias_rows.reshape((T_own, Sk_full))


def _selected_current_keep(
    current_sib_i: nl.NkiTensor,
    mla: MlaDecodeShape,
    T: int,
) -> nl.NkiTensor:
    """Return [spec, T] 0/1 membership for current siblings present in each fixed-width top-k row, for
    the ``T`` tokens of the window ``current_sib_i`` was built over.

    Reads the sibling-index table ``build_prior_index`` already produced in SBUF. The earlier form
    re-read ``gather_indices`` from HBM per token and rebuilt the absolute sibling positions to compare
    against -- 2,048 four-byte DMA descriptors per token, because the ``[p, t] = key t * P_MAX + p``
    convention puts stride P_MAX on the innermost access-pattern level. The classification that writes
    the non-resident sentinel already computes this predicate on chip at full partition width, so the
    whole read is redundant rather than merely badly shaped.
    """
    spec = mla.spec
    n_tiles = mla.num_prior_tiles
    selected = nl.ndarray((P_MAX, T), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=selected[0:P_MAX, 0:T], value=0.0)

    ones = nl.ndarray((P_MAX, 1), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.memset(dst=ones[0:P_MAX, 0:1], value=1.0)

    for tok in range(T):
        # current_sib_i holds the slot's sibling index, so the test is against the constant s rather
        # than against base + s: one iota, no per-token position broadcast.
        delta = nl.ndarray((P_MAX, spec, n_tiles), dtype=nl.int32, buffer=nl.sbuf)
        nisa.iota(
            delta[0:P_MAX, 0:spec, 0:n_tiles],
            pattern=[[1, spec], [0, n_tiles]],
            offset=0,
            channel_multiplier=0,
        )
        hit_i = nl.ndarray((P_MAX, spec, n_tiles), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_tensor(
            dst=hit_i[0:P_MAX, 0:spec, 0:n_tiles],
            data1=current_sib_i[0:P_MAX, tok, 0:n_tiles].reshape((P_MAX, 1, n_tiles)).broadcast(1, spec),
            data2=delta[0:P_MAX, 0:spec, 0:n_tiles],
            op=nl.equal,
        )
        hit_bf = nl.ndarray((P_MAX, spec * n_tiles), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(
            dst=hit_bf[0:P_MAX, 0 : spec * n_tiles],
            src=hit_i.reshape((P_MAX, spec * n_tiles))[0:P_MAX, 0 : spec * n_tiles],
        )

        hit_sum_psum = nl.ndarray((P_MAX, spec * n_tiles), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(
            dst=hit_sum_psum[0:1, 0 : spec * n_tiles],
            stationary=ones[0:P_MAX, 0:1],
            moving=hit_bf[0:P_MAX, 0 : spec * n_tiles],
        )
        hit_sum = nl.ndarray((P_MAX, spec, n_tiles), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(
            dst=hit_sum[0:1, 0:spec, 0:n_tiles],
            src=hit_sum_psum[0:1, 0 : spec * n_tiles].reshape((1, spec, n_tiles)),
        )
        row = nl.ndarray((P_MAX, spec, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(
            dst=row[0:1, 0:spec, 0:1],
            op=nl.maximum,
            data=hit_sum[0:1, 0:spec, 0:n_tiles],
            axis=2,
        )
        nisa.tensor_scalar(
            dst=row[0:1, 0:spec, 0:1],
            data=row[0:1, 0:spec, 0:1],
            op0=nl.greater,
            operand0=0.0,
        )
        row_t_psum = nl.ndarray((P_MAX, P_MAX), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_transpose(
            dst=row_t_psum[0:spec, 0:1],
            data=row[0:1, 0:spec].reshape((1, spec)),
        )
        nisa.tensor_copy(
            dst=selected[0:spec, tok : tok + 1],
            src=row_t_psum[0:spec, 0:1],
        )

    return selected


def append_spec_rows_sbuf(
    rows_bf: nl.NkiTensor,
    slot: int,
    packed_new: nl.NkiTensor,
    tok: int,
    mla: MlaDecodeShape,
) -> None:
    """Move one sequence's packed sibling rows onto leading partitions using only SBUF and PSUM."""
    spec, T = mla.spec, mla.num_tokens
    row_words = mla.kv_row_bytes // 2
    seq = tok // spec
    tile = mla.num_prior_tiles
    packed_bf = packed_new.view(nl.bfloat16)

    for word_tile in TiledRange(row_words, P_MAX):
        w0, w1, wsz = word_tile.start_offset, word_tile.end_offset, word_tile.size
        feature_psum = nl.ndarray((P_MAX, P_MAX), dtype=nl.bfloat16, buffer=nl.psum)
        nisa.nc_transpose(
            dst=feature_psum[0:wsz, 0:T],
            data=packed_bf[0:T, w0:w1],
        )
        feature_sbuf = nl.ndarray((P_MAX, P_MAX), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(
            dst=feature_sbuf[0:wsz, 0:T],
            src=feature_psum[0:wsz, 0:T],
            engine=nisa.engine.vector,
        )
        rows_psum = nl.ndarray((P_MAX, P_MAX), dtype=nl.bfloat16, buffer=nl.psum)
        nisa.nc_transpose(
            dst=rows_psum[0:spec, 0:wsz],
            data=feature_sbuf[0:wsz, seq * spec : (seq + 1) * spec],
        )
        nisa.tensor_copy(
            dst=rows_bf[0:spec, slot, tile, w0:w1],
            src=rows_psum[0:spec, 0:wsz],
            engine=nisa.engine.vector,
        )
