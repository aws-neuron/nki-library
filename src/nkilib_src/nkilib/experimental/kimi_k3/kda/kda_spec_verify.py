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

"""Kimi Delta Attention (KDA) speculative-decoding verify step for a batch of sequences, in the chunked (WY) form."""

import nki
import nki.isa as nisa
import nki.language as nl

from ....core.utils.kernel_assert import kernel_assert
from ....core.utils.kernel_helpers import get_lnc_shard

# Key and value head dimension: one (sequence, head) state is one [128, 128] fp32 tile.
_HEAD_DIM = 128


@nki.jit
def kda_spec_verify(
    state: nl.NkiTensor,
    has_initial_state: nl.NkiTensor,
    commit_k: nl.NkiTensor,
    commit_v: nl.NkiTensor,
    commit_g: nl.NkiTensor,
    commit_beta: nl.NkiTensor,
    q: nl.NkiTensor,
    k: nl.NkiTensor,
    v: nl.NkiTensor,
    g: nl.NkiTensor,
    beta: nl.NkiTensor,
):
    """
    KDA verify step of speculative decoding: commit the accepted tokens, then score the draft tokens.

    Per (sequence, head) pair, folds the previous step's RW commit tokens (the draft tokens it
    accepted; the others are masked with g = beta = 0) into the recurrent state, returns that
    committed state, and computes the outputs of the RW window tokens (this step's draft
    tokens) from it without writing their state. Intended usage: D = 128, RW * H <= 128 and
    RW from 1 to 16 (Kimi-K3 per rank: H = 3, RW = 4 to 16, B = 2 to 16 sequences under LNC2);
    any B >= 1.

    Dimensions:
        B: Number of sequences
        RW: Tokens per chunk: commit tokens per sequence, and window tokens per sequence
        H: Number of heads
        D: Key and value head dimension (128)
        R: Rows (sequence, token, head) of one group of sequences, at most 128

    Args:
        state (nl.NkiTensor): [B, H, D, D], fp32 recurrent state [key, value] of every
            (sequence, head) pair before the commit tokens. Not read for new sequences.
        has_initial_state (nl.NkiTensor): [B, 1], int32. 1 if state[b] holds sequence b's
            state; 0 for a new sequence, which starts from a zero state that the kernel writes
            itself, so state[b] may hold anything, NaN included.
        commit_k (nl.NkiTensor): [B, RW, H, D], fp32 L2-normalized keys of the commit tokens.
        commit_v (nl.NkiTensor): [B, RW, H, D], fp32 values of the commit tokens.
        commit_g (nl.NkiTensor): [B, RW, H, D], fp32 per-channel log decay (<= 0) of the
            commit tokens, 0 for a masked token.
        commit_beta (nl.NkiTensor): [B, RW, H], fp32 write strength (after the sigmoid) of the
            commit tokens, 0 for a masked token.
        q (nl.NkiTensor): [B, RW, H, D], fp32 queries of the window tokens, L2-normalized and
            scaled (normally by D ** -0.5).
        k (nl.NkiTensor): [B, RW, H, D], fp32 L2-normalized keys of the window tokens.
        v (nl.NkiTensor): [B, RW, H, D], fp32 values of the window tokens.
        g (nl.NkiTensor): [B, RW, H, D], fp32 per-channel log decay (<= 0) of the window tokens.
        beta (nl.NkiTensor): [B, RW, H], fp32 write strength (after the sigmoid) of the window
            tokens.

    Returns:
        out (nl.NkiTensor): [B, RW, H, D], fp32 outputs of the window tokens.
        committed_state (nl.NkiTensor): [B, H, D, D], fp32 state after the commit tokens, the
            state the next verify step starts from.

    Notes:
        - Why a separate kernel: a verify step processes RW commit tokens plus RW window tokens
          per sequence. The single-token kernels (kda_decode_batch, kda_tkg) would take 2 * RW
          calls for that, each paying the launch and its Scalar-bound preprocessing, and they
          update the state in place, while speculative decoding must not commit the draft
          tokens before it knows which ones are accepted. Here their state is never written:
          the next step commits the accepted ones as its commit tokens. The inputs are already
          activated (q, k normalized, g and beta final), as for kda_cte.
        - All (sequence, head) pairs of a group are processed at once. The rows (b, t, h) of a
          group of floor(128 / (RW * H)) sequences go on the partitions, and the per-pair
          RW x RW matrices form one R x R block-diagonal matrix whose cross-pair entries are
          masked to zero, so one instruction covers every pair. The masks are built in the
          kernel (iota and rank-1 matmuls). Under LNC2 each program takes half the sequences.
        - Each chunk (commit, window) uses the WY form of the gated delta rule with
          per-channel decay: G = inclusive cumulative sum of g, A[t, s] = sum_d k_t k_s
          exp(G_t - G_s) for s < t, T = (I + diag(beta) A)^-1, w = T (beta k exp(G)) and
          u = T (beta v). T^T comes from the transposed Horner recursion Y <- I - L^T Y with
          L = diag(beta) A: RW - 1 matmuls, whose rows come out exact in the order of back
          substitution.
        - Numerics: the pairwise factor exp(G_t - G_s) is the product of exp(G_t - G_m) and
          exp(G_m - G_s), anchored at token m = max(RW // 2 - 1, 0) in the middle of the chunk.
          With |g| <= g_max, each factor lies in [exp(-ceil(RW / 2) g_max), exp(ceil(RW / 2)
          g_max)]: [e^-20, e^20] for RW = 8 and g_max = 5. The products that the masks discard
          (later keys, other pairs) reach exp((RW - 1) g_max) before the mask multiplies them
          by zero, and must stay finite: (RW - 1) g_max < 88. For per-channel log decays in
          [-5, 0] (Kimi-K3's gate lower bound) that allows RW <= 18. The other exponents
          (exp(G), exp(G_last - G_t)) are <= 0.
        - Masked commit tokens (g = beta = 0) leave the state unchanged; their k and v must be
          finite. The outputs differ from the token-by-token recurrence by the rounding of the
          Scalar Engine's exp (about 1e-5 relative).

    Pseudocode:
        for each group of sequences of this program:
            for each (sequence b, head h) pair p of the group, all pairs at once:
                S0 = state[b, h] if has_initial_state[b] else 0
                for chunk in (commit tokens, window tokens):
                    G = cumsum_t(g)                                # [RW, D], inclusive
                    A[t, s] = sum_d k_t k_s exp(G_t - G_s)  (s < t)
                    T = (I + diag(beta) A)^-1                      # Horner recursion
                    w = T (beta k exp(G)), u = T (beta v)
                # commit tokens
                Kd = k exp(G_last - G)
                S1 = diag(exp(G_last)) S0 + Kd^T (u - w S0)
                committed_state[b, h] = S1
                # window tokens
                Aqk[t, s] = sum_d q_t k_s exp(G_t - G_s)  (s <= t)
                out[b, :, h] = (q exp(G) - Aqk w) S1 + Aqk u
    """
    B, RW, H, D = q.shape
    _validate_inputs(
        state=state,
        has_initial_state=has_initial_state,
        commit_k=commit_k,
        commit_v=commit_v,
        commit_g=commit_g,
        commit_beta=commit_beta,
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
    )
    P_MAX = nl.tile_size.pmax
    # (sequence, head) pairs whose [D, D] blocks fit one PSUM bank side by side.
    pairs_per_bank = nl.tile_size.psum_bank_fmax // D

    out = nl.ndarray((B, RW, H, D), dtype=nl.float32, buffer=nl.shared_hbm)
    committed_state = nl.ndarray((B, H, D, D), dtype=nl.float32, buffer=nl.shared_hbm)

    n_seqs_shard, seq_offset = get_lnc_shard(B)
    group_seqs = P_MAX // (RW * H)
    masks_by_group_seqs = {}
    for group_start in range(seq_offset, seq_offset + n_seqs_shard, group_seqs):
        n_seqs = min(group_seqs, seq_offset + n_seqs_shard - group_start)
        n_rows = n_seqs * RW * H
        n_pairs = n_seqs * H
        if n_seqs not in masks_by_group_seqs:
            masks_by_group_seqs[n_seqs] = _PairMasks(n_seqs=n_seqs, RW=RW, H=H)
        masks = masks_by_group_seqs[n_seqs]

        # ---- loads: rows (b, t, h) on the partitions ----
        commit_g_rows = _load_rows(src=commit_g, seq_start=group_start, n_seqs=n_seqs)
        commit_k_rows = _load_rows(src=commit_k, seq_start=group_start, n_seqs=n_seqs)
        commit_v_rows = _load_rows(src=commit_v, seq_start=group_start, n_seqs=n_seqs)
        g_rows = _load_rows(src=g, seq_start=group_start, n_seqs=n_seqs)
        k_rows = _load_rows(src=k, seq_start=group_start, n_seqs=n_seqs)
        v_rows = _load_rows(src=v, seq_start=group_start, n_seqs=n_seqs)
        q_rows = _load_rows(src=q, seq_start=group_start, n_seqs=n_seqs)
        commit_beta_rows = nl.ndarray((n_rows, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=commit_beta_rows,
            src=commit_beta.ap(pattern=[[1, n_rows], [1, 1]], offset=group_start * RW * H),
        )
        beta_rows = nl.ndarray((n_rows, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=beta_rows, src=beta.ap(pattern=[[1, n_rows], [1, 1]], offset=group_start * RW * H))

        # All the group's states in one DMA: [key, sequence, head, value].
        state_in = nl.ndarray((D, n_seqs, H, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=state_in, src=state[group_start : group_start + n_seqs].permute((2, 0, 1, 3)))
        # New sequences start from zero: overwrite their states, since 0 * NaN would be NaN.
        has_state = nl.ndarray((D, n_seqs), dtype=has_initial_state.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=has_state, src=has_initial_state.ap(pattern=[[0, D], [1, n_seqs]], offset=group_start))
        is_new = nl.ndarray((D, n_seqs), dtype=nl.uint8, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=is_new, data=has_state, op0=nl.equal, operand0=0.0)
        nisa.tensor_copy_predicated(
            dst=state_in,
            src=0.0,
            predicate=is_new.expand_dim(2).broadcast(2, H).expand_dim(3).broadcast(3, D),
        )
        state_pairs = state_in.reshape((D, n_pairs, D))

        # ---- state-independent part of both chunks, all pairs at once ----
        commit_lower, _, _ = _decay_matrix(
            masks=masks, g_rows=commit_g_rows, k_rows=commit_k_rows, beta_rows=commit_beta_rows
        )
        window_lower, window_decay_pos, window_k_neg = _decay_matrix(
            masks=masks, g_rows=g_rows, k_rows=k_rows, beta_rows=beta_rows
        )
        commit_inv_t, window_inv_t = _unit_lower_inverse_t(masks=masks, lowers=[commit_lower, window_lower], RW=RW)
        commit_w, commit_u = _wy_rows(
            masks=masks,
            inv_t=commit_inv_t,
            g_rows=commit_g_rows,
            k_rows=commit_k_rows,
            v_rows=commit_v_rows,
            beta_rows=commit_beta_rows,
        )
        window_w, window_u = _wy_rows(
            masks=masks, inv_t=window_inv_t, g_rows=g_rows, k_rows=k_rows, v_rows=v_rows, beta_rows=beta_rows
        )

        # ---- commit tokens: S1 = diag(exp(G_last)) S0 + M S0 + c, M = -Kd^T w, c = Kd^T u ----
        # Kd = k exp(G_last - G): the exclusive suffix sum of g is strict_lower^T g.
        suffix_g = nl.ndarray((n_rows, D), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=suffix_g, stationary=masks.strict_lower, moving=commit_g_rows)
        suffix_decay = nl.ndarray((n_rows, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=suffix_decay, op=nl.exp, data=suffix_g)
        k_dec = nl.ndarray((n_rows, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=k_dec, data1=commit_k_rows, data2=suffix_decay, op=nl.multiply)
        # exp(G_last) per pair, channels on the partitions: [D, n_pairs].
        total_g = nl.ndarray((D, n_pairs), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=total_g, stationary=commit_g_rows, moving=masks.pair_select)
        total_decay = nl.ndarray((D, n_pairs), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=total_decay, op=nl.exp, data=total_g)
        # Kd and u spread block-diagonally over the pairs: [R, n_pairs, D], zero outside the pair's rows.
        pair_mask = masks.pair_select.expand_dim(2).broadcast(2, D)
        k_dec_blocks = nl.ndarray((n_rows, n_pairs, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(
            dst=k_dec_blocks, data1=k_dec.expand_dim(1).broadcast(1, n_pairs), data2=pair_mask, op=nl.multiply
        )
        u_blocks = nl.ndarray((n_rows, n_pairs, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(
            dst=u_blocks, data1=commit_u.expand_dim(1).broadcast(1, n_pairs), data2=pair_mask, op=nl.multiply
        )
        # M^T = -w^T Kd per pair, pairs_per_bank pairs per matmul.
        m_t = nl.ndarray((D, n_pairs, D), dtype=nl.float32, buffer=nl.sbuf)
        for pair_start in range(0, n_pairs, pairs_per_bank):
            n_bank_pairs = min(pairs_per_bank, n_pairs - pair_start)
            w_kd = nl.ndarray((D, pairs_per_bank, D), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(
                dst=w_kd[0:D, 0:n_bank_pairs, 0:D],
                stationary=commit_w,
                moving=k_dec_blocks[0:n_rows, pair_start : pair_start + n_bank_pairs, 0:D],
            )
            nisa.tensor_scalar(
                dst=m_t[0:D, pair_start : pair_start + n_bank_pairs, 0:D],
                data=w_kd[0:D, 0:n_bank_pairs, 0:D],
                op0=nl.multiply,
                operand0=-1.0,
            )

        # ---- window tokens: o^T = S1^T a^T + b^T, a = q exp(G) - Aqk w, b = Aqk u ----
        q_t = nl.ndarray((D, n_rows), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_transpose(dst=q_t, data=q_rows)
        q_pos_t = nl.ndarray((D, n_rows), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=q_pos_t, data1=q_t, data2=window_decay_pos, op=nl.multiply)
        cum_g_t = nl.ndarray((D, n_rows), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=cum_g_t, stationary=g_rows, moving=masks.upper_incl)
        cum_decay_t = nl.ndarray((D, n_rows), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=cum_decay_t, op=nl.exp, data=cum_g_t)
        q_dec_t = nl.ndarray((D, n_rows), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=q_dec_t, data1=q_t, data2=cum_decay_t, op=nl.multiply)
        # Aqk^T[s, t] = Kneg_s . Qpos_t, kept for s <= t of the same pair.
        qk = nl.ndarray((n_rows, n_rows), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=qk, stationary=window_k_neg, moving=q_pos_t)
        qk_t = nl.ndarray((n_rows, n_rows), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=qk_t, data1=qk, data2=masks.upper_incl, op=nl.multiply)
        qk_w = nl.ndarray((D, n_rows), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=qk_w, stationary=window_w, moving=qk_t)
        a_t = nl.ndarray((D, n_rows), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=a_t, data1=q_dec_t, data2=qk_w, op=nl.subtract)
        # o^T [value, (b, t, h)] starts as b^T; each pair then adds S1^T a^T on its own columns.
        out_t = nl.ndarray((D, n_seqs, RW, H), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=out_t.reshape((D, n_rows)), stationary=window_u, moving=qk_t, accumulate=False)
        a_t_cols = a_t.reshape((D, n_seqs, RW, H))

        # ---- per pair: S1 = (M S0 + c) + exp(G_last) * S0, then the window outputs ----
        new_state = nl.ndarray((D, n_seqs, H, D), dtype=nl.float32, buffer=nl.sbuf)
        for seq_idx in range(n_seqs):
            for head_idx in range(H):
                pair_idx = seq_idx * H + head_idx
                state_update = nl.ndarray((D, D), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(
                    dst=state_update,
                    stationary=m_t[0:D, pair_idx, 0:D],
                    moving=state_pairs[0:D, pair_idx, 0:D],
                    accumulate=False,
                )
                nisa.nc_matmul(
                    dst=state_update,
                    stationary=k_dec,
                    moving=u_blocks[0:n_rows, pair_idx, 0:D],
                    accumulate=True,
                )
                pair_state = new_state[0:D, seq_idx, head_idx, 0:D]
                nisa.scalar_tensor_tensor(
                    dst=pair_state,
                    data=state_pairs[0:D, pair_idx, 0:D],
                    op0=nl.multiply,
                    operand0=total_decay[0:D, pair_idx : pair_idx + 1],
                    op1=nl.add,
                    operand1=state_update,
                )
                nisa.nc_matmul(
                    dst=out_t[0:D, seq_idx, 0:RW, head_idx],
                    stationary=pair_state,
                    moving=a_t_cols[0:D, seq_idx, 0:RW, head_idx],
                    accumulate=True,
                )
            nisa.dma_copy(
                dst=committed_state[group_start + seq_idx].permute((1, 0, 2)),
                src=new_state[0:D, seq_idx, 0:H, 0:D],
            )

        # ---- outputs: o^T -> rows (b, t, h) ----
        out_t_sb = nl.ndarray((D, n_rows), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=out_t_sb, src=out_t.reshape((D, n_rows)))
        out_rows_ps = nl.ndarray((n_rows, D), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_transpose(dst=out_rows_ps, data=out_t_sb)
        out_rows = nl.ndarray((n_rows, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=out_rows, src=out_rows_ps)
        nisa.dma_copy(dst=out.ap(pattern=[[D, n_rows], [1, D]], offset=group_start * RW * H * D), src=out_rows)

    return out, committed_state


def _validate_inputs(
    state: nl.NkiTensor,
    has_initial_state: nl.NkiTensor,
    commit_k: nl.NkiTensor,
    commit_v: nl.NkiTensor,
    commit_g: nl.NkiTensor,
    commit_beta: nl.NkiTensor,
    q: nl.NkiTensor,
    k: nl.NkiTensor,
    v: nl.NkiTensor,
    g: nl.NkiTensor,
    beta: nl.NkiTensor,
):
    """Check the shapes and dtypes kda_spec_verify supports."""
    B, RW, H, D = q.shape
    kernel_assert(D == _HEAD_DIM, f"kda_spec_verify requires D == {_HEAD_DIM}, got D={D}")
    kernel_assert(RW >= 1, f"kda_spec_verify requires RW >= 1, got RW={RW}")
    kernel_assert(
        RW * H <= nl.tile_size.pmax,
        f"kda_spec_verify requires RW * H <= {nl.tile_size.pmax}, got RW={RW}, H={H}",
    )
    token_shape = (B, RW, H, D)
    for name, tensor in (
        ("commit_k", commit_k),
        ("commit_v", commit_v),
        ("commit_g", commit_g),
        ("q", q),
        ("k", k),
        ("v", v),
        ("g", g),
    ):
        kernel_assert(tuple(tensor.shape) == token_shape, f"{name} shape {tensor.shape} must be {token_shape}")
        kernel_assert(tensor.dtype == nl.float32, f"{name} dtype must be float32, got {tensor.dtype}")
    for name, tensor in (("commit_beta", commit_beta), ("beta", beta)):
        kernel_assert(tuple(tensor.shape) == (B, RW, H), f"{name} shape {tensor.shape} must be {(B, RW, H)}")
        kernel_assert(tensor.dtype == nl.float32, f"{name} dtype must be float32, got {tensor.dtype}")
    kernel_assert(tuple(state.shape) == (B, H, D, D), f"state shape {state.shape} must be {(B, H, D, D)}")
    kernel_assert(state.dtype == nl.float32, f"state dtype must be float32, got {state.dtype}")
    kernel_assert(
        tuple(has_initial_state.shape) == (B, 1),
        f"has_initial_state shape {has_initial_state.shape} must be {(B, 1)}",
    )
    kernel_assert(
        has_initial_state.dtype == nl.int32,
        f"has_initial_state dtype must be int32, got {has_initial_state.dtype}",
    )


class _PairMasks(nl.NKIObject):
    """0/1 matrices over the rows (b, t, h) of one group of n_seqs sequences, R = n_seqs * RW * H.

    For rows i, j of the same (sequence, head) pair:
        upper_incl[i, j]   = [t_i <= t_j]     upper_incl^T @ g is the inclusive cumulative sum G
        strict_lower[i, j] = [t_i > t_j]      strict_lower^T @ g is G_last - G
        anchored[i, j]     = upper_incl[i, j] - [t_i <= m]   anchored^T @ g is G - G_m
    and 0 across pairs; pair_select[i, p] = [pair(i) == p] ([R, n_pairs]); identity is I_R.
    """

    def __init__(self, n_seqs: int, RW: int, H: int):
        n_rows, n_pairs = n_seqs * RW * H, n_seqs * H
        anchor = max(RW // 2 - 1, 0)
        ones = nl.ndarray((1, n_rows), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=ones, value=1.0)
        # Per-row pair id b * H + h, token t, and their negations, as [1, R] rows.
        pair_row = nl.ndarray((1, n_rows), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=pair_row, pattern=[[H, n_seqs], [0, RW], [1, H]])
        neg_pair_row = nl.ndarray((1, n_rows), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=neg_pair_row, pattern=[[-H, n_seqs], [0, RW], [-1, H]])
        token_row = nl.ndarray((1, n_rows), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=token_row, pattern=[[0, n_seqs], [1, RW], [0, H]])
        neg_token_row = nl.ndarray((1, n_rows), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=neg_token_row, pattern=[[0, n_seqs], [-1, RW], [0, H]])
        neg_pair_ids = nl.ndarray((1, n_pairs), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=neg_pair_ids, pattern=[[-1, n_pairs]])
        anchor_row = nl.ndarray((1, n_rows), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=anchor_row, data=token_row, op0=nl.less_equal, operand0=float(anchor))

        # Row-minus-column differences as two rank-1 matmuls: diff[i, j] = f(i) - f(j).
        pair_diff = nl.ndarray((n_rows, n_rows), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=pair_diff, stationary=pair_row, moving=ones, accumulate=False)
        nisa.nc_matmul(dst=pair_diff, stationary=ones, moving=neg_pair_row, accumulate=True)
        token_diff = nl.ndarray((n_rows, n_rows), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=token_diff, stationary=token_row, moving=ones, accumulate=False)
        nisa.nc_matmul(dst=token_diff, stationary=ones, moving=neg_token_row, accumulate=True)
        pair_id_diff = nl.ndarray((n_rows, n_pairs), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=pair_id_diff, stationary=pair_row, moving=ones[0:1, 0:n_pairs], accumulate=False)
        nisa.nc_matmul(dst=pair_id_diff, stationary=ones, moving=neg_pair_ids, accumulate=True)
        anchor_col_ps = nl.ndarray((n_rows, 1), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=anchor_col_ps, stationary=anchor_row, moving=ones[0:1, 0:1], accumulate=False)
        anchor_col = nl.ndarray((n_rows, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=anchor_col, src=anchor_col_ps)

        same_pair = nl.ndarray((n_rows, n_rows), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=same_pair, data=pair_diff, op0=nl.equal, operand0=0.0)
        self.upper_incl = nl.ndarray((n_rows, n_rows), dtype=nl.float32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(
            dst=self.upper_incl,
            data=token_diff,
            op0=nl.less_equal,
            operand0=0.0,
            op1=nl.multiply,
            operand1=same_pair,
        )
        self.strict_lower = nl.ndarray((n_rows, n_rows), dtype=nl.float32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(
            dst=self.strict_lower,
            data=token_diff,
            op0=nl.greater,
            operand0=0.0,
            op1=nl.multiply,
            operand1=same_pair,
        )
        # anchored = upper_incl - same_pair * [t_i <= m]
        self.anchored = nl.ndarray((n_rows, n_rows), dtype=nl.float32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(
            dst=self.anchored,
            data=same_pair,
            op0=nl.multiply,
            operand0=anchor_col,
            op1=nl.subtract,
            operand1=self.upper_incl,
            reverse1=True,
        )
        self.pair_select = nl.ndarray((n_rows, n_pairs), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=self.pair_select, data=pair_id_diff, op0=nl.equal, operand0=0.0)
        row_minus_col = nl.ndarray((n_rows, n_rows), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=row_minus_col, pattern=[[-1, n_rows]], channel_multiplier=1)
        self.identity = nl.ndarray((n_rows, n_rows), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=self.identity, data=row_minus_col, op0=nl.equal, operand0=0.0)


def _load_rows(src: nl.NkiTensor, seq_start: int, n_seqs: int) -> nl.NkiTensor:
    """Load the rows (b, t, h) of n_seqs sequences of a [B, RW, H, D] tensor as an [R, D] tile."""
    _, RW, H, D = src.shape
    n_rows = n_seqs * RW * H
    rows = nl.ndarray((n_rows, D), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=rows, src=src.ap(pattern=[[D, n_rows], [1, D]], offset=seq_start * RW * H * D))
    return rows


def _decay_matrix(masks: _PairMasks, g_rows: nl.NkiTensor, k_rows: nl.NkiTensor, beta_rows: nl.NkiTensor):
    """L = diag(beta) A of one chunk, with A[i, j] = sum_d k_i k_j exp(G_i - G_j) for t_j < t_i, same pair.

    The pairwise factor is split at the anchor token m: k_i exp(G_i - G_m) times k_j exp(G_m - G_j).
    Returns (L [R, R], exp(G - G_m)^T [D, R], (k exp(G_m - G))^T [D, R]); the window chunk reuses the
    last two for its query-key matrix.
    """
    n_rows, D = k_rows.shape
    anchored_g_t = nl.ndarray((D, n_rows), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=anchored_g_t, stationary=g_rows, moving=masks.anchored)
    k_t = nl.ndarray((D, n_rows), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_transpose(dst=k_t, data=k_rows)
    decay_pos = nl.ndarray((D, n_rows), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=decay_pos, op=nl.exp, data=anchored_g_t)
    decay_neg = nl.ndarray((D, n_rows), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=decay_neg, op=nl.exp, data=anchored_g_t, scale=-1.0)
    k_pos = nl.ndarray((D, n_rows), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=k_pos, data1=k_t, data2=decay_pos, op=nl.multiply)
    k_neg = nl.ndarray((D, n_rows), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=k_neg, data1=k_t, data2=decay_neg, op=nl.multiply)
    kk = nl.ndarray((n_rows, n_rows), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=kk, stationary=k_pos, moving=k_neg)
    lower = nl.ndarray((n_rows, n_rows), dtype=nl.float32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(
        dst=lower, data=kk, op0=nl.multiply, operand0=beta_rows, op1=nl.multiply, operand1=masks.strict_lower
    )
    return lower, decay_pos, k_neg


def _unit_lower_inverse_t(masks: _PairMasks, lowers: list, RW: int) -> list:
    """Y = ((I + L)^-1)^T for each strictly lower L of lowers, by the Horner recursion Y <- I - L^T Y.

    L^T is nilpotent of order RW, so RW - 1 steps from Y = I are exact. The chunks' recursions are
    interleaved, step by step, so that one chunk's matmul overlaps the other's subtraction.
    """
    inverses = [masks.identity for _ in lowers]
    for _ in range(RW - 1):
        next_inverses = []
        for lower, inverse in zip(lowers, inverses):
            n_rows = lower.shape[0]
            l_t_y = nl.ndarray((n_rows, n_rows), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=l_t_y, stationary=lower, moving=inverse)
            next_inverse = nl.ndarray((n_rows, n_rows), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=next_inverse, data1=masks.identity, data2=l_t_y, op=nl.subtract)
            next_inverses.append(next_inverse)
        inverses = next_inverses
    return inverses


def _wy_rows(
    masks: _PairMasks,
    inv_t: nl.NkiTensor,
    g_rows: nl.NkiTensor,
    k_rows: nl.NkiTensor,
    v_rows: nl.NkiTensor,
    beta_rows: nl.NkiTensor,
):
    """w = T (beta k exp(G)) and u = T (beta v) of one chunk as [R, D] rows, from inv_t = T^T."""
    n_rows, D = k_rows.shape
    cum_g = nl.ndarray((n_rows, D), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=cum_g, stationary=masks.upper_incl, moving=g_rows)
    cum_decay = nl.ndarray((n_rows, D), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=cum_decay, op=nl.exp, data=cum_g)
    k_scaled = nl.ndarray((n_rows, D), dtype=nl.float32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(
        dst=k_scaled, data=k_rows, op0=nl.multiply, operand0=beta_rows, op1=nl.multiply, operand1=cum_decay
    )
    v_scaled = nl.ndarray((n_rows, D), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=v_scaled, data=v_rows, op0=nl.multiply, operand0=beta_rows)
    w_ps = nl.ndarray((n_rows, D), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=w_ps, stationary=inv_t, moving=k_scaled)
    u_ps = nl.ndarray((n_rows, D), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=u_ps, stationary=inv_t, moving=v_scaled)
    w = nl.ndarray((n_rows, D), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=w, src=w_ps)
    u = nl.ndarray((n_rows, D), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=u, src=u_ps)
    return w, u
