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
GLM5.3 DSA indexer score primitives shared by ``indexer_kv_score`` and ``indexer_kv_score_topk_fused``: the
key projection and norm, RoPE, the query and head-weight loads, the per-chunk score and head sum, the block
eviction, and this step's own keys scored from SBUF and written to the cache.
"""

import nki.isa as nisa
import nki.language as nl

from ...utils.kernel_assert import kernel_assert
from ...utils.kernel_helpers import div_ceil
from ..mla_tkg.mla_proj_primitives import linear
from .indexer_constants import F_MAX, P_MAX, IndexerScoreShape


def score_current_keys(
    k_new_sbuf: nl.NkiTensor,
    q_t_sbuf: nl.NkiTensor,
    head_w_sbuf: list[nl.NkiTensor],
    new_slot_mapping: nl.NkiTensor,
    positions: nl.NkiTensor,
    shapes: IndexerScoreShape,
    key_start: int,
    key_count: int,
) -> tuple[nl.NkiTensor, nl.NkiTensor, int, int]:
    """
    Score this step's projected keys directly from SBUF, for :func:`scatter_current_keys` to write the
    causal ones into ``scores_out``, whose column ``i`` is local key ``key_start + i``; a current key
    outside the window is skipped.

    ``indexer_kv_score``'s key scan fills every current-step cache column with the mask sentinel, because the
    residency threshold is strictly below ``positions[0]``. The scatter overwrites exactly
    the owned, position-consistent and causal current columns. Invalid, non-owning and future rows skip
    their scatter and therefore retain the sentinel.

    Returns:
        ``(score_pairs, offsets, pairs, num_tokens)``: pair ``(tok, j)``'s score and flat
        ``scores_out`` offset on partition ``tok * T + j``, past the end for a pair that is skipped.
    """
    T, NH, HD = shapes.num_tokens, shapes.num_heads, shapes.head_dim
    dtype = shapes.dtype
    oob_score = T * key_count

    k_t_psum = nl.ndarray((P_MAX, P_MAX), dtype=dtype, buffer=nl.psum)
    nisa.nc_transpose(
        dst=k_t_psum[0:HD, 0:T],
        data=k_new_sbuf[0:T, 0:HD],
    )
    k_t_sbuf = nl.ndarray((P_MAX, P_MAX), dtype=dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=k_t_sbuf[0:HD, 0:T], src=k_t_psum[0:HD, 0:T])

    head_sum_psum = nl.ndarray((P_MAX, P_MAX), dtype=nl.float32, buffer=nl.psum)
    for group in range(shapes.num_token_groups):
        gp = shapes.group_partitions(group)
        t0 = group * shapes.tokens_per_group
        raw_psum = nl.ndarray((P_MAX, P_MAX), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(
            dst=raw_psum[0:gp, 0:T],
            stationary=q_t_sbuf[0:HD, t0 * NH : t0 * NH + gp],
            moving=k_t_sbuf[0:HD, 0:T],
        )
        relu_sbuf = nl.ndarray((P_MAX, P_MAX), dtype=dtype, buffer=nl.sbuf)
        nisa.activation(
            dst=relu_sbuf[0:gp, 0:T],
            op=nl.relu,
            data=raw_psum[0:gp, 0:T],
        )
        nisa.nc_matmul(
            dst=head_sum_psum[0:T, 0:T],
            stationary=head_w_sbuf[group][0:gp, 0:T],
            moving=relu_sbuf[0:gp, 0:T],
            accumulate=group > 0,
        )

    head_sum_sbuf = nl.ndarray((P_MAX, P_MAX), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(
        dst=head_sum_sbuf[0:T, 0:T],
        src=head_sum_psum[0:T, 0:T],
    )
    # ONE scatter for every (query, current key) pair instead of one per query token: those serialized,
    # each waiting for the previous write into the same tensor to land (~2.4 us apiece). A scatter's
    # index tile takes one element per partition, so pair (tok, j) sits on partition tok * T + j. Its
    # offsets are built there from broadcast rows and one-hot picks, with the same tests as before: key
    # j is owned (its cache slot is its position's), inside this window, and causal for query tok; a
    # pair that fails any test aims past the end and is skipped. None of it depends on the scores, so it
    # runs while they are computed. Every value is an integer below 2**24, exact in fp32.
    pairs = T * T
    kernel_assert(
        pairs <= P_MAX and T & (T - 1) == 0,
        f"the batched current-key scatter puts T * T = {pairs} pairs on partitions and needs T a power of two",
    )
    pair_i32 = nl.ndarray((P_MAX, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(pair_i32[0:pairs, 0:1], pattern=[[0, 1]], offset=0, channel_multiplier=1)
    key_i32 = nl.ndarray((P_MAX, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=key_i32[0:pairs, 0:1], data=pair_i32[0:pairs, 0:1], op0=nl.bitwise_and, operand0=T - 1)
    query_i32 = nl.ndarray((P_MAX, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=query_i32[0:pairs, 0:1], data=pair_i32[0:pairs, 0:1], op0=nl.right_shift, operand0=T.bit_length() - 1
    )
    key_f32 = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=key_f32[0:pairs, 0:1], src=key_i32[0:pairs, 0:1])
    query_f32 = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=query_f32[0:pairs, 0:1], src=query_i32[0:pairs, 0:1])
    column_i32 = nl.ndarray((P_MAX, T), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(column_i32[0:pairs, 0:T], pattern=[[1, T]], offset=0, channel_multiplier=0)
    column = nl.ndarray((P_MAX, T), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=column[0:pairs, 0:T], src=column_i32[0:pairs, 0:T])
    pick_key = nl.ndarray((P_MAX, T), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=pick_key[0:pairs, 0:T], data=column[0:pairs, 0:T], op0=nl.equal, operand0=key_f32[0:pairs, 0:1]
    )
    pick_query = nl.ndarray((P_MAX, T), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=pick_query[0:pairs, 0:T], data=column[0:pairs, 0:T], op0=nl.equal, operand0=query_f32[0:pairs, 0:1]
    )

    def picked(row: nl.NkiTensor, pick: nl.NkiTensor) -> nl.NkiTensor:
        """``row[pick]`` on every pair partition: the one-hot weighted sum of a broadcast [T] row."""
        row_i32 = nl.ndarray((P_MAX, T), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=row_i32[0:pairs, 0:T], src=row[0:T].reshape((1, T)).broadcast(0, pairs))
        row_f32 = nl.ndarray((P_MAX, T), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=row_f32[0:pairs, 0:T], src=row_i32[0:pairs, 0:T])
        nisa.tensor_tensor(
            dst=row_f32[0:pairs, 0:T], data1=row_f32[0:pairs, 0:T], data2=pick[0:pairs, 0:T], op=nl.multiply
        )
        out = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(out[0:pairs, 0:1], op=nl.add, data=row_f32[0:pairs, 0:T], axis=1)
        return out

    key_pos = picked(positions, pick_key)
    query_pos = picked(positions, pick_query)
    key_slot = picked(new_slot_mapping, pick_key)

    # owned: slot_j == positions_j - key_base.
    live = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=live[0:pairs, 0:1], data=key_pos[0:pairs, 0:1], op0=nl.subtract, operand0=float(shapes.key_base)
    )
    nisa.tensor_tensor(dst=live[0:pairs, 0:1], data1=key_slot[0:pairs, 0:1], data2=live[0:pairs, 0:1], op=nl.equal)
    # The slot as a column of this window's scores; ownership above is tested on the whole range.
    window = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=window[0:pairs, 0:1], data=key_slot[0:pairs, 0:1], op0=nl.subtract, operand0=float(key_start)
    )
    test = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=test[0:pairs, 0:1], data=window[0:pairs, 0:1], op0=nl.greater_equal, operand0=0.0)
    nisa.tensor_tensor(dst=live[0:pairs, 0:1], data1=live[0:pairs, 0:1], data2=test[0:pairs, 0:1], op=nl.multiply)
    nisa.tensor_scalar(dst=test[0:pairs, 0:1], data=window[0:pairs, 0:1], op0=nl.less, operand0=float(key_count))
    nisa.tensor_tensor(dst=live[0:pairs, 0:1], data1=live[0:pairs, 0:1], data2=test[0:pairs, 0:1], op=nl.multiply)
    # causal: positions_j <= positions_tok.
    nisa.tensor_tensor(
        dst=test[0:pairs, 0:1], data1=key_pos[0:pairs, 0:1], data2=query_pos[0:pairs, 0:1], op=nl.less_equal
    )
    nisa.tensor_tensor(dst=live[0:pairs, 0:1], data1=live[0:pairs, 0:1], data2=test[0:pairs, 0:1], op=nl.multiply)
    # offset = live * (tok * key_count + window - oob) + oob.
    offset = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=offset[0:pairs, 0:1],
        data=query_f32[0:pairs, 0:1],
        op0=nl.multiply,
        operand0=float(key_count),
        op1=nl.subtract,
        operand1=float(oob_score),
    )
    nisa.tensor_tensor(dst=offset[0:pairs, 0:1], data1=offset[0:pairs, 0:1], data2=window[0:pairs, 0:1], op=nl.add)
    nisa.tensor_tensor(dst=offset[0:pairs, 0:1], data1=offset[0:pairs, 0:1], data2=live[0:pairs, 0:1], op=nl.multiply)
    nisa.tensor_scalar(dst=offset[0:pairs, 0:1], data=offset[0:pairs, 0:1], op0=nl.add, operand0=float(oob_score))
    offset_u32 = nl.ndarray((P_MAX, 1), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=offset_u32[0:pairs, 0:1], src=offset[0:pairs, 0:1])

    # The scores [tok, j] onto the pair partitions, through a 2-byte-per-pair HBM scratch.
    score_hbm = nl.ndarray((T, T), dtype=nl.bfloat16, buffer=nl.private_hbm)
    nisa.dma_copy(dst=score_hbm[0:T, 0:T], src=head_sum_sbuf[0:T, 0:T])
    score_pairs = nl.ndarray((P_MAX, 1), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=score_pairs[0:pairs, 0:1], src=score_hbm.reshape((pairs, 1)))
    return score_pairs, offset_u32, pairs, T


def scatter_current_keys(
    scores_out: nl.NkiTensor, score_pairs: nl.NkiTensor, offsets: nl.NkiTensor, pairs: int, num_tokens: int
) -> None:
    """Scatter :func:`score_current_keys`'s pairs into ``scores_out``, skipping those aimed past its end."""
    nisa.dma_copy(
        dst=scores_out.reshape((num_tokens * scores_out.shape[1], 1)).ap(
            pattern=[[1, pairs], [1, 1]],
            offset=0,
            vector_offset=offsets[0:pairs, 0:1],
            indirect_dim=0,
        ),
        src=score_pairs[0:pairs, 0:1],
        oob_mode=nisa.oob_mode.skip,
    )


def project_and_norm_key(
    hidden_tiles_sbuf: nl.NkiTensor,
    wk: nl.NkiTensor,
    k_norm_weight: nl.NkiTensor,
    k_norm_bias: nl.NkiTensor,
    eps: float,
    shapes: IndexerScoreShape,
) -> nl.NkiTensor:
    """
    Projects this step's hidden states to one key per token and applies the LayerNorm.

    Returns ``[P_MAX, head_dim]``. The norm is a TRUE LayerNorm -- it subtracts the mean and adds a
    bias -- so ``mla_proj_primitives.rmsnorm_inplace`` is not a substitute: that one never centres and
    has no bias term.
    """

    T, HD = shapes.num_tokens, shapes.head_dim

    k_sbuf = linear(hidden_tiles_sbuf, wk, T)

    gain_sbuf = nl.ndarray((P_MAX, HD), dtype=nl.float32, buffer=nl.sbuf)
    bias_sbuf = nl.ndarray((P_MAX, HD), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=gain_sbuf[0:T, 0:HD], src=k_norm_weight[0:1, 0:HD].broadcast(0, T), dge_mode=nisa.dge_mode.none)
    nisa.dma_copy(dst=bias_sbuf[0:T, 0:HD], src=k_norm_bias[0:1, 0:HD].broadcast(0, T), dge_mode=nisa.dge_mode.none)

    _layernorm_inplace(k_sbuf[0:P_MAX, 0:HD], gain_sbuf, bias_sbuf, T, eps)

    return k_sbuf


def _layernorm_inplace(
    x_sbuf: nl.NkiTensor,
    gain_sbuf: nl.NkiTensor,
    bias_sbuf: nl.NkiTensor,
    P: int,
    eps: float,
) -> None:
    """
    Applies ``x = (x - mean(x)) * rsqrt(var(x) + eps) * gain + bias`` in place, in fp32.

    Ported from the DeepSeek-V3.2 indexer rather than derived: the variance is taken about the
    already-centred data, so it never forms ``E[x^2] - E[x]^2`` and cannot lose precision to
    cancellation when the projection output is far from zero-mean. The mean carries its own
    ``1 / head_dim``; the variance's rides the rsqrt's scale.
    """

    F = x_sbuf.shape[1]

    scratch = nl.ndarray((P_MAX, F), dtype=nl.float32, buffer=nl.sbuf)
    stat = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)

    nisa.activation_reduce(
        dst=scratch[0:P, 0:F],
        op=nl.copy,
        data=x_sbuf[0:P, 0:F],
        reduce_op=nl.add,
        reduce_res=stat[0:P, 0:1],
    )
    nisa.tensor_scalar(dst=stat[0:P, 0:1], data=stat[0:P, 0:1], op0=nl.multiply, operand0=1.0 / F)
    nisa.tensor_scalar(dst=x_sbuf[0:P, 0:F], data=x_sbuf[0:P, 0:F], op0=nl.subtract, operand0=stat[0:P, 0:1])

    nisa.activation_reduce(
        dst=scratch[0:P, 0:F],
        op=nl.square,
        data=x_sbuf[0:P, 0:F],
        reduce_op=nl.add,
        reduce_res=stat[0:P, 0:1],
    )
    nisa.activation(stat[0:P, 0:1], op=nl.rsqrt, data=stat[0:P, 0:1], scale=1.0 / F, bias=eps)

    nisa.scalar_tensor_tensor(
        dst=x_sbuf[0:P, 0:F],
        data=x_sbuf[0:P, 0:F],
        op0=nl.multiply,
        operand0=stat[0:P, 0:1],
        op1=nl.multiply,
        operand1=gain_sbuf[0:P, 0:F],
    )
    nisa.tensor_tensor(dst=x_sbuf[0:P, 0:F], data1=x_sbuf[0:P, 0:F], data2=bias_sbuf[0:P, 0:F], op=nl.add)


def rope_leading_hf_half_packed_inplace(
    x_sbuf: nl.NkiTensor,
    cos_sbuf: nl.NkiTensor,
    sin_sbuf: nl.NkiTensor,
    P: int,
) -> None:
    """
    Rotate the leading interleaved pairs into HF's half-packed indexer layout.

    ``modeling_glm_moe_dsa.apply_rotary_pos_emb_interleave`` reads pairs ``(2i, 2i + 1)`` but returns
    ``cat([all_even_rotated, all_odd_rotated])``. The true indexer cache is stored directly from that
    result, so both newly published keys and queries must use the same feature permutation. This is
    intentionally indexer-local; MLA has its own half-split helper because its feature offsets and
    block strides differ from the indexer contract.

    The unrotated tail begins at ``2 * cos_sbuf.shape[1]`` and is left untouched.
    """

    rope_dim_half = cos_sbuf.shape[1]
    partition_stride = x_sbuf.shape[1]
    pair_pattern = [[partition_stride, P], [2, rope_dim_half]]

    even = x_sbuf.ap(pattern=pair_pattern, offset=0)
    odd = x_sbuf.ap(pattern=pair_pattern, offset=1)

    even_out = nl.ndarray((P_MAX, rope_dim_half), dtype=nl.float32, buffer=nl.sbuf)
    odd_out = nl.ndarray((P_MAX, rope_dim_half), dtype=nl.float32, buffer=nl.sbuf)
    scratch = nl.ndarray((P_MAX, rope_dim_half), dtype=nl.float32, buffer=nl.sbuf)

    nisa.tensor_tensor(
        dst=even_out[0:P, 0:rope_dim_half],
        data1=even,
        data2=cos_sbuf[0:P, 0:rope_dim_half],
        op=nl.multiply,
    )
    nisa.tensor_tensor(
        dst=scratch[0:P, 0:rope_dim_half],
        data1=odd,
        data2=sin_sbuf[0:P, 0:rope_dim_half],
        op=nl.multiply,
    )
    nisa.tensor_tensor(
        dst=even_out[0:P, 0:rope_dim_half],
        data1=even_out[0:P, 0:rope_dim_half],
        data2=scratch[0:P, 0:rope_dim_half],
        op=nl.subtract,
    )

    nisa.tensor_tensor(
        dst=odd_out[0:P, 0:rope_dim_half],
        data1=odd,
        data2=cos_sbuf[0:P, 0:rope_dim_half],
        op=nl.multiply,
    )
    nisa.tensor_tensor(
        dst=scratch[0:P, 0:rope_dim_half],
        data1=even,
        data2=sin_sbuf[0:P, 0:rope_dim_half],
        op=nl.multiply,
    )
    nisa.tensor_tensor(
        dst=odd_out[0:P, 0:rope_dim_half],
        data1=odd_out[0:P, 0:rope_dim_half],
        data2=scratch[0:P, 0:rope_dim_half],
        op=nl.add,
    )

    nisa.tensor_copy(
        dst=x_sbuf[0:P, 0:rope_dim_half],
        src=even_out[0:P, 0:rope_dim_half],
    )
    nisa.tensor_copy(
        dst=x_sbuf[0:P, rope_dim_half : 2 * rope_dim_half],
        src=odd_out[0:P, 0:rope_dim_half],
    )


def store_new_keys(
    k_cache: nl.NkiTensor,
    k_new_sbuf: nl.NkiTensor,
    new_slot_mapping: nl.NkiTensor,
    shapes: IndexerScoreShape,
) -> None:
    """
    Scatters this step's keys into the cache, skipping any token this rank does not own.

    The write is pure bookkeeping for LATER steps: this step's own keys are excluded from the score
    (see the kernel's ``base_position`` note), so there is no write-then-read ordering hazard here at
    all -- unlike the MLA cache, which must reason about it.
    """

    T, HD = shapes.num_tokens, shapes.head_dim

    slot_sbuf = nl.ndarray((T, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=slot_sbuf[0:T, 0:1], src=new_slot_mapping[0:T].reshape((T, 1)))

    nisa.dma_copy(
        dst=k_cache.ap(
            pattern=[[HD, T], [1, HD]],
            offset=0,
            vector_offset=slot_sbuf.ap(pattern=[[1, T], [1, 1]], offset=0),
            indirect_dim=0,
        ),
        src=k_new_sbuf[0:T, 0:HD],
        oob_mode=nisa.oob_mode.skip,
    )


def head_sum_weights(
    hidden_tiles_sbuf: nl.NkiTensor,
    weights_proj: nl.NkiTensor,
    shapes: IndexerScoreShape,
) -> list[nl.NkiTensor]:
    """
    Builds the matrices that do the head weighting AND the head sum in one matmul.

    Returns one ``[P_MAX, T_q]`` tile per token group. Entry ``[i * num_heads + h, t]`` is
    ``w[t, h] * (num_heads * head_dim) ** -0.5`` exactly when ``t`` is that group's ``i``-th token, and
    zero everywhere else. So

        dst[t, key] = sum over (i, h) of W[i * num_heads + h, t] * relu(score)[i * num_heads + h, key]

    weights each of a token's own heads and sums them, in a single instruction, on the PE.

    Why the PE at all: with keys on the free axis the head axis lies on PARTITIONS, and no Vector,
    Scalar or GpSimd instruction reduces across partitions. The PE is the only engine that does, and it
    is otherwise idle in this kernel.

    Why the weight rides the stationary rather than a separate per-partition multiply: the obvious
    alternative is a two-operator ``tensor_scalar`` fusing ``relu`` with a per-partition ``w``, but
    ``(nl.maximum, nl.multiply)`` is not a pair the Scalar Engine implements -- it accepts only
    ``(multiply, add)``, ``(multiply, None)`` and ``(add, None)`` -- so that form would be pinned to the
    Vector Engine and make Vector the bottleneck. Folding ``w`` into the stationary leaves a plain
    ``nisa.activation`` relu, which is Scalar-native, and costs no instruction at all.

    Precision is unaffected. ``weights_proj``'s output already leaves ``linear`` in the kernel dtype,
    and at GLM5.3's shape the folded scale is ``(32 * 128) ** -0.5 = 1/64`` exactly -- a power of two,
    so applying it only changes an exponent. The products themselves are exact: a bfloat16 times a
    bfloat16 accumulates into fp32 PSUM without rounding.

    The partition move here MUST go through the PE, not the DMA. A small partition-strided SBUF-to-SBUF
    DMA is dominated by descriptor setup, not bytes, and because the last one gates the second token
    group's head sum, a one-DMA-per-token version serializes the whole kernel behind itself. A transpose
    does the same move in a few nanoseconds.
    """

    T, NH = shapes.num_tokens, shapes.num_heads
    dtype = shapes.dtype
    fold = float(NH * shapes.head_dim) ** -0.5

    w_sbuf = linear(hidden_tiles_sbuf, weights_proj, T)

    w_scaled_sbuf = nl.ndarray((P_MAX, NH), dtype=dtype, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=w_scaled_sbuf[0:T, 0:NH], data=w_sbuf[0:T, 0:NH], op0=nl.multiply, operand0=fold)

    # One transpose per token slot in a group, each landing [head, token] at that slot's partition
    # block, so stacked[i * num_heads + h, t] = w[t, h] for every slot i. The block start is
    # 32-aligned by tokens_per_group, which is what makes the offset slice legal.
    stacked_psum = nl.ndarray((P_MAX, T), dtype=dtype, buffer=nl.psum)
    for i in range(shapes.tokens_per_group):
        nisa.nc_transpose(stacked_psum[i * NH : (i + 1) * NH, 0:T], w_scaled_sbuf[0:T, 0:NH])

    # Keep only each token's OWN block. Without this mask a token's head sum would also pick up the
    # other tokens sharing its group, because every block holds every token's weights.
    weights_sbuf = []
    for group in range(shapes.num_token_groups):
        block = nl.ndarray((P_MAX, T), dtype=dtype, buffer=nl.sbuf)
        nisa.memset(dst=block[0:P_MAX, 0:T], value=0.0)
        for i in range(shapes.group_tokens(group)):
            token = group * shapes.tokens_per_group + i
            # Same partition range on both sides, so this is a lane-wise copy, not a partition move.
            nisa.tensor_copy(
                dst=block[i * NH : (i + 1) * NH, token : token + 1],
                src=stacked_psum[i * NH : (i + 1) * NH, token : token + 1],
            )
        weights_sbuf.append(block)

    return weights_sbuf


def load_query_feature_major(
    q: nl.NkiTensor,
    cos_sbuf: nl.NkiTensor,
    sin_sbuf: nl.NkiTensor,
    shapes: IndexerScoreShape,
) -> nl.NkiTensor:
    """
    Loads the gathered query, rotates it, and lays it out with head_dim on partitions.

    Returns ``[head_dim, T_q * num_heads]``, flat column ``t * num_heads + h`` -- head INNERMOST, so
    one token group's ``(token, head)`` pairs are a CONTIGUOUS run of columns. That matters: the score
    matmul takes this as its stationary operand, and a matmul's stationary access pattern may have
    only ONE free dimension, so a ``[head_dim, T_q, num_heads]`` tile sliced on the token axis is
    rejected by the backend even though the elements it names are contiguous.

    RoPE runs here rather than in ``indexer_q_proj`` because it needs whole heads. The rotated slice
    LEADS each head and its result is half-packed exactly like HF's indexer cache:
    ``[all_even_rotated, all_odd_rotated, passthrough]``.

    **The query is loaded ONE (token, head) PAIR PER PARTITION, not one token per partition, which
    shortens the kernel's serial preamble.** The obvious layout -- ``[T_q, num_heads *
    head_dim]``, matching how ``q`` sits in HBM -- puts the whole rotation on 8 of 128 partitions with
    2048 elements each, and ``rope_inplace``'s six ``tensor_tensor`` all have both operands in SBUF, so
    they pay Formula B's 2 cycles per element on 4% of the lanes. Loading ``[(token, head), head_dim]``
    instead spreads the same work over 128 partitions at 32 elements each, and it makes the transpose
    to the returned layout ONE instruction per token group instead
    of one per head -- 2 rather than 32.

    The rotation stays legal in this layout because a partition holds one head's WHOLE ``head_dim``, so
    the input pairs ``(2i, 2i + 1)`` remain on the same partition. What it costs is replicating each
    token's ``cos``/``sin`` row across its head block, which is another partition move and so goes
    through the PE -- see ``_broadcast_rope_rows``.
    """

    T, NH, HD = shapes.num_tokens, shapes.num_heads, shapes.head_dim
    dtype = shapes.dtype

    q_t_sbuf = nl.ndarray((P_MAX, T * NH), dtype=dtype, buffer=nl.sbuf)

    for group in range(shapes.num_token_groups):
        gp, gt = shapes.group_partitions(group), shapes.group_tokens(group)
        t0 = group * shapes.tokens_per_group

        # Partition i * num_heads + h holds token t0 + i, head h -- a contiguous run of gt * num_heads
        # rows of q's row-major (token, head, head_dim) layout, so it is one plain DMA.
        q_g_sbuf = nl.ndarray((P_MAX, HD), dtype=dtype, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=q_g_sbuf[0:gp, 0:HD],
            src=q.ap(pattern=[[NH * HD, gt], [HD, NH], [1, HD]], offset=t0 * NH * HD),
            dge_mode=nisa.dge_mode.none,
        )

        cos_g, sin_g = _broadcast_rope_rows(cos_sbuf, sin_sbuf, t0, gt, shapes)
        rope_leading_hf_half_packed_inplace(q_g_sbuf, cos_g, sin_g, gp)

        # One transpose per group: [(token, head), head_dim] -> [head_dim, (token, head)], which is
        # already the returned layout's column order.
        g_psum = nl.ndarray((P_MAX, P_MAX), dtype=dtype, buffer=nl.psum)
        nisa.nc_transpose(g_psum[0:HD, 0:gp], q_g_sbuf[0:gp, 0:HD])
        nisa.tensor_copy(dst=q_t_sbuf[0:HD, t0 * NH : t0 * NH + gp], src=g_psum[0:HD, 0:gp])

    return q_t_sbuf


def _broadcast_rope_rows(
    cos_sbuf: nl.NkiTensor,
    sin_sbuf: nl.NkiTensor,
    t0: int,
    n_tokens: int,
    shapes: IndexerScoreShape,
) -> tuple[nl.NkiTensor, nl.NkiTensor]:
    """
    Replicates each token's RoPE row across that token's block of head partitions.

    ``cos_sbuf`` / ``sin_sbuf`` are ``[T_q, rope_dim / 2]``, one row per TOKEN. With the query laid out
    one (token, head) pair per partition, partition ``i * num_heads + h`` needs token ``t0 + i``'s row,
    so each row must reach ``num_heads`` partitions.

    That is a partition move, so it goes through the PE: transpose the table once so tokens lie on the
    FREE axis, broadcast one token's column along that axis -- the only direction a broadcast is
    available -- then transpose back, which lands the replication on partitions. Two details make this
    the shape it is rather than something shorter:

    * A DMA is the obvious alternative and is a trap: a small partition-strided SBUF-to-SBUF DMA costs
      orders of magnitude more than these instructions.
    * The token's row cannot be broadcast from ``table[token : token + 1]`` directly, because an SBUF
      partition range must start on a multiple of 32 and ``token`` does not. Transposing first turns the
      per-token select into a FREE-axis slice, which has no such rule.
    """

    NH = shapes.num_heads
    T = shapes.num_tokens
    rope_half = cos_sbuf.shape[1]
    out = []

    for table in (cos_sbuf, sin_sbuf):
        # [rope_half, T_q]: tokens onto the free axis, so selecting one is a free-axis slice.
        t_psum = nl.ndarray((P_MAX, P_MAX), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_transpose(t_psum[0:rope_half, 0:T], table[0:T, 0:rope_half])
        t_sbuf = nl.ndarray((P_MAX, P_MAX), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=t_sbuf[0:rope_half, 0:T], src=t_psum[0:rope_half, 0:T])

        dst = nl.ndarray((P_MAX, rope_half), dtype=nl.float32, buffer=nl.sbuf)
        for i in range(n_tokens):
            token = t0 + i
            wide = nl.ndarray((P_MAX, P_MAX), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=wide[0:rope_half, 0:NH], src=t_sbuf[0:rope_half, token : token + 1].broadcast(1, NH))
            psum = nl.ndarray((P_MAX, P_MAX), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_transpose(psum[0:NH, 0:rope_half], wide[0:rope_half, 0:NH])
            nisa.tensor_copy(dst=dst[i * NH : (i + 1) * NH, 0:rope_half], src=psum[0:NH, 0:rope_half])
        out.append(dst)

    return out[0], out[1]


def score_chunk(
    head_sum_psum: nl.NkiTensor,
    k_t_sbuf: nl.NkiTensor,
    csz: int,
    chunk_tile0: int,
    q_t_sbuf: nl.NkiTensor,
    head_w_sbuf: list[nl.NkiTensor],
    shapes: IndexerScoreShape,
) -> None:
    """
    Score one key chunk, ``k_t_sbuf[:, 0:csz]`` (feature-major), against every head, relu it and head-sum
    it into tiles ``chunk_tile0 ..`` of the block's ``head_sum_psum``.
    """
    NH, HD = shapes.num_heads, shapes.head_dim
    T, dtype, chunk = shapes.num_tokens, shapes.dtype, shapes.key_chunk
    for group in range(shapes.num_token_groups):
        gp = shapes.group_partitions(group)
        t0 = group * shapes.tokens_per_group

        # dst[(token, head), key] = <q[token, head], k[key]>. The contraction is
        # head_dim = 128, filling the PE rows exactly; the stationary is this group's 128
        # (token, head) columns and the moving axis is the whole key chunk. NOT double-buffered
        # by chunk parity: that is no faster and gives wrong results on the full key shard.
        raw = nl.ndarray((P_MAX, chunk), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(
            dst=raw[0:gp, 0:csz],
            stationary=q_t_sbuf[0:HD, t0 * NH : t0 * NH + gp],
            moving=k_t_sbuf[0:HD, 0:csz],
        )

        # Plain relu, evicting PSUM fp32 to SBUF bfloat16. This is the ONLY elementwise pass
        # over the score -- both fixed scales and the head weight ride the head-sum weights
        # instead, see head_sum_weights.
        #
        # EVERY group's relu is SPLIT BY KEY HALVES across the two engines: the first half on
        # nisa.activation (Scalar-native relu), the second on max(x, 0) on Vector, which is
        # the same function -- Vector implements the full ALU set where Scalar accepts only
        # (multiply, add), (multiply, None) and (add, None). The two halves run concurrently,
        # so the relu stage that every head-sum matmul of the group waits on takes half as
        # long, and the two engines carry identical loads. Splitting by group instead (group 0
        # on Scalar, group 1 on Vector) has the same totals but twice the stage latency, leaving
        # the PE idle ahead of the head-sum loads.
        relu_sbuf = nl.ndarray((P_MAX, chunk), dtype=dtype, buffer=nl.sbuf)
        half = div_ceil(csz, 2 * P_MAX) * P_MAX  # tile-aligned so a head-sum tile is on one half
        nisa.activation(relu_sbuf[0:gp, 0:half], op=nl.relu, data=raw[0:gp, 0:half])
        if half < csz:
            nisa.tensor_scalar(
                dst=relu_sbuf[0:gp, half:csz],
                data=raw[0:gp, half:csz],
                op0=nl.maximum,
                operand0=0.0,
                engine=nisa.engine.vector,
            )

        # Weight and sum each token's own heads across partitions, KEYS OUT ON PARTITIONS:
        # out[key, t] = sum_(i,h) relu(score)[(i,h), key] * W[(i,h), t]. One matmul per 128-key
        # tile, into THIS GROUP'S OWN token columns of the block's bank.
        #
        # EACH GROUP OWNS ITS COLUMNS OUTRIGHT; THE GROUPS DO NOT ACCUMULATE. Having every group
        # write all T columns with ``accumulate=group > 0``, relying on head_sum_weights' zeros
        # outside the group's own tokens, is arithmetically equivalent but WRONG ON TRN2: with
        # two token groups the first group's tokens come back uncorrelated with the reference
        # while the second group's are exact.
        #
        # Writing disjoint slices removes the cross-group PSUM dependency instead of trusting
        # it, and is strictly less work: the moving operand loses its (T - group_tokens) zero
        # columns, halving the head-sum matmul width at this shape.
        gt = shapes.group_tokens(group)
        for tile in range(div_ceil(csz, P_MAX)):
            k0 = tile * P_MAX
            ksz = min(P_MAX, csz - k0)
            c0 = (chunk_tile0 + tile) * T + t0
            nisa.nc_matmul(
                dst=head_sum_psum[0:ksz, c0 : c0 + gt],
                stationary=relu_sbuf[0:gp, k0 : k0 + ksz],
                moving=head_w_sbuf[group][0:gp, t0 : t0 + gt],
                accumulate=False,
            )


def evict_block(
    head_sum_psum: nl.NkiTensor,
    mask_sbuf: nl.NkiTensor,
    n_tiles: int,
    shapes: IndexerScoreShape,
    transpose_on_dma: bool,
) -> nl.NkiTensor:
    """
    The block's masked head sums, ``[T, keys]`` bf16 SBUF in the layout the top-k reads.

    ``transpose_on_dma`` moves them to token-major with one transposing DMA; otherwise the PE transposes
    them, which the last block of a scan uses because the top-k waits on it and the PE is idle by then.
    """
    T = shapes.num_tokens
    blk_tiles, blk_keys = shapes.head_sum_block_tiles, shapes.head_sum_block_keys
    # Drop every key at or above this step's base position, and narrow to bfloat16, in ONE pass
    # over the block on all 128 lanes: the precomputed additive mask (0.0 keep / -MASK_BOUND drop)
    # was DMA'd in above in the same layout. Vector: it reads PSUM, which GpSimd cannot.
    scores_km_sbuf = nl.ndarray((P_MAX, blk_tiles * T), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_tensor(
        dst=scores_km_sbuf[0:P_MAX, 0 : n_tiles * T],
        data1=head_sum_psum[0:P_MAX, 0 : n_tiles * T],
        data2=mask_sbuf[0:P_MAX, 0 : n_tiles * T],
        op=nl.add,
        engine=nisa.engine.vector,
    )

    # Back to the [T, keys] layout the top-k reads: [key, tile, 1, token] -> [token, tile, 1, key]
    # is dma_transpose's fixed 4-D permutation [3, 1, 2, 0], with the tile order UNCHANGED, so
    # column tile * 128 + key of the result is exactly global key blk.start + tile * 128 + key.
    scores_tm_sbuf = nl.ndarray((T, blk_keys), dtype=nl.bfloat16, buffer=nl.sbuf)
    if transpose_on_dma:
        nisa.dma_transpose(
            scores_tm_sbuf[0:T, 0 : n_tiles * P_MAX].reshape_dim(1, [n_tiles, 1, P_MAX]),
            scores_km_sbuf[0:P_MAX, 0 : n_tiles * T].reshape_dim(1, [n_tiles, 1, T]),
        )
    else:
        _scores_token_major(scores_tm_sbuf, scores_km_sbuf, n_tiles, T)
    return scores_tm_sbuf


def _scores_token_major(
    scores_tm_sbuf: nl.NkiTensor,
    scores_km_sbuf: nl.NkiTensor,
    n_tiles: int,
    T: int,
) -> None:
    """``scores_tm_sbuf[t, tile * 128 + key] = scores_km_sbuf[key, tile * T + t]``, through the PE."""
    tiles_per_bank = F_MAX // P_MAX
    for first in range(0, n_tiles, tiles_per_bank):
        count = min(tiles_per_bank, n_tiles - first)
        t_psum = nl.ndarray((P_MAX, F_MAX), dtype=nl.bfloat16, buffer=nl.psum)
        for i in range(count):
            tile = first + i
            nisa.nc_transpose(
                dst=t_psum[0:T, i * P_MAX : (i + 1) * P_MAX],
                data=scores_km_sbuf[0:P_MAX, tile * T : (tile + 1) * T],
            )
        nisa.tensor_copy(
            dst=scores_tm_sbuf[0:T, first * P_MAX : (first + count) * P_MAX],
            src=t_psum[0:T, 0 : count * P_MAX],
        )
