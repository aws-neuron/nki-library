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
GLM5.3 DSA indexer: key projection, RoPE, cache write, and the head-reduced relevance score.

Everything between the query gather and the top-k, for one rank's slice of one sequence's key cache:
that sequence's speculative tokens against the keys the rank holds, with no batch axis at all.

    scores[t, e] = sum_h w[t, h] * relu( <q[t, h, :], k[e, :]> / sqrt(head_dim) )

Two things about that expression drive the implementation. ``relu`` sits between the head scores and
the head sum, so the head weight cannot be folded into ``q``; and ``weights_proj`` is unconstrained in
sign, so a real score can be negative and a masked slot must be clamped rather than zeroed.

This step's own keys are scored directly from SBUF and overlaid into their local cache columns before
the top-k, while the cache write is still published for later steps. ``mla_decode_attention`` then
appends only the siblings that survived the top-k.
"""

import nki
import nki.isa as nisa
import nki.language as nl

from ...utils.kernel_assert import kernel_assert
from ...utils.kernel_helpers import div_ceil
from ...utils.tiled_range import TiledRange
from ..mla_tkg.mla_proj_primitives import load_rope_tables, transpose_into_k_tiles
from .indexer_constants import P_MAX, IndexerScoreShape, get_indexer_score_shape
from .indexer_score_primitives import (
    evict_block,
    head_sum_weights,
    load_query_feature_major,
    project_and_norm_key,
    rope_leading_hf_half_packed_inplace,
    scatter_current_keys,
    score_chunk,
    score_current_keys,
    store_new_keys,
)


@nki.jit
def indexer_kv_score(
    q: nl.NkiTensor,
    hidden_states: nl.NkiTensor,
    wk: nl.NkiTensor,
    k_norm_weight: nl.NkiTensor,
    k_norm_bias: nl.NkiTensor,
    weights_proj: nl.NkiTensor,
    cos: nl.NkiTensor,
    sin: nl.NkiTensor,
    k_cache: nl.NkiTensor,
    new_slot_mapping: nl.NkiTensor,
    positions: nl.NkiTensor,
    mask_add: nl.NkiTensor,
    num_heads: int,
    rope_dim: int,
    key_base: int,
    norm_eps: float = 1e-6,
    key_start: int = 0,
    key_count: int = -1,
    write_key_cache: bool = True,
    scores_out: nl.NkiTensor = None,
) -> tuple[nl.NkiTensor, nl.NkiTensor]:
    """
    Score this rank's key range against every query head, reduce the heads, and update the key cache.

    Usage:
        Tuned for: GLM5.3 DSA indexer decode on Trn2, one sequence's keys on one CP rank; the two
            programs of an LNC2 launch score complementary key windows
        Applicable to: any DSA indexer score whose key range is contiguous and context-sharded

    Args:
        q (nl.NkiTensor): [T_q, num_heads * head_dim] @ HBM. The COMPLETE query, i.e. the all-to-all
            of every rank's column slice from ``indexer_q_proj``. Completeness is asserted, because the
            head axis is reduced here and a missing head would silently drop a term.
        hidden_states (nl.NkiTensor): [T_q, hidden] @ HBM. This step's residual stream, feeding both
            the key projection and the head weights.
        wk (nl.NkiTensor): [hidden, head_dim] @ HBM. Key projection, REPLICATED across ranks. It emits
            a SINGLE head shared by all ``num_heads`` query heads, so there is no head axis to shard,
            and its output axis is the one the LayerNorm reduces over and the score contracts over.
        k_norm_weight (nl.NkiTensor): [1, head_dim] fp32 @ HBM. LayerNorm gain.
        k_norm_bias (nl.NkiTensor): [1, head_dim] fp32 @ HBM. LayerNorm bias. Its presence is why this
            is a LayerNorm and not the RMSNorm used elsewhere in this fork.
        weights_proj (nl.NkiTensor): [hidden, num_heads] @ HBM. Per-head mixing weights, no bias.
        cos (nl.NkiTensor): [T_q, rope_dim // 2] fp32 @ HBM. Interleaved RoPE cosine table.
        sin (nl.NkiTensor): [T_q, rope_dim // 2] fp32 @ HBM. Interleaved RoPE sine table.
        k_cache (nl.NkiTensor): [num_keys, head_dim] @ HBM, **mutated in place**. This rank's
            contiguous slice of the sequence's key cache: local row ``i`` is global position
            ``key_base + i``.
        new_slot_mapping (nl.NkiTensor): [T_q] int32 @ HBM. Local cache row for each new key, or any
            negative value to skip it. Under a contiguous key shard only one rank of the group owns a
            given new position, so the other three pass negatives.
        positions (nl.NkiTensor): [T_q] int32 @ HBM. Absolute position of each query token, for the
            per-query causal and ownership tests in ``score_current_keys``. The residency threshold
            comes from ``mask_add``.
        mask_add (nl.NkiTensor): [P_MAX, (num_keys / P_MAX) * T_q] fp32 @ HBM. The additive residency
            mask from ``indexer_residency_mask`` in the head sum's key-major layout -- element
            ``[p, tile * T_q + t]`` belongs to key ``tile * P_MAX + p`` -- ``0.0`` for a key below this
            step's base position, ``-MASK_BOUND`` for one at or above it. Built once per step and shared
            by every indexer layer; this kernel only DMAs the slice each block needs.
        num_heads (int): Indexer query heads. Cannot be derived: ``q`` flattens head and head_dim.
        rope_dim (int): Rotated width. It is the LEADING slice of each head, the opposite of the MLA
            path's ``[nope | pe]``, because the reference cats ``[q_rot, q_pass]``.
        key_base (int): Global position of this rank's local row 0.
        norm_eps (float): Epsilon for the key LayerNorm.
        key_start (int): First local key this invocation scores, a multiple of ``P_MAX``.
        key_count (int): Local keys scored, a multiple of ``P_MAX``, or -1 for the rest of the cache.
            Complementary windows, with ``write_key_cache`` set on exactly one, score what one
            whole-range invocation does; that is how the two programs of an LNC2 launch split the keys.
            ``k_cache``, ``new_slot_mapping`` and ``mask_add`` stay whole-range.
        write_key_cache (bool): Scatter this step's keys into ``k_cache``. Nothing this step scores
            reads them back -- the current keys are scored from SBUF -- so a window that skips the write
            is still exact.
        scores_out (nl.NkiTensor): [T_q, key_count] bfloat16 @ HBM, or None to allocate one in shared
            HBM. Caller-owned so that two programs scoring different windows each write their own: a
            shared allocation made identically by both programs of an LNC2 launch is ONE tensor.

    Returns:
        tuple[nl.NkiTensor, nl.NkiTensor]:
            - index_scores [T_q, key_count] bfloat16 @ HBM, token-major, column ``i`` being local key
              ``key_start + i``. bfloat16 because
              ``nisa.topk`` accepts nothing else; the reference ranks in fp32, so this is a real
              selection divergence rather than a free choice.
            - k_cache, the same tensor, mutated.

    Notes:
        The residency mask drops every key at or above this step's base position, so the cache pass
        never reads a row the same kernel is writing; this step's own keys are scored from
        ``k_new_sbuf`` and scattered into their columns, causal and owned ones only. Because the masked
        range is a suffix of the rank's key slice, the mask is a single threshold on the key position
        rather than a per-token comparison, and that threshold is the same for every indexer layer of a
        step, which is why the mask is an INPUT here rather than computed in the loop, where it would
        repeat the same Vector work on 8 of 128 lanes in every layer. See ``indexer_residency_mask``.

        The key cache is stored row-major, so the score's contraction has to be moved onto partitions.
        That is done by the DMA engine on the way in (``nisa.dma_transpose``), not by the PE, so the
        layout costs no compute at all and the cache keeps a token-major write. Storing the cache
        feature-major instead is slower: a key tile's 128 runs of 256 B stop being adjacent, which
        destroys HBM burst locality.

    Performance:
        The kernel is bound by its per-chunk dependency CHAIN, not by the busiest engine: balancing the
        three compute engines is slower than loading Vector more heavily while letting more of the
        chain proceed at once. See ``_score_all_keys``.
    """

    shapes = get_indexer_score_shape(
        q, hidden_states, wk, weights_proj, k_cache, mask_add, num_heads, rope_dim, key_base
    )
    T = shapes.num_tokens
    n_keys = shapes.num_keys
    if key_count < 0:
        key_count = n_keys - key_start
    kernel_assert(
        key_start % P_MAX == 0 and key_count % P_MAX == 0 and 0 < key_count and key_start + key_count <= n_keys,
        f"key window [{key_start}, {key_start + key_count}) must be whole {P_MAX}-key tiles inside [0, {n_keys})",
    )

    cos_sbuf, sin_sbuf = load_rope_tables(cos, sin, T)

    hidden_sbuf = nl.ndarray((P_MAX, shapes.hidden), dtype=shapes.dtype, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=hidden_sbuf[0:T, 0 : shapes.hidden], src=hidden_states[0:T, 0 : shapes.hidden], dge_mode=nisa.dge_mode.none
    )
    hidden_tiles_sbuf = transpose_into_k_tiles(hidden_sbuf[0:P_MAX, 0 : shapes.hidden], T)

    k_new_sbuf = project_and_norm_key(hidden_tiles_sbuf, wk, k_norm_weight, k_norm_bias, norm_eps, shapes)
    rope_leading_hf_half_packed_inplace(k_new_sbuf, cos_sbuf, sin_sbuf, T)
    head_w_sbuf = head_sum_weights(hidden_tiles_sbuf, weights_proj, shapes)
    q_t_sbuf = load_query_feature_major(q, cos_sbuf, sin_sbuf, shapes)

    if scores_out is None:
        scores_out = nl.ndarray((T, key_count), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    kernel_assert(
        tuple(scores_out.shape) == (T, key_count), f"scores_out must be ({T}, {key_count}), got {scores_out.shape}"
    )
    # The current rows are scored from k_new_sbuf, so no write-then-read dependency or HBM round trip is
    # needed. Their scores and offsets are made ahead of the scan, so only the scatter, which must follow
    # the scan's writes into the same columns, trails it on the way to the top-k.
    current = score_current_keys(
        k_new_sbuf, q_t_sbuf, head_w_sbuf, new_slot_mapping, positions, shapes, key_start, key_count
    )
    # Read the prior cache before publishing this step's rows.
    _score_all_keys(scores_out, k_cache, q_t_sbuf, head_w_sbuf, mask_add, shapes, key_start, key_count)
    # _score_all_keys PUBLISHES index_scores as [T, keys], transposing back once per block, so the
    # current-key scatter addresses that layout.
    scatter_current_keys(scores_out, *current)
    if write_key_cache:
        store_new_keys(k_cache, k_new_sbuf, new_slot_mapping, shapes)

    return scores_out, k_cache


def _score_all_keys(
    scores_out: nl.NkiTensor,
    k_cache: nl.NkiTensor,
    q_t_sbuf: nl.NkiTensor,
    head_w_sbuf: list[nl.NkiTensor],
    mask_add: nl.NkiTensor,
    shapes: IndexerScoreShape,
    key_start: int,
    key_count: int,
) -> None:
    """
    Walks local keys ``[key_start, key_start + key_count)``, scoring every key against every head and
    reducing the heads into ``scores_out[:, 0:key_count]``.

    KEYS LIE ON THE FREE AXIS OF THE SCORE, AND ON THE PARTITION AXIS OF THE HEAD SUM. The score matmul
    emits ``dst[(token, head), key]`` with a 512-key chunk per PSUM bank, so the relu is a full-width
    ``[128, 512]`` pass and the head axis lands on partitions -- where only the PE can reduce it. The
    head sum is that PE contraction, but ORIENTED with the keys on its output partitions: the relu'd
    128-key tile is the stationary (``[(token, head), 128 keys]``) and the per-token head weights the
    moving (``[(token, head), T]``), so the PSUM result is ``[128 keys, T]``. Every elementwise pass
    downstream of it runs on 128 lanes instead of ``T``:

    * the residency mask is a per-key value, so it is a plain add of a same-shaped tile, on 128 lanes;
    * the score eviction is ``[128, blk_tiles * T]`` once per BLOCK of tiles, not ``[T, 512]`` per chunk:
      one PSUM bank holds ``512 / T`` key tiles of head sums, so 8192 keys are evicted in one ~512-element
      pass rather than 16 passes of 512 elements on 8 partitions;
    * what remains on 8 partitions is a single transposing DMA per block back to the ``[T, keys]``
      layout the top-k reads, on a DMA engine that is otherwise a few percent busy.

    The price is on the PE: the head-sum stationary is a fresh 128-column tile per 128 keys (4 loads
    per chunk per group, each streaming only ``T`` moving columns) where the token-major form loaded an
    ``[128, T]`` stationary once and streamed 512 keys. The token-major form instead costs two
    elementwise passes over the score on 8 of 128 lanes, so the trade is Vector time for PE stationary
    loads.

    Per 512 keys this issues 1 transposing key DMA, 2 score matmuls, 4 relu half-passes and 8 head-sum
    matmuls; per block, 1 mask DMA, 1 masked eviction, 1 transposing DMA and 1 output DMA. Engines by
    hand: PE the matmuls, Scalar the first key-half of every relu, Vector the second half and the
    eviction. GpSimd takes nothing -- it has no PSUM read port, and both PSUM-reading passes are the
    relu and the eviction.
    """

    T, HD = shapes.num_tokens, shapes.head_dim
    dtype = shapes.dtype
    chunk = shapes.key_chunk
    blk_tiles, blk_keys = shapes.head_sum_block_tiles, shapes.head_sum_block_keys

    for blk in TiledRange(key_count, blk_keys):
        n_tiles = div_ceil(blk.size, P_MAX)
        tile0 = (key_start + blk.start_offset) // P_MAX

        # The residency mask for this block, in the head sum's own [128 keys, (tile, token)] layout
        # (see indexer_residency_mask), so the eviction below adds it elementwise on 128 lanes.
        mask_sbuf = nl.ndarray((P_MAX, blk_tiles * T), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=mask_sbuf[0:P_MAX, 0 : n_tiles * T],
            src=mask_add[0:P_MAX, tile0 * T : (tile0 + n_tiles) * T],
            dge_mode=nisa.dge_mode.none,
        )

        # One bank of head sums for the whole block: column (tile, token), partition = key within tile.
        head_sum_psum = nl.ndarray((P_MAX, blk_tiles * T), dtype=nl.float32, buffer=nl.psum)

        for key_chunk in TiledRange(blk.size, chunk):
            csz = key_chunk.size
            base = key_start + blk.start_offset + key_chunk.start_offset

            # The cache is token-major, so the score's contraction has to be moved onto partitions.
            # The DMA engine does it on the way in, in ONE instruction: this replaces a load plus 4
            # nc_transpose plus a PSUM eviction, taking 5 steps out of the per-chunk dependency chain
            # and freeing both the Tensor engine and a PSUM bank.
            #
            # The 4-D permutation is [3, 1, 2, 0], so [keys, 1, 1, head_dim] becomes
            # [head_dim, 1, 1, keys] with the key order UNCHANGED -- no permutation leaks into the
            # score's key axis, which a 2-D or 3-D view would have introduced.
            k_t_sbuf = nl.ndarray((HD, chunk), dtype=dtype, buffer=nl.sbuf)
            nisa.dma_transpose(
                k_t_sbuf.slice(1, start=0, end=csz).reshape_dim(1, [1, 1, csz]),
                k_cache.slice(0, start=base, end=base + csz).reshape_dim(1, [1, 1, HD]),
            )
            score_chunk(head_sum_psum, k_t_sbuf, csz, key_chunk.start_offset // P_MAX, q_t_sbuf, head_w_sbuf, shapes)

        # The last block's transpose is the only one the top-k waits on, and the PE is idle by then: on the
        # transposing DMA it took ~16 us past the scan's end.
        last = blk.end_offset == key_count
        scores_tm_sbuf = evict_block(head_sum_psum, mask_sbuf, n_tiles, shapes, transpose_on_dma=not last)
        nisa.dma_copy(
            dst=scores_out[0:T, blk.start_offset : blk.end_offset],
            src=scores_tm_sbuf[0:T, 0 : blk.size],
            dge_mode=nisa.dge_mode.none,
        )
