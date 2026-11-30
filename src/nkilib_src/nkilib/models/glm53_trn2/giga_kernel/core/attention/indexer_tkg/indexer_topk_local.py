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
GLM5.3 DSA indexer: stage 1 of the context-parallel top-k.

Each rank selects the top ``topk`` of its OWN key slice and publishes them as candidates with
GLOBAL positions. The caller gathers the ranks' candidate lists; stage 2 merges them.

The two-stage merge is EXACT, not approximate: if a key is in the global top-K then fewer than K keys
globally exceed it, hence fewer than K on its own shard, so it survives its shard's local top-K. The
local count must be the FULL K -- with a smaller local budget, random data over a few shards already
loses true winners.
"""

import nki
import nki.isa as nisa
import nki.language as nl

from ...utils.kernel_assert import kernel_assert
from .indexer_constants import MASK_BOUND, SNAKE_PARTITIONS, TOPK_SELECT_MAX_KEYS, get_indexer_topk_shape
from .indexer_topk_common import load_snake, snake_position_to_candidate


@nki.jit
def indexer_topk_local(
    index_scores: nl.NkiTensor,
    topk: int,
    key_base: int,
    rows_contiguous: bool = False,
) -> tuple[nl.NkiTensor, nl.NkiTensor]:
    """
    Select this rank's top-``topk`` keys and publish them with global positions.

    Usage:
        Tuned for: GLM5.3 DSA indexer decode on Trn2, stage 1 of a context-parallel top-k
        Applicable to: any exact distributed top-k whose shards are contiguous key ranges

    Args:
        index_scores (nl.NkiTensor): [T_q, num_keys] bfloat16 @ HBM, token-major, as
            ``indexer_kv_score`` emits it. bfloat16 is required by ``nisa.topk``, which is the source
            of a real selection divergence from the fp32 reference rather than a free choice.
        topk (int): Candidates to publish. Must be the FULL global budget, not a per-shard fraction:
            the exactness argument needs every shard to offer K.
        key_base (int): Global position of this rank's local key 0. Ownership is contiguous, so local
            index ``i`` is global position ``key_base + i``.
        rows_contiguous (bool): ``index_scores`` is a plain tensor whose rows are exactly ``num_keys``
            apart, so the snake loads in one DMA (``load_snake``).
    Returns:
        tuple[nl.NkiTensor, nl.NkiTensor]:
            - cand_values [T_q, 16, topk // 16] bfloat16 @ HBM, the candidate scores.
            - cand_positions [T_q, 16, topk // 16] int32 @ HBM, their GLOBAL positions, or -1 where the
              slot holds a masked key. The caller concatenates these across the key group; stage 2
              merges them.

        The trailing two axes are the snake ``nisa.topk`` writes -- 16 partitions by ``topk // 16``
        columns -- left in the shape rather than flattened, so the layout is part of the contract
        instead of a comment. Flattening them row-major gives the candidate list.

    Notes:
        Slot order is NOT the ranking order, and nothing downstream needs it to be. ``nisa.topk``
        returns its results snaked across the 16 partitions of a row and in ascending value order, and
        this kernel publishes them in the snake's blocked order because both the merge and the final
        ``gather_indices`` treat the 2048 slots as an unordered set. De-snaking would be pure cost.

        A slot whose score is the mask sentinel gets position -1, which is what
        ``mla_decode_attention``'s selector-empty test already skips. That is the case early in a
        sequence, when a rank owns fewer than ``topk`` live keys.
    """

    shapes = get_indexer_topk_shape(index_scores, topk)
    T, n_keys = shapes.num_tokens, shapes.num_candidates
    kernel_assert(
        n_keys <= TOPK_SELECT_MAX_KEYS,
        f"{n_keys} keys exceed one select of {TOPK_SELECT_MAX_KEYS}; use indexer_topk_local_chunked",
    )
    n_cols, k_cols = shapes.snake_columns, topk // SNAKE_PARTITIONS
    P = shapes.snake_partitions

    src_snake = load_snake(index_scores, shapes, rows_contiguous)

    val_snake = nl.ndarray((P, topk), dtype=nl.bfloat16, buffer=nl.sbuf)
    idx_snake = nl.ndarray((P, topk), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.topk(val_dst=val_snake[:, 0:topk], idx_dst=idx_snake[:, 0:topk], src=src_snake, n=n_keys)

    """
    THE VALUES ARE TAKEN FROM ``nisa.topk``'s OWN VALUE TILE, read through a DMA.

    A COMPUTE read of ``val_snake`` hits the GpSimd/Vector hazard ``snake_position_to_candidate``
    documents: in the 128-rank layer it can return a foreign tile while ``idx_snake`` from the same
    instruction stays correct. Reading the value tile through a DMA closes the hazard, because a DMA is
    semaphore-ordered against the GpSimd write where a ``tensor_copy`` is not, and it avoids
    re-gathering each winner's score from ``index_scores``. The hazard only shows at rank scale, so
    validate changes here in the 128-rank layer, not just standalone. See ``publish_pairs_direct``.
    """
    cand_local = snake_position_to_candidate(idx_snake, n_cols, P, k_cols, offset=0)
    # Clamp before the gather so every descriptor addresses a real element; a masked slot's value comes
    # back as the sentinel either way, which is what marks it dead below.
    nisa.tensor_scalar(cand_local[0:P, 0:k_cols], cand_local[0:P, 0:k_cols], op0=nl.minimum, operand0=n_keys - 1)
    nisa.tensor_scalar(cand_local[0:P, 0:k_cols], cand_local[0:P, 0:k_cols], op0=nl.maximum, operand0=0)

    # private_hbm: each program hands its own copy to the layer's candidate gather.
    cand_values = nl.ndarray((T, SNAKE_PARTITIONS, k_cols), dtype=nl.bfloat16, buffer=nl.private_hbm)
    cand_positions = nl.ndarray((T, SNAKE_PARTITIONS, k_cols), dtype=nl.int32, buffer=nl.private_hbm)
    publish_pairs_direct(cand_values, cand_positions, val_snake, cand_local, P, k_cols, key_base)

    return cand_values, cand_positions


def publish_pairs_direct(
    cand_values: nl.NkiTensor,
    cand_positions: nl.NkiTensor,
    val_snake: nl.NkiTensor,
    cand_local: nl.NkiTensor,
    partitions: int,
    k_cols: int,
    key_base: int,
) -> None:
    """Publish (score, global position) straight from ``nisa.topk``'s own two output tiles.

    No gather, so no transpose and no per-row loop: the stock stage's ``P_MAX x per_partition`` round trip
    through HBM exists ONLY to undo the permutation the batched indirect gather introduces, and both tiles
    here are already in the same layout. The liveness gate is therefore elementwise and pairs by
    construction.

    ``val_sync`` is the value tile read through a DMA rather than a compute op. That is not cosmetic: a
    compute read of a GpSimd-written SBUF tile is unordered and returns stale data, while a DMA is
    semaphore-ordered against the write -- the hazard and the fix that ``snake_position_to_candidate``
    documents for the index tile. See the caller for what is and is not yet established about applying it
    here.

    Slot ORDER differs from the gather path's, and that is inside the contract: the merge and the final
    ``gather_indices`` treat the ``topk`` slots as an unordered set.
    """
    val_sync = nl.ndarray((partitions, k_cols), dtype=cand_values.dtype, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=val_sync[0:partitions, 0:k_cols], src=val_snake[0:partitions, 0:k_cols], dge_mode=nisa.dge_mode.none
    )

    live_f32 = nl.ndarray((partitions, k_cols), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=live_f32[0:partitions, 0:k_cols],
        data=val_sync[0:partitions, 0:k_cols],
        op0=nl.greater,
        operand0=-0.5 * MASK_BOUND,
    )
    live_i32 = nl.ndarray((partitions, k_cols), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=live_i32[0:partitions, 0:k_cols], src=live_f32[0:partitions, 0:k_cols])

    # position = live * (local + key_base + 1) - 1, so a dead slot reports -1.
    pos_i32 = nl.ndarray((partitions, k_cols), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=pos_i32[0:partitions, 0:k_cols],
        data=cand_local[0:partitions, 0:k_cols],
        op0=nl.add,
        operand0=key_base + 1,
    )
    nisa.tensor_tensor(
        dst=pos_i32[0:partitions, 0:k_cols],
        data1=pos_i32[0:partitions, 0:k_cols],
        data2=live_i32[0:partitions, 0:k_cols],
        op=nl.multiply,
    )
    nisa.tensor_scalar(
        dst=pos_i32[0:partitions, 0:k_cols],
        data=pos_i32[0:partitions, 0:k_cols],
        op0=nl.subtract,
        operand0=1,
    )

    nisa.dma_copy(
        dst=cand_values.reshape((partitions, k_cols)), src=val_sync[0:partitions, 0:k_cols], dge_mode=nisa.dge_mode.none
    )
    nisa.dma_copy(
        dst=cand_positions.reshape((partitions, k_cols)),
        src=pos_i32[0:partitions, 0:k_cols],
        dge_mode=nisa.dge_mode.none,
    )
