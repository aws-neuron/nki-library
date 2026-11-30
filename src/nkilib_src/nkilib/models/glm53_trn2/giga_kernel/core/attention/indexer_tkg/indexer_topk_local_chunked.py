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
GLM5.3 DSA indexer: stage 1 of the context-parallel top-k for a shard wider than one select.

The widest ``nisa.topk`` the kernels issue on Trn2 is ``TOPK_SELECT_MAX_KEYS`` (32768) keys, so a rank
holding more -- 131072 keys at a 1M context over CP8, 262144 over CP4 -- selects in two phases. Phase 1 splits the shard into ``C`` chunks
under the cap and takes each chunk's top-``topk``; phase 2 takes the top-``topk`` of their ``C * topk``
union. Exact by the same lemma as the cross-rank merge: a key in the shard's top-``topk`` is in its
chunk's top-``topk``.

Same ABI as ``indexer_topk_local``, so the layer's key-group gather and merge are unchanged.
"""

import nki
import nki.isa as nisa
import nki.language as nl

from ...utils.kernel_assert import kernel_assert
from .indexer_constants import (
    P_MAX,
    SNAKE_PARTITIONS,
    TOPK_MAX_N,
    TOPK_SELECT_MAX_KEYS,
    IndexerTopkShape,
    get_indexer_topk_shape,
)
from .indexer_topk_common import load_snake, snake_position_to_candidate
from .indexer_topk_local import publish_pairs_direct


def pick_local_chunks(n_keys: int, topk: int) -> tuple[int, int]:
    """Return ``(C, W)``: the fewest power-of-two chunks whose width ``W = n_keys / C`` is at most
    ``TOPK_SELECT_MAX_KEYS``.

    ``W`` must also split evenly over the 16 snake partitions, and the phase-2 union ``C * topk`` must
    be under ``TOPK_MAX_N`` so phase 2 is one select.
    """
    chunks = 2
    while chunks * topk < TOPK_MAX_N:
        width, leftover = divmod(n_keys, chunks)
        if leftover == 0 and width <= TOPK_SELECT_MAX_KEYS and width % SNAKE_PARTITIONS == 0 and width >= topk:
            return chunks, width
        chunks *= 2
    kernel_assert(False, f"no chunking of {n_keys} keys at topk={topk} keeps both phases under {TOPK_MAX_N}")
    return 0, 0


@nki.jit
def indexer_topk_local_chunked(
    index_scores: nl.NkiTensor,
    topk: int,
    key_base: int,
) -> tuple[nl.NkiTensor, nl.NkiTensor]:
    """
    Select this rank's top-``topk`` keys over a shard wider than ``TOPK_SELECT_MAX_KEYS`` keys.

    Usage:
        Tuned for: GLM5.3 DSA indexer decode on Trn2 at a 1M context, stage 1 of a context-parallel top-k
        Applicable to: any exact top-k over a contiguous key range wider than one ``nisa.topk``

    Args:
        index_scores (nl.NkiTensor): [T_q, num_keys] bfloat16 @ HBM, token-major, as
            ``indexer_kv_score`` emits it. ``num_keys`` must split into power-of-two chunks under the cap.
        topk (int): Candidates to publish, the full global budget. A multiple of ``P_MAX``.
        key_base (int): Global position of this rank's local key 0.

    Returns:
        tuple[nl.NkiTensor, nl.NkiTensor]: ``(cand_values, cand_positions)``, each [T_q, 16, topk // 16]
        @ private HBM, exactly as ``indexer_topk_local`` publishes them: the scores and their GLOBAL
        positions, -1 for a slot holding a masked key, in an unordered slot order.

    Notes:
        Phase 1 is ``indexer_topk_local``'s select per chunk, publishing through the same
        ``publish_pairs_direct``, so each chunk's dead slots already carry -1.

        Phase 2 gathers each winner's score AND position through one shared lookup, so the pair stays
        aligned whatever slot order the batched indirect gather deposits them in. The cross-rank merge
        ranks by these values and then reads the paired position, so a misaligned pair would select a
        wrong key without any error.
    """
    T, n_keys = index_scores.shape
    chunks, width = pick_local_chunks(n_keys, topk)
    k_cols = topk // SNAKE_PARTITIONS
    kernel_assert(topk % P_MAX == 0, f"topk={topk} must be a multiple of {P_MAX}")
    chunk_shapes = IndexerTopkShape(num_tokens=T, num_candidates=width, topk=topk, dtype=index_scores.dtype)
    kernel_assert(
        index_scores.dtype == nl.bfloat16 and chunk_shapes.snake_partitions <= P_MAX,
        f"index_scores must be bfloat16 with at most {P_MAX // SNAKE_PARTITIONS} rows",
    )
    P = chunk_shapes.snake_partitions
    n_cols = chunk_shapes.snake_columns

    union_values = nl.ndarray((T, chunks * topk), dtype=nl.bfloat16, buffer=nl.private_hbm)
    union_positions = nl.ndarray((T, chunks * topk), dtype=nl.int32, buffer=nl.private_hbm)
    for chunk in range(chunks):
        src_snake = _load_snake_window(index_scores, chunk_shapes, chunk * width)
        val_snake = nl.ndarray((P, topk), dtype=nl.bfloat16, buffer=nl.sbuf)
        idx_snake = nl.ndarray((P, topk), dtype=nl.uint32, buffer=nl.sbuf)
        nisa.topk(val_dst=val_snake[:, 0:topk], idx_dst=idx_snake[:, 0:topk], src=src_snake, n=width)

        cand_local = snake_position_to_candidate(idx_snake, n_cols, P, k_cols, offset=0)
        nisa.tensor_scalar(cand_local[0:P, 0:k_cols], cand_local[0:P, 0:k_cols], op0=nl.minimum, operand0=width - 1)
        nisa.tensor_scalar(cand_local[0:P, 0:k_cols], cand_local[0:P, 0:k_cols], op0=nl.maximum, operand0=0)

        chunk_values = nl.ndarray((T, SNAKE_PARTITIONS, k_cols), dtype=nl.bfloat16, buffer=nl.private_hbm)
        chunk_positions = nl.ndarray((T, SNAKE_PARTITIONS, k_cols), dtype=nl.int32, buffer=nl.private_hbm)
        publish_pairs_direct(chunk_values, chunk_positions, val_snake, cand_local, P, k_cols, key_base + chunk * width)
        nisa.dma_copy(
            dst=union_values[0:T, chunk * topk : (chunk + 1) * topk],
            src=chunk_values.reshape((T, topk)),
            dge_mode=nisa.dge_mode.none,
        )
        nisa.dma_copy(
            dst=union_positions[0:T, chunk * topk : (chunk + 1) * topk],
            src=chunk_positions.reshape((T, topk)),
            dge_mode=nisa.dge_mode.none,
        )
    return select_union(union_values, union_positions, topk)


def select_union(
    union_values: nl.NkiTensor,
    union_positions: nl.NkiTensor,
    topk: int,
    rows_contiguous: bool = False,
) -> tuple[nl.NkiTensor, nl.NkiTensor]:
    """
    The top-``topk`` (score, position) pairs of each row of a candidate union.

    Args:
        union_values (nl.NkiTensor): [T_q, n] bfloat16 @ HBM, candidate scores in any order.
        union_positions (nl.NkiTensor): [T_q, n] int32 @ HBM, each candidate's position, same order.
        topk (int): Pairs kept per row, a multiple of ``P_MAX``.
        rows_contiguous (bool): ``union_values`` is a plain tensor whose rows are exactly ``n`` apart
            (``load_snake``).

    Returns:
        tuple[nl.NkiTensor, nl.NkiTensor]: ``(cand_values, cand_positions)``, each [T_q, 16, topk // 16]
        @ private HBM, in an unordered slot order. A dead candidate keeps its sentinel score and position.
    """
    T, n_cand = union_values.shape
    k_cols = topk // SNAKE_PARTITIONS
    union_shapes = get_indexer_topk_shape(union_values, topk)
    P = union_shapes.snake_partitions
    src_snake = load_snake(union_values, union_shapes, rows_contiguous)
    # DMA-write / GpSimd-read ordering, as in indexer_topk_merge.
    src_sync = nl.ndarray(src_snake.shape, dtype=src_snake.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=src_sync, src=src_snake)
    val_snake = nl.ndarray((P, topk), dtype=nl.bfloat16, buffer=nl.sbuf)
    idx_snake = nl.ndarray((P, topk), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.topk(val_dst=val_snake[:, 0:topk], idx_dst=idx_snake[:, 0:topk], src=src_sync, n=n_cand)
    cand_idx = snake_position_to_candidate(idx_snake, union_shapes.snake_columns, P, k_cols)

    cand_values = nl.ndarray((T, SNAKE_PARTITIONS, k_cols), dtype=nl.bfloat16, buffer=nl.private_hbm)
    cand_positions = nl.ndarray((T, SNAKE_PARTITIONS, k_cols), dtype=nl.int32, buffer=nl.private_hbm)
    _gather_pairs(cand_values, cand_positions, union_values, union_positions, cand_idx, T, n_cand, topk, k_cols)
    return cand_values, cand_positions


def _load_snake_window(scores: nl.NkiTensor, shapes: IndexerTopkShape, start: int) -> nl.NkiTensor:
    """``load_snake`` over columns ``[start, start + num_candidates)`` of every row of ``scores``.

    Addressed with an explicit access pattern off the tensor's own base rather than a slice-then-reshape
    view, so the chunk's row stride is the full row width by construction.
    """
    n_keys = scores.shape[1]
    width, n_cols = shapes.num_candidates, shapes.snake_columns
    src_snake = nl.ndarray((shapes.snake_partitions, n_cols), dtype=nl.bfloat16, buffer=nl.sbuf)
    # Precomputed descriptors: generating each row's in hardware held the in-order queue ~0.9 us a row.
    for row in range(shapes.num_tokens):
        base = row * SNAKE_PARTITIONS
        nisa.dma_copy(
            dst=src_snake[base : base + SNAKE_PARTITIONS, 0:n_cols],
            src=scores.ap(pattern=[[n_cols, SNAKE_PARTITIONS], [1, n_cols]], offset=row * n_keys + start),
            dge_mode=nisa.dge_mode.none,
        )
    kernel_assert(width == SNAKE_PARTITIONS * n_cols, f"chunk width {width} must fill the 16-partition snake")
    return src_snake


def _gather_pairs(
    cand_values: nl.NkiTensor,
    cand_positions: nl.NkiTensor,
    union_values: nl.NkiTensor,
    union_positions: nl.NkiTensor,
    cand_idx: nl.NkiTensor,
    tokens: int,
    n_cand: int,
    topk: int,
    k_cols: int,
) -> None:
    """Gather each phase-2 winner's score and position from the union through ONE lookup per row.

    The lookup is ``indexer_topk_merge._gather_positions``'s: the row's indices re-partitioned through
    HBM onto all 128 partitions, which the batched indirect form requires. Both gathers read the same
    lookup tile with the same pattern, so whatever order they deposit in, it is the same order.
    """
    per_partition = topk // P_MAX
    lookup_hbm = nl.ndarray((tokens, SNAKE_PARTITIONS, k_cols), dtype=nl.int32, buffer=nl.private_hbm)
    nisa.dma_copy(
        dst=lookup_hbm.reshape((tokens * SNAKE_PARTITIONS, k_cols)),
        src=cand_idx[0 : tokens * SNAKE_PARTITIONS, 0:k_cols],
    )
    # One buffer set per row so consecutive rows overlap; see _gather_positions.
    lookup_wide = nl.ndarray((P_MAX, tokens, per_partition), dtype=nl.int32, buffer=nl.sbuf)
    positions_sbuf = nl.ndarray((P_MAX, tokens, per_partition), dtype=nl.int32, buffer=nl.sbuf)
    values_sbuf = nl.ndarray((P_MAX, tokens, per_partition), dtype=nl.bfloat16, buffer=nl.sbuf)
    for row in range(tokens):
        nisa.dma_copy(
            dst=lookup_wide[0:P_MAX, row, 0:per_partition],
            src=lookup_hbm[row].reshape((P_MAX, per_partition)),
        )
        for src, dst in ((union_positions, positions_sbuf), (union_values, values_sbuf)):
            nisa.dma_copy(
                dst=dst[0:P_MAX, row, 0:per_partition],
                src=src[row]
                .reshape((n_cand, 1))
                .ap(
                    pattern=[[1, topk], [1, 1]],
                    offset=0,
                    vector_offset=lookup_wide[0:P_MAX, row, 0:per_partition],
                    indirect_dim=0,
                ),
            )
        nisa.dma_copy(
            dst=cand_positions[row].reshape((P_MAX, per_partition)), src=positions_sbuf[0:P_MAX, row, 0:per_partition]
        )
        nisa.dma_copy(
            dst=cand_values[row].reshape((P_MAX, per_partition)), src=values_sbuf[0:P_MAX, row, 0:per_partition]
        )
