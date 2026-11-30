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
GLM5.3 DSA indexer: stage 2 of the context-parallel top-k, the merge.

Takes the gathered candidate lists from every key shard and selects the global top-k out of their
union. Exact, by the lemma in ``indexer_topk_local``: the global winners are all present among the
per-shard local winners, so a top-k of the union is the global top-k.

The only genuinely awkward step is recovering each winner's POSITION. ``nisa.topk`` reports which
candidate won, not what that candidate pointed at, and the mapping from candidate to position is data
rather than arithmetic -- so it takes an indirect gather, one index per selected slot.
"""

import nki
import nki.isa as nisa
import nki.language as nl

from ...utils.kernel_assert import kernel_assert
from .indexer_constants import P_MAX, SNAKE_PARTITIONS, get_indexer_topk_shape
from .indexer_topk_common import load_snake, snake_position_to_candidate

_SPLIT_GATHER_PIPE_ID = 19
"""``sendrecv`` pipe of the two programs' halves of the position gather (``split_program``)."""


@nki.jit
def indexer_topk_merge(
    cand_values: nl.NkiTensor,
    cand_positions: nl.NkiTensor,
    topk: int,
    publish_key_major: bool = False,
    positions_out: nl.NkiTensor = None,
    positions_km_out: nl.NkiTensor = None,
    rows_contiguous: bool = False,
    split_program: int = -1,
) -> nl.NkiTensor:
    """
    Merge every key shard's candidates into the global top-``topk`` and return their positions.

    Usage:
        Tuned for: GLM5.3 DSA indexer decode on Trn2, stage 2 of a context-parallel top-k
        Applicable to: any exact distributed top-k merge over concatenated per-shard candidate lists

    Args:
        cand_values (nl.NkiTensor): [T_q, degree * topk] bfloat16 @ HBM. Every shard's candidate scores
            concatenated, shard-major, as an AllGather of ``indexer_topk_local``'s output leaves them.
            bfloat16 because ``nisa.topk`` accepts nothing else.
        cand_positions (nl.NkiTensor): [T_q, degree * topk] int32 @ HBM. The GLOBAL key position each
            candidate stands for, in the same order, or -1 for a candidate that was already dead.
        topk (int): The global budget. Must match the per-shard budget the candidates were built with;
            the exactness lemma requires every shard to have offered the full K.
        publish_key_major (bool): Also return the selection with the gather's partition axis kept, for
            a consumer that indexes by key rather than by token -- ``prior_index.build_prior_index``.
            Free apart from the store: the positions already sit on 128 partitions when they land.
        positions_out (nl.NkiTensor): [T_q, 16, topk // 16] int32 @ HBM to write the selection into, or
            None to allocate it in private HBM. Caller-owned so that one tensor can stack the selections
            of several sequences.
        positions_km_out (nl.NkiTensor): [P_MAX, T_q, topk // P_MAX] int32 @ HBM for the key-major
            selection, or None to allocate it. Only with ``publish_key_major``.
        rows_contiguous (bool): ``cand_values`` is a plain tensor whose rows are exactly
            ``degree * topk`` apart, so its snake loads in one DMA (``load_snake``).
        split_program (int): At LNC2, this program's id: each program gathers the positions of half
            the rows and the two swap their halves over one ``sendrecv``, so both still publish every
            row. -1 gathers every row here.

    Returns:
        nl.NkiTensor: [T_q, 16, topk // 16] int32 @ HBM. The global top-``topk`` key positions, or -1
        where a slot has no live candidate. The trailing two axes are the snake, kept in the shape for
        the same reason stage 1 keeps them. Flattening them row-major gives the list
        ``mla_decode_attention`` consumes as ``gather_indices`` once the caller has gathered the
        sequence axis back.

        With ``publish_key_major``, a second tensor [P_MAX, T_q, topk // P_MAX] int32 @ HBM holding the
        same selection, entry ``[p, t, i]`` being one of token ``t``'s selected positions. Its slot
        numbering is a permutation of the first tensor's; nothing needs them to agree, because every
        consumer treats the ``topk`` slots as an unordered set.

    Notes:
        A dead candidate needs no special handling. It carries the mask sentinel, so it ranks below
        every live score and is only selected when there are fewer than ``topk`` live candidates -- at
        which point the gather returns its -1 unchanged, which is exactly the right answer.

        The position lookup is an indirect gather of one int32 per selected slot, so it issues
        ``T_q * topk`` descriptors of four bytes each. That is the least efficient step in the indexer
        and the reason to revisit it first: the alternative is to rank on a key that carries the
        position in its low bits, which bfloat16 has nowhere near enough mantissa for.

        The lookup indices make an HBM round trip before the gather, and not for tiling reasons. The
        batched indirect form requires its index tile to occupy all 128 partitions whenever it carries
        more than one element per partition, but the top-k leaves them on 16 partitions per row. The
        round trip is the cheapest way to re-partition them, and it is order-preserving, so the
        gathered positions come back in exactly the slot order the output declares.
    """

    shapes = get_indexer_topk_shape(cand_values, topk)
    T, n_cand = shapes.num_tokens, shapes.num_candidates
    n_cols, k_cols = shapes.snake_columns, topk // SNAKE_PARTITIONS
    P = shapes.snake_partitions

    src_snake = load_snake(cand_values, shapes, rows_contiguous)
    # Same DMA-write / GpSimd-read pair as stage 1; see indexer_topk_local.
    src_sync = nl.ndarray(src_snake.shape, dtype=src_snake.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=src_sync, src=src_snake)

    val_snake = nl.ndarray((P, topk), dtype=nl.bfloat16, buffer=nl.sbuf)
    idx_snake = nl.ndarray((P, topk), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.topk(val_dst=val_snake[:, 0:topk], idx_dst=idx_snake[:, 0:topk], src=src_sync, n=n_cand)

    # ONE full-height call. Slicing the snake per row would put a compute op's partition start at 16,
    # 48, ... and only {0, 32, 64, 96} are legal starts for a 16-partition access -- so every per-row
    # step below is a DMA, which carries no such rule, and no candidate index is biased by its row.
    cand_idx = snake_position_to_candidate(idx_snake, n_cols, P, k_cols)

    # private_hbm by default: each program keeps its own copy of the selection.
    if positions_out is None:
        positions_out = nl.ndarray((T, SNAKE_PARTITIONS, k_cols), dtype=nl.int32, buffer=nl.private_hbm)
    positions_km = positions_km_out
    if publish_key_major and positions_km is None:
        positions_km = nl.ndarray((P_MAX, T, topk // P_MAX), dtype=nl.int32, buffer=nl.private_hbm)
    kernel_assert(
        tuple(positions_out.shape) == (T, SNAKE_PARTITIONS, k_cols)
        and (positions_km is None or tuple(positions_km.shape) == (P_MAX, T, topk // P_MAX)),
        f"merge outputs must be ({T}, {SNAKE_PARTITIONS}, {k_cols}) and ({P_MAX}, {T}, {topk // P_MAX})",
    )
    kernel_assert(publish_key_major or positions_km_out is None, "positions_km_out needs publish_key_major")
    _gather_positions(positions_out, cand_positions, cand_idx, T, n_cand, topk, k_cols, positions_km, split_program)

    if publish_key_major:
        return positions_out, positions_km
    return positions_out


def _gather_positions(
    positions_out: nl.NkiTensor,
    cand_positions: nl.NkiTensor,
    cand_idx: nl.NkiTensor,
    tokens: int,
    n_cand: int,
    topk: int,
    k_cols: int,
    positions_km: nl.NkiTensor = None,
    split_program: int = -1,
) -> None:
    """
    Gathers the global position of every selected candidate, one query row at a time.

    Two ISA rules shape this. The batched indirect form needs its index tile to span all 128
    partitions, while the top-k leaves the indices on 16 partitions per row -- so the indices are
    re-partitioned through HBM, which is order-preserving, so slot correspondence survives. And a
    partition-unaligned COMPUTE op is illegal, so every per-row step here is a DMA.

    Per-row gathering also removes the need to bias each index by its row: the row's block start rides
    the access pattern's own ``offset`` instead.

    Both sides stay int32. The batched indirect form forbids a cast, so the value lands in SBUF exactly
    as it sits in HBM.

    With ``split_program`` >= 0 this program gathers only its half of the rows -- the gathers are the
    longest serial chain of the merge, one GpSimd-generated descriptor per selected slot -- and the
    two programs swap their gathered halves over one ``sendrecv`` before every row is published.
    """

    kernel_assert(
        topk % P_MAX == 0,
        f"topk={topk} must be a multiple of {P_MAX}: the indirect gather needs its index tile to span every partition",
    )
    per_partition = topk // P_MAX

    lookup_hbm = nl.ndarray((tokens, SNAKE_PARTITIONS, k_cols), dtype=nl.int32, buffer=nl.private_hbm)
    nisa.dma_copy(
        dst=lookup_hbm.reshape((tokens * SNAKE_PARTITIONS, k_cols)),
        src=cand_idx[0 : tokens * SNAKE_PARTITIONS, 0:k_cols],
    )

    # MULTI-BUFFERED, and that is the point rather than a detail. With one ``lookup_wide`` and one
    # ``gathered_sbuf`` the three DMAs of row i+1 cannot start until row i has finished reading them:
    # the index load waits on the gather (WAR) and the store waits on the gather (RAW), so the loop runs
    # strictly serially and pays ~1300 ns of semaphore-to-start on every one of its 3*T launches. Each
    # extra set lets one more consecutive row overlap, for 128 bytes per partition per set, so the ring
    # is sized to the row count and the chain is gone entirely. Pure scheduling -- the instruction stream,
    # the indices and every gathered value are identical at every ring size.
    nbuf = max(1, tokens)
    lookup_wide = nl.ndarray((P_MAX, nbuf, per_partition), dtype=nl.int32, buffer=nl.sbuf)
    gathered_sbuf = nl.ndarray((P_MAX, nbuf, per_partition), dtype=nl.int32, buffer=nl.sbuf)

    def publish(row: int, tile: nl.NkiTensor) -> None:
        nisa.dma_copy(dst=positions_out[row].reshape((P_MAX, per_partition)), src=tile)
        if positions_km is not None:
            # The SAME tile published a second time with the partition axis KEPT. The store above
            # flattens it into the token-major slot order, which a key-major consumer then has to undo
            # with a stride-P_MAX read -- one four-byte descriptor per selected key. Here partition p
            # keeps its own ``per_partition`` run, so the consumer reads a contiguous block per
            # partition instead. Slot numbering differs between the two views, which costs nothing:
            # both this merge and gather_indices treat the topk slots as an unordered SET.
            nisa.dma_copy(dst=positions_km[0:P_MAX, row, 0:per_partition], src=tile)

    split = split_program >= 0
    kernel_assert(not split or tokens % 2 == 0, f"split position gather needs an even row count, got {tokens}")
    half = tokens // 2
    own_rows = range(split_program * half, (split_program + 1) * half) if split else range(tokens)
    for row in own_rows:
        buf = row % nbuf
        nisa.dma_copy(
            dst=lookup_wide[0:P_MAX, buf, 0:per_partition],
            src=lookup_hbm[row].reshape((P_MAX, per_partition)),
        )
        # THIS ROW'S OWN VIEW, not a flat reshape plus ``offset = row * n_cand``. That form assumes the
        # tensor's rows are exactly ``n_cand`` apart, and ``cand_positions`` arrives here as a
        # ``shared_hbm`` buffer built by the layer's key-group all-gather rather than a plain kernel
        # input. Indexing the row first cannot get the stride wrong. A wrong stride is invisible in any
        # test that gives all query rows the same data.
        nisa.dma_copy(
            dst=gathered_sbuf[0:P_MAX, buf, 0:per_partition],
            src=cand_positions[row]
            .reshape((n_cand, 1))
            .ap(
                pattern=[[1, topk], [1, 1]],
                offset=0,
                vector_offset=lookup_wide[0:P_MAX, buf, 0:per_partition],
                indirect_dim=0,
            ),
        )
        publish(row, gathered_sbuf[0:P_MAX, buf, 0:per_partition])
    if split:
        start = split_program * half
        peer_start = (1 - split_program) * half
        peer_sbuf = nl.ndarray((P_MAX, half, per_partition), dtype=nl.int32, buffer=nl.sbuf)
        nisa.sendrecv(
            src=gathered_sbuf[0:P_MAX, start : start + half, 0:per_partition],
            dst=peer_sbuf[0:P_MAX, 0:half, 0:per_partition],
            send_to_rank=1 - split_program,
            recv_from_rank=1 - split_program,
            pipe_id=_SPLIT_GATHER_PIPE_ID,
        )
        for i in range(half):
            publish(peer_start + i, peer_sbuf[0:P_MAX, i, 0:per_partition])
