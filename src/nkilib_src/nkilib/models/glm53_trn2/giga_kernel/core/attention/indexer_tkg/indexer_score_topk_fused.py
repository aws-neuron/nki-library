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
GLM5.3 DSA indexer: the key score, the local top-k and the merge of the two programs' tops in ONE kernel.

This kernel scores, selects and merges an LNC2 rank's key window when the two programs split the rank's
keys and each half is wider than one select, in place of three steps: the key score
(``indexer_kv_score``), a chunked local top-k's phase-1 union, and the merge of the two programs'
unions. Its output is the pair that merge would return.

A score-then-select path writes the whole ``[T, key_count]`` score to HBM, and the local top-k starts after
the last score write; a record-based merge writes both programs' unions to HBM as (score, position) records
and reads each winner's record back with per-row indirect DMAs. This kernel keeps all of it in SBUF:

* The scan is the stock one: the same mask load, ``score_chunk`` and masked eviction per block. It runs in
  chunks of ``chunk_keys``, and the ``nisa.topk`` of chunk ``c`` starts as soon as chunk ``c`` is scored, so
  the GpSimd top-k of chunk ``c`` can run while the PE, Scalar and Vector engines score chunk ``c + 1``.
* No chunk score goes to HBM. Each evicted block is moved into the chunk's ``nisa.topk`` input tile with PE
  transposes (the "PE snake"). Chunk key ``2048 g + 128 i + k`` lands at partition ``16 t + i``, column
  ``128 g + k``, so a winner's snake position ``s`` maps back to the key
  ``(s >> 11 << 11) + ((s & 15) << 7) + ((s >> 4) & 127)``.
* Per chunk, only GpSimd work is issued (one SBUF-to-SBUF sync copy, the ``nisa.topk``, and two
  software-DGE copies into the SBUF union). The position conversion runs once after the scan, so no Vector
  op sits between two chunks' scans.
* This step's own keys are not overlaid into the scores. They join the union as two extra candidate
  columns (the second one holds only dead slots, so the union width stays even). The scan's residency
  mask already drops their cache slots, so no key is counted twice. The liveness and slot rules are
  ``score_current_keys``'s, unchanged.
* The union is written straight into the packed tile that the two programs swap in one ``sendrecv``
  (values as bfloat16 words, then positions), so no union goes to HBM. The merge selects from both halves
  in SBUF, takes the values from the ``nisa.topk`` value tile, and reads each winner's position on chip
  (``nc_stream_shuffle`` rotations, then ``nc_n_gather``).

Output contract: ``(values, positions)``, each ``[T, 16, topk / 16]`` @ private HBM, as the stock score,
chunked local top-k and LNC2 union merge would produce. They are the rank's top-``topk`` values and their rank-local positions (-1 for a dead slot),
paired, in an unordered slot order. The merged set equals the stock merge's except at keys tied with the
``topk``-th value.
"""

import nki
import nki.isa as nisa
import nki.language as nl

from ...utils.kernel_assert import kernel_assert
from ...utils.kernel_helpers import div_ceil
from ...utils.tiled_range import TiledRange
from ..mla_tkg.mla_proj_primitives import load_rope_tables, transpose_into_k_tiles
from .indexer_constants import (
    MASK_BOUND,
    P_MAX,
    SNAKE_PARTITIONS,
    TOPK_MAX_N,
    TOPK_SELECT_MAX_KEYS,
    IndexerScoreShape,
    get_indexer_score_shape,
)
from .indexer_score_primitives import (
    head_sum_weights,
    load_query_feature_major,
    project_and_norm_key,
    rope_leading_hf_half_packed_inplace,
    score_chunk,
    score_current_keys,
    store_new_keys,
)

FUSED_CHUNK_KEYS = TOPK_SELECT_MAX_KEYS
"""Keys per streamed chunk: the widest single select (32768). 4 chunks for one LNC2 half of a CP4 1M rank."""

SNAKE_SLOTS = 3
"""Slots of the per-chunk ``nisa.topk`` input tile and of its sync copy."""

TOPK_OUT_SLOTS = 2
"""Slots of the ``nisa.topk`` value and index output tiles."""

PE_SNAKE_SLOTS = 2
"""Slots of the permuted 16-tile group (SBUF) and of its transpose (PSUM)."""

_PE_GROUP_KEYS = SNAKE_PARTITIONS * P_MAX
"""Keys of one PE-snake group: 16 key tiles, one 128 x 128 transpose."""


@nki.jit
def indexer_kv_score_topk_fused(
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
    topk: int,
    prg_id: int,
    pipe_id: int,
    norm_eps: float = 1e-6,
    key_start: int = 0,
    key_count: int = -1,
    write_key_cache: bool = True,
    chunk_keys: int = FUSED_CHUNK_KEYS,
) -> tuple[nl.NkiTensor, nl.NkiTensor, nl.NkiTensor]:
    """
    Score local keys ``[key_start, key_start + key_count)``, select their top-k and merge it with the other
    program's top-k.

    Usage:
        Tuned for: GLM5.3 DSA indexer decode on Trn2, an LNC2 rank's split-key window wider than 32768 keys
        Applicable to: an LNC2 indexer whose two programs each score one half of a rank's keys

    Args:
        q, hidden_states, wk, k_norm_weight, k_norm_bias, weights_proj, cos, sin, k_cache,
        new_slot_mapping, positions, mask_add, num_heads, rope_dim, key_base, norm_eps, key_start,
        key_count, write_key_cache:
            As ``indexer_kv_score``.
        topk (int): Candidates per chunk and keys kept for the rank (the resident capacity on the resident
            path). A multiple of ``P_MAX``.
        prg_id (int): This program's LNC2 index (0 or 1). The other program runs the same call on the other
            half of the rank's keys.
        pipe_id (int): The ``sendrecv`` pipe of the exchange of the two programs' unions.
        chunk_keys (int): Keys per streamed chunk. ``key_count`` must be a whole number of chunks, and a
            chunk a whole number of 2048-key PE-snake groups, at least ``topk`` and at most
            ``TOPK_SELECT_MAX_KEYS`` keys.

    Returns:
        tuple:
            - values [T, 16, topk / 16] bfloat16 @ private HBM, the rank's top-``topk`` scores.
            - positions [T, 16, topk / 16] int32 @ private HBM, their rank-local positions or -1.
            - k_cache, the same tensor, mutated when ``write_key_cache``.
    """
    shapes = get_indexer_score_shape(
        q, hidden_states, wk, weights_proj, k_cache, mask_add, num_heads, rope_dim, key_base
    )
    T = shapes.num_tokens
    n_keys = shapes.num_keys
    if key_count < 0:
        key_count = n_keys - key_start
    G = SNAKE_PARTITIONS
    P = T * G
    kernel_assert(P == P_MAX, f"the fused indexer needs T * 16 == {P_MAX} snake partitions, got T={T}")
    kernel_assert(prg_id in (0, 1), f"prg_id={prg_id} must be 0 or 1")
    kernel_assert(
        key_start % P_MAX == 0 and key_count % P_MAX == 0 and 0 < key_count and key_start + key_count <= n_keys,
        f"key window [{key_start}, {key_start + key_count}) must be whole {P_MAX}-key tiles inside [0, {n_keys})",
    )
    kernel_assert(topk % P_MAX == 0, f"topk={topk} must be a multiple of {P_MAX}")
    chunk_keys = min(chunk_keys, key_count)
    blk_keys = shapes.head_sum_block_keys
    kernel_assert(
        key_count % chunk_keys == 0
        and chunk_keys % _PE_GROUP_KEYS == 0
        and chunk_keys % blk_keys == 0
        and topk <= chunk_keys <= TOPK_SELECT_MAX_KEYS,
        f"key_count={key_count} must split into chunks of {chunk_keys} keys, each a multiple of "
        f"{_PE_GROUP_KEYS} and {blk_keys}, in [{topk}, {TOPK_SELECT_MAX_KEYS}]",
    )
    chunks = key_count // chunk_keys
    n_cols = chunk_keys // G
    k_cols = topk // G
    # Two extra columns for this step's own keys; see the module docstring.
    ucols = chunks * k_cols + 2
    kernel_assert(ucols % 2 == 0, f"the union width {ucols} must be even to pack its values as int32 words")
    kernel_assert(2 * G * ucols < TOPK_MAX_N, f"the merge of {2 * G * ucols} candidates exceeds one select")

    # ---- prologue: exactly indexer_kv_score's ---- #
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

    # Scored from k_new_sbuf ahead of the scan; the prior cache is read before this step's rows land.
    current = score_current_keys(
        k_new_sbuf, q_t_sbuf, head_w_sbuf, new_slot_mapping, positions, shapes, key_start, key_count
    )

    # ---- every cross-stage tile, allocated once ---- #
    snake = [nl.ndarray((P, n_cols), dtype=nl.bfloat16, buffer=nl.sbuf) for _ in range(SNAKE_SLOTS)]
    snake_in = [nl.ndarray((P, n_cols), dtype=nl.bfloat16, buffer=nl.sbuf) for _ in range(SNAKE_SLOTS)]
    val_out = [nl.ndarray((P, topk), dtype=nl.bfloat16, buffer=nl.sbuf) for _ in range(TOPK_OUT_SLOTS)]
    idx_out = [nl.ndarray((P, topk), dtype=nl.uint32, buffer=nl.sbuf) for _ in range(TOPK_OUT_SLOTS)]
    # The union as the exchange packs it: ucols bfloat16 values in vwords int32 words, then ucols positions.
    vwords = ucols // 2
    own = nl.ndarray((P, vwords + ucols), dtype=nl.int32, buffer=nl.sbuf)
    union_val = own.view(nl.bfloat16)
    pe_state = _PeSnakeState(shapes)

    # ---- streamed scan + per-chunk select (GpSimd only) ---- #
    for c in range(chunks):
        slot = c % SNAKE_SLOTS
        out = c % TOPK_OUT_SLOTS
        _scan_chunk_to_snake(
            snake[slot],
            k_cache,
            q_t_sbuf,
            head_w_sbuf,
            mask_add,
            shapes,
            key_start + c * chunk_keys,
            chunk_keys,
            pe_state,
        )
        # One SBUF-to-SBUF copy before nisa.topk reads the tile: the DMA-to-GpSimd ordering that
        # indexer_topk_merge uses.
        nisa.dma_copy(dst=snake_in[slot][0:P, 0:n_cols], src=snake[slot][0:P, 0:n_cols], dge_mode=nisa.dge_mode.swdge)
        nisa.topk(
            val_dst=val_out[out][0:P, 0:topk],
            idx_dst=idx_out[out][0:P, 0:topk],
            src=snake_in[slot][0:P, 0:n_cols],
            n=chunk_keys,
        )
        c0 = c * k_cols
        # DMAs read the GpSimd-written tiles: they are semaphore-ordered against the topk writes.
        nisa.dma_copy(
            dst=union_val[0:P, c0 : c0 + k_cols], src=val_out[out][0:P, 0:k_cols], dge_mode=nisa.dge_mode.swdge
        )
        nisa.dma_copy(
            dst=own[0:P, vwords + c0 : vwords + c0 + k_cols],
            src=idx_out[out][0:P, 0:k_cols],
            dge_mode=nisa.dge_mode.swdge,
        )

    if write_key_cache:
        store_new_keys(k_cache, k_new_sbuf, new_slot_mapping, shapes)

    # ---- after the scan: snake positions -> local key positions, in place ---- #
    temps = _GlueTemps(P, k_cols)
    for c in range(chunks):
        c0 = c * k_cols
        _finalize_chunk_positions(
            union_val[0:P, c0 : c0 + k_cols],
            own[0:P, vwords + c0 : vwords + c0 + k_cols],
            temps,
            P,
            k_cols,
            chunk_keys,
            key_start + c * chunk_keys,
        )
    # Built in their own small tiles, so their per-token DMAs do not wait on the union tile's other writes.
    cur_val = nl.ndarray((P, 2), dtype=nl.bfloat16, buffer=nl.sbuf)
    cur_pos = nl.ndarray((P, 2), dtype=nl.int32, buffer=nl.sbuf)
    _current_as_candidates(cur_val, cur_pos, 0, 0, current, T, key_start, key_count)
    c0 = chunks * k_cols
    nisa.dma_copy(dst=union_val[0:P, c0 : c0 + 2], src=cur_val[0:P, 0:2], dge_mode=nisa.dge_mode.none)
    nisa.dma_copy(dst=own[0:P, vwords + c0 : vwords + c0 + 2], src=cur_pos[0:P, 0:2], dge_mode=nisa.dge_mode.none)

    values, positions_out = _merge_halves_on_chip(own, ucols, vwords, prg_id, T, topk, pipe_id)
    return values, positions_out, k_cache


class _PeSnakeState:
    """Rotating tiles of the PE-snake eviction: the permuted group (SBUF) and its transpose (PSUM)."""

    def __init__(self, shapes: IndexerScoreShape):
        P = shapes.num_tokens * SNAKE_PARTITIONS
        self.perm = [nl.ndarray((P_MAX, P), dtype=nl.bfloat16, buffer=nl.sbuf) for _ in range(PE_SNAKE_SLOTS)]
        self.tr = [nl.ndarray((P_MAX, P_MAX), dtype=nl.bfloat16, buffer=nl.psum) for _ in range(PE_SNAKE_SLOTS)]
        self.n = 0


class _GlueTemps:
    """Temporaries of the post-scan position conversion."""

    def __init__(self, P: int, k_cols: int):
        self.a = nl.ndarray((P, k_cols), dtype=nl.int32, buffer=nl.sbuf)
        self.q = nl.ndarray((P, k_cols), dtype=nl.int32, buffer=nl.sbuf)
        self.b = nl.ndarray((P, k_cols), dtype=nl.int32, buffer=nl.sbuf)
        self.key = nl.ndarray((P, k_cols), dtype=nl.int32, buffer=nl.sbuf)
        self.live_f32 = nl.ndarray((P, k_cols), dtype=nl.float32, buffer=nl.sbuf)
        self.live_i32 = nl.ndarray((P, k_cols), dtype=nl.int32, buffer=nl.sbuf)


def _scan_chunk_to_snake(
    snake: nl.NkiTensor,
    k_cache: nl.NkiTensor,
    q_t_sbuf: nl.NkiTensor,
    head_w_sbuf: list,
    mask_add: nl.NkiTensor,
    shapes: IndexerScoreShape,
    key_start: int,
    key_count: int,
    pe_state: _PeSnakeState,
) -> None:
    """``indexer_kv_score``'s key scan over one chunk, with each evicted block written into ``snake``.

    The mask load, the key loads and ``score_chunk`` are the stock ones. Only the eviction differs: the
    masked key-major block goes to the snake tile through PE transposes instead of to HBM.
    """
    T, HD = shapes.num_tokens, shapes.head_dim
    dtype = shapes.dtype
    chunk = shapes.key_chunk
    blk_tiles, blk_keys = shapes.head_sum_block_tiles, shapes.head_sum_block_keys
    for blk in TiledRange(key_count, blk_keys):
        n_tiles = div_ceil(blk.size, P_MAX)
        tile0 = (key_start + blk.start_offset) // P_MAX
        mask_sbuf = nl.ndarray((P_MAX, blk_tiles * T), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=mask_sbuf[0:P_MAX, 0 : n_tiles * T],
            src=mask_add[0:P_MAX, tile0 * T : (tile0 + n_tiles) * T],
            dge_mode=nisa.dge_mode.none,
        )
        head_sum_psum = nl.ndarray((P_MAX, blk_tiles * T), dtype=nl.float32, buffer=nl.psum)
        for key_chunk in TiledRange(blk.size, chunk):
            csz = key_chunk.size
            base = key_start + blk.start_offset + key_chunk.start_offset
            k_t_sbuf = nl.ndarray((HD, chunk), dtype=dtype, buffer=nl.sbuf)
            nisa.dma_transpose(
                k_t_sbuf.slice(1, start=0, end=csz).reshape_dim(1, [1, 1, csz]),
                k_cache.slice(0, start=base, end=base + csz).reshape_dim(1, [1, 1, HD]),
            )
            score_chunk(head_sum_psum, k_t_sbuf, csz, key_chunk.start_offset // P_MAX, q_t_sbuf, head_w_sbuf, shapes)
        _evict_block_to_snake(snake, head_sum_psum, mask_sbuf, blk.start_offset // P_MAX, n_tiles, T, pe_state)


def _evict_block_to_snake(
    snake: nl.NkiTensor,
    head_sum_psum: nl.NkiTensor,
    mask_sbuf: nl.NkiTensor,
    tile0: int,
    n_tiles: int,
    T: int,
    pe_state: _PeSnakeState,
) -> None:
    """Evict one score block (the stock masked eviction) and write it into the chunk's snake tile.

    ``tile0`` is the block's first key tile inside the chunk. For each group of 16 tiles, a strided copy
    puts the group in (token, tile) column order, and one transpose writes partition ``16 t + i`` with the
    128 keys of tile ``16 g + i`` of token ``t``, at snake columns ``[128 g', 128 g' + 128)``, where
    ``g' = tile0 / 16 + g``. ``_finalize_chunk_positions`` holds the inverse.
    """
    G = SNAKE_PARTITIONS
    P = T * G
    kernel_assert(
        tile0 % G == 0 and n_tiles % G == 0, f"the PE snake needs whole {G}-tile groups: tile {tile0}, {n_tiles} tiles"
    )
    blk_cols = mask_sbuf.shape[1]
    # Drop every key at or above this step's base position, and narrow to bfloat16 (stock eviction).
    scores_km_sbuf = nl.ndarray((P_MAX, blk_cols), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_tensor(
        dst=scores_km_sbuf[0:P_MAX, 0 : n_tiles * T],
        data1=head_sum_psum[0:P_MAX, 0 : n_tiles * T],
        data2=mask_sbuf[0:P_MAX, 0 : n_tiles * T],
        op=nl.add,
        engine=nisa.engine.vector,
    )
    for g in range(n_tiles // G):
        k = pe_state.n
        pe_state.n += 1
        perm = pe_state.perm[k % PE_SNAKE_SLOTS]
        tr = pe_state.tr[k % PE_SNAKE_SLOTS]
        # perm[key, t * 16 + i] = block[key, (16 g + i) * T + t]
        nisa.tensor_copy(
            dst=perm.ap(pattern=[[P, P_MAX], [G, T], [1, G]], offset=0),
            src=scores_km_sbuf.ap(pattern=[[blk_cols, P_MAX], [1, T], [T, G]], offset=g * G * T),
            engine=nisa.engine.scalar if k % 2 else nisa.engine.vector,
        )
        nisa.nc_transpose(dst=tr[0:P, 0:P_MAX], data=perm[0:P_MAX, 0:P])
        col = (tile0 // G + g) * P_MAX
        nisa.tensor_copy(
            dst=snake[0:P, col : col + P_MAX],
            src=tr[0:P, 0:P_MAX],
            engine=nisa.engine.vector if k % 2 else nisa.engine.scalar,
        )


def _finalize_chunk_positions(
    val_cols: nl.NkiTensor,
    pos_cols: nl.NkiTensor,
    tmp: _GlueTemps,
    P: int,
    k_cols: int,
    width: int,
    key_offset: int,
) -> None:
    """Convert one chunk's snake positions in the union to local key positions, in place.

    ``pos_cols`` holds ``nisa.topk``'s snake positions ``s`` (DMA-written, so a compute read is ordered).
    The PE snake put chunk key ``(s >> 11 << 11) + ((s & 15) << 7) + ((s >> 4) & 127)`` at ``s``. The result
    is ``live * (key + key_offset + 1) - 1``, as ``indexer_topk_local.publish_pairs_direct`` writes it.
    """
    vec = nisa.engine.vector
    a, q, b, key = tmp.a[0:P, 0:k_cols], tmp.q[0:P, 0:k_cols], tmp.b[0:P, 0:k_cols], tmp.key[0:P, 0:k_cols]
    nisa.tensor_scalar(dst=a, data=pos_cols, op0=nl.right_shift, operand0=11, engine=vec)
    nisa.tensor_scalar(dst=a, data=a, op0=nl.left_shift, operand0=11, engine=vec)
    nisa.tensor_scalar(dst=q, data=pos_cols, op0=nl.bitwise_and, operand0=SNAKE_PARTITIONS - 1, engine=vec)
    nisa.tensor_scalar(dst=q, data=q, op0=nl.left_shift, operand0=7, engine=vec)
    nisa.tensor_scalar(dst=b, data=pos_cols, op0=nl.right_shift, operand0=4, engine=vec)
    nisa.tensor_scalar(dst=b, data=b, op0=nl.bitwise_and, operand0=P_MAX - 1, engine=vec)
    nisa.tensor_tensor(dst=key, data1=a, data2=q, op=nl.add, engine=vec)
    nisa.tensor_tensor(dst=key, data1=key, data2=b, op=nl.add, engine=vec)
    nisa.tensor_scalar(dst=key, data=key, op0=nl.minimum, operand0=width - 1, op1=nl.maximum, operand1=0, engine=vec)
    live_f32, live_i32 = tmp.live_f32[0:P, 0:k_cols], tmp.live_i32[0:P, 0:k_cols]
    nisa.tensor_scalar(dst=live_f32, data=val_cols, op0=nl.greater, operand0=-0.5 * MASK_BOUND, engine=vec)
    nisa.tensor_copy(dst=live_i32, src=live_f32, engine=vec)
    # position = live * (key + key_offset + 1) - 1
    nisa.tensor_scalar(dst=key, data=key, op0=nl.add, operand0=key_offset + 1, engine=vec)
    nisa.tensor_tensor(dst=key, data1=key, data2=live_i32, op=nl.multiply, engine=vec)
    nisa.tensor_scalar(dst=pos_cols, data=key, op0=nl.subtract, operand0=1, engine=vec)


def _current_as_candidates(
    union_val: nl.NkiTensor,
    union_pos: nl.NkiTensor,
    col: int,
    pos_col: int,
    current: tuple,
    T: int,
    key_start: int,
    key_count: int,
) -> None:
    """This step's own keys as candidates in union columns ``col`` and ``col + 1``.

    ``union_val`` (bfloat16) holds the values at columns ``col``, ``col + 1`` and ``union_pos`` (int32) the
    positions at columns ``pos_col``, ``pos_col + 1``.

    ``current`` is ``score_current_keys``'s ``(score_pairs, offsets, pairs, T)``: pair ``(tok, j)`` on
    partition ``tok * T + j`` carries its score and its flat offset ``tok * key_count + slot - key_start``
    into the window's scores, or ``T * key_count`` when the pair fails the owned / in-window / causal tests.
    A live pair becomes candidate ``j`` of query row ``tok`` (union partition ``16 tok + j``, column ``col``)
    with its score and local slot. Every other slot of both columns holds the mask sentinel and -1.
    """
    score_pairs, offsets, pairs, num_tokens = current
    kernel_assert(num_tokens == T and pairs == T * T, f"current-key pairs {pairs} must be T * T for T={T}")
    G = SNAKE_PARTITIONS
    vec = nisa.engine.vector
    oob = float(T * key_count)
    nisa.memset(dst=union_val[0 : T * G, col : col + 2], value=-MASK_BOUND)
    nisa.memset(dst=union_pos[0 : T * G, pos_col : pos_col + 2], value=-1)

    off_f = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=off_f[0:pairs, 0:1], src=offsets[0:pairs, 0:1], engine=vec)
    pair_i = nl.ndarray((P_MAX, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(pair_i[0:pairs, 0:1], pattern=[[0, 1]], offset=0, channel_multiplier=1)
    tok_i = nl.ndarray((P_MAX, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=tok_i[0:pairs, 0:1], data=pair_i[0:pairs, 0:1], op0=nl.right_shift, operand0=T.bit_length() - 1, engine=vec
    )
    tok_f = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=tok_f[0:pairs, 0:1], src=tok_i[0:pairs, 0:1], engine=vec)
    live = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=live[0:pairs, 0:1], data=off_f[0:pairs, 0:1], op0=nl.less, operand0=oob, engine=vec)
    # slot = offset - tok * key_count + key_start; position = live * (slot + 1) - 1. Integers below 2**24.
    pos_f = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=pos_f[0:pairs, 0:1],
        data=tok_f[0:pairs, 0:1],
        op0=nl.multiply,
        operand0=-float(key_count),
        op1=nl.add,
        operand1=float(key_start + 1),
        engine=vec,
    )
    nisa.tensor_tensor(
        dst=pos_f[0:pairs, 0:1], data1=pos_f[0:pairs, 0:1], data2=off_f[0:pairs, 0:1], op=nl.add, engine=vec
    )
    nisa.tensor_tensor(
        dst=pos_f[0:pairs, 0:1], data1=pos_f[0:pairs, 0:1], data2=live[0:pairs, 0:1], op=nl.multiply, engine=vec
    )
    nisa.tensor_scalar(dst=pos_f[0:pairs, 0:1], data=pos_f[0:pairs, 0:1], op0=nl.subtract, operand0=1.0, engine=vec)
    pos_i = nl.ndarray((P_MAX, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=pos_i[0:pairs, 0:1], src=pos_f[0:pairs, 0:1], engine=vec)
    # value = live * score + (live - 1) * MASK_BOUND
    val_f = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=val_f[0:pairs, 0:1], src=score_pairs[0:pairs, 0:1], engine=vec)
    nisa.tensor_tensor(
        dst=val_f[0:pairs, 0:1], data1=val_f[0:pairs, 0:1], data2=live[0:pairs, 0:1], op=nl.multiply, engine=vec
    )
    pen = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=pen[0:pairs, 0:1],
        data=live[0:pairs, 0:1],
        op0=nl.multiply,
        operand0=MASK_BOUND,
        op1=nl.subtract,
        operand1=MASK_BOUND,
        engine=vec,
    )
    val_b = nl.ndarray((P_MAX, 1), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_tensor(
        dst=val_b[0:pairs, 0:1], data1=val_f[0:pairs, 0:1], data2=pen[0:pairs, 0:1], op=nl.add, engine=vec
    )
    for tok in range(T):
        src = slice(tok * T, (tok + 1) * T)
        nisa.dma_copy(dst=union_val[tok * G : tok * G + T, col : col + 1], src=val_b[src, 0:1])
        nisa.dma_copy(dst=union_pos[tok * G : tok * G + T, pos_col : pos_col + 1], src=pos_i[src, 0:1])


_GATHER_MAX_ELEMS = 4608
"""Largest per-partition data size of one ``nc_n_gather`` measured to pass the ISA pool-buffer check (it
must be a multiple of 512 elements; 2048, 2560 and 4608 pass, 4112 and 1799 fail)."""


def _gather_parts(groups: int, ucols: int) -> tuple:
    """``(blocks_per_part, n_parts, part_elems)``: the replica's ``groups`` blocks of ``ucols`` int32, packed
    into the fewest ``nc_n_gather`` data tiles of at most ``_GATHER_MAX_ELEMS`` elements, each padded to 512."""
    blocks_per_part = min(groups, _GATHER_MAX_ELEMS // ucols)
    kernel_assert(blocks_per_part >= 1, f"union width {ucols} exceeds one gather part of {_GATHER_MAX_ELEMS}")
    n_parts = div_ceil(groups, blocks_per_part)
    part_elems = div_ceil(blocks_per_part * ucols, 512) * 512
    return blocks_per_part, n_parts, part_elems


def _merge_halves_on_chip(
    own: nl.NkiTensor,
    cols: int,
    vwords: int,
    prg_id: int,
    spec: int,
    topk: int,
    pipe_id: int,
) -> tuple[nl.NkiTensor, nl.NkiTensor]:
    """
    The LNC2 union merge on this program's packed SBUF union, with the winners' positions read on chip.

    ``own`` is ``[16 T, vwords + cols]`` int32 @ SBUF: ``cols`` bfloat16 values in the first ``cols / 2``
    words, then ``cols`` rank-local positions from word ``vwords``. The two programs swap it in one
    ``sendrecv``, as the stock merge swaps its tile. The stock merge then writes both unions to HBM as
    (score, position) records, selects from an HBM snake load, and reads each winner's record back with
    per-row indirect DMAs. Here both unions stay in SBUF:

    * The select's source is the two halves side by side, ``[16 T, 2 * cols]`` (half ``h`` at columns
      ``[h * cols, (h + 1) * cols)``). This is the snake that the stock ``load_snake`` builds from the HBM
      records, so ``nisa.topk`` sees the same candidates in the same snake order: the same winners.
    * The values come straight from the ``nisa.topk`` value tile (through a DMA, for the GpSimd-write order).
    * A winner at partition ``16 t + q`` with snake index ``s`` came from partition ``16 t + (s & 15)``,
      column ``s >> 4``. ``nc_n_gather`` reads only its own partition, so 16 ``nc_stream_shuffle`` rotations
      per half first copy each token's 16 position rows to all 16 partitions of its group (block ``k`` of
      partition ``16 t + q`` holds row ``16 t + (q + k) % 16``). The own half is copied while the
      ``sendrecv`` is in flight.
    * Only DMAs read an ``nc_n_gather`` output, as for the GpSimd-written ``nisa.topk`` tiles. When the
      replica needs more than one gather part, each part's result goes through an SBUF-to-SBUF DMA before
      the Vector ops that keep the part holding the winner's block.

    Returns:
        (values, positions), each [spec, 16, topk / 16] @ private HBM, as the stock merge: values and
        rank-local positions of the rank's top-``topk``, paired, in an unordered slot order.
    """
    G = SNAKE_PARTITIONS
    rows = spec * G
    kernel_assert(rows == P_MAX and cols % 2 == 0, f"the on-chip key-union merge needs spec * 16 == {P_MAX}")
    kernel_assert(topk % P_MAX == 0, f"topk={topk} must be a multiple of {P_MAX}")
    vec = nisa.engine.vector
    kernel_assert(2 * vwords >= cols, f"vwords={vwords} words cannot hold {cols} bfloat16 values")
    slot = vwords + cols
    halves = 2
    ucols = halves * cols
    n_cand = G * ucols
    k_cols = topk // G
    kernel_assert(n_cand < TOPK_MAX_N and topk <= n_cand, f"{n_cand} merge candidates for topk={topk}")

    peer = nl.ndarray((rows, slot), dtype=nl.int32, buffer=nl.sbuf)
    nisa.sendrecv(src=own, dst=peer, send_to_rank=1 - prg_id, recv_from_rank=1 - prg_id, pipe_id=pipe_id)
    by_half = [own, peer] if prg_id == 0 else [peer, own]

    # Position replica: own half first, so its shuffles overlap the exchange.
    bpp, n_parts, part_elems = _gather_parts(G, ucols)
    rep = nl.ndarray((P_MAX, n_parts, part_elems), dtype=nl.int32, buffer=nl.sbuf)
    for h in (prg_id, 1 - prg_id):
        tile = by_half[h]
        for k in range(G):
            part, part_slot = divmod(k, bpp)
            off = part_slot * ucols + h * cols
            mask = [G * group + (lane + k) % G for group, lane in (divmod(i, G) for i in range(32))]
            nisa.nc_stream_shuffle(
                dst=rep[0:rows, part, off : off + cols], src=tile[0:rows, vwords:slot], shuffle_mask=mask
            )

    # Select source: both halves' values side by side (the DMA also orders the writes before the GpSimd read).
    src = nl.ndarray((rows, ucols), dtype=nl.bfloat16, buffer=nl.sbuf)
    for h, tile in enumerate(by_half):
        nisa.dma_copy(
            dst=src[0:rows, h * cols : (h + 1) * cols],
            src=tile.view(nl.bfloat16)[0:rows, 0:cols],
            dge_mode=nisa.dge_mode.none,
        )
    val = nl.ndarray((rows, topk), dtype=nl.bfloat16, buffer=nl.sbuf)
    idx = nl.ndarray((rows, topk), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.topk(val_dst=val[0:rows, 0:topk], idx_dst=idx[0:rows, 0:topk], src=src[0:rows, 0:ucols], n=n_cand)
    cand_values = nl.ndarray((spec, G, k_cols), dtype=nl.bfloat16, buffer=nl.private_hbm)
    cand_positions = nl.ndarray((spec, G, k_cols), dtype=nl.int32, buffer=nl.private_hbm)
    nisa.dma_copy(dst=cand_values.reshape((rows, k_cols)), src=val[0:rows, 0:k_cols], dge_mode=nisa.dge_mode.none)

    # The index tile is GpSimd-written: read it through a DMA.
    idx_i = nl.ndarray((P_MAX, k_cols), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=idx_i[0:rows, 0:k_cols], src=idx[0:rows, 0:k_cols], dge_mode=nisa.dge_mode.none)
    src_q = nl.ndarray((P_MAX, k_cols), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=src_q[0:rows, 0:k_cols], data=idx_i[0:rows, 0:k_cols], op0=nl.bitwise_and, operand0=G - 1, engine=vec
    )
    col = nl.ndarray((P_MAX, k_cols), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=col[0:rows, 0:k_cols], data=idx_i[0:rows, 0:k_cols], op0=nl.right_shift, operand0=4, engine=vec
    )
    own_q = nl.ndarray((P_MAX, k_cols), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(own_q[0:rows, 0:k_cols], pattern=[[0, k_cols]], offset=0, channel_multiplier=1)
    nisa.tensor_scalar(
        dst=own_q[0:rows, 0:k_cols], data=own_q[0:rows, 0:k_cols], op0=nl.bitwise_and, operand0=G - 1, engine=vec
    )
    # block = (q' - q + 16) & 15
    block = nl.ndarray((P_MAX, k_cols), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_tensor(
        dst=block[0:rows, 0:k_cols],
        data1=src_q[0:rows, 0:k_cols],
        data2=own_q[0:rows, 0:k_cols],
        op=nl.subtract,
        engine=vec,
    )
    nisa.tensor_scalar(dst=block[0:rows, 0:k_cols], data=block[0:rows, 0:k_cols], op0=nl.add, operand0=G, engine=vec)
    nisa.tensor_scalar(
        dst=block[0:rows, 0:k_cols], data=block[0:rows, 0:k_cols], op0=nl.bitwise_and, operand0=G - 1, engine=vec
    )

    pos = nl.ndarray((P_MAX, k_cols), dtype=nl.int32, buffer=nl.sbuf)
    got = nl.ndarray((P_MAX, k_cols), dtype=nl.int32, buffer=nl.sbuf)
    got_sync = nl.ndarray((P_MAX, k_cols), dtype=nl.int32, buffer=nl.sbuf)
    elem = nl.ndarray((P_MAX, k_cols), dtype=nl.int32, buffer=nl.sbuf)
    elem_u32 = nl.ndarray((P_MAX, k_cols), dtype=nl.uint32, buffer=nl.sbuf)
    in_part = nl.ndarray((P_MAX, k_cols), dtype=nl.int32, buffer=nl.sbuf)
    below = nl.ndarray((P_MAX, k_cols), dtype=nl.int32, buffer=nl.sbuf)
    for part in range(n_parts):
        b0 = part * bpp
        nb = min(bpp, G - b0)
        # element in this part = (block - b0) * ucols + column, clamped into the part
        nisa.tensor_scalar(
            dst=elem[0:rows, 0:k_cols],
            data=block[0:rows, 0:k_cols],
            op0=nl.subtract,
            operand0=b0,
            op1=nl.multiply,
            operand1=ucols,
            engine=vec,
        )
        nisa.tensor_tensor(
            dst=elem[0:rows, 0:k_cols], data1=elem[0:rows, 0:k_cols], data2=col[0:rows, 0:k_cols], op=nl.add, engine=vec
        )
        nisa.tensor_scalar(
            dst=elem[0:rows, 0:k_cols],
            data=elem[0:rows, 0:k_cols],
            op0=nl.minimum,
            operand0=nb * ucols - 1,
            op1=nl.maximum,
            operand1=0,
            engine=vec,
        )
        nisa.tensor_copy(dst=elem_u32[0:rows, 0:k_cols], src=elem[0:rows, 0:k_cols], engine=vec)
        if n_parts == 1:
            # One part: the gather result goes out through a DMA only.
            nisa.nc_n_gather(
                dst=pos[0:rows, 0:k_cols], data=rep[0:rows, part, 0:part_elems], indices=elem_u32[0:rows, 0:k_cols]
            )
            break
        nisa.nc_n_gather(
            dst=got[0:rows, 0:k_cols], data=rep[0:rows, part, 0:part_elems], indices=elem_u32[0:rows, 0:k_cols]
        )
        # The gather result is GpSimd-written: read it through a DMA before the Vector ops use it.
        nisa.dma_copy(dst=got_sync[0:rows, 0:k_cols], src=got[0:rows, 0:k_cols], dge_mode=nisa.dge_mode.none)
        # Keep the part that holds the winner's block: pos = sum_p got_p * (b0 <= block < b0 + nb).
        nisa.tensor_scalar(
            dst=in_part[0:rows, 0:k_cols], data=block[0:rows, 0:k_cols], op0=nl.greater_equal, operand0=b0, engine=vec
        )
        nisa.tensor_scalar(
            dst=below[0:rows, 0:k_cols], data=block[0:rows, 0:k_cols], op0=nl.less, operand0=b0 + nb, engine=vec
        )
        nisa.tensor_tensor(
            dst=in_part[0:rows, 0:k_cols],
            data1=in_part[0:rows, 0:k_cols],
            data2=below[0:rows, 0:k_cols],
            op=nl.multiply,
            engine=vec,
        )
        if part == 0:
            nisa.tensor_tensor(
                dst=pos[0:rows, 0:k_cols],
                data1=got_sync[0:rows, 0:k_cols],
                data2=in_part[0:rows, 0:k_cols],
                op=nl.multiply,
                engine=vec,
            )
        else:
            nisa.tensor_tensor(
                dst=got_sync[0:rows, 0:k_cols],
                data1=got_sync[0:rows, 0:k_cols],
                data2=in_part[0:rows, 0:k_cols],
                op=nl.multiply,
                engine=vec,
            )
            nisa.tensor_tensor(
                dst=pos[0:rows, 0:k_cols],
                data1=pos[0:rows, 0:k_cols],
                data2=got_sync[0:rows, 0:k_cols],
                op=nl.add,
                engine=vec,
            )
    nisa.dma_copy(dst=cand_positions.reshape((rows, k_cols)), src=pos[0:rows, 0:k_cols], dge_mode=nisa.dge_mode.none)
    return cand_values, cand_positions


__all__ = ["indexer_kv_score_topk_fused", "FUSED_CHUNK_KEYS"]
