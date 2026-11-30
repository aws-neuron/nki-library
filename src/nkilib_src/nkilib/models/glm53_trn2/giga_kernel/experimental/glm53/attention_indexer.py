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

"""The GLM5.3 attention layer's DSA indexer path at LNC2: score, select and merge one sequence's keys."""

import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl
from nki.collectives import ReplicaGroup

from ...core.attention.indexer_tkg.indexer_constants import SNAKE_PARTITIONS, TOPK_SELECT_MAX_KEYS
from ...core.attention.indexer_tkg.indexer_kv_score import indexer_kv_score
from ...core.attention.indexer_tkg.indexer_q_proj import indexer_q_proj
from ...core.attention.indexer_tkg.indexer_residency_mask import indexer_residency_mask
from ...core.attention.indexer_tkg.indexer_score_topk_fused import FUSED_CHUNK_KEYS, indexer_kv_score_topk_fused
from ...core.attention.indexer_tkg.indexer_topk_local import indexer_topk_local
from ...core.attention.indexer_tkg.indexer_topk_local_chunked import indexer_topk_local_chunked, select_union
from ...core.attention.indexer_tkg.indexer_topk_merge import indexer_topk_merge
from ...core.utils.kernel_assert import kernel_assert
from ...core.utils.trace_names import unique_name
from .attention_state import AttentionState, all_gather_columns, kernel_sbuf_tile, offset_live_positions, own_rows_hbm
from .indexer_resident import ResidentSelect

_ERROR_PREFIX = "[GLM5.3 DSA Attention Decode Layer Trn2 Kernel]"
_P_MAX = 128
_LNC_CORES = (0, 1)
KEY_HALF_RELAY_PIPE_ID = 13
"""LNC2 sendrecv pipe that swaps the two programs' key halves (candidates, or the local tops)."""


def resident_capacity(index_topk: int, key_size: int) -> int:
    """Prior keys per token the resident select offers per rank and its MLA core scores: twice a rank's even
    share of the selection, in whole 128-key tiles. Exact while no rank holds more than that many of a token's
    winners, which holds below ``2 * index_topk`` live keys and, beyond, while the round-robin blocks spread
    the winners: 512 at CP8, 1024 at CP4."""
    return min(index_topk, -(-2 * index_topk // key_size // _P_MAX) * _P_MAX)


def gather_key_candidates_lnc2(
    values: nl.NkiTensor,
    positions_local: nl.NkiTensor,
    key_offset: nl.NkiTensor,
    key_replica_group: ReplicaGroup,
    key_size: int,
    prg_id: int,
    spec: int,
    index_topk: int,
    split_keys: bool,
    rr_block: int,
) -> tuple[nl.NkiTensor, nl.NkiTensor]:
    """
    Collect every key rank's candidates, and with ``split_keys`` both programs' halves of them, as one
    ``(values, positions)`` pair of ``[spec, halves * key_size * index_topk]`` @ HBM.

    The candidates stay in the snake ``[spec * 16, index_topk / 16]`` they were selected in, a full
    128-partition tile per program. The slot packs the bfloat16 values (as ``index_topk / 32`` int32
    words) ahead of the int32 global positions, so ONE lane-local AllGather and ONE ``sendrecv`` move
    everything: the exchange is latency-bound, and two collectives cost a fixed start each. Row ``t``'s
    candidates are then contiguous in HBM, in an order the merge does not depend on; both programs lay
    the halves out program-major, so both merge identical inputs.
    """
    rows, cols = spec * SNAKE_PARTITIONS, index_topk // SNAKE_PARTITIONS
    kernel_assert(rows == _P_MAX, f"{_ERROR_PREFIX} the LNC2 key split needs spec * 16 == {_P_MAX}")
    kernel_assert(cols % 2 == 0, f"{_ERROR_PREFIX} packed candidate values need an even snake width")
    vwords = cols // 2
    slot = vwords + cols
    width = key_size * cols
    halves = len(_LNC_CORES) if split_keys else 1

    local_sb = nl.ndarray((rows, slot), dtype=nl.int32, buffer=nl.sbuf)
    local_bf16 = local_sb.view(nl.bfloat16)
    nisa.dma_copy(dst=local_bf16[0:rows, 0:cols], src=values.reshape((rows, cols)))
    offset_live_positions(
        positions_local.reshape((rows, cols)),
        key_offset,
        rows,
        cols,
        dst_sb=local_sb[0:rows, vwords:slot],
        rr_block=rr_block,
        rr_ranks=key_size,
    )
    # Rank-major: rank k's tile at [k, slot].
    # NOT a kernel_sbuf_tile: kernel-lifetime exchange destinations dropped this AllGather's handshake
    # and made the window's output vary run to run.
    own_sb = nl.ndarray((rows, key_size, slot), dtype=nl.int32, buffer=nl.sbuf)
    ncc.all_gather(
        srcs=[local_sb],
        dsts=[own_sb.reshape((rows, key_size * slot))],
        replica_group=key_replica_group,
        collective_dim=1,
    )
    by_half = [own_sb]
    if split_keys:
        peer_sb = nl.ndarray(own_sb.shape, dtype=nl.int32, buffer=nl.sbuf)
        nisa.sendrecv(
            src=own_sb.reshape((rows, key_size * slot)),
            dst=peer_sb.reshape((rows, key_size * slot)),
            send_to_rank=1 - prg_id,
            recv_from_rank=1 - prg_id,
            pipe_id=KEY_HALF_RELAY_PIPE_ID,
        )
        # by_half[h] holds program h's half of every key rank's candidates.
        by_half = [own_sb, peer_sb] if prg_id == 0 else [peer_sb, own_sb]
    cand_values = nl.ndarray(
        (rows, halves, key_size, cols), dtype=nl.bfloat16, buffer=nl.private_hbm, name=unique_name("trn2_cand_all")
    )
    cand_positions = nl.ndarray(
        (rows, halves, key_size, cols), dtype=nl.int32, buffer=nl.private_hbm, name=unique_name("trn2_cand_all")
    )
    for half, tile in enumerate(by_half):
        nisa.dma_copy(
            dst=cand_values[0:rows, half, 0:key_size, 0:cols],
            src=tile.view(nl.bfloat16)[0:rows, 0:key_size, 0:cols],
        )
        nisa.dma_copy(dst=cand_positions[0:rows, half, 0:key_size, 0:cols], src=tile[0:rows, 0:key_size, vwords:slot])
    return (
        cand_values.reshape((spec, SNAKE_PARTITIONS * halves * width)),
        cand_positions.reshape((spec, SNAKE_PARTITIONS * halves * width)),
    )


def merge_key_halves_lnc2(
    values: nl.NkiTensor, positions: nl.NkiTensor, prg_id: int, spec: int, topk: int
) -> tuple[nl.NkiTensor, nl.NkiTensor]:
    """
    The rank's top-``topk`` over both programs' key halves, held identically on both programs.

    Each program's local top-``topk`` of its half (``values`` bf16 and rank-local ``positions`` int32, both
    [spec, 16, topk / 16] @ HBM) crosses to the other program in one ``sendrecv``, values packed as int32
    words ahead of the positions as in ``gather_key_candidates_lnc2``. Both programs lay the two halves
    out program-major and select from the same union, so both hold the same pairs. Exact: a key in the
    rank's top-``topk`` is in its half's.

    Returns:
        (values, positions), each [spec, 16, topk / 16] @ private HBM, ``select_union``'s.
    """
    rows, cols = spec * SNAKE_PARTITIONS, topk // SNAKE_PARTITIONS
    kernel_assert(rows == _P_MAX and cols % 2 == 0, f"{_ERROR_PREFIX} the key-half merge needs spec * 16 == {_P_MAX}")
    vwords = cols // 2
    slot = vwords + cols
    own_sb = nl.ndarray((rows, slot), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=own_sb.view(nl.bfloat16)[0:rows, 0:cols], src=values.reshape((rows, cols)))
    nisa.dma_copy(dst=own_sb[0:rows, vwords:slot], src=positions.reshape((rows, cols)))
    peer_sb = nl.ndarray((rows, slot), dtype=nl.int32, buffer=nl.sbuf)
    nisa.sendrecv(
        src=own_sb, dst=peer_sb, send_to_rank=1 - prg_id, recv_from_rank=1 - prg_id, pipe_id=KEY_HALF_RELAY_PIPE_ID
    )
    by_half = [own_sb, peer_sb] if prg_id == 0 else [peer_sb, own_sb]
    halves = len(by_half)
    union_values = nl.ndarray(
        (rows, halves, cols), dtype=nl.bfloat16, buffer=nl.private_hbm, name=unique_name("trn2_key_halves")
    )
    union_positions = nl.ndarray(
        (rows, halves, cols), dtype=nl.int32, buffer=nl.private_hbm, name=unique_name("trn2_key_halves")
    )
    for half, tile in enumerate(by_half):
        nisa.dma_copy(dst=union_values[0:rows, half, 0:cols], src=tile.view(nl.bfloat16)[0:rows, 0:cols])
        nisa.dma_copy(dst=union_positions[0:rows, half, 0:cols], src=tile[0:rows, vwords:slot])
    width = halves * topk
    return select_union(
        union_values.reshape((spec, width)), union_positions.reshape((spec, width)), topk, rows_contiguous=True
    )


def _round_robin_mask_positions(idx_positions: nl.NkiTensor, idx_slots: nl.NkiTensor) -> nl.NkiTensor:
    """``idx_positions + (idx_slots < 0)``: the round-robin layout's keep threshold for the mask.

    A round-robin threshold is a rank's last row at or below the query's position, which is the
    current key's own row when the rank holds it, and the last historical row when it does not. The
    mask keeps rows strictly below the threshold of each sequence's first row, so a first position the
    rank does not hold (no slot) moves it up by one.
    """
    T = idx_positions.shape[0]
    pos = nl.ndarray((1, T), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=pos, src=idx_positions.reshape((1, T)))
    slots = nl.ndarray((1, T), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=slots, src=idx_slots.reshape((1, T)))
    unheld = nl.ndarray((1, T), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=unheld, data=slots, op0=nl.less, operand0=0, engine=nisa.engine.vector)
    nisa.tensor_tensor(dst=pos, data1=pos, data2=unheld, op=nl.add, engine=nisa.engine.vector)
    out = nl.ndarray((T,), dtype=nl.int32, buffer=nl.private_hbm, name=unique_name("trn2_idx_rr_mask_pos"))
    nisa.dma_copy(dst=out.reshape((1, T)), src=pos)
    return out


def indexer_residency_masks(
    idx_positions: nl.NkiTensor,
    idx_k_cache: nl.NkiTensor,
    spec: int,
    idx_slots: nl.NkiTensor = None,
    rr_block: int = 0,
) -> nl.NkiTensor:
    """
    The step's additive key-residency mask (``indexer_residency_mask``) for the CP group's sequence.

    ``idx_positions`` holds the sequence's ``spec`` rows and ``idx_k_cache`` its slice of keys. The mask
    depends only on its first position and the key slice, so one build serves every indexer layer of the
    step. ``idx_slots`` (the step's ``idx_new_slot_mapping``) is required by the round-robin key layout
    (``rr_block`` > 0, see the attention kernel's ``idx_rr_block``).

    Returns:
        [P_MAX, (keys / P_MAX) * spec] fp32 @ shared HBM.
    """
    kernel_assert(idx_positions.shape[0] == spec, f"{_ERROR_PREFIX} the residency mask covers one sequence")
    if rr_block:
        kernel_assert(idx_slots is not None, f"{_ERROR_PREFIX} the round-robin key layout's mask needs the slots")
        idx_positions = _round_robin_mask_positions(idx_positions, idx_slots)
    return indexer_residency_mask(idx_positions, idx_k_cache.shape[0], spec, 0)


def run_attention_indexer(
    *,
    prg_id: int,
    q_latent_normed: nl.NkiTensor,
    hidden: nl.NkiTensor,
    query_gather: tuple | None,
    idx_wq_b: nl.NkiTensor,
    idx_wk: nl.NkiTensor,
    idx_k_norm_w: nl.NkiTensor,
    idx_k_norm_b: nl.NkiTensor,
    idx_weights_proj: nl.NkiTensor,
    idx_cos: nl.NkiTensor,
    idx_sin: nl.NkiTensor,
    idx_k_cache: nl.NkiTensor,
    idx_new_slot_mapping: nl.NkiTensor,
    idx_positions: nl.NkiTensor,
    key_offset: nl.NkiTensor,
    key_replica_group: ReplicaGroup,
    key_size: int,
    idx_n_heads: int,
    idx_rope_dim: int,
    index_topk: int,
    spec: int,
    idx_norm_eps: float,
    idx_q_shard: int,
    idx_mask_add: nl.NkiTensor = None,
    key_limit: int = 0,
    cc_state: AttentionState = None,
    resident_select: bool = False,
    idx_rr_block: int = 0,
) -> tuple[nl.NkiTensor, nl.NkiTensor]:
    """
    Run the indexer on every program, each scoring its own half of the keys.

    Program ``p`` scores local keys ``[p * N / 2, (p + 1) * N / 2)`` and selects its top-k
    from them, and the key group's lane-local AllGather collects every rank's candidates from the same
    half. The two halves meet over one ``sendrecv`` and both programs merge the union, so both hold
    the same selection for their MLA windows. Every half offered its full top-k, so the merge is exact;
    a cache whose halves hold fewer than ``index_topk`` keys is scored whole by both programs instead.

    ``key_limit`` > 0 is a sequence bucket for steps whose positions all stay below ``key_limit``: each
    rank scores only the leading local keys that can hold such positions (with the round-robin layout,
    ``ceil(key_limit / key_size)`` of them, and never fewer than ``index_topk``), so the keys it skips
    are dead and the selection is the full scan's.

    ``idx_mask_add`` is the per-step additive key-residency mask ``indexer_kv_score`` takes instead
    of deriving the threshold itself (``indexer_residency_masks``). It depends only on the sequence's
    first position and key range, so it is identical for every indexer layer of
    a step and a caller that runs more than one layer SHOULD build it once and pass it here -- that is
    the whole point of the input. None means "build my own", which is right for a single layer and
    costs one extra kernel per layer if used in a loop.

    ``cc_state`` (the kernel's ``AttentionState``) holds the query gather's kernel-lifetime SBUF destination
    (``kernel_sbuf_tile``); None allocates it per call.

    ``resident_select`` stops after the local top-k and the value exchange: the merge and the tables
    are ``ResidentSelect``'s. It needs the round-robin key layout. Each rank offers
    its top ``resident_capacity`` keys; with split keys the two programs first merge their halves' tops
    into the rank's (``merge_key_halves_lnc2``).

    ``idx_rr_block`` > 0: the indexer keys are dealt over the key group in blocks of that many positions,
    round-robin, like the latent cache (see the attention kernel).

    ``query_gather`` is ``(query group, its size, this CP group's first row)`` when the query group
    spans CP groups: ``q_latent_normed`` then holds the query group's rows, the indexer query is
    projected for all of them on the query group's shards of ``idx_wq_b``, and this CP group's rows
    are cut from the gathered query. ``hidden`` and every other per-row input are this CP group's rows.

    Returns:
        (selection [T_local, index_topk], selection_km [P_MAX, spec, index_topk / P_MAX]) @ private HBM;
        ``(ResidentSelect, None)`` with ``resident_select``.
    """
    T_local = idx_positions.shape[0]
    T_query = q_latent_normed.shape[0]
    seq_keys = idx_k_cache.shape[0]
    if idx_mask_add is None:
        idx_mask_add = indexer_residency_masks(idx_positions, idx_k_cache, spec, idx_new_slot_mapping, idx_rr_block)
    q_private = indexer_q_proj(q_resid=q_latent_normed, wq_b=idx_wq_b)
    q_group, q_degree = (key_replica_group, key_size) if query_gather is None else query_gather[:2]
    q_idx = all_gather_columns(
        q_private,
        q_group,
        q_degree,
        "trn2_idx_q",
        dst_sb=kernel_sbuf_tile(cc_state, "trn2_idx_q", (T_query, q_degree * idx_q_shard), q_private.dtype),
    )
    if query_gather is not None:
        q_idx = own_rows_hbm(q_idx, T_local, query_gather[2], "trn2_idx_q_own")

    if key_limit > 0 and idx_rr_block:
        # Round-robin keys: a context below key_limit positions holds 1/key_size of them on each rank,
        # and a half that offers a full top-k needs index_topk keys.
        local_limit = max(-(-key_limit // key_size), index_topk)
        key_limit = -(-local_limit // _P_MAX) * _P_MAX
    n_keys = min(key_limit, seq_keys) if key_limit > 0 else seq_keys
    # Every half must offer the full top-k, so a cache too small to halve is scored whole by both.
    n_prgs = len(_LNC_CORES)
    split_keys = n_keys // n_prgs >= index_topk
    key_count = n_keys // n_prgs if split_keys else n_keys
    key_start = prg_id * key_count if split_keys else 0
    # A window wider than TOPK_SELECT_MAX_KEYS selects in chunks (the 1M scan's 65536 keys a program, or a
    # 98304-key bucket, whose 49152 keys in one select hung the next launch).
    chunked = key_count > TOPK_SELECT_MAX_KEYS
    local_topk = resident_capacity(index_topk, key_size) if resident_select else index_topk
    # A chunked window of the resident select runs the fused indexer: the score, each chunk's select and
    # the merge of the rank's two key halves in one kernel.
    fused = resident_select and split_keys and chunked
    kernel_assert(
        not fused or key_count % FUSED_CHUNK_KEYS == 0,
        f"{_ERROR_PREFIX} the fused indexer splits a window into whole {FUSED_CHUNK_KEYS}-key chunks, "
        f"got {key_count} keys",
    )
    if fused:
        # One kernel scores the window, selects each chunk under the scan, and merges the
        # two programs' tops on chip. Its output is the merged pair that the stock merge returns.
        values, positions_local, _ = indexer_kv_score_topk_fused(
            q=q_idx,
            hidden_states=hidden,
            wk=idx_wk,
            k_norm_weight=idx_k_norm_w,
            k_norm_bias=idx_k_norm_b,
            weights_proj=idx_weights_proj,
            cos=idx_cos,
            sin=idx_sin,
            k_cache=idx_k_cache,
            new_slot_mapping=idx_new_slot_mapping,
            positions=idx_positions,
            mask_add=idx_mask_add,
            num_heads=idx_n_heads,
            rope_dim=idx_rope_dim,
            key_base=0,
            topk=local_topk,
            prg_id=prg_id,
            pipe_id=KEY_HALF_RELAY_PIPE_ID,
            norm_eps=idx_norm_eps,
            key_start=key_start,
            key_count=key_count,
            write_key_cache=prg_id == 0,
        )
    else:
        index_scores, _ = indexer_kv_score(
            q=q_idx,
            hidden_states=hidden,
            wk=idx_wk,
            k_norm_weight=idx_k_norm_w,
            k_norm_bias=idx_k_norm_b,
            weights_proj=idx_weights_proj,
            cos=idx_cos,
            sin=idx_sin,
            k_cache=idx_k_cache,
            new_slot_mapping=idx_new_slot_mapping,
            positions=idx_positions,
            mask_add=idx_mask_add,
            num_heads=idx_n_heads,
            rope_dim=idx_rope_dim,
            key_base=0,
            norm_eps=idx_norm_eps,
            key_start=key_start,
            key_count=key_count,
            # The scatter is whole-range and idempotent, so exactly one program owns it.
            write_key_cache=prg_id == 0,
            # Private: the two programs' windows differ, and a shared output both allocate is one tensor.
            scores_out=nl.ndarray(
                (spec, key_count), dtype=nl.bfloat16, buffer=nl.private_hbm, name=unique_name("trn2_index_scores")
            ),
        )
        if chunked:
            values, positions_local = indexer_topk_local_chunked(
                index_scores=index_scores, topk=local_topk, key_base=key_start
            )
        else:
            # The scores tensor is allocated just above with exactly key_count columns per row.
            values, positions_local = indexer_topk_local(
                index_scores=index_scores, topk=local_topk, key_base=key_start, rows_contiguous=True
            )

    if resident_select:
        kernel_assert(
            idx_rr_block > 0,
            f"{_ERROR_PREFIX} the resident select needs the round-robin key layout, got idx_rr_block={idx_rr_block}",
        )
        # The fused kernel has merged the two programs' tops already.
        if split_keys and not fused:
            values, positions_local = merge_key_halves_lnc2(values, positions_local, prg_id, spec, local_topk)
        resident = ResidentSelect(
            values, key_offset, key_replica_group, key_size, idx_rr_block, spec, index_topk, cc_state, local_topk
        )
        rows, cols = spec * SNAKE_PARTITIONS, local_topk // SNAKE_PARTITIONS
        global_positions = nl.ndarray((rows, cols), dtype=nl.float32, buffer=nl.sbuf)
        offset_live_positions(
            positions_local.reshape((rows, cols)),
            key_offset,
            rows,
            cols,
            dst_sb=global_positions,
            rr_block=idx_rr_block,
            rr_ranks=key_size,
        )
        resident.set_positions(global_positions)
        return resident, None

    cand_values_all, cand_positions_all = gather_key_candidates_lnc2(
        values,
        positions_local,
        key_offset,
        key_replica_group,
        key_size,
        prg_id,
        spec,
        index_topk,
        split_keys,
        idx_rr_block,
    )

    # The key-major selection is the layout build_prior_index resolves in.
    k_cols, km_cols = index_topk // SNAKE_PARTITIONS, index_topk // _P_MAX
    selected = nl.ndarray(
        (spec, SNAKE_PARTITIONS, k_cols),
        dtype=nl.int32,
        buffer=nl.private_hbm,
        name=unique_name("trn2_selection"),
    )
    selected_km = nl.ndarray(
        (_P_MAX, spec, km_cols), dtype=nl.int32, buffer=nl.private_hbm, name=unique_name("trn2_selection_km")
    )
    indexer_topk_merge(
        cand_values=cand_values_all,
        cand_positions=cand_positions_all,
        topk=index_topk,
        publish_key_major=True,
        positions_out=selected,
        positions_km_out=selected_km,
        # The exchange allocates the candidates as one plain private tensor.
        rows_contiguous=True,
        split_program=prg_id,
    )
    return selected.reshape((T_local, index_topk)), selected_km
