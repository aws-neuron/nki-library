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
"""Host-side round tables for ``a2av_moe_chunked_fwd`` and ``a2av_moe_chunked_bwd`` (numpy only).

Quota: each round, each (destination, local expert) receives at most ``expert_quota`` rows,
summed over the sources. Rows are granted by water-filling across the sources in source order,
so the number of rounds is ``max over (d, e) of ceil(total_{d,e} / expert_quota)``.

The per-round block tables are those of the packed multi-expert BWMM kernels for the round's
received rows: ``round_X[r]`` equals ``packed_block_tables(n_r, num_blocks, block_size)`` for
the rows ``n_r`` each local expert receives in round r.
"""

import numpy as np


def packed_num_blocks(recv_capacity: int, block_size: int, num_local_experts: int) -> int:
    """Length of the block tables: the capacity in blocks plus one block per local expert."""
    return -(-recv_capacity // block_size) + num_local_experts


def packed_block_tables(
    expert_rows: np.ndarray, num_blocks: int, block_size: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Block tables of the packed multi-expert BWMM for expert-major rows.

    Args:
        expert_rows (np.ndarray): [E] rows of each local expert; expert ``e``'s rows follow
            expert ``e - 1``'s.
        num_blocks (int): Table length, at least the active blocks (``packed_num_blocks``).
        block_size (int): Rows per block.

    Returns:
        tuple: ``(block_expert, block_row_start, block_valid_rows, active_blocks)``, int32
        ``[num_blocks, 1]`` x 3 and ``[1, 1]``. Expert ``e`` runs ``ceil(rows_e / block_size)``
        consecutive blocks; block ``k`` of ``e`` starts at row ``start_e + k * block_size`` with
        ``min(block_size, rows_e - k * block_size)`` valid rows. Entries past the active blocks
        are expert 0, row 0 and 0 valid rows.
    """
    rows = np.asarray(expert_rows, dtype=np.int64).reshape(-1)
    starts = np.cumsum(rows) - rows
    blocks = -(-rows // block_size)
    active = int(blocks.sum())
    if active > num_blocks:
        raise ValueError(f"{active} active blocks do not fit {num_blocks} table entries")
    expert = np.zeros((num_blocks, 1), dtype=np.int32)
    row_start = np.zeros((num_blocks, 1), dtype=np.int32)
    valid = np.zeros((num_blocks, 1), dtype=np.int32)
    block = 0
    for e, (n, start, count) in enumerate(zip(rows, starts, blocks, strict=True)):
        for k in range(int(count)):
            expert[block, 0] = e
            row_start[block, 0] = start + k * block_size
            valid[block, 0] = min(block_size, n - k * block_size)
            block += 1
    return expert, row_start, valid, np.array([[active]], dtype=np.int32)


def water_fill_grants(counts: np.ndarray, expert_quota: int) -> list[np.ndarray]:
    """Per-round grants [EP_src, EP_dst, NLE]: up to ``expert_quota`` rows per (d, e), sources in order.

    One grant per round, at least one: ``len(water_fill_grants(counts, q))`` is the round count,
    ``max(1, max over (d, e) of ceil(total_{d,e} / q))``. Raises ValueError unless ``expert_quota > 0``.
    """
    if expert_quota <= 0:
        raise ValueError(f"expert_quota must be positive, got {expert_quota}")
    remaining = np.array(counts, dtype=np.int64)
    grants = []
    while remaining.sum() > 0 or not grants:
        grant = np.zeros_like(remaining)
        budget = np.full(remaining.shape[1:], expert_quota, dtype=np.int64)
        for source in range(remaining.shape[0]):
            take = np.minimum(remaining[source], budget)
            grant[source] = take
            budget -= take
            remaining[source] -= take
        grants.append(grant)
    return grants


def build_a2av_moe_chunked_tables(
    expert_ids: np.ndarray,
    counts: np.ndarray,
    rank: int,
    expert_quota: int,
    recv_capacity: int,
    block_size: int,
    r_max: int,
) -> dict:
    """Build this rank's round tables for the chunked MoE kernels.

    Args:
        expert_ids (np.ndarray): [N] global expert of each routed row of this rank; expert
            ``g`` is local expert ``g % NLE`` of rank ``g // NLE``.
        counts (np.ndarray): [EP, EP, NLE] rows each source sends to each (destination, local
            expert), identical on every rank (one count all-to-all gives each rank its slice).
        rank (int): This rank.
        expert_quota (int): c_e > 0, the most rows a (destination, local expert) receives per
            round.
        recv_capacity (int): C_r of the kernels, a multiple of ``block_size``. Every round must
            receive at most ``C_r - block_size + 1`` rows on this rank (the last block reads
            ``block_size`` rows from its first row); ``NLE * c_e + block_size`` always fits.
        block_size (int): BWMM block size.
        r_max (int): Depth of the tables; at least the number of rounds.

    Returns:
        dict: The kernels' table arguments by name (int32), plus ``num_rounds`` [1, 1].
    """
    ep, _, nle = counts.shape
    rows = expert_ids.shape[0]
    if recv_capacity % block_size:
        raise ValueError(f"recv_capacity={recv_capacity} must be a multiple of block_size={block_size}")
    if not np.array_equal(np.bincount(expert_ids, minlength=ep * nle).reshape(ep, nle), counts[rank]):
        raise ValueError("counts[rank] must equal the expert histogram of expert_ids")
    grants = water_fill_grants(counts, expert_quota)
    if len(grants) > r_max:
        raise ValueError(f"routing needs {len(grants)} rounds, more than r_max={r_max}")

    segments = [np.flatnonzero(expert_ids == d * nle + e) for d in range(ep) for e in range(nle)]
    packed = np.concatenate(segments).astype(np.int32)
    num_blocks = packed_num_blocks(recv_capacity, block_size, nle)
    tables = {
        "round_send_counts": np.zeros((r_max, ep, nle), dtype=np.int32),
        "round_source_indices": np.tile(packed, (r_max, 1)),
        "round_send_lengths": np.zeros((r_max,), dtype=np.int32),
        "round_send_rank_counts": np.zeros((r_max, 1, ep), dtype=np.int32),
        "round_recv_rank_counts": np.zeros((r_max, 1, ep), dtype=np.int32),
        "round_combine_rows": np.full((r_max, rows), rows, dtype=np.int32),
    }
    block_tables = [packed_block_tables(np.zeros(nle), num_blocks, block_size) for _ in range(r_max)]
    sent = np.zeros(ep * nle, dtype=np.int64)
    for r, grant in enumerate(grants):
        tables["round_send_counts"][r] = grant[rank]
        tables["round_send_rank_counts"][r, 0] = grant[rank].sum(axis=1)
        tables["round_recv_rank_counts"][r, 0] = grant[:, rank, :].sum(axis=1)
        chosen = []
        for seg_id, seg in enumerate(segments):
            take = int(grant[rank].reshape(-1)[seg_id])
            chosen.append(seg[sent[seg_id] : sent[seg_id] + take])
            sent[seg_id] += take
        chosen = np.concatenate(chosen).astype(np.int32)
        unsent = np.ones(rows, dtype=bool)
        unsent[chosen] = False
        tables["round_source_indices"][r] = np.concatenate([chosen, packed[unsent[packed]]])
        tables["round_combine_rows"][r, : len(chosen)] = chosen
        tables["round_send_lengths"][r] = len(chosen)
        expert_rows = grant[:, rank, :].sum(axis=0)
        received = int(expert_rows.sum())
        if received > recv_capacity - block_size + 1:
            raise ValueError(
                f"round {r} receives {received} rows, more than recv_capacity - block_size + 1"
                f" = {recv_capacity - block_size + 1}"
            )
        block_tables[r] = packed_block_tables(expert_rows, num_blocks, block_size)
    for k, name in enumerate(("round_block_expert", "round_block_row_start", "round_block_valid_rows")):
        tables[name] = np.stack([t[k] for t in block_tables])
    tables["round_active_blocks"] = np.stack([t[3] for t in block_tables])
    tables["num_rounds"] = np.array([[len(grants)]], dtype=np.int32)
    return tables
