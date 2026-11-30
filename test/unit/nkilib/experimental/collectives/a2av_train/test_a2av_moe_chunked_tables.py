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
"""Host-side round tables of the chunked MoE kernels: coverage, quota, block tables and errors."""

import numpy as np
import pytest
import torch
from nkilib.experimental.collectives.a2av_train.a2av_moe_chunked_tables import (
    build_a2av_moe_chunked_tables,
    packed_block_tables,
    packed_num_blocks,
    water_fill_grants,
)

_EP = 8
_ROWS = 512
_BLOCK = 128


def _routing(num_local_experts: int, hot_share: float, seed: int) -> np.ndarray:
    """[EP, N] global expert per row; ``hot_share`` of every source's rows go to one expert."""
    rng = np.random.default_rng(seed)
    num_experts = _EP * num_local_experts
    ids = rng.integers(0, num_experts, size=(_EP, _ROWS))
    hot = rng.random((_EP, _ROWS)) < hot_share
    ids[hot] = num_experts // 2 + 1
    return ids


def _capacity(num_local_experts: int, quota: int) -> int:
    """Receive capacity with one block of slack, rounded up to whole blocks."""
    return -(-(num_local_experts * quota + _BLOCK) // _BLOCK) * _BLOCK


def _all_tables(ids: np.ndarray, num_local_experts: int, quota: int, r_max: int) -> tuple[list[dict], np.ndarray]:
    counts = np.stack(
        [np.bincount(row, minlength=_EP * num_local_experts).reshape(_EP, num_local_experts) for row in ids]
    )
    capacity = _capacity(num_local_experts, quota)
    tables = [build_a2av_moe_chunked_tables(ids[r], counts, r, quota, capacity, _BLOCK, r_max) for r in range(_EP)]
    return tables, counts


def _reference_packed_block_tables(num_tokens_per_expert_E, num_received_tokens_E, num_blocks, block_size):
    """The caller's reference block-table builder for the packed multi-expert BWMM, in torch.

    A caller builds the tables from the dispatch's per-expert counts, in which the last expert
    also holds the unused capacity, and the received total; the last expert's real count is the
    total minus the other experts' counts.
    """
    device = num_tokens_per_expert_E.device
    counts_e = num_tokens_per_expert_E.to(torch.int64).reshape(-1)
    num_experts = counts_e.numel()
    received = num_received_tokens_E.to(torch.int64).reshape(())
    counts_e = torch.cat((counts_e[:-1], (received - counts_e[:-1].sum()).reshape(1)))
    starts_e = counts_e.cumsum(dim=0) - counts_e
    blocks_e = (counts_e + block_size - 1) // block_size
    block_ends_e = blocks_e.cumsum(dim=0)
    block_starts_e = block_ends_e - blocks_e

    blocks_N = torch.arange(num_blocks, device=device, dtype=torch.int64)
    expert_N = (blocks_N.unsqueeze(1) >= block_ends_e.unsqueeze(0)).sum(dim=1)
    active_N = expert_N < num_experts
    expert_N = expert_N.clamp(max=num_experts - 1)
    offset_N = (blocks_N - block_starts_e[expert_N]) * block_size
    row_start_N = torch.where(active_N, starts_e[expert_N] + offset_N, 0)
    valid_N = torch.where(active_N, (counts_e[expert_N] - offset_N).clamp(min=0, max=block_size), 0)
    expert_N = torch.where(active_N, expert_N, 0)
    active_block_count = block_ends_e[-1:].reshape(1, 1)
    return (
        expert_N.to(torch.int32).reshape(num_blocks, 1),
        row_start_N.to(torch.int32).reshape(num_blocks, 1),
        valid_N.to(torch.int32).reshape(num_blocks, 1),
        active_block_count.to(torch.int32),
    )


@pytest.mark.parametrize("num_local_experts", [1, 2, 4])
@pytest.mark.parametrize("hot_share", [0.0, 0.3, 0.9])
def test_tables_cover_every_row_once_within_quota(num_local_experts: int, hot_share: float):
    ids = _routing(num_local_experts, hot_share, seed=num_local_experts)
    quota = 2 * _ROWS // num_local_experts
    r_max = -(-_EP * _ROWS // quota)
    tables, counts = _all_tables(ids, num_local_experts, quota, r_max)
    rounds = int(tables[0]["num_rounds"][0, 0])
    # The round count is the most quotas any (destination, local expert) needs.
    assert rounds == len(water_fill_grants(counts, quota)) == max(1, int(np.max(-(-counts.sum(axis=0) // quota))))
    assert all(int(t["num_rounds"][0, 0]) == rounds for t in tables)
    for rank, t in enumerate(tables):
        sent = np.concatenate([t["round_combine_rows"][r, : t["round_send_lengths"][r]] for r in range(r_max)])
        assert np.array_equal(np.sort(sent), np.arange(_ROWS))
        for r in range(r_max):
            send_len = int(t["round_send_lengths"][r])
            assert send_len == int(t["round_send_counts"][r].sum())
            assert np.array_equal(np.sort(t["round_source_indices"][r]), np.arange(_ROWS))
            prefix = t["round_source_indices"][r, :send_len]
            assert np.array_equal(t["round_combine_rows"][r, :send_len], prefix)
            assert (t["round_combine_rows"][r, send_len:] == _ROWS).all()
            # The prefix is destination-major and grouped by local expert as the counts say.
            experts = ids[rank][prefix]
            expected = np.repeat(np.arange(_EP * num_local_experts), t["round_send_counts"][r].reshape(-1))
            assert np.array_equal(experts, expected)
            assert np.array_equal(t["round_send_rank_counts"][r, 0], t["round_send_counts"][r].sum(axis=1))
            for peer in range(_EP):
                assert t["round_recv_rank_counts"][r, 0, peer] == tables[peer]["round_send_rank_counts"][r, 0, rank]
            expert_rows = sum(tables[peer]["round_send_counts"][r, rank] for peer in range(_EP))
            assert (expert_rows <= quota).all()
            # The block tables of the round's received rows.
            valid = t["round_block_valid_rows"][r, :, 0]
            expert = t["round_block_expert"][r, :, 0]
            for e in range(num_local_experts):
                assert int(valid[expert == e].sum()) == int(expert_rows[e])
            assert int(valid.sum()) == int(expert_rows.sum())
    assert all(int(t["round_send_lengths"][rounds:].sum()) == 0 for t in tables)


def test_balanced_routing_needs_one_round():
    ids = np.tile(np.arange(_EP * 2).repeat(_ROWS // (_EP * 2)), (_EP, 1))
    tables, _ = _all_tables(ids, 2, 2 * _ROWS // 2, 8)
    assert all(int(t["num_rounds"][0, 0]) == 1 for t in tables)


@pytest.mark.parametrize("num_local_experts", [1, 2, 4])
@pytest.mark.parametrize("hot_share", [0.0, 0.5, 0.9])
def test_round_block_tables_equal_the_reference_builder(num_local_experts: int, hot_share: float):
    """``round_X[r]`` equals the reference block-table builder for round r's received rows.

    The reference takes the dispatch's ``bwmm_counts`` (the last expert also holds the unused
    capacity) and the received total; with the true last-expert count it gives the same tables.
    """
    ids = _routing(num_local_experts, hot_share, seed=7 + num_local_experts)
    quota = 2 * _ROWS // num_local_experts
    r_max = -(-_EP * _ROWS // quota)
    tables, _ = _all_tables(ids, num_local_experts, quota, r_max)
    capacity = _capacity(num_local_experts, quota)
    num_blocks = packed_num_blocks(capacity, _BLOCK, num_local_experts)
    assert num_blocks == -(-capacity // _BLOCK) + num_local_experts
    for rank, t in enumerate(tables):
        assert t["round_block_expert"].shape == (r_max, num_blocks, 1)
        assert t["round_active_blocks"].shape == (r_max, 1, 1)
        for r in range(r_max):
            expert_rows = sum(tables[peer]["round_send_counts"][r, rank] for peer in range(_EP)).astype(np.int64)
            received = int(expert_rows.sum())
            bwmm_counts = expert_rows.copy()
            bwmm_counts[-1] = capacity - int(expert_rows[:-1].sum())
            reference = _reference_packed_block_tables(
                torch.from_numpy(bwmm_counts), torch.tensor([received]), num_blocks, _BLOCK
            )
            ours = [t[name][r] for name in ("round_block_expert", "round_block_row_start", "round_block_valid_rows")]
            ours.append(t["round_active_blocks"][r])
            for got, want in zip(ours, reference, strict=True):
                assert got.dtype == np.int32 and want.dtype == torch.int32
                assert np.array_equal(got, want.numpy())


def test_packed_block_tables_layout():
    expert, row_start, valid, active = packed_block_tables(np.array([300, 0, 129]), 8, _BLOCK)
    assert active.tolist() == [[5]]
    assert expert[:, 0].tolist() == [0, 0, 0, 2, 2, 0, 0, 0]
    assert row_start[:, 0].tolist() == [0, 128, 256, 300, 428, 0, 0, 0]
    assert valid[:, 0].tolist() == [128, 128, 44, 128, 1, 0, 0, 0]
    with pytest.raises(ValueError, match="do not fit"):
        packed_block_tables(np.array([300, 0, 129]), 4, _BLOCK)


def test_build_rejects_inconsistent_inputs():
    ids = _routing(2, 0.9, seed=5)
    counts = np.stack([np.bincount(row, minlength=_EP * 2).reshape(_EP, 2) for row in ids])
    with pytest.raises(ValueError, match="r_max"):
        build_a2av_moe_chunked_tables(ids[0], counts, 0, 64, 256, _BLOCK, 1)
    with pytest.raises(ValueError, match="histogram"):
        build_a2av_moe_chunked_tables(ids[1], counts, 0, _ROWS, 2 * _ROWS + _BLOCK, _BLOCK, 8)
    with pytest.raises(ValueError, match="multiple of block_size"):
        build_a2av_moe_chunked_tables(ids[0], counts, 0, 256, 600, _BLOCK, 64)
    assert counts[:, 4].sum() > 512 - _BLOCK + 1  # rank 4 holds the hot expert
    # Without a block of slack the round does not fit.
    with pytest.raises(ValueError, match="recv_capacity - block_size"):
        build_a2av_moe_chunked_tables(ids[4], counts, 4, 512, 512, _BLOCK, 64)


@pytest.mark.parametrize("quota", [0, -1])
def test_non_positive_quota_is_rejected(quota: int):
    ids = _routing(2, 0.5, seed=3)
    counts = np.stack([np.bincount(row, minlength=_EP * 2).reshape(_EP, 2) for row in ids])
    with pytest.raises(ValueError, match="expert_quota must be positive"):
        water_fill_grants(counts, quota)
    with pytest.raises(ValueError, match="expert_quota must be positive"):
        build_a2av_moe_chunked_tables(ids[0], counts, 0, quota, 2 * _ROWS + _BLOCK, _BLOCK, 64)
