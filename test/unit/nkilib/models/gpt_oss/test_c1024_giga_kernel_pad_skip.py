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

"""VLLM_NEURON_MEGA_MOE_SKIP_PADS in the c1024 GK: the pad-row keep mask and the rank layout that it needs.

The TP ReduceScatter gives the rank at TP position p rows p * T_shard to (p + 1) * T_shard - 1 of its replica, and
vLLM puts pad rows at position 0. The keep mask of a rank must be 0.0 for exactly the pad rows of its own slice. An
off-by-slice error zeroes the MoE output of live rows, which only an accuracy run would show otherwise. The mask runs
here in the CPU simulator.
"""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np
import pytest
from nkilib_src.nkilib.models.gpt_oss.c1024_giga_kernel.experimental.gpt_oss.gpt_oss_decode_layer_dp_tp_ep import (
    _moe_pad_groups_ok,
    _moe_pad_keep_mask,
)

TP, B_ATTN, S_TKG = 8, 64, 1
T_SHARD = B_ATTN * S_TKG // TP
# Pad rows (position 0) in TP slices 0, 1, 2, 5 and 7; slices 3, 4 and 6 have none.
PAD_ROWS = (0, 3, 13, 20, 21, 41, 42, 47, 63)


def _keep_mask_kernel(pos_ids, rank_id):
    keep = _moe_pad_keep_mask(pos_ids, rank_id, TP, B_ATTN, S_TKG)
    out = nl.ndarray((T_SHARD, 1), dtype=nl.float32, buffer=nl.shared_hbm, name="keep_out")
    nisa.dma_copy(dst=out, src=keep)
    return out


@pytest.mark.parametrize("rank_id", [0, 5, 13, 30])
def test_the_keep_mask_zeroes_exactly_the_pad_rows_of_the_rank_slice(rank_id):
    rng = np.random.default_rng(rank_id)
    pos = rng.integers(1, 10240, size=B_ATTN * S_TKG).astype(np.float32)
    pos[list(PAD_ROWS)] = 0.0
    got = nki.simulate(_keep_mask_kernel)(pos.reshape(B_ATTN, S_TKG), np.array([[rank_id]], dtype=np.uint32))
    tp_pos = rank_id % TP
    rows = range(tp_pos * T_SHARD, (tp_pos + 1) * T_SHARD)
    want = np.array([[0.0 if r in PAD_ROWS else 1.0] for r in rows], dtype=np.float32)
    assert np.array_equal(np.asarray(got), want), f"rank {rank_id}: rows {list(rows)}"


def test_a_rank_without_pad_rows_keeps_every_row():
    pos = np.arange(1, B_ATTN * S_TKG + 1, dtype=np.float32).reshape(B_ATTN, S_TKG)
    got = nki.simulate(_keep_mask_kernel)(pos, np.array([[3]], dtype=np.uint32))
    assert np.array_equal(np.asarray(got), np.ones((T_SHARD, 1), dtype=np.float32))


def _contiguous(n_ranks, tp):
    return [list(range(k, k + tp)) for k in range(0, n_ranks, tp)]


def test_the_layout_of_the_vllm_caller_is_accepted():
    assert _moe_pad_groups_ok(_contiguous(128, TP), [list(range(128))], TP)
    assert _moe_pad_groups_ok(_contiguous(16, 4)[::-1], [list(range(16))], 4)


@pytest.mark.parametrize(
    "tp_groups, ep_groups",
    [
        # strided TP groups: rank 16 is at TP position 1, but 16 % 8 == 0
        ([list(range(k, 128, 16)) for k in range(16)], [list(range(128))]),
        # contiguous blocks, but not aligned to tp_size (and not the ranks of the EP group)
        ([list(range(4, 12)), list(range(12, 20))], [list(range(16))]),
        # rank_id is not the global rank: one EP group per half
        (_contiguous(16, TP), [list(range(8)), list(range(8, 16))]),
        # EP group of all ranks, but not in order
        (_contiguous(16, TP), [list(range(8, 16)) + list(range(8))]),
    ],
)
def test_layouts_where_rank_id_is_not_the_tp_position_are_refused(tp_groups, ep_groups):
    assert not _moe_pad_groups_ok(tp_groups, ep_groups, TP)
