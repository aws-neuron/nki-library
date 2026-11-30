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

"""CPU check that the KV-parallel walk's device frontier equals the plan's host frontier.

The walk computes each superchunk's p0, band start, trip counts and junction start with register arithmetic
(_sc_frontier). With scalar_alu replaced by Python min and max, the same code runs on host integers and must
match the plan's _frontier for every valid kvp_q_offset, rank and superchunk.
"""

import types
from typing import cast

import nki.language as nl
from nkilib_src.nkilib.core.attention import attention_kv_parallel_plan as plan_mod
from nkilib_src.nkilib.core.attention import attention_kv_parallel_walk as walk_mod
from nkilib_src.nkilib.core.attention.attention_kv_parallel_plan import KvpWalkPlan

_K_TILE = 512

# (group_size, block_size, seg_size, local_kv_len, rows, superchunks). rows is G * seg, or less where the
# plan caps it at S or halves it for the o accumulator.
_SHAPES = [
    (2, 16, 512, 4096, 1024, 2),
    (2, 64, 512, 3072, 1024, 1),
    (2, 64, 512, 3072, 1024, 3),
    (4, 16, 512, 2048, 2048, 2),
    (4, 128, 512, 1024, 2048, 2),
    (8, 16, 512, 1024, 4096, 1),
    (8, 128, 512, 1536, 4096, 2),
    (2, 16, 1024, 8192, 2048, 2),
    (2, 16, 1024, 1024, 1024, 2),
    (4, 128, 1024, 1536, 4096, 1),
    (2, 16, 2048, 8192, 4096, 1),
    (4, 16, 4096, 22528, 16384, 2),
    (8, 16, 4096, 8192, 16384, 2),
    (2, 16, 4096, 69632, 8192, 2),
]


def _host_alu(a, b, op):
    return min(a, b) if op is nl.minimum else max(a, b)


def _offsets(last_q0):
    """About 200 offsets spread over [0, last_q0] (odd step: every residue mod G * bs), plus both ends."""
    step = (last_q0 // 200) | 1
    ends = set(range(min(last_q0, 1024) + 1)) | set(range(max(0, last_q0 - 1024), last_q0 + 1))
    return sorted(set(range(0, last_q0 + 1, step)) | ends)


def test_sc_frontier_matches_plan_frontier(monkeypatch):
    monkeypatch.setattr(walk_mod.nisa, "scalar_alu", _host_alu)
    for group_size, block_size, seg_size, local_kv_len, rows, superchunks in _SHAPES:
        # Only the plan fields that _sc_frontier reads.
        plan = cast(
            KvpWalkPlan,
            types.SimpleNamespace(
                group_size=group_size,
                block_size=block_size,
                local_kv_len=local_kv_len,
                seg_size=seg_size,
                rows=rows,
                band_tiles=-(-(rows // group_size) // _K_TILE),
            ),
        )
        # The walk's tail trip: seg / 2 keys in whole K tiles (none at seg 512).
        tail_keys = (seg_size // _K_TILE // 2) * _K_TILE
        last_q0 = group_size * local_kv_len - rows * superchunks
        assert last_q0 >= 0
        for q0 in _offsets(last_q0):
            for rank in range(group_size):
                for sc in range(superchunks):
                    got = walk_mod._sc_frontier(q0, rank, sc, plan, tail_keys)
                    p0, _, _, _, band, _, main, tail, lo_j, junc = plan_mod._frontier(
                        q0, sc, rank, group_size, block_size, local_kv_len, seg_size, rows, plan.band_tiles
                    )
                    want = (p0, band, main, tail, lo_j, junc)
                    assert got == want, (group_size, block_size, seg_size, local_kv_len, rows, q0, rank, sc)
