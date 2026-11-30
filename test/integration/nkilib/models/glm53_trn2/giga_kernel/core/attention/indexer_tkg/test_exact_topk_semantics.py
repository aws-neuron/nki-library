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

"""Focused CPU checks for the guarded Trn2 exact DSA top-k handoff."""

import numpy as np
import torch
from nkilib.models.glm53_trn2.giga_kernel.core.attention.indexer_tkg.indexer_torch import (
    MASK_BOUND,
    _overlay_current_scores,
)
from nkilib.models.glm53_trn2.giga_kernel.core.attention.mla_tkg.kv_row_layout import ROW_BYTES
from nkilib.models.glm53_trn2.giga_kernel.core.attention.mla_tkg.mla_decode_attention_torch import (
    _gather_token_keys,
    pack_kv_rows,
)

SPEC = 8
TOPK = 2048
PRIOR = 4096
BASE = PRIOR


def _ranked_scores() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    prior = torch.arange(PRIOR, 0, -1, dtype=torch.float32)
    scores = torch.full((SPEC, PRIOR + SPEC), -MASK_BOUND, dtype=torch.float32)
    scores[:, :PRIOR] = prior
    current = torch.full((SPEC, SPEC), float(PRIOR + 100), dtype=torch.float32)
    slots = torch.arange(BASE, BASE + SPEC, dtype=torch.int32)
    positions = slots.clone()
    return scores, current, slots, positions


def _selected_positions(scores: torch.Tensor, query: int) -> set[int]:
    return set(torch.topk(scores[query], TOPK).indices.tolist())


def test_exact_topk_keeps_fixed_width_when_all_causal_siblings_win():
    scores, current, slots, positions = _ranked_scores()
    exact = _overlay_current_scores(scores, current, slots, positions, key_base=0)

    for query in range(SPEC):
        selected = _selected_positions(exact, query)
        causal = set(range(BASE, BASE + query + 1))
        assert len(selected) == TOPK
        assert causal <= selected
        assert selected.isdisjoint(range(BASE + query + 1, BASE + SPEC))
        assert len(selected & set(range(PRIOR))) == TOPK - len(causal)


def test_exact_topk_can_reject_one_causal_sibling_and_keep_a_prior():
    scores, current, slots, positions = _ranked_scores()
    current[7, 2] = -100.0
    exact = _overlay_current_scores(scores, current, slots, positions, key_base=0)
    selected = _selected_positions(exact, query=7)

    assert BASE + 2 not in selected
    assert len(selected) == TOPK
    assert len(selected & set(range(PRIOR))) == TOPK - (SPEC - 1)


def test_exact_mla_handoff_has_no_current_position_twice():
    r_dim, c_dim = 64, 512
    own_pos = torch.arange(100, 100 + SPEC, dtype=torch.int32)
    logical = torch.arange(SPEC * (r_dim + c_dim), dtype=torch.float32).reshape(SPEC, r_dim + c_dim)
    own_rows = pack_kv_rows(logical, 1.0, r_dim, c_dim).numpy()
    cache_rows = np.zeros((256, ROW_BYTES), dtype=np.uint8)
    table = torch.arange(2, dtype=torch.int32)
    selection = torch.tensor([100, 107, 5, 6], dtype=torch.int32)

    _, pos_out = _gather_token_keys(
        selection,
        table,
        cache_rows,
        own_rows,
        own_pos,
        1.0,
        r_dim,
        c_dim,
        128,
        1,
        0,
        query_pos=own_pos[-1],
    )
    live = [int(pos) for pos in pos_out if pos < 1 << 29]

    assert len(live) == selection.numel()
    assert sorted(live) == sorted(selection.tolist())
    assert live.count(100) == 1
    assert live.count(107) == 1


def test_negative_nonowning_rows_are_safe_in_exact_mode():
    scores, current, slots, positions = _ranked_scores()
    slots[0] = -1
    slots[1] = 17
    exact = _overlay_current_scores(scores, current, slots, positions, key_base=0)

    assert torch.equal(exact[:, BASE], scores[:, BASE])
    assert torch.equal(exact[:, BASE + 1], scores[:, BASE + 1])

    r_dim, c_dim = 64, 512
    own_pos = torch.arange(0, SPEC, dtype=torch.int32)
    own_rows = pack_kv_rows(torch.zeros((SPEC, r_dim + c_dim)), 1.0, r_dim, c_dim).numpy()
    _, pos_out = _gather_token_keys(
        torch.tensor([0, -1], dtype=torch.int32),
        torch.zeros((1,), dtype=torch.int32),
        np.zeros((128, ROW_BYTES), dtype=np.uint8),
        own_rows,
        own_pos,
        1.0,
        r_dim,
        c_dim,
        128,
        2,
        1,
        query_pos=own_pos[-1],
    )
    assert torch.all(pos_out >= 1 << 29)
