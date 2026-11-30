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

"""Pin the c128spec GK schedule-move guards for the serving graph.

The schedule moves run over a name -> handle table in trace order, so a fake table drives them on CPU. A layer
without the attention-input AllGather (layer 0 when the caller passes ``x_first_full``) records its affinity and quant
AllGathers as ag0 / ag1. The tests check how the moves bind such a layer (the K-prior move must skip it: an edge to
its ag0 would point backwards) and that an nki without ``nisa.dependency`` imports the module and skips the moves.
"""

import importlib

import nki.isa as nisa
import pytest
from nkilib_src.nkilib.models.gpt_oss.c128spec_giga_kernel.experimental.gpt_oss import spec_schedule

_HAS_DEPENDENCY = getattr(nisa, "dependency", None) is not None


class _Handle:
    """Stands in for an NkiInstruction: records the targets of its ordering edges."""

    def __init__(self, name):
        self.name = name
        self.after = []

    def depends_on(self, target, kind=None):
        self.after.append(target.name)


def _table(names):
    return {n: _Handle(n) for n in names}


# Trace order of two layers. Layer 0 has no attention-input AllGather: its K-prior gathers come first, then the
# affinity (ag0) and quant (ag1) AllGathers. Layer 1 starts with its attention-input AllGather (ag0).
_SERVING_LAYERS = [
    "L0_attn_L0_k_prior_0",
    "L0_attn_L0_k_prior_1",
    "L0_attn_L0_k_prior_2",
    "L0_ag0",
    "L0_moe_affinity_hbm_load",
    "L0_ag1",
    "L0_down_bias_bc_matmul_e0_h0",
    "L1_ag0",
    "L1_attn_L1_k_prior_0",
    "L1_attn_L1_k_prior_1",
    "L1_attn_L1_k_prior_2",
    "L1_attn_L1_k_prior_3",
    "L1_ag1",
    "L1_moe_affinity_hbm_load",
    "L1_ag2",
    "L1_down_bias_bc_matmul_e0_h0",
]


@pytest.mark.skipif(not _HAS_DEPENDENCY, reason="the moves need nisa.dependency")
def test_moves_bind_a_layer_without_attn_ag_by_index():
    """Layer 0 binds by index: its K-prior gathers stay, its down-bias broadcasts follow its quant AllGather (ag1), and
    with no ag2 its affinity slice stays unmoved."""
    table = _table(_SERVING_LAYERS)
    moved = [move(table, 2) for _, move in spec_schedule._MOVES]
    assert [name for name, _ in spec_schedule._MOVES] == [
        "kprior_after_ag0",
        "aff_slice_after_ag2",
        "down_bias_after_ag1",
    ]
    assert moved == [2, 1, 2]
    assert [table[f"L0_attn_L0_k_prior_{k}"].after for k in range(3)] == [[], [], []]
    assert [table[f"L1_attn_L1_k_prior_{k}"].after for k in range(4)] == [[], [], ["L1_ag0"], ["L1_ag0"]]
    assert table["L0_down_bias_bc_matmul_e0_h0"].after == ["L0_ag1"]
    assert table["L0_moe_affinity_hbm_load"].after == []
    assert table["L1_down_bias_bc_matmul_e0_h0"].after == ["L1_ag1"]
    assert table["L1_moe_affinity_hbm_load"].after == ["L1_ag2"]


@pytest.fixture
def nki_without_dependency(monkeypatch):
    """An nki without the dependency-kind enum, with spec_schedule re-imported against it and restored after."""
    monkeypatch.delattr(nisa, "dependency", raising=False)
    yield importlib.reload(spec_schedule)
    monkeypatch.undo()
    importlib.reload(spec_schedule)


def test_module_imports_and_skips_moves_without_dependency(nki_without_dependency, capsys):
    mod = nki_without_dependency
    assert not mod.enabled()
    mod.install()
    assert not mod._installed
    mod.apply(2)
    assert "moves skipped" in capsys.readouterr().out
