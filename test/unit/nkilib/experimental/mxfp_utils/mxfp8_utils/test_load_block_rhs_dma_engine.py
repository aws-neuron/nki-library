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

"""_rhs_dma_engine pins the Sync engine's hardware DGE only for an unswizzled 1x32 RHS at a
runtime row offset (routed expert weights), outside a dynamic block loop."""

from types import SimpleNamespace

import nki.isa as nisa
import pytest
from nkilib_src.nkilib.experimental.mxfp_utils.mxfp8_utils import _load_block
from nkilib_src.nkilib.experimental.mxfp_utils.mxfp8_utils.common_dataclasses import QuantScheme


def _rhs(quant_scheme=QuantScheme._1x32, unswizzled=True, f_offset=True, k_offset=False):
    return SimpleNamespace(
        is_unswizzled_bf16=unswizzled,
        quant_scheme=quant_scheme,
        f_scalar_offset=object() if f_offset else None,
        k_scalar_offset=object() if k_offset else None,
    )


@pytest.mark.parametrize(
    "rhs_td, expected",
    [
        pytest.param(_rhs(), nisa.engine.sync, id="f_by_k_expert_offset"),
        pytest.param(_rhs(f_offset=False, k_offset=True), nisa.engine.sync, id="k_by_f_expert_offset"),
        pytest.param(_rhs(f_offset=False), None, id="no_runtime_offset"),
        pytest.param(_rhs(quant_scheme=QuantScheme.WRAPX), None, id="wrapx"),
        pytest.param(_rhs(unswizzled=False), None, id="prequantized_or_swizzled"),
        pytest.param(None, None, id="no_rhs"),
    ],
)
def test_rhs_dma_engine(rhs_td, expected):
    assert _load_block._rhs_dma_engine(rhs_td) == expected


def test_rhs_dma_engine_keeps_the_software_dge_in_a_dynamic_block_loop(monkeypatch):
    monkeypatch.setattr(_load_block, "in_dynamic_block_loop", lambda: True)
    assert _load_block._rhs_dma_engine(_rhs()) is None
