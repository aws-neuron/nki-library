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

"""load_tile refuses a per-expert scalar_offset on loaders that cannot apply it.

Routed 1x32 weights carry the expert offset as f_scalar_offset (F rows) instead, which the
1x32 loader applies, and a 1x32 tile skips the DGT vector-offset setup.
"""

from types import SimpleNamespace
from typing import cast

import nki.language as nl
import pytest
from nkilib_src.nkilib.experimental.mxfp_utils.mxfp8_utils import _load_apis
from nkilib_src.nkilib.experimental.mxfp_utils.mxfp8_utils.common_dataclasses import (
    QuantScheme,
    SwizzleMode,
    TensorDescriptor,
    _TileLocation,
)

_LOADERS = (
    "load_tile_PE_Swizzle_1x32",
    "load_tile_tensor_copy_1x32",
    "load_tile_PE_swizzle_wrapX",
    "load_tile_dgt",
    "_load_tile_dma_copy",
)


def _load_with_scalar_offset(
    monkeypatch, quant_scheme, swizzle_mode, layout="unswizzled", scalar_offset=True, f_scalar_offset=None
):
    # Each fake loader records its name and the f_scalar_offset of the tile it was handed.
    calls = []
    for name in _LOADERS:
        monkeypatch.setattr(
            _load_apis,
            name,
            lambda load_loc, *args, _name=name, **kwargs: calls.append((_name, load_loc.tensor.f_scalar_offset)),
        )
    tensor = SimpleNamespace(
        scalar_offset=object() if scalar_offset else None,
        f_scalar_offset=f_scalar_offset,
        k_scalar_offset=None,
        is_quantized=layout == "quantized",
        is_prequant_logical_layout=False,
        is_swizzled=layout != "unswizzled",
        is_f_by_k=layout == "unswizzled",
        quant_scheme=quant_scheme,
        swizzle_mode=swizzle_mode,
        uses_pe_swizzle=swizzle_mode == SwizzleMode.PE,
        data=SimpleNamespace(dtype=nl.bfloat16),
    )
    _load_apis.load_tile(cast(_TileLocation, SimpleNamespace(tensor=tensor)), cast(_TileLocation, SimpleNamespace()))
    return calls


@pytest.mark.parametrize(
    "quant_scheme, swizzle_mode",
    [
        (QuantScheme._1x32, SwizzleMode.DGT),
        (QuantScheme._1x32, SwizzleMode.PE),
        (QuantScheme.WRAPX, SwizzleMode.PE),
        (QuantScheme.WRAPX, SwizzleMode.DGT_FAST),
    ],
)
def test_offset_unaware_loaders_reject_scalar_offset(monkeypatch, quant_scheme, swizzle_mode):
    with pytest.raises(AssertionError, match="do not apply the per-expert scalar_offset") as error:
        _load_with_scalar_offset(monkeypatch, quant_scheme, swizzle_mode)
    assert f"quant_scheme={quant_scheme}, swizzle_mode={swizzle_mode}" in str(error.value)


@pytest.mark.parametrize(
    "quant_scheme, swizzle_mode, layout, expected",
    [
        (QuantScheme.WRAPX, SwizzleMode.DGT, "unswizzled", "load_tile_dgt"),
        (QuantScheme._1x32, SwizzleMode.PE, "quantized", "_load_tile_dma_copy"),
        (QuantScheme._1x32, SwizzleMode.PE, "swizzled", "_load_tile_dma_copy"),
    ],
)
def test_offset_aware_loaders_accept_scalar_offset(monkeypatch, quant_scheme, swizzle_mode, layout, expected):
    assert _load_with_scalar_offset(monkeypatch, quant_scheme, swizzle_mode, layout) == [(expected, None)]


@pytest.mark.parametrize("swizzle_mode", [SwizzleMode.PE, SwizzleMode.DGT])
def test_1x32_expert_offset_via_f_scalar_offset_reaches_1x32_loader(monkeypatch, swizzle_mode):
    f_scalar_offset = object()
    calls = _load_with_scalar_offset(
        monkeypatch, QuantScheme._1x32, swizzle_mode, scalar_offset=False, f_scalar_offset=f_scalar_offset
    )
    assert calls == [("load_tile_PE_Swizzle_1x32", f_scalar_offset)]


@pytest.mark.parametrize(
    "quant_scheme, expected_calls",
    [(QuantScheme._1x32, 0), (QuantScheme.WRAPX, 1)],
)
def test_tile_location_builds_dgt_offsets_only_for_wrapx(monkeypatch, quant_scheme, expected_calls):
    # The 1x32 loaders never read DGT vector offsets, so a 1x32 tile skips building them even
    # with SwizzleMode.DGT.
    calls = []
    monkeypatch.setattr(_TileLocation, "set_vector_offset", lambda self: calls.append(self))
    monkeypatch.setattr(_TileLocation, "generate_ap", lambda self: None)
    tensor = TensorDescriptor(quant_scheme=quant_scheme, swizzle_mode=SwizzleMode.DGT)
    _TileLocation(tensor=tensor, tile_k=512, tile_f=128)
    assert len(calls) == expected_calls
