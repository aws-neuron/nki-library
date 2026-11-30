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

"""Host-side tiling resolution from caller-owned tuned configs (matmul_mxfp8_tuning)."""

from typing import Any

from nkilib_src.nkilib.experimental.matmul_mxfp8 import matmul_mxfp8_config as cfg
from nkilib_src.nkilib.experimental.matmul_mxfp8.matmul_mxfp8_tuning import (
    _backward_phase_operands,
    _resolve_call,
    resolve_matmul_mxfp8_backward_configs,
    resolve_matmul_mxfp8_configs,
)
from nkilib_src.nkilib.experimental.mxfp_utils.mxfp8_utils.common_dataclasses import TensorOrientation

WRAPX: dict[str, Any] = {"lhs_is_swizzled": False, "rhs_is_swizzled": False, "fast_dma_transpose": True}
ONE_BY_32: dict[str, Any] = {
    "lhs_is_swizzled": False,
    "rhs_is_swizzled": False,
    "load_with_PE_swizzle": True,
    "quant_scheme": "1x32",
}


def test_builtin_cache_entries_resolve():
    # The resolver builds the kernel's own key: every built-in entry is found under it.
    overlays = [cfg._AUTOTUNE_CACHE]
    for M, K, N in ((8192, 5120, 2560), (8192, 2048, 5120), (8192, 5120, 6400), (8192, 6400, 5120)):
        assert resolve_matmul_mxfp8_configs((M, K), (N, K), overlays=overlays, **WRAPX)
        assert resolve_matmul_mxfp8_configs((M, K), (N, K), overlays=overlays, **ONE_BY_32)
        configs = resolve_matmul_mxfp8_backward_configs((M, N), (N, K), (M, K), overlays=overlays, quant_scheme="1x32")
        assert None not in configs.values()


def test_miss_and_overlay_order():
    key = "4096x5120x2560_pe_1x32_pe_1x32"
    entry = cfg._AUTOTUNE_CACHE[key]
    assert resolve_matmul_mxfp8_configs((8192, 5120), (2560, 5120), overlays=[{}], **ONE_BY_32) == {}
    later = {key: dict(entry, TILES_IN_BLOCK_M=16)}
    tiling = resolve_matmul_mxfp8_configs((8192, 5120), (2560, 5120), overlays=[{key: entry}, later], **ONE_BY_32)
    assert tiling["TILES_IN_BLOCK_M"] == 16


def _phase_keys(*operands, **kwargs):
    keys = []
    for phase in _backward_phase_operands(*operands, **kwargs):
        phase = dict(phase)
        keys.append(_resolve_call(phase.pop("lhs"), phase.pop("rhs"), [], False, quant_scheme="1x32", **phase)[1])
    return keys


def test_logical_layout_weights_resolve_to_swizzled_keys():
    # A logical-layout pre-quantized W keys as its swizzled form, so it reuses those tuned configs.
    M, K, N = 8192, 5120, 2560
    pq: dict[str, Any] = {"lhs_is_swizzled": False, "load_with_PE_swizzle": True, "quant_scheme": "1x32"}
    swizzled = _resolve_call((M, K), (K // 4, N * 4), [], False, rhs_scales=(K // 32, N), rhs_is_swizzled=True, **pq)
    for orientation, data, scales in (
        (TensorOrientation.F_BY_K, (N, K), (N, K // 32)),
        (TensorOrientation.K_BY_F, (K, N), (K // 32, N)),
    ):
        logical = _resolve_call(
            (M, K),
            data,
            [],
            False,
            rhs_scales=scales,
            rhs_orientation=orientation,
            **pq,
        )
        assert logical[1] == swizzled[1]
    # Backward dX: W [N, K] contracted over N, blocked along N.
    dy, x = (M, N), (M, K)
    assert _phase_keys(dy, (N // 4, K * 4), x, weight_scales=(N // 32, K), weights_is_swizzled=True) == _phase_keys(
        dy, (N, K), x, weight_scales=(N // 32, K)
    )
    assert resolve_matmul_mxfp8_backward_configs(dy, (N, K), x, weight_scales=(N // 32, K), quant_scheme="1x32")
