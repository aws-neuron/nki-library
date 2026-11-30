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

"""Pin qkv_cte's skip_dma behavior on the host.

skip_token may change only the oob_mode of the block-KV scatter. These tests check that mapping, that the SBUF budget
lookahead gives the same tiling with skip_token on and off, and that the K/V store makes the same allocations and copies
with skip_token on and off.
"""

import re
from types import SimpleNamespace
from typing import Any
from unittest import mock

import nki.isa as nisa
import nki.language as nl
import pytest
from nkilib_src.nkilib.core.qkv import qkv_cte
from nkilib_src.nkilib.core.utils.allocator import SbufManager
from nkilib_src.nkilib.core.utils.common_types import NormType, QuantizationType, SkipMode

# The budget functions take an SbufManager but do not allocate from it.
_SBM = SbufManager(0, 1 << 20)


def _cfg(skip_token: bool) -> Any:
    """Config for a bf16 projection with no norm, bias, RoPE or QK-norm that writes a bf16 block-KV cache.

    For this config _get_sbuf_space_taken_by_tensors_about_to_be_multi_buffered reads quantization_config,
    compute_mm_dtype, fused_norm_type and fused_rope, and _multi_buffering_degree_for_seqlen also reads add_bias,
    fp8_packed, qk_norm_pre_rope, qk_norm_post_rope and total_available_sbuf_space_to_this_kernel. Neither reads
    use_kv_cache, use_kv_quantization or skip_dma. Those three describe the bf16 block-KV store, the path a
    skip-dependent SBUF term would belong to; _kv_scatter_oob_mode reads skip_dma.
    """
    return SimpleNamespace(
        quantization_config=SimpleNamespace(quantization_type=QuantizationType.NONE),
        compute_mm_dtype=nl.bfloat16,
        fused_norm_type=NormType.NO_NORM,
        add_bias=False,
        fused_rope=False,
        qk_norm_pre_rope=None,
        qk_norm_post_rope=None,
        fp8_packed=False,
        use_kv_cache=True,
        use_kv_quantization=False,
        skip_dma=SkipMode(skip_token=skip_token),
        total_available_sbuf_space_to_this_kernel=1 << 30,
    )


def _dims(kv_dim: int, H: int = 4096, n_q_heads: int = 8, d_head: int = 128) -> Any:
    I = n_q_heads * d_head + 2 * kv_dim
    return SimpleNamespace(
        H=H,
        I=I,
        kv_dim=kv_dim,
        d_head=d_head,
        S_shard=512,
        MAX_S_MULTI_BUFFER_DEGREE=5,
        num_128_tiles_per_H=H // 128,
        num_512_tiles_per_I=-(-I // 512),
        WEIGHT_LOAD_BLOCK_SIZE_PER_H_DEFAULT=1024,
        NUM_WEIGHT_BUFFERS_DEFAULT=4,
    )


def test_kv_scatter_oob_mode_follows_skip_token():
    # qkv_cte substitutes SkipMode() for skip_dma=None, which must keep the default oob_mode.error.
    assert qkv_cte._kv_scatter_oob_mode(_cfg(False)) == nisa.oob_mode.error
    assert qkv_cte._kv_scatter_oob_mode(_cfg(True)) == nisa.oob_mode.skip


def test_skip_token_leaves_sbuf_budget_unchanged(monkeypatch):
    """The SBUF budget lookahead gives the same per-S-tile space and the same tiling with skip_token on and off.

    This pins the lookahead only (_get_sbuf_space_taken_by_tensors_about_to_be_multi_buffered and
    _multi_buffering_degree_for_seqlen). What the K/V store itself allocates is pinned by
    test_skip_token_adds_no_copy_or_allocation_to_the_kv_store.
    """
    # The real value needs a traced NeuronCore version; the budget only uses it for one [pmax, 1] tile.
    monkeypatch.setattr(qkv_cte, "_scalar_activation_bias_supported", lambda: False)
    dims = _dims(256)
    per_tile = qkv_cte._get_sbuf_space_taken_by_tensors_about_to_be_multi_buffered
    assert per_tile(cfg=_cfg(True), dims=dims, sbm=_SBM) == per_tile(cfg=_cfg(False), dims=dims, sbm=_SBM)
    degree = qkv_cte._multi_buffering_degree_for_seqlen
    assert degree(cfg=_cfg(True), dims=dims, sbm=_SBM) == degree(cfg=_cfg(False), dims=dims, sbm=_SBM)


def _kv_store_calls(monkeypatch, skip_token: bool, head_split: bool) -> list[str]:
    """Every call one bf16 block-KV store in _quantize_and_store_kv makes, recorded with mocks, ids removed."""
    rec = mock.MagicMock()
    monkeypatch.setattr(qkv_cte, "nisa", rec.nisa)
    num_blocks, block_size, kv_dim = 64, 32, 64
    rec.cache_hbm.shape = (num_blocks, 1, block_size, kv_dim) if head_split else (num_blocks, block_size, kv_dim)
    # The QKV_CTE_Config and QKV_CTE_Dims fields this store reads, one KV head.
    cfg: Any = SimpleNamespace(
        use_block_kv=True,
        fp8_packed=False,
        head_split_kv_cache=head_split,
        block_size=block_size,
        skip_dma=SkipMode(skip_token=skip_token),
    )
    dims: Any = SimpleNamespace(kv_dim=kv_dim, d_head=kv_dim, num_kv_heads=1)
    qkv_cte._quantize_and_store_kv(
        output_sb=rec.output_sb,
        scale_sb=None,
        cache_hbm=rec.cache_hbm,
        kv_offset=512,
        i_batch=0,
        s_tile_global_offset=0,
        s_tile_size=128,
        cfg=cfg,
        dims=dims,
        sbm=rec.sbm,
        slot_mapping_sb=rec.slot_mapping_sb,
    )
    return [re.sub(r" id='\d+'", "", repr(c)) for c in rec.mock_calls]


@pytest.mark.parametrize("head_split", [False, True], ids=["plain", "head_split_one_kv_head"])
def test_skip_token_adds_no_copy_or_allocation_to_the_kv_store(monkeypatch, head_split):
    """A bf16 K/V store makes the same calls with skip_token on and off, apart from the scatter's oob_mode.

    So the skip path allocates no SBUF and copies nothing: the scatter reads the output_sb sub-view either way.
    """
    on = _kv_store_calls(monkeypatch, True, head_split)
    off = _kv_store_calls(monkeypatch, False, head_split)
    assert [c for c in on if ".alloc_stack(" in c or ".tensor_copy(" in c] == []
    assert sum("oob_mode=<MagicMock name='mock.nisa.oob_mode.skip'" in c for c in on) == 1
    assert [c.replace("mock.nisa.oob_mode.skip", "mock.nisa.oob_mode.error") for c in on] == off
