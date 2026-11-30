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
import nki.language as nl
import numpy as np
import pytest
import torch
from nkilib_src.nkilib.core.qkv.qkv_cte_torch import qkv_cte_torch_ref
from nkilib_src.nkilib.core.utils.common_types import SkipMode


@pytest.mark.parametrize(
    "dtype,expected",
    [(torch.float32, 128.0), (torch.bfloat16, 128.0), (torch.float16, 144.0)],
)
@pytest.mark.parametrize("transpose_k_cache", [False, True])
def test_qkv_cte_fp8_cache_rounds_projection_before_scaling(dtype, expected, transpose_k_cache):
    # The projection -227.25 rounds to -227 in BF16, crossing the FP8 boundary after scaling.
    result = qkv_cte_torch_ref(
        input=torch.tensor([[[1.0, 1.0], [-1.0, -1.0]]], dtype=dtype),
        fused_qkv_weights=torch.tensor([[0.0, -227.0, -227.0], [0.0, -0.25, -0.25]], dtype=dtype),
        num_q_heads=1,
        num_kv_heads=1,
        d_head=1,
        k_cache=torch.zeros((1, 1, 4) if transpose_k_cache else (1, 4, 1)),
        v_cache=torch.zeros((1, 4, 1)),
        k_scale=torch.tensor([1.67]),
        v_scale=torch.tensor([1.67]),
        fp8_min=-240.0,
        fp8_max=240.0,
        kv_dtype=np.dtype(nl.float8_e4m3).type,
        transpose_k_cache=transpose_k_cache,
    )

    expected_cache = [-expected, expected, 0.0, 0.0]
    np.testing.assert_array_equal(np.asarray(result["k_cache"], dtype=np.float32).ravel(), expected_cache)
    np.testing.assert_array_equal(np.asarray(result["v_cache"], dtype=np.float32).ravel(), expected_cache)


@pytest.mark.parametrize("transpose_k_cache", [False, True])
def test_qkv_cte_fp8_transposed_k_rounds_after_scaling(transpose_k_cache):
    # 228 / 1.675 rounds to 136 in the BF16 transpose buffer, then to 128 in FP8.
    result = qkv_cte_torch_ref(
        input=torch.ones((1, 1, 1)),
        fused_qkv_weights=torch.tensor([[0.0, 228.0, 228.0]]),
        num_q_heads=1,
        num_kv_heads=1,
        d_head=1,
        k_cache=torch.zeros((1, 1, 1)),
        v_cache=torch.zeros((1, 1, 1)),
        k_scale=torch.tensor([1.675]),
        v_scale=torch.tensor([1.675]),
        fp8_min=-240.0,
        fp8_max=240.0,
        kv_dtype=np.dtype(nl.float8_e4m3).type,
        transpose_k_cache=transpose_k_cache,
    )

    assert result["k_cache"].item() == (128.0 if transpose_k_cache else 144.0)
    assert result["v_cache"].item() == 144.0


@pytest.mark.parametrize(
    "skip_dma,slot_mapping,expected_k",
    [
        # Default: every slot in range, every token written.
        (None, [2, 1, 3, 0], [4.0, 2.0, 1.0, 3.0]),
        (SkipMode(), [2, 1, 3, 0], [4.0, 2.0, 1.0, 3.0]),
        # skip_token: slot -1 and slot 4 (one past the end) write nothing; slots 1 and 3 keep 0.
        (SkipMode(skip_token=True), [2, -1, 4, 0], [4.0, 0.0, 1.0, 0.0]),
    ],
)
def test_qkv_cte_block_kv_skip_token_drops_out_of_range_slots(skip_dma, slot_mapping, expected_k):
    # 2 blocks of 2 slots, d_head 1. Token t projects to K = t + 1 and V = 2 * (t + 1).
    result = qkv_cte_torch_ref(
        input=torch.tensor([[[1.0], [2.0], [3.0], [4.0]]]),
        fused_qkv_weights=torch.tensor([[0.0, 1.0, 2.0]]),
        num_q_heads=1,
        num_kv_heads=1,
        d_head=1,
        k_cache=torch.zeros((2, 2, 1)),
        v_cache=torch.zeros((2, 2, 1)),
        kv_dtype=np.float32,
        use_block_kv=True,
        block_size=2,
        slot_mapping=torch.tensor([slot_mapping], dtype=torch.int32),
        skip_dma=skip_dma,
    )

    np.testing.assert_array_equal(np.asarray(result["k_cache"]).ravel(), expected_k)
    np.testing.assert_array_equal(np.asarray(result["v_cache"]).ravel(), [2.0 * k for k in expected_k])
