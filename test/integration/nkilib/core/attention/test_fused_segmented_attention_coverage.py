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
"""KV-parallel (KVP) paths of fused_segmented_attention, run as a single rank.

Tests call attention_segmented_cte with kvp_q_offset set (KVP mode). With one
rank owning the whole KV cache (contiguous, or interleaved with kvp_group_size=1)
the normalised output equals standard attention, so the standard torch reference
validates it.

In KVP mode the kernel returns its outputs in nl.hbm for the KV-parallel caller,
so the wrapper copies the normalised output into shared_hbm, as
attention_kv_parallel_segmented_cte does.
"""

from typing import Optional, final

import neuron_dtypes as dt
import nki.isa as nisa
import nki.language as nl
import numpy as np
import pytest
from nkilib.core.attention.attention_segmented_cte import attention_segmented_cte
from nkilib.core.attention.attention_segmented_cte_torch import (
    attention_segmented_cte_torch_ref,
)

from test.integration.nkilib.core.attention.test_attention_segmented_cte import (
    generate_inputs,
    output_tensors,
)
from test.utils.common_dataclasses import CompilerArgs
from test.utils.pytest_test_metadata import pytest_test_metadata
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

# ---------------------------------------------------------------------------
# Shared shape constants — small shapes keep per-test simulation time short.
# ---------------------------------------------------------------------------
_BS = 1
_NUM_Q_HEADS = 2  # bs_q = 2 → uses fused_segmented_attention_impl_multihead
_HEAD_DIM = 128
_BLOCK_SIZE = 128
_PRIOR_SEG_SIZE = 512
# Interleaved KVP with group size 1: rank 0 still owns every K tile.
_KVP_GROUP_SIZE = 1


# Every KVP case whose heads share one KV head runs with and without kvp_fast_paths. The programs place their HBM
# buffers differently, which branch coverage does not show, so both stay in the fast set. The ids are the ones
# these runs had while a rolled head loop ran beside them.
_KEEP_FAST_PATHS_TWIN = pytest.mark.keep_fast(
    reason="runs of one case with and without kvp_fast_paths: their HBM placement differs, which branch coverage "
    "does not show"
)
_KVP_FAST_PATHS = pytest.mark.parametrize(
    "kvp_fast_paths",
    [
        pytest.param(False, id="unrolled", marks=_KEEP_FAST_PATHS_TWIN),
        pytest.param(True, id="unrolled_fast_paths", marks=_KEEP_FAST_PATHS_TWIN),
    ],
)


def _make_i32(val: int):
    """Return a (1, 1) int32 scalar tensor suitable for kvp_q_offset / kvp_rank_id."""
    return dt.static_cast(np.full((1, 1), val, dtype=np.int32), nl.int32)


def _kvp_wrapper(
    q,
    k_cache,
    v_cache,
    block_tables,
    prior_tokens,
    block_size: int,
    prior_seg_size: int,
    scale: float = 1.0,
    tp_q: bool = True,
    tp_out: bool = False,
    sliding_window: Optional[int] = None,
    sink=None,
    num_q_heads: int = 1,
    k_pre_transposed: bool = False,
    fp8_packed: bool = False,
    k_scale=None,
    v_scale=None,
    kvp_q_offset=None,
    kvp_rank_id=None,
    kvp_group_size: int = 0,
    kvp_cp_offset_int: int = 0,
    kvp_seg_block_offset_int: int = 0,
    kvp_prior_load_blocks: int = 0,
    kvp_prior_fully_visible: bool = False,
    allow_vector_exp: bool = True,
    kvp_fast_paths: bool = False,
):
    """Wrapper that unpacks the KVP 3-tuple and returns only the normalised output.

    attention_segmented_cte returns (result, neg_max, sum_recip) in nl.hbm when
    kvp_q_offset is not None.  This wrapper discards the stats and copies result
    into shared_hbm so the UnitTestFramework sees a single-output kernel.
    """
    ret = attention_segmented_cte(
        q,
        k_cache,
        v_cache,
        block_tables,
        prior_tokens,
        block_size=block_size,
        prior_seg_size=prior_seg_size,
        scale=scale,
        tp_q=tp_q,
        tp_out=tp_out,
        sliding_window=sliding_window,
        sink=sink,
        num_q_heads=num_q_heads,
        k_pre_transposed=k_pre_transposed,
        fp8_packed=fp8_packed,
        k_scale=k_scale,
        v_scale=v_scale,
        kvp_q_offset=kvp_q_offset,
        kvp_rank_id=kvp_rank_id,
        kvp_group_size=kvp_group_size,
        kvp_cp_offset_int=kvp_cp_offset_int,
        kvp_seg_block_offset_int=kvp_seg_block_offset_int,
        kvp_prior_load_blocks=kvp_prior_load_blocks,
        kvp_prior_fully_visible=kvp_prior_fully_visible,
        allow_vector_exp=allow_vector_exp,
        kvp_fast_paths=kvp_fast_paths,
    )
    if not isinstance(ret, tuple):
        return ret
    out = nl.ndarray(ret[0].shape, dtype=ret[0].dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=ret[0])
    return out


def _base_inputs(*, num_q_heads: int, prior_tokens: int, num_kv_heads: int = 1):
    """Minimal inputs for a single-rank KVP coverage test."""
    return generate_inputs(
        bs=_BS,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        block_size=_BLOCK_SIZE,
        prior_seg_size=_PRIOR_SEG_SIZE,
        head_dim=_HEAD_DIM,
        prior_tokens=prior_tokens,
        tp_q=True,
        tp_out=False,
        dtype=nl.bfloat16,
    )


def _run_kvp_test(test_manager, platform_target, inputs, *, num_q_heads, rtol=1e-1, atol=1e-3):
    """Run a KVP simulation test using the standard attention torch reference."""
    bs_q = _BS * num_q_heads
    out_desc = output_tensors(
        kernel_input=inputs,
        bs_q=bs_q,
        prior_seg_size=_PRIOR_SEG_SIZE,
        head_dim=_HEAD_DIM,
        tp_out=False,
        dtype="bfloat16",
    )

    # Single-rank KVP produces the same normalised output as standard attention.
    # The torch ref accepts and ignores KVP params.
    framework = UnitTestFramework(
        test_manager=test_manager,
        kernel_entry=_kvp_wrapper,
        torch_ref=torch_ref_wrapper(attention_segmented_cte_torch_ref),
        kernel_input_generator=lambda _tc, _itd=None: inputs,
        output_tensor_descriptor=lambda _ki: out_desc,
    )
    framework.run_test(
        test_config=None,
        compiler_args=CompilerArgs(platform_target=platform_target, logical_nc_config=1),
        rtol=rtol,
        atol=atol,
    )


# ---------------------------------------------------------------------------
# Test class
# ---------------------------------------------------------------------------


@pytest_test_metadata(
    name="Fused Segmented Attention KVP Coverage",
    pytest_marks=["attention", "segmented", "coverage"],
    tags=[],
)
@final
class TestFusedSegmentedAttentionKVPCoverage:
    """Single-rank KVP through fused_segmented_attention_impl_multihead.

    num_q_heads >= 2 gives bs_q >= 2, which routes to the multihead
    implementation (KVP forces num_shard=1).
    """

    # Active segment only (no prior).

    @pytest.mark.fast
    def test_kvp_contiguous_multihead_mha_no_prior(self, test_manager, platform_target):
        """Contiguous KVP, MHA 4:4, no prior: KV is reloaded per head."""
        np.random.seed(42)
        num_q_heads = 4
        inputs = _base_inputs(num_q_heads=num_q_heads, prior_tokens=0, num_kv_heads=4)
        inputs.update(num_q_heads=num_q_heads, kvp_q_offset=_make_i32(0), kvp_group_size=0)
        _run_kvp_test(test_manager, platform_target, inputs, num_q_heads=num_q_heads)

    # Partial prior (0 < prior_tokens < prior_seg_size): _kvp_partial_prior_attention.

    @pytest.mark.fast
    @_KVP_FAST_PATHS
    def test_kvp_interleaved_multihead_partial_prior_no_full_vis(self, test_manager, platform_target, kvp_fast_paths):
        """Interleaved KVP with a partial prior that is not fully visible (masked prior path)."""
        np.random.seed(42)
        prior_tokens = 256
        inputs = _base_inputs(num_q_heads=_NUM_Q_HEADS, prior_tokens=prior_tokens)
        inputs.update(
            kvp_fast_paths=kvp_fast_paths,
            kvp_q_offset=_make_i32(prior_tokens),
            kvp_rank_id=_make_i32(0),
            kvp_group_size=_KVP_GROUP_SIZE,
            kvp_prior_fully_visible=False,
        )
        # The interleaved-prior path uses a different masking schedule; loosen tolerance.
        _run_kvp_test(test_manager, platform_target, inputs, num_q_heads=_NUM_Q_HEADS, rtol=2e-1, atol=1e-2)

    @pytest.mark.fast
    @_KVP_FAST_PATHS
    def test_kvp_interleaved_multihead_partial_prior_fully_vis(self, test_manager, platform_target, kvp_fast_paths):
        """Interleaved KVP with a fully visible partial prior (unmasked prior path)."""
        np.random.seed(42)
        prior_tokens = 256
        inputs = _base_inputs(num_q_heads=_NUM_Q_HEADS, prior_tokens=prior_tokens)
        inputs.update(
            kvp_fast_paths=kvp_fast_paths,
            kvp_q_offset=_make_i32(prior_tokens),
            kvp_rank_id=_make_i32(0),
            kvp_group_size=_KVP_GROUP_SIZE,
            kvp_prior_fully_visible=True,
        )
        _run_kvp_test(test_manager, platform_target, inputs, num_q_heads=_NUM_Q_HEADS)

    # One full prior segment (prior_tokens == prior_seg_size): _run_prior_segment.

    @pytest.mark.fast
    @_KVP_FAST_PATHS
    def test_kvp_contiguous_multihead_full_prior(self, test_manager, platform_target, kvp_fast_paths):
        """Contiguous KVP with one full prior segment."""
        np.random.seed(42)
        inputs = _base_inputs(num_q_heads=_NUM_Q_HEADS, prior_tokens=_PRIOR_SEG_SIZE)
        inputs.update(
            kvp_fast_paths=kvp_fast_paths,
            kvp_q_offset=_make_i32(_PRIOR_SEG_SIZE),
            kvp_group_size=0,
        )
        _run_kvp_test(test_manager, platform_target, inputs, num_q_heads=_NUM_Q_HEADS)

    @pytest.mark.fast
    @_KVP_FAST_PATHS
    def test_kvp_interleaved_multihead_full_prior_fully_vis(self, test_manager, platform_target, kvp_fast_paths):
        """Interleaved KVP with one fully visible full prior segment."""
        np.random.seed(42)
        inputs = _base_inputs(num_q_heads=_NUM_Q_HEADS, prior_tokens=_PRIOR_SEG_SIZE)
        inputs.update(
            kvp_fast_paths=kvp_fast_paths,
            kvp_q_offset=_make_i32(_PRIOR_SEG_SIZE),
            kvp_rank_id=_make_i32(0),
            kvp_group_size=_KVP_GROUP_SIZE,
            kvp_prior_fully_visible=True,
        )
        _run_kvp_test(test_manager, platform_target, inputs, num_q_heads=_NUM_Q_HEADS)

    @pytest.mark.fast
    @_KVP_FAST_PATHS
    def test_kvp_multihead_prior_load_blocks(self, test_manager, platform_target, kvp_fast_paths):
        """Contiguous KVP with a partial prior and kvp_prior_load_blocks=2 (prior K/V tiles zero-filled first)."""
        np.random.seed(42)
        prior_tokens = 256
        inputs = _base_inputs(num_q_heads=_NUM_Q_HEADS, prior_tokens=prior_tokens)
        inputs.update(
            kvp_fast_paths=kvp_fast_paths,
            kvp_q_offset=_make_i32(prior_tokens),
            kvp_group_size=0,
            kvp_prior_load_blocks=2,
        )
        _run_kvp_test(test_manager, platform_target, inputs, num_q_heads=_NUM_Q_HEADS)

    # Non-KVP and post-pass variants.

    @pytest.mark.fast
    def test_causal_pow2_scale_prescaling(self, test_manager, platform_target):
        """Non-KVP with scale=0.5: a power-of-two scale on the causal active segment folds into Q."""
        np.random.seed(42)
        inputs = _base_inputs(num_q_heads=_NUM_Q_HEADS, prior_tokens=0)
        inputs["scale"] = 0.5
        _run_kvp_test(test_manager, platform_target, inputs, num_q_heads=_NUM_Q_HEADS)

    @pytest.mark.fast
    @_KVP_FAST_PATHS
    def test_kvp_tp_out_true(self, test_manager, platform_target, kvp_fast_paths):
        """KVP with tp_out=True: attention_segmented_cte's KVP post-pass writes the output transposed."""
        np.random.seed(42)
        inputs = generate_inputs(
            bs=_BS,
            num_q_heads=_NUM_Q_HEADS,
            num_kv_heads=1,
            block_size=_BLOCK_SIZE,
            prior_seg_size=_PRIOR_SEG_SIZE,
            head_dim=_HEAD_DIM,
            prior_tokens=0,
            tp_q=True,
            tp_out=True,  # enables the branch under test
            dtype=nl.bfloat16,
        )
        inputs.update(
            kvp_fast_paths=kvp_fast_paths,
            kvp_q_offset=_make_i32(0),
            kvp_group_size=0,
        )

        bs_q = _BS * _NUM_Q_HEADS
        out_desc = output_tensors(
            kernel_input=inputs,
            bs_q=bs_q,
            prior_seg_size=_PRIOR_SEG_SIZE,
            head_dim=_HEAD_DIM,
            tp_out=True,
            dtype="bfloat16",
        )

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=_kvp_wrapper,
            torch_ref=torch_ref_wrapper(attention_segmented_cte_torch_ref),
            kernel_input_generator=lambda _tc, _itd=None: inputs,
            output_tensor_descriptor=lambda _ki: out_desc,
        )
        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(platform_target=platform_target, logical_nc_config=1),
            rtol=1e-1,
            atol=1e-3,
        )
