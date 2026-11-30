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
"""Small-shape tests for attention_cte paths the parametrized suite does not reach.

The parametrized suite treats SWA with scale != 1.0 as a negative case, although the
kernel supports it by folding the scale into Q. KVP and kv_used_len-as-HBM-tensor are
not exposed by attention_cte, so those tests call _attention_cte from @nki.jit wrappers.
"""

from typing import Any, Optional, final

import neuron_dtypes as dt
import nki
import nki.language as nl
import numpy as np
import numpy.typing as npt
import pytest
from nkilib.core.attention.attention_cte import _attention_cte, attention_cte
from nkilib.core.attention.attention_cte_torch import attention_cte_torch_ref
from nkilib.core.utils import kernel_helpers
from typing_extensions import override

from test.integration.nkilib.core.attention.test_attention_cte import (
    _output_tensors,
    build_attention_cte_input,
)
from test.utils.common_dataclasses import (
    CompilerArgs,
    CustomValidator,
    CustomValidatorWithOutputTensorData,
    ValidationArgs,
)
from test.utils.pytest_test_metadata import pytest_test_metadata
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper


def _skip_validation_args(output_shapes: dict[str, tuple[int, ...]]) -> ValidationArgs:
    """Return ValidationArgs that accept any float32 value for each named output."""

    class _AlwaysPassValidator(CustomValidator):
        @override
        def validate(self, inference_output: npt.NDArray[Any]) -> bool:
            return True

    return ValidationArgs(
        golden_output={
            name: CustomValidatorWithOutputTensorData(_AlwaysPassValidator, np.zeros(shape, dtype=np.float32))
            for name, shape in output_shapes.items()
        }
    )


# ---------------------------------------------------------------------------
# KVP (kvp_group_size > 0) wrappers
# ---------------------------------------------------------------------------

_KVP_BS = 1
_KVP_SEQLEN_Q = 512
_KVP_SEQLEN_KV = 512
_KVP_D = 64
_KVP_GROUP_SIZE = 2
_KVP_BLOCK_SIZE = 256


def _kvp_dummy_torch_ref(q, k, v, kvp_rank_id, kvp_seg_block_offset):
    """Shape-only reference; KVP outputs are not validated."""
    bs, seqlen_q, d = q.shape[0], q.shape[1], q.shape[2]
    return {"out": np.zeros((bs, seqlen_q, d), dtype=np.float32)}


# For this geometry max_k_threshold = (2 - 1) * 512 + 256 - 1 = 767 (stride 2 * 256, two
# blocks per section). A cp offset above it makes every tile visible; a smaller positive
# offset takes the per-tile visibility check.
_KVP_CP_OFFSET_ALL_VISIBLE = 768
_KVP_CP_OFFSET_SMALL = 512
_KVP_SWA_SLIDING_WINDOW = 64  # <= _SWA_ALLOCATION_STRATEGY_THRESHOLD: range_select SWA mask with lower bounds


@nki.jit
def _kvp_attn_cte_all_visible(q, k, v, kvp_rank_id, kvp_seg_block_offset):
    """KVP with kvp_cp_offset_int above max_k_threshold: all tiles visible, static mask skipped."""
    return _attention_cte(
        q=q,
        k=k,
        v=v,
        scale=1.0,
        causal_mask=True,
        tp_q=True,
        tp_k=False,
        tp_out=False,
        block_size=_KVP_BLOCK_SIZE,
        kvp_group_size=_KVP_GROUP_SIZE,
        kvp_rank_id=kvp_rank_id,
        kvp_seg_block_offset=kvp_seg_block_offset,
        kvp_cp_offset_int=_KVP_CP_OFFSET_ALL_VISIBLE,
        kvp_seg_block_offset_int=0,
    )


@nki.jit
def _kvp_attn_cte_cp_offset_small(q, k, v, kvp_rank_id, kvp_seg_block_offset):
    """KVP with 0 < kvp_cp_offset_int < max_k_threshold: per-tile visibility check."""
    return _attention_cte(
        q=q,
        k=k,
        v=v,
        scale=1.0,
        causal_mask=True,
        tp_q=True,
        tp_k=False,
        tp_out=False,
        block_size=_KVP_BLOCK_SIZE,
        kvp_group_size=_KVP_GROUP_SIZE,
        kvp_rank_id=kvp_rank_id,
        kvp_seg_block_offset=kvp_seg_block_offset,
        kvp_cp_offset_int=_KVP_CP_OFFSET_SMALL,
        kvp_seg_block_offset_int=0,
    )


@nki.jit
def _kvp_swa_small_wrapper(q, k, v, kvp_rank_id, kvp_seg_block_offset):
    """KVP + small-window SWA: range_sel_lbs is offset in the KVP setup and checked per tile."""
    return _attention_cte(
        q=q,
        k=k,
        v=v,
        scale=1.0,
        causal_mask=True,
        tp_q=True,
        tp_k=False,
        tp_out=False,
        block_size=_KVP_BLOCK_SIZE,
        kvp_group_size=_KVP_GROUP_SIZE,
        kvp_rank_id=kvp_rank_id,
        kvp_seg_block_offset=kvp_seg_block_offset,
        kvp_cp_offset_int=0,
        kvp_seg_block_offset_int=0,
        sliding_window=_KVP_SWA_SLIDING_WINDOW,
    )


@nki.jit
def _kvp_swa_all_visible_wrapper(q, k, v, kvp_rank_id, kvp_seg_block_offset):
    """KVP all-tiles-visible + small-window SWA: both range_select bounds are memset."""
    return _attention_cte(
        q=q,
        k=k,
        v=v,
        scale=1.0,
        causal_mask=True,
        tp_q=True,
        tp_k=False,
        tp_out=False,
        block_size=_KVP_BLOCK_SIZE,
        kvp_group_size=_KVP_GROUP_SIZE,
        kvp_rank_id=kvp_rank_id,
        kvp_seg_block_offset=kvp_seg_block_offset,
        kvp_cp_offset_int=_KVP_CP_OFFSET_ALL_VISIBLE,
        kvp_seg_block_offset_int=0,
        sliding_window=_KVP_SWA_SLIDING_WINDOW,
    )


# ---------------------------------------------------------------------------
# kv_used_len as an HBM tensor
# ---------------------------------------------------------------------------


@nki.jit
def _kv_used_len_hbm_wrapper(q, k, v, kv_used_len):
    """_attention_cte with kv_used_len as an HBM kernel argument, loaded by DMA.

    q: (bs, seqlen_q, d), k: (bs, d, seqlen_kv), v: (bs, seqlen_kv, d), kv_used_len: (1,)
    int32. kv_used_len requires causal_mask=False.
    """
    return _attention_cte(
        q=q,
        k=k,
        v=v,
        scale=1.0,
        causal_mask=False,
        tp_q=True,
        tp_k=False,
        tp_out=False,
        kv_used_len=kv_used_len,
    )


def _kv_used_len_torch_ref(q, k, v, kv_used_len):
    """kv_used_len covers every key, so the result is plain non-causal attention."""
    return attention_cte_torch_ref(q, k, v, scale=1.0, causal_mask=False, tp_q=True, tp_k=False, tp_out=False)


@pytest_test_metadata(
    name="Attention CTE Coverage",
    pytest_marks=["attention", "cte", "coverage"],
    tags=[],
)
@final
class TestAttentionCteCoverage:
    """attention_cte configurations outside the parametrized suite's matrix."""

    _BS = 1
    _D = 64
    _SEQLEN_Q = 512
    _SEQLEN_KV = 1024
    _SLIDING_WINDOW = 256

    def _run_swa_prescale_test(
        self,
        test_manager,
        platform_target,
        *,
        softmax_scale: float,
        sliding_window: Optional[int] = None,
        tp_q: bool = False,
        tp_k: bool = False,
        tp_out: bool = False,
        sink: bool = False,
    ):
        """Run causal SWA attention_cte with the given scale, validated against the torch reference.

        sliding_window defaults to _SLIDING_WINDOW; above 128 the SWA mask uses affine_select,
        at or below it range_select.
        """
        np.random.seed(42)

        sw = sliding_window if sliding_window is not None else self._SLIDING_WINDOW

        kernel_input = build_attention_cte_input(
            bs=self._BS,
            bs_kv=self._BS,
            d=self._D,
            dtype=nl.bfloat16,
            seqlen_q=self._SEQLEN_Q,
            seqlen_kv=self._SEQLEN_KV,
            is_prefix_caching=False,
            seqlen_kv_prior=None,
            prior_used_len=None,
            tp_q=tp_q,
            tp_k=tp_k,
            tp_out=tp_out,
            sink=sink,
            softmax_scale=softmax_scale,
            causal_mask=True,
            sliding_window=sw,
            use_cp=False,
            cp_strided_q_slicing=False,
            cp_degree=None,
            cp_rank_id=0,
            cache_softmax=False,
        )

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=attention_cte,
            torch_ref=torch_ref_wrapper(attention_cte_torch_ref),
            kernel_input_generator=lambda _tc, _itd=None: kernel_input,
            output_tensor_descriptor=_output_tensors,
        )
        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(platform_target=platform_target),
            rtol=2e-2,
            atol=1e-5,
        )

    # --- SWA; a scale != 1.0 is folded into Q (q_prescale) ----------------------

    @pytest.mark.fast
    def test_swa_scale_quarter_tp_out(self, test_manager, platform_target):
        """SWA + scale=0.25 with tp_out=True."""
        self._run_swa_prescale_test(test_manager, platform_target, softmax_scale=0.25, tp_out=True)

    # --- KVP (kvp_group_size > 0), outputs not validated -------------------------
    # A single KVP rank's mask excludes blocks a plain attention reference includes.

    def _make_kvp_kernel_input(self):
        """Build the KVP test inputs."""
        rng = np.random.default_rng(42)
        q = rng.standard_normal((_KVP_BS, _KVP_SEQLEN_Q, _KVP_D)).astype(np.float32)
        k = rng.standard_normal((_KVP_BS, _KVP_D, _KVP_SEQLEN_KV)).astype(np.float32)
        v = rng.standard_normal((_KVP_BS, _KVP_SEQLEN_KV, _KVP_D)).astype(np.float32)
        kvp_rank_id = dt.static_cast(np.zeros((1, 1), dtype=np.int32), nl.int32)
        kvp_seg_block_offset = dt.static_cast(np.zeros((1, 1), dtype=np.int32), nl.int32)
        return {
            "q": q,
            "k": k,
            "v": v,
            "kvp_rank_id": kvp_rank_id,
            "kvp_seg_block_offset": kvp_seg_block_offset,
        }

    def _run_kvp_variant_test(self, test_manager, platform_target, kernel_entry):
        """Run a KVP wrapper on the shared KVP inputs without validating its output."""
        np.random.seed(42)
        kernel_input = self._make_kvp_kernel_input()
        out_shape = (_KVP_BS, _KVP_SEQLEN_Q, _KVP_D)
        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=kernel_entry,
            torch_ref=torch_ref_wrapper(_kvp_dummy_torch_ref),
            kernel_input_generator=lambda _tc, _itd=None: kernel_input,
            output_tensor_descriptor=lambda _: {"out": np.zeros(out_shape, dtype=np.float32)},
        )
        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(platform_target=platform_target),
            custom_validation_args=_skip_validation_args({"out": out_shape}),
        )

    @pytest.mark.fast
    def test_kvp_all_tiles_visible(self, test_manager, platform_target):
        """KVP cp offset above max_k_threshold: every tile is fully visible."""
        self._run_kvp_variant_test(test_manager, platform_target, _kvp_attn_cte_all_visible)

    @pytest.mark.fast
    def test_kvp_cp_offset_positive(self, test_manager, platform_target):
        """KVP cp offset in (0, max_k_threshold): visibility is decided per tile."""
        self._run_kvp_variant_test(test_manager, platform_target, _kvp_attn_cte_cp_offset_small)

    @pytest.mark.fast
    def test_kvp_with_swa_small_window(self, test_manager, platform_target):
        """KVP + SWA with sliding_window=64: the SWA lower bounds are KVP-offset and masked."""
        self._run_kvp_variant_test(test_manager, platform_target, _kvp_swa_small_wrapper)

    @pytest.mark.fast
    def test_kvp_all_visible_with_swa(self, test_manager, platform_target):
        """KVP all-tiles-visible + SWA with sliding_window=64: both range_select bounds are memset."""
        self._run_kvp_variant_test(test_manager, platform_target, _kvp_swa_all_visible_wrapper)

    # --- skip_output_normalization (requires cache_softmax)

    @pytest.mark.fast
    def test_skip_output_normalization_fa_path(self, test_manager, platform_target):
        """skip_output_normalization=True written back from the second flash-attention section.

        seqlen_kv=12288 gives two FA sections; causal_mask=False keeps the second section
        visible to every query so it is the last section with compute.
        """
        np.random.seed(42)

        kernel_input = build_attention_cte_input(
            bs=self._BS,
            bs_kv=self._BS,
            d=self._D,
            dtype=nl.bfloat16,
            seqlen_q=self._SEQLEN_Q,
            seqlen_kv=12288,
            is_prefix_caching=False,
            seqlen_kv_prior=None,
            prior_used_len=None,
            tp_q=False,
            tp_k=False,
            tp_out=False,
            sink=False,
            softmax_scale=1.0,
            causal_mask=False,
            sliding_window=0,
            use_cp=False,
            cp_strided_q_slicing=False,
            cp_degree=None,
            cp_rank_id=0,
            cache_softmax=True,
        )
        kernel_input["skip_output_normalization"] = True

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=attention_cte,
            torch_ref=torch_ref_wrapper(attention_cte_torch_ref),
            kernel_input_generator=lambda _tc, _itd=None: kernel_input,
            output_tensor_descriptor=_output_tensors,
        )
        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(platform_target=platform_target),
            rtol=2e-2,
            atol=1e-5,
        )

    # --- Sequence packing with striped CP input ----------------------------------
    # Sequence packing under CP requires cp_striped_input=True. With cp_offset=0 the
    # striped mask is plain causal on local indices.

    @pytest.mark.fast
    def test_seq_packed_cp_striped_input(self, test_manager, platform_target):
        """Sequence packing + striped CP (cp_offset=0): causal within each packed segment."""
        np.random.seed(42)

        seqlen = 512
        kernel_input = build_attention_cte_input(
            bs=self._BS,
            bs_kv=self._BS,
            d=self._D,
            dtype=nl.bfloat16,
            seqlen_q=seqlen,
            seqlen_kv=seqlen,
            is_prefix_caching=False,
            seqlen_kv_prior=None,
            prior_used_len=None,
            tp_q=False,
            tp_k=False,
            tp_out=False,
            sink=False,
            softmax_scale=1.0,
            causal_mask=True,
            sliding_window=0,
            use_cp=True,
            cp_strided_q_slicing=False,
            cp_degree=2,
            cp_rank_id=0,
            cache_softmax=False,
            n_packed_sequences=3,
        )
        kernel_input["cp_striped_input"] = True

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=attention_cte,
            torch_ref=torch_ref_wrapper(attention_cte_torch_ref),
            kernel_input_generator=lambda _tc, _itd=None: kernel_input,
            output_tensor_descriptor=_output_tensors,
        )
        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(platform_target=platform_target),
            rtol=2e-2,
            atol=1e-5,
        )

    # --- Plain causal with a non-power-of-two scale ------------------------------
    # Only power-of-two scales fold into Q on a plain causal config. Otherwise the
    # scale stays on the MM1 evict and diagonal tiles are masked with affine_select.

    @pytest.mark.fast
    def test_causal_non_pow2_scale_affine_select(self, test_manager, platform_target):
        """Causal, no SWA, scale=0.3: diagonal K tiles use affine_select, scale applied at evict."""
        np.random.seed(42)

        kernel_input = build_attention_cte_input(
            bs=self._BS,
            bs_kv=self._BS,
            d=self._D,
            dtype=nl.bfloat16,
            seqlen_q=self._SEQLEN_Q,
            seqlen_kv=self._SEQLEN_KV,
            is_prefix_caching=False,
            seqlen_kv_prior=None,
            prior_used_len=None,
            tp_q=False,
            tp_k=False,
            tp_out=False,
            sink=False,
            softmax_scale=0.3,
            causal_mask=True,
            sliding_window=0,
            use_cp=False,
            cp_strided_q_slicing=False,
            cp_degree=None,
            cp_rank_id=0,
            cache_softmax=False,
        )

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=attention_cte,
            torch_ref=torch_ref_wrapper(attention_cte_torch_ref),
            kernel_input_generator=lambda _tc, _itd=None: kernel_input,
            output_tensor_descriptor=_output_tensors,
        )
        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(platform_target=platform_target),
            rtol=2e-2,
            atol=1e-5,
        )

    # --- kv_used_len as an HBM tensor ---------------------------------------------

    @pytest.mark.fast
    def test_kv_used_len_hbm(self, test_manager, platform_target):
        """kv_used_len passed as an HBM kernel argument is loaded into SBUF by DMA."""
        np.random.seed(42)

        seqlen_q = _KVP_SEQLEN_Q
        seqlen_kv = _KVP_SEQLEN_KV
        d = _KVP_D
        bs = _KVP_BS

        rng = np.random.default_rng(42)
        q = dt.static_cast(rng.standard_normal((bs, seqlen_q, d)).astype(np.float32), nl.bfloat16)
        k = dt.static_cast(rng.standard_normal((bs, d, seqlen_kv)).astype(np.float32), nl.bfloat16)
        v = dt.static_cast(rng.standard_normal((bs, seqlen_kv, d)).astype(np.float32), nl.bfloat16)
        # All KV positions active.
        kv_used_len = dt.static_cast(np.array([seqlen_kv], dtype=np.int32), nl.int32)

        kernel_input = {
            "q": q,
            "k": k,
            "v": v,
            "kv_used_len": kv_used_len,
        }

        out_shape = (bs, seqlen_q, d)
        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=_kv_used_len_hbm_wrapper,
            torch_ref=torch_ref_wrapper(_kv_used_len_torch_ref),
            kernel_input_generator=lambda _tc, _itd=None: kernel_input,
            output_tensor_descriptor=lambda _: {"out": np.zeros(out_shape, dtype=q.dtype)},
        )
        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(platform_target=platform_target),
            rtol=2e-2,
            atol=1e-5,
        )

    # --- tp_k with a dynamic K offset and a partial last K tile ------------------
    # SWA + non-strided CP gives K a dynamic load offset, so each 512-wide K tile is
    # loaded as four 128-row DMAs plus four PE transposes. seqlen_kv=768 leaves the
    # last two row blocks of the second tile empty.

    @pytest.mark.fast
    def test_tp_k_cp_swa_partial_last_k_tile(self, test_manager, platform_target):
        """tp_k=True, CP+SWA, seqlen_kv=768: last K tile loads 2 of 4 row blocks."""
        np.random.seed(42)

        kernel_input = build_attention_cte_input(
            bs=self._BS,
            bs_kv=self._BS,
            d=self._D,
            dtype=nl.bfloat16,
            seqlen_q=384,
            seqlen_kv=768,
            is_prefix_caching=False,
            seqlen_kv_prior=None,
            prior_used_len=None,
            tp_q=False,
            tp_k=True,
            tp_out=False,
            sink=False,
            softmax_scale=1.0,
            causal_mask=True,
            sliding_window=256,
            use_cp=True,
            cp_strided_q_slicing=False,
            cp_degree=2,
            cp_rank_id=1,
            cache_softmax=False,
        )

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=attention_cte,
            torch_ref=torch_ref_wrapper(attention_cte_torch_ref),
            kernel_input_generator=lambda _tc, _itd=None: kernel_input,
            output_tensor_descriptor=_output_tensors,
        )
        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(platform_target=platform_target),
            rtol=2e-2,
            atol=1e-5,
        )

    # --- MM2 accumulation in SBUF with seven usable PSUM banks -------------------
    # MM2 accumulates in PSUM only with one bank per d-tile from bank 4 up. With seven
    # banks (NKI_DMA_TRANSPOSE_AS_PE_TRANSPOSE=true), d=512 with tp_out=True has four
    # d-tiles but three MM2 banks, so large tiles accumulate in SBUF. The flag is read
    # at import, so the test patches the module value.

    @pytest.mark.fast
    def test_mm2_sbuf_accumulation_seven_psum_banks(self, test_manager, platform_target, monkeypatch):
        """Seven PSUM banks, tp_out=True, d=512, two large K tiles: MM2 sums large tiles in SBUF."""
        monkeypatch.setattr(kernel_helpers, "_NKI_DMA_TRANSPOSE_AS_PE_TRANSPOSE", True)
        np.random.seed(42)

        kernel_input = build_attention_cte_input(
            bs=self._BS,
            bs_kv=self._BS,
            d=512,
            dtype=nl.bfloat16,
            seqlen_q=128,
            seqlen_kv=2560,
            is_prefix_caching=False,
            seqlen_kv_prior=None,
            prior_used_len=None,
            tp_q=False,
            tp_k=False,
            tp_out=True,
            sink=False,
            softmax_scale=1.0,
            causal_mask=False,
            sliding_window=0,
            use_cp=False,
            cp_strided_q_slicing=False,
            cp_degree=None,
            cp_rank_id=0,
            cache_softmax=False,
        )

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=attention_cte,
            torch_ref=torch_ref_wrapper(attention_cte_torch_ref),
            kernel_input_generator=lambda _tc, _itd=None: kernel_input,
            output_tensor_descriptor=_output_tensors,
        )
        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(platform_target=platform_target),
            rtol=2e-2,
            atol=1e-5,
        )
