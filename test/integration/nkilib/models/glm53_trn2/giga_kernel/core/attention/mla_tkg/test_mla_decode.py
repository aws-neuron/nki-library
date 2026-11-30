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
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from nkilib.models.glm53_trn2.giga_kernel.core.attention.mla_tkg.mla_decode_attention import (
    mla_decode_attention,
)
from nkilib.models.glm53_trn2.giga_kernel.core.attention.mla_tkg.mla_decode_attention_torch import (
    mla_decode_attention_torch_ref,
)
from typing_extensions import override

from test.integration.nkilib.models.glm53_trn2.giga_kernel.core.attention.mla_tkg.test_mla_decode_utils import (
    build_mla_decode,
    dequant_cache,
    selection_key_major,
)
from test.utils.common_dataclasses import (
    TKG_INFERENCE_ARGS,
    CompilerArgs,
    CustomValidator,
    CustomValidatorWithOutputTensorData,
    InferenceArgs,
    Platforms,
)
from test.utils.comparators import maxAllClose
from test.utils.pytest_parametrize import pytest_parametrize
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

mla_ref = torch_ref_wrapper(mla_decode_attention_torch_ref)

# =============================================================================
# GLM5.3 MLA decode attention core, one CP rank, as the Trn2 decode gigakernel runs it.
#
# The gigakernel holds one sequence per CP group, with 8 speculative slots, and hands the core each
# rank's resident share of the 2048-key selection: 512 keys at CP8 (all 64 query heads on the rank),
# 1024 at CP4 (the query heads split over the chip pair, 32 per rank). The selection includes this
# step's own positions (exact top-k), and the core reads it key-major with a per-rank position shift.
# =============================================================================

_HEADS = 64
_KV_LORA = 512
_QK_ROPE = 64
_BLOCK_SIZE = 32
_GLOBAL_CONTEXT = 128 * 1024
# Per-tensor latent dequant. A power of two so pre-dividing the bf16 k_pe is bit-exact; 1.0 is a
# true no-op and suffices for a layernorm-output latent.
_KV_SCALE = 1.0
_POS_SHIFT = 96
"""Shift a ``pos_offset`` arm stores the selection under; the kernel adds ``-_POS_SHIFT`` back."""

_TRN2_ONLY = [platform for platform in Platforms if platform != Platforms.TRN2]

_ABBREVS = {
    "num_seqs": "b",
    "spec": "sq",
    "n_heads": "nh",
    "num_prior": "k",
    "resident_fraction": "res",
    "cp_degree": "cp",
    "prior_limit": "pl",
    "key_major": "km",
    "pos_offset": "off",
    "window": "win",
}

# fmt: off
MLA_DECODE_PARAM_NAMES = "num_seqs, spec, n_heads, num_prior, cp_rank, resident_fraction, cp_degree, prior_limit, key_major, pos_offset, window"
MLA_DECODE_FAST_PARAMS = [
    # num_seqs, spec, n_heads, num_prior, cp_rank, resident_fraction, cp_degree, prior_limit, key_major, pos_offset, window
    # Selection drawn over the global context: ~1/CP of the picks land on this rank, the rest are masked.
    (2, 8, 8, 2048, 0, None, 8, None, False, False, None),
    # A non-zero CP rank, so the owner test runs against a nonzero residue.
    (2, 8, 8, 2048, 3, None, 8, None, False, False, None),
    # All resident, and nothing resident (only the appended siblings survive; the lse stays finite).
    (2, 8, 8, 2048, 0, 1.0, 8, None, False, False, None),
    (2, 8, 8, 2048, 0, 0.0, 8, None, False, False, None),
    # Short context: most slots are empty (-1).
    (2, 8, 8, 2048, 0, None, 8, 512, False, False, None),
    # The gigakernel's inputs: a key-major selection, a per-rank position shift, and one program's
    # token window of an LNC2 launch.
    (1, 8, 8, 512, 0, None, 8, None, True, False, None),
    (1, 8, 8, 512, 2, None, 8, None, False, True, None),
    (1, 8, 8, 512, 0, None, 8, None, True, True, (4, 4)),
]
MLA_DECODE_PROD_PARAMS = [
    # The CP8 point: one sequence, 64 heads, the rank's 512 resident keys.
    (1, 8, _HEADS, 512, 0, None, 8, None, True, True, None),
    # The CP4 pair: one sequence, 32 heads on this chip, 1024 resident keys.
    (1, 8, _HEADS // 2, 1024, 1, None, 4, None, True, True, None),
]
# fmt: on

MLA_DECODE_ALL_PARAMS = [pytest.param(*c, marks=pytest.mark.fast) for c in MLA_DECODE_FAST_PARAMS] + [
    pytest.param(*c) for c in MLA_DECODE_PROD_PARAMS
]


@pytest_test_metadata(name="GLM53 MLA Decode Attention")
@pytest_marks(["attention", "mla", "tkg", "glm53"])
class TestGlm53MlaDecodeAttention:
    @pytest.mark.platforms(exclude=_TRN2_ONLY)
    @pytest_parametrize(MLA_DECODE_PARAM_NAMES, MLA_DECODE_ALL_PARAMS, abbrevs=_ABBREVS)
    def test_mla_decode(
        self,
        test_manager: Orchestrator,
        num_seqs: int,
        spec: int,
        n_heads: int,
        num_prior: int,
        cp_rank: int,
        resident_fraction,
        cp_degree: int,
        prior_limit,
        key_major: bool,
        pos_offset: bool,
        window,
        platform_target,
    ):
        """One CP rank of GLM5.3 absorbed-MLA decode with exact top-k selections (see the params)."""
        build_kw: dict[str, Any] = {
            "num_seqs": num_seqs,
            "spec": spec,
            "num_heads": n_heads,
            "kv_lora_rank": _KV_LORA,
            "qk_rope_dim": _QK_ROPE,
            "num_prior": num_prior,
            "block_size": _BLOCK_SIZE,
            # CP shards the global context by block, so a rank holds 1 / cp_degree of every sequence.
            "local_rows_per_seq": _GLOBAL_CONTEXT // cp_degree,
            "global_context": _GLOBAL_CONTEXT,
            "cp_degree": cp_degree,
            "cp_rank": cp_rank,
            "dtype": "bfloat16",
            "resident_fraction": resident_fraction,
            "prior_limit": prior_limit,
            "current_in_selection": "mixed",
        }
        tokens = num_seqs * spec

        def _inputs():
            inputs = build_mla_decode(**build_kw)
            if pos_offset:
                # Store the selection shifted and let the kernel undo it, as the gigakernel does with
                # its per-rank position shift. Unselected (-1) slots stay -1.
                sel = inputs["gather_indices"]
                inputs["gather_indices"] = np.where(sel >= 0, sel + _POS_SHIFT, sel).astype(np.int32)
                inputs["pos_offset"] = np.full((1, 1), -_POS_SHIFT, dtype=np.int32)
            if key_major:
                inputs["positions_km"] = selection_key_major(inputs["gather_indices"])
            if window is not None:
                inputs["tok_start"], inputs["tok_count"] = window
            return inputs

        def output_tensor_descriptor(ki):
            # Order must match the kernel's return tuple. kv_cache is the in-place update, declared
            # here as an output and passed in under the .must_alias_input suffix so the framework
            # compares the MUTATED cache rather than a fresh buffer.
            cache = ki["kv_cache.must_alias_input"]
            return {
                "ctx": np.zeros((tokens, n_heads, _KV_LORA), dtype=ki["q_absorbed"].dtype),
                "lse": np.zeros((tokens, n_heads), dtype=np.float32),
                "kv_cache": np.zeros(cache.shape, dtype=cache.dtype),
            }

        def _comparator(golden_dict, output_tensors):
            """
            Validate the PACKED cache logically, not bytewise.

            The default comparator derives its tolerance from a global range, so on a uint8 tensor of
            packed bytes it would allow ~7.7 raw byte units -- enough to span an fp8 mantissa field
            and change a value by well over 1.5x, which would leave the write path effectively
            unchecked. Dequantizing both sides first restores a meaningful comparison. ctx and lse are
            left to the default comparison at the tolerances below.
            """
            cache_golden = golden_dict["kv_cache"]

            class _CacheValidator(CustomValidator):
                @override
                def validate(self, inference_output: npt.NDArray[Any]) -> bool:
                    return maxAllClose(
                        dequant_cache(inference_output, _KV_SCALE, _QK_ROPE, _KV_LORA),
                        dequant_cache(cache_golden, _KV_SCALE, _QK_ROPE, _KV_LORA),
                        rtol=3e-2,
                        atol=1e-2,
                        verbose=1,
                    )

            return {
                "kv_cache": CustomValidatorWithOutputTensorData(
                    validator=_CacheValidator, output_ndarray=output_tensors["kv_cache"]
                )
            }

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=mla_decode_attention,
            torch_ref=mla_ref,
            kernel_input_generator=lambda _config: _inputs(),
            output_tensor_descriptor=output_tensor_descriptor,
        )
        # The wide-head arms issue enough DMA descriptors per run that a PROFILED execution
        # (--enable-perf-analysis forces NEURON_RT_ENABLE_DGE_NOTIFICATIONS=1) overflows the
        # notification queue: NRT_EXEC_SW_NQ_OVERFLOW, status 1204. The runtime only defaults the
        # variable when it is absent from InferenceArgs.env_vars, so this is the supported override.
        inference_args = TKG_INFERENCE_ARGS
        if n_heads > 8:
            inference_args = InferenceArgs(
                enable_determinism_check=True,
                num_runs=10,
                env_vars={"NEURON_RT_ENABLE_DGE_NOTIFICATIONS": "0"},
            )
        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(logical_nc_config=1, platform_target=platform_target),
            rtol=3e-2,
            atol=1e-2,
            inference_args=inference_args,
            custom_comparator=_comparator,
        )
