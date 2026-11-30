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
import math

from test.utils.model_test_configs import no_model_configs

try:
    from test.integration.nkilib.core.attention.test_attention_cte_model_config import attention_cte_model_configs
except ImportError:
    attention_cte_model_configs = no_model_configs()

from functools import lru_cache
from typing import Any, Optional, final

import neuron_dtypes as dt
import nki.language as nl
import numpy as np
import numpy.typing as npt
import pytest
from nkilib.core.attention.attention_cte import (
    _MAX_BS,
    _MAX_BS_TIMES_SEQLEN_QK,
    _MAX_GLOBAL_CP_DEGREE,
    _MAX_HEAD_DIM,
    _MAX_SEQLEN,
    _MIN_GLOBAL_CP_DEGREE,
    attention_cte,
)
from nkilib.core.attention.attention_cte_torch import (
    attention_cte_torch_ref,
)

from test.integration.nkilib.utils.tensor_generators import np_random_sample
from test.utils.common_dataclasses import (
    CompilerArgs,
    LazyGoldenGenerator,
    ModelTestType,
    Platforms,
    ValidationArgs,
    prepare_model_parametrize,
)
from test.utils.coverage_parametrized_tests import (
    BoundedRange,
    FilterResult,
    assert_negative_test_case,
)
from test.utils.metadata_loader import load_model_configs
from test.utils.metrics_collector import IMetricsCollector
from test.utils.pytest_parametrize import pytest_parametrize
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

# the shape of q, k, v are interlinked, therefore
# we pass in the config as one object
ATTN_CTE_OPT = "attn_cte"
BATCH_DIM_NAME = "bs"
GQA_FACTOR_DIM_NAME = "gqa"
SEQLEN_KV_DIM_NAME = "s_kv"
SEQLEN_KV_PRIOR_DIM_NAME = "s_kv_prior"
CP_DEGREE_DIM_NAME = "cp_deg"
CP_STRIDED_Q_DIM_NAME = "cp_strided"
SEQLEN_Q_DIM_NAME = "s_q"
D_DIM_NAME = "d"
SLIDING_WINDOW_DIM_NAME = "sw"
CAUSAL_MASK_DIM_NAME = "causal"
TP_Q_DIM_NAME = "tp_q"
TP_K_DIM_NAME = "tp_k"
TP_OUT_DIM_NAME = "tp_out"
SINK_DIM_NAME = "sink"
DTYPE_DIM_NAME = "dtype"
CP_RANK_ID_DIM_NAME = "cp_rank_id"
PRIOR_USED_LEN_DIM_NAME = "prior_used_len"

# Keys to exclude from metadata matching
_METADATA_EXCLUDE_KEYS = {"self", "test_manager", "collector"}

# max bs*seqlen_q*seqlen_k to run validation on (to avoid OOM during testing)
_MAX_BS_TIMES_SEQLEN_QK_VALIDATE = 4.0 * 16 * 1024 * 16 * 1024

dtype_mapping = {
    np.float32: "float32",
}


def build_attention_cte_input(
    bs,
    bs_kv,
    d,
    dtype,
    seqlen_q,
    seqlen_kv,
    is_prefix_caching,
    seqlen_kv_prior,
    prior_used_len,
    tp_q,
    tp_k,
    tp_out,
    sink,
    softmax_scale,
    causal_mask,
    sliding_window,
    use_cp,
    cp_strided_q_slicing,
    cp_degree,
    cp_rank_id,
    cache_softmax,
    softmax_dtype=np.float32,
    mm_out_dtype=np.float32,
    n_packed_sequences=None,
    position_bias=None,
    bias_layout="dense",
    bias_band_params=None,
    d_v=None,
):
    """Generate kernel inputs as a dict matching the attention_cte kernel signature."""
    softmax_dtype = dtype_mapping[softmax_dtype]
    mm_out_dtype = dtype_mapping[mm_out_dtype]

    if use_cp:
        cp_offset_val = cp_rank_id if cp_strided_q_slicing else cp_rank_id * seqlen_q
        cp_offset = dt.static_cast(np.full(shape=(1, 1), fill_value=cp_offset_val, dtype=nl.int32), nl.int32)
    else:
        cp_offset = None

    random_gen = np_random_sample()
    q = random_gen(shape=(bs, seqlen_q, d) if tp_q else (bs, d, seqlen_q), dtype=dtype)
    k = random_gen(shape=(bs_kv, seqlen_kv, d) if tp_k else (bs_kv, d, seqlen_kv), dtype=dtype)
    d_v_actual = d_v if d_v is not None else d
    v = random_gen(shape=(bs_kv, seqlen_kv, d_v_actual), dtype=dtype)

    k_prior, v_prior, prior_used_len_t = None, None, None
    if is_prefix_caching:
        k_prior = random_gen(shape=(bs_kv, seqlen_kv_prior, d) if tp_k else (bs_kv, d, seqlen_kv_prior), dtype=dtype)
        v_prior = random_gen(shape=(bs_kv, seqlen_kv_prior, d_v_actual), dtype=dtype)
        prior_used_len_t = dt.static_cast(np.full(shape=(1,), fill_value=prior_used_len, dtype=nl.int32), nl.int32)

    # Make sink a big value to be sensitive
    sink_t = dt.static_cast(np.random.uniform(low=15.0, high=25.0, size=(bs, 1)), nl.float32) if sink else None

    # Generate sequence packing bounds
    # Each batch line gets its own random segment boundaries
    bound_min_arr, bound_max_arr = None, None
    if n_packed_sequences is not None:
        assert seqlen_q == seqlen_kv, "sequence packing requires seqlen_q == seqlen_kv"
        bound_min_vals = np.zeros((bs, seqlen_q, 1), dtype=np.int32)
        bound_max_vals = np.zeros((bs, seqlen_q, 1), dtype=np.int32)
        for b in range(bs):
            partitions = np.sort(np.random.rand(n_packed_sequences - 1))
            partitions = np.concatenate(([0], partitions, [1]))
            seg_lens = np.round(np.diff(partitions) * seqlen_q).astype(int)
            seg_lens[-1] += seqlen_q - seg_lens.sum()
            cumsum = np.cumsum(seg_lens)
            starts = np.concatenate(([0], cumsum[:-1]))
            for seg_idx in range(n_packed_sequences):
                s, e = starts[seg_idx], cumsum[seg_idx]
                bound_min_vals[b, s:e, 0] = s
                bound_max_vals[b, s:e, 0] = e
        bound_min_arr = dt.static_cast(bound_min_vals, nl.float32)
        bound_max_arr = dt.static_cast(bound_max_vals, nl.float32)

    return {
        "q": q,
        "k": k,
        "v": v,
        "scale": softmax_scale,
        "causal_mask": causal_mask,
        "k_prior": k_prior,
        "v_prior": v_prior,
        "prior_used_len": prior_used_len_t,
        "sink": sink_t,
        "sliding_window": sliding_window,
        "tp_q": tp_q,
        "tp_k": tp_k,
        "tp_out": tp_out,
        "cp_offset": cp_offset,
        "global_cp_deg": cp_degree if use_cp else None,
        "cp_strided_q_slicing": cp_strided_q_slicing,
        "cache_softmax": cache_softmax,
        "softmax_dtype": softmax_dtype,
        "mm_out_dtype": mm_out_dtype,
        "bound_min": bound_min_arr,
        "bound_max": bound_max_arr,
        "position_bias": position_bias,
        "bias_layout": bias_layout,
        "bias_band_params": bias_band_params,
    }


def _output_tensors(kernel_input):
    """Generate output tensor descriptors from kernel inputs."""
    q = kernel_input["q"]
    tp_q = kernel_input["tp_q"]
    tp_out = kernel_input["tp_out"]
    cache_softmax = kernel_input["cache_softmax"]

    bs = q.shape[0]
    seqlen_q = q.shape[1] if tp_q else q.shape[2]
    d = q.shape[2] if tp_q else q.shape[1]
    dtype = np.float32 if kernel_input.get("out_dtype") == nl.float32 else q.dtype

    out_shape = (bs, d, seqlen_q) if tp_out else (bs, seqlen_q, d)
    outputs = {"out": np.ndarray(shape=out_shape, dtype=dtype)}
    if cache_softmax:
        padded_seq_grps = math.ceil(seqlen_q / 128.0)
        outputs["out_cached_negative_max"] = np.ndarray(shape=(bs, 128, padded_seq_grps), dtype=np.float32)
        outputs["out_cached_sum_reciprocal"] = np.ndarray(shape=(bs, 128, padded_seq_grps), dtype=np.float32)
    return outputs


@lru_cache(maxsize=1)
def _get_attention_cte_metadata():
    return load_model_configs("test_attention_cte")


_ATTN_CTE_ABBREVS = {
    "vnc_degree": "vnc",
    "lnc_degree": "lnc",
    "bs": "b",
    "bs_kv": "bkv",
    "gqa_factor": "gqa",
    "seqlen": "s",
    "seqlen_q": "sq",
    "seqlen_kv": "skv",
    "seqlen_kv_prior": "skv_p",
    "q_seqlen_partial": "sq_p",
    "kv_seqlen": "kvs",
    "kv_seqlen_prior": "kvs_p",
    "prior_len": "pl",
    "prior_used_len": "pul",
    "kv_prior_used_len": "kpul",
    "d": "d",
    "softmax_scale": "sc",
    "causal_mask": "cm",
    "sliding_window": "sw",
    "n_packed_sequences": "nps",
    "cp_degree": "cpd",
    "cp_rank_id": "cpr",
}


# (bs, gqa_factor, seqlen_kv, seqlen_kv_prior, prior_used_len, seqlen_q, d, sliding_window) keys for full-only tests (excluded from fast suite)
_FULL_ONLY_KEYS = {
    (4, 2, 15000, 1092, 1000, 16384, 128, 0),
    (2, 1, 32768, None, None, 32768, 128, 3),
    (2, 1, 32768, None, None, 32768, 64, 2048),
    (1, 1, 16384, 16384, 0, 16384, 128, 0),
    (2, 1, 32768, None, None, 32768, 64, 1),
    (1, 1, 32768, None, None, 32768, 64, 128),
    (1, 1, 16384, 16384, 15873, 16384, 128, 1),
    (1, 1, 32768, None, None, 32768, 128, 2),
    (3, 3, 25600, 5000, 4500, 5, 2, 63),
}


@pytest_test_metadata(name="Attention CTE", tags=["model"])
@pytest_marks(["attention", "cte", "mx"])
@final
class TestRangedAttentionCTEKernels:
    def run_range_attention_cte_test(
        self,
        test_manager: Orchestrator,
        compiler_args: CompilerArgs,
        test_options,
        collector: IMetricsCollector,
        lnc_degree,  # FIXME, pass to compiler/runtime once framework supports
        softmax_scale,
        cache_softmax=False,  # test cache softmax (training)
        softmax_dtype=np.float32,
        skip_no_causal=False,
        # skip causal=False tests (useful when this comes up as a boundary test for CP/SWA)
    ):
        np.random.seed(0)  # so we generate random tensors reproducibly

        attn_opt = test_options
        bs = attn_opt[BATCH_DIM_NAME]
        gqa_factor = attn_opt[GQA_FACTOR_DIM_NAME]
        if gqa_factor == 0 or gqa_factor > _MAX_BS:
            pytest.skip("gqa_factor out of bounds")
        if bs % gqa_factor == 0:
            bs_kv = bs // gqa_factor  # GQA case when gqa_factor != 1
        else:
            bs_kv = bs  # MHA

        seqlen_kv = attn_opt[SEQLEN_KV_DIM_NAME]

        use_cp = CP_DEGREE_DIM_NAME in attn_opt
        if use_cp:
            assert SEQLEN_Q_DIM_NAME not in attn_opt, f"both {SEQLEN_Q_DIM_NAME} and {CP_DEGREE_DIM_NAME} provided"
            cp_degree = attn_opt[CP_DEGREE_DIM_NAME]
            if cp_degree <= 0:
                pytest.skip("cp degree of 0 not allowed")
            seqlen_q = seqlen_kv // cp_degree
            cp_rank_id = np.random.randint(max(cp_degree, 1))
            if attn_opt[CP_STRIDED_Q_DIM_NAME] not in [0, 1]:
                pytest.skip("Got not binary value for bool parameter.")
            cp_strided_q_slicing = attn_opt[CP_STRIDED_Q_DIM_NAME] == 1
        else:
            cp_degree = None
            cp_rank_id = None
            cp_strided_q_slicing = False
            seqlen_q = attn_opt[SEQLEN_Q_DIM_NAME]

        seqlen_kv_prior = attn_opt.get(SEQLEN_KV_PRIOR_DIM_NAME, None)

        d = attn_opt[D_DIM_NAME]
        sliding_window = attn_opt.get(SLIDING_WINDOW_DIM_NAME, 0)
        if seqlen_kv == 0 or seqlen_q == 0:
            pytest.skip("Skip test due to tensor shape being 0 which is unsupported in NKI")
        prior_used_len = None
        if seqlen_kv_prior is not None:
            if seqlen_kv_prior == 0:
                pytest.skip("Skip test with seqlen_kv_prior since shape cannot be 0 in NKI")
            prior_used_len = np.random.randint(seqlen_kv_prior)

        # handle bool dims
        bool_dims = {}
        for dim_name in [
            CAUSAL_MASK_DIM_NAME,
            TP_Q_DIM_NAME,
            TP_K_DIM_NAME,
            TP_OUT_DIM_NAME,
            SINK_DIM_NAME,
        ]:
            if attn_opt[dim_name] not in [0, 1]:
                pytest.skip("Got not binary value for bool parameter.")
            bool_dims[dim_name] = attn_opt[dim_name] == 1

        if skip_no_causal and not bool_dims[CAUSAL_MASK_DIM_NAME]:
            pytest.skip("Test config requires causal mask, skipping.")

        # handle dtype dim
        if attn_opt[DTYPE_DIM_NAME] not in [0, 1, 2]:
            pytest.skip("Got invalid value for dtype parameter.")
        dtype_int_to_type = {0: nl.bfloat16, 1: nl.float16, 2: nl.float32}
        dtype = dtype_int_to_type[attn_opt[DTYPE_DIM_NAME]]

        is_negative_test_case = False
        # GQA condition (since bs is derived from batch kv and gqa factor)
        if bs > _MAX_BS:
            is_negative_test_case = True

        seqlen_kv_total = seqlen_kv + seqlen_kv_prior if seqlen_kv_prior else seqlen_kv

        # seqlen_kv_total can't be above _MAX_SEQLEN
        if seqlen_kv_total > _MAX_SEQLEN:
            is_negative_test_case = True

        # bs times seqlen can't be too large otherwise tracing too slow
        if bs * seqlen_q * seqlen_kv_total > _MAX_BS_TIMES_SEQLEN_QK:
            is_negative_test_case = True

        # softmax scale must be 1.0 for SWA/Prefix Caching/CP
        if (sliding_window > 0 or seqlen_kv_prior or use_cp) and softmax_scale != 1.0:
            is_negative_test_case = True

        # SWA/CP only works with causal mask
        if (sliding_window > 0 or use_cp) and not bool_dims[CAUSAL_MASK_DIM_NAME]:
            is_negative_test_case = True

        # Cache softmax currently requires seqlen_q multiple of 128
        if cache_softmax and seqlen_q % 128 != 0:
            is_negative_test_case = True

        if not use_cp and sliding_window > 0:
            if seqlen_q - sliding_window >= seqlen_kv:
                pytest.skip(
                    "Skipping test because some queries do not attend to any KV (due to SWA). "
                    "This causes NaN (0/0) which is not handled well by tests."
                )

        with assert_negative_test_case(is_negative_test_case):
            self.run_attention_cte_test(
                test_manager,
                compiler_args,
                collector,
                bool_dims,
                bs,
                bs_kv,
                cache_softmax,
                cp_degree,
                d,
                dtype,
                seqlen_kv,
                seqlen_kv_prior,
                seqlen_q,
                sliding_window,
                softmax_scale,
                cp_rank_id,
                use_cp,
                cp_strided_q_slicing,
                prior_used_len,
                softmax_dtype,
            )

    def run_attention_cte_test(
        self,
        test_manager: Orchestrator,
        compiler_args: CompilerArgs,
        collector: IMetricsCollector,
        bool_dims: dict[Any, Any],
        bs: int,
        bs_kv: int,
        cache_softmax: bool,
        cp_degree: Optional[int],
        d: int,
        dtype: npt.DTypeLike,
        seqlen_kv: int,
        seqlen_kv_prior,
        seqlen_q: int,
        sliding_window: int,
        softmax_scale,
        cp_rank_id,
        use_cp: bool,
        cp_strided_q_slicing: bool = False,
        prior_used_len: Optional[int] = None,
        softmax_dtype=np.float32,
        mm_out_dtype=np.float32,
        n_packed_sequences=None,
        d_v=None,
        allow_vector_exp=None,
        out_dtype=None,
    ):
        skip_validation = False
        seqlen_kv_total = (seqlen_kv + seqlen_kv_prior) if seqlen_kv_prior else seqlen_kv
        if bs * seqlen_q * seqlen_kv_total > _MAX_BS_TIMES_SEQLEN_QK_VALIDATE:
            skip_validation = True

        def input_generator(test_config):
            kernel_input = build_attention_cte_input(
                bs=bs,
                bs_kv=bs_kv,
                d=d,
                dtype=dtype,
                seqlen_kv=seqlen_kv,
                seqlen_q=seqlen_q,
                is_prefix_caching=seqlen_kv_prior is not None,
                seqlen_kv_prior=seqlen_kv_prior,
                prior_used_len=prior_used_len,
                tp_q=bool_dims[TP_Q_DIM_NAME],
                tp_k=bool_dims[TP_K_DIM_NAME],
                tp_out=bool_dims[TP_OUT_DIM_NAME],
                sink=bool_dims[SINK_DIM_NAME],
                softmax_scale=softmax_scale,
                causal_mask=bool_dims[CAUSAL_MASK_DIM_NAME],
                sliding_window=sliding_window,
                use_cp=use_cp,
                cp_strided_q_slicing=cp_strided_q_slicing,
                cp_degree=cp_degree,
                cp_rank_id=cp_rank_id,
                cache_softmax=cache_softmax,
                softmax_dtype=softmax_dtype,
                mm_out_dtype=mm_out_dtype,
                n_packed_sequences=n_packed_sequences,
                d_v=d_v,
            )
            if allow_vector_exp is not None:
                kernel_input["allow_vector_exp"] = allow_vector_exp
            if out_dtype is not None:
                kernel_input["out_dtype"] = out_dtype
            return kernel_input

        # Build custom validation args when skipping validation for large configs
        custom_validation = None
        if skip_validation:
            kernel_input = input_generator(None)
            custom_validation = ValidationArgs(
                golden_output=LazyGoldenGenerator(
                    lazy_golden_generator=None,
                    output_ndarray=_output_tensors(kernel_input),
                ),
                relative_accuracy=2e-2,
                absolute_accuracy=1e-5,
            )

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=attention_cte,
            torch_ref=torch_ref_wrapper(attention_cte_torch_ref),
            kernel_input_generator=input_generator,
            output_tensor_descriptor=_output_tensors,
            collector=collector,
        )
        framework.run_test(
            test_config=None,
            compiler_args=compiler_args,
            rtol=2e-2,
            atol=1e-5,
            custom_validation_args=custom_validation,
        )

    # fmt: off
    attention_cte_no_cp_unit_params = "bs, seqlen_kv, seqlen_q, d, softmax_scale, dtype, causal_mask, tp_q, tp_out, tpbSgCyclesSum"
    attention_cte_no_cp_unit_perms = [
        # causal mask false
        [1, 9216, 4096, 64, 0.5, np.float32, False, True, False, 580e6],
        [1, 4096, 9216, 64, 0.5, np.float32, False, True, False, 567e6],
        [1, 9216, 9216, 64, 0.5, np.float32, False, True, False, 125e7],
        [1, 9216, 9216, 64, 0.134, nl.bfloat16, False, True, False, 125e7],

        # Causal attention
        # [1, 32*1024-1, 32*1024-1, 128, 1.000, np.float16, True, True, False, 950e7 * 1.02], # TODO: NKIFE-518
        # [1, 32*1024, 32*1024, 64, 1.000, np.float16, True, True, False, 930e7 * 1.02], # TODO: NKIFE-518
        # [1, 64*1024, 64*1024, 64, 1.000, np.float16, True, True, False, 3623e7 * 1.02], # TODO: wait for trace time fix
        [1, 16 * 1024, 16 * 1024, 64, 1.000, np.float16, True, True, False, 196e7],
        [1, 9216, 9216, 64, 1.000, nl.bfloat16, True, True, False, 694e6],

        # Layouts favourable to LLM cases - don't transpose Q inside kernel and transpose output
        [1, 16 * 1024, 16 * 1024, 128, 1.000, np.float16, True, False, True, 203e7],
        # [1, 32*1024, 32*1024, 128, 1.000, np.float16, True, False, True, 990e7*1.02], # TODO: NKIFE-518
        [1, 16 * 1024 + 16, 16 * 1024 + 16, 128, 1.000, np.float16, True, False, True, 207e7],
        # [1, 32*1024+221, 32*1024+221, 128, 1.000, np.float16, True, False, True, 1023e7*1.02], # TODO: NKIFE-518
        # [1, 64*1024, 64*1024, 128, 1.000, bfloat16, True, False, True, 3781e7*1.02], # TODO: wait for trace time fix

        # Unequal Q vs. KV seqlen
        [1, 16384, 2048, 128, 1.000, np.float32, False, True, False, 520e6],
        [1, 16384, 4096, 128, 1.000, nl.bfloat16, False, True, False, 981e6],
        [1, 16384, 8192, 128, 1.000, np.float32, False, True, False, 196e7],
        [1, 32768, 4096, 128, 1.000, nl.bfloat16, False, True, False, 188e7],

        # Configuration from TnX 32core parallel RMSNorm Llama testcase
        [1, 16384, 16384, 8, 1.000, np.float32, True, False, False, 188e7],

        [3, 2048, 2048, 128, 1.000, np.float16, True, True, False, 209e6],
        [3, 1024, 512, 128, 1.000, np.float16, False, False, True, None],

        [1, 128, 128, 128, 1.000, nl.bfloat16, True, False, True, None],

        # Llama4 + vision configs, have bs = image batches
        [1, 36864, 36864, 128, 1.000, nl.bfloat16, True, False, True, None],
        # [512, 4096, 4096, 128, 1.000, nl.bfloat16, False, False, True, None], TODO: timeout

        # d > 128 support
        # Gemma4 sliding: d=256, causal, various seqlens
        [1, 4096, 4096, 256, 1.000, nl.bfloat16, True, False, False, None],
        [1, 16384, 16384, 256, 1.000, nl.bfloat16, True, False, True, None],
        # Gemma4 global: d=512
        [1, 8192, 8192, 512, 1.000, nl.bfloat16, True, False, True, None],
        # Qwen3.6: d=256, non-causal
        [1, 12288, 12288, 256, 1.000, nl.bfloat16, False, False, False, None],
        # Unequal Q/KV, non-multiple d
        [1, 16384, 2048, 192, 1.000, nl.bfloat16, True, False, False, None],
        [1, 4096, 4096, 192, 1.000, nl.bfloat16, True, False, True, None],
        [3, 6144, 6144, 256, 1.000, nl.bfloat16, True, True, False, None],
        [1, 9216, 9216, 512, 1.000, nl.bfloat16, True, False, False, None],
        # 32k seqlen
        [1, 32768, 32768, 256, 1.000, nl.bfloat16, True, False, True, None],
        # Wan VAE attention regression: d=384 selects three D tiles and flash sections.
        pytest.param(
            1,
            4096,
            128,
            384,
            1.000,
            nl.bfloat16,
            False,
            True,
            False,
            None,
            marks=pytest.mark.fast,
        ),

    ]
    # fmt: on

    @pytest_parametrize(attention_cte_no_cp_unit_params, attention_cte_no_cp_unit_perms, abbrevs=_ATTN_CTE_ABBREVS)
    def test_attention_cte_no_cp_unit(
        self,
        test_manager: Orchestrator,
        collector: IMetricsCollector,
        platform_target: Platforms,
        bs,
        seqlen_kv,
        seqlen_q,
        d,
        softmax_scale,
        dtype,
        causal_mask,
        tp_q,
        tp_out,
        tpbSgCyclesSum,  # FIXME: use qor once framework supports
    ):
        # Deterministic timeout at skv=sq=16400, d=128: inference exceeds the 55s
        # profile-capture limit on trn3.
        if platform_target == Platforms.TRN3 and seqlen_kv == 16 * 1024 + 16 and d == 128:
            pytest.xfail("Persistent inference timeout (55s profile-capture limit) on trn3 at skv=sq=16400, d=128")
        compiler_args = CompilerArgs(platform_target=platform_target)
        self.run_attention_cte_test(
            test_manager=test_manager,
            compiler_args=compiler_args,
            collector=collector,
            bool_dims={
                CAUSAL_MASK_DIM_NAME: causal_mask,
                TP_Q_DIM_NAME: tp_q,
                TP_OUT_DIM_NAME: tp_out,
                TP_K_DIM_NAME: False,
                SINK_DIM_NAME: False,
            },
            bs=bs,
            bs_kv=bs,
            cache_softmax=False,
            cp_degree=None,
            d=d,
            dtype=dtype,
            seqlen_kv=seqlen_kv,
            seqlen_kv_prior=None,
            seqlen_q=seqlen_q,
            sliding_window=0,
            softmax_scale=softmax_scale,
            cp_rank_id=None,
            use_cp=False,
        )

    # fmt: off
    # DeepSeek V3 MLA: d_v != d (V head dim differs from Q/K head dim)
    attention_cte_mla_dv_unit_params = "bs, seqlen_kv, seqlen_q, d, d_v, softmax_scale, dtype, causal_mask, tp_q, tp_out, tpbSgCyclesSum"
    attention_cte_mla_dv_unit_perms = [
        # DeepSeek V3 MLA: d=192 (Q/K latent), d_v=128 (V head dim)
        [1, 4096, 4096, 192, 128, 1.000, nl.bfloat16, True, True, False, None],
        [1, 4096, 4096, 192, 128, 1.000, nl.bfloat16, True, False, True, None],
        [1, 4096, 4096, 192, 128, 1.000, nl.bfloat16, False, True, False, None],
        # Larger seqlen
        [1, 8192, 8192, 192, 128, 1.000, nl.bfloat16, True, True, False, None],
        # GQA: bs > 1
        [4, 4096, 4096, 192, 128, 1.000, nl.bfloat16, True, True, False, None],
        # d=256, d_v=128 (hypothetical MLA variant)
        [1, 4096, 4096, 256, 128, 1.000, nl.bfloat16, True, False, False, None],
        # d=128, d_v=64 (smaller MLA variant)
        [1, 4096, 4096, 128, 64, 1.000, nl.bfloat16, True, True, False, None],
    ]
    # fmt: on

    @pytest_parametrize(attention_cte_mla_dv_unit_params, attention_cte_mla_dv_unit_perms, abbrevs=_ATTN_CTE_ABBREVS)
    def test_attention_cte_mla_dv_unit(
        self,
        test_manager: Orchestrator,
        collector: IMetricsCollector,
        platform_target: Platforms,
        bs,
        seqlen_kv,
        seqlen_q,
        d,
        d_v,
        softmax_scale,
        dtype,
        causal_mask,
        tp_q,
        tp_out,
        tpbSgCyclesSum,
    ):
        """Test attention_cte with d_v != d (MLA: Multi-Latent Attention)."""
        compiler_args = CompilerArgs(platform_target=platform_target)
        self.run_attention_cte_test(
            test_manager=test_manager,
            compiler_args=compiler_args,
            collector=collector,
            bool_dims={
                CAUSAL_MASK_DIM_NAME: causal_mask,
                TP_Q_DIM_NAME: tp_q,
                TP_OUT_DIM_NAME: tp_out,
                TP_K_DIM_NAME: False,
                SINK_DIM_NAME: False,
            },
            bs=bs,
            bs_kv=bs,
            cache_softmax=False,
            cp_degree=None,
            d=d,
            dtype=dtype,
            seqlen_kv=seqlen_kv,
            seqlen_kv_prior=None,
            seqlen_q=seqlen_q,
            sliding_window=0,
            softmax_scale=softmax_scale,
            cp_rank_id=None,
            use_cp=False,
            d_v=d_v,
        )

    # fmt: off
    attention_cte_no_cp_vnc_apc_klr_unit_params = \
        "vnc_degree, bs, seqlen_kv, seqlen_q, prior_len, prior_used_len, d, softmax_scale, dtype, causal_mask, tp_q, tp_k, tp_out, sink, sliding_window, tpbSgCyclesSum"
    attention_cte_no_cp_vnc_apc_klr_unit_perms = [
        # causal False (range of prior_used_len)
        [2, 2, 2048, 2048, 4096, 0, 64, 1.0, nl.bfloat16, False, False, False, True, True, 0, (232e6, None)],
        [2, 2, 2048, 2048, 4096, 4095, 64, 1.0, nl.bfloat16, False, False, False, True, True, 0, (232e6, None)],
        [2, 2, 2048, 2048, 4096, 4096, 64, 1.0, nl.bfloat16, False, False, False, True, True, 0, (232e6, None)],

        # causal True (range of prior_used_len)
        [2, 2, 2048, 2048, 4096, 0, 64, 1.0, nl.bfloat16, True, False, False, True, True, 0, (232e6, None)],
        [2, 2, 2048, 2048, 4096, 1, 64, 1.0, nl.bfloat16, True, False, False, True, True, 0, (232e6, None)],
        [2, 2, 2048, 2048, 4096, 2048, 64, 1.0, nl.bfloat16, True, False, False, True, True, 0, (232e6, None)],
        [2, 2, 2048, 2048, 4096, 4095, 64, 1.0, nl.bfloat16, True, False, False, True, True, 0, (232e6, None)],
        [2, 2, 2048, 2048, 4096, 4096, 64, 1.0, nl.bfloat16, True, False, False, True, True, 0, (232e6, None)],

        # Test if single core works
        [1, 3, 2048, 2048, 512, 500, 128, 1.0, nl.bfloat16, False, False, False, False, False, 0, (297e6, None)],
        [1, 2, 2048, 2048, 512, 500, 128, 1.0, nl.bfloat16, True, False, False, False, False, 0, (165e6, None)],

        # combinations of tp_out, tp_q and tp_k
        [2, 2, 2048, 2048, 4096, 2048, 64, 1.0, nl.bfloat16, True, False, False, False, True, 0, (219e6, None)],
        [2, 2, 2048, 2048, 4096, 2048, 64, 1.0, nl.bfloat16, True, True, True, False, True, 0, (220e6, None)],
        [2, 2, 2048, 2048, 4096, 2048, 64, 1.0, nl.bfloat16, True, True, True, True, True, 0, (227e6, None)],

        # SWA
        [2, 2, 2048, 2048, 4096, 4096, 64, 1.0, nl.bfloat16, True, False, False, True, True, 128, (194e6, None)],
        [2, 2, 2048, 2048, 4096, 2048, 64, 1.0, nl.bfloat16, True, False, False, True, True, 128, (194e6, None)],
        [2, 2, 2048, 2048, 512, 500, 64, 1.0, nl.bfloat16, True, False, False, True, True, 1024, (116e6, None)],

        # odd lengths and num_sections > 1
        [2, 1, 2001, 2001, 3555, 3000, 64, 1.0, nl.bfloat16, True, False, False, True, False, 0, (140e6, None)],
        [2, 3, 2001, 2001, 3555, 3555, 64, 1.0, nl.bfloat16, True, False, False, True, False, 0, (304e6, None)],
        [2, 1, 16384 + 1, 16384 + 1, 4096 + 1, 4096, 64, 1.0, nl.bfloat16, True, False, False, True, False, 0, (167e7, None)],
        [2, 3, 10240, 10240, 1, 1, 64, 1.0, nl.bfloat16, True, False, False, True, False, 0, (151e7, None)],

        # GPT-OSS configs (with sink. Use causal mask or SWA)
        [2, 2, 4096, 4096, 2048, 2048 - 45, 64, 1.0, nl.bfloat16, True, False, False, True, True, 0, (324e6, None)],
        [2, 2, 6144, 6144, 2048, 2048 - 511, 64, 1.0, nl.bfloat16, True, False, False, True, True, 0, (546e6, None)],
        [2, 2, 8192, 8192, 4096, 4096 - 512, 64, 1.0, nl.bfloat16, True, False, False, True, True, 0, (114e7, None)],
        [2, 2, 8192, 8192, 4096, 4096 - 512, 64, 1.0, nl.bfloat16, True, False, True, True, True, 0, (115e7, None)],
        [2, 2, 8192, 8192, 4096, 4096 - 512, 64, 1.0, nl.bfloat16, True, True, True, True, True, 0, (117e7, None)],
        [2, 2, 4096, 4096, 2048, 2048 - 513, 64, 1.0, nl.bfloat16, True, False, False, True, True, 128, (219e6, None)],
        [2, 2, 6144, 6144, 512, 400, 64, 1.0, nl.bfloat16, True, False, False, True, True, 128, (224e6, None)],
        [2, 2, 8192, 8192, 128, 100, 64, 1.0, nl.bfloat16, True, False, False, True, True, 128, (275e6, None)],
        [2, 2, 8192, 8192, 128, 100, 64, 1.0, nl.bfloat16, True, False, True, True, True, 128, (290e6, None)],
        [2, 2, 8192, 8192, 128, 100, 64, 1.0, nl.bfloat16, True, True, True, True, True, 128, (295e6, None)],

        # Llama 70B configs
        [2, 1, 256, 256, 2048, 2048 - 128, 128, 1.0, nl.bfloat16, True, True, True, True, False, 0, (53e6, None)],
        [2, 1, 2048, 2048, 2048, 2048 - 511, 128, 1.0, nl.bfloat16, True, False, False, True, False, 0, (111e6, None)],
        [2, 1, 4096, 4096, 2048, 1543, 128, 1.0, nl.bfloat16, True, False, False, True, False, 0, (204e6, None)],
        [2, 1, 4096, 4096, 2048, 1543, 128, 1.0, nl.bfloat16, True, True, True, True, False, 0, (198e6, None)],
        [2, 1, 8192, 8192, 4096, 900, 128, 1.0, nl.bfloat16, True, False, False, True, False, 0, (635e6, None)],
        [2, 1, 8192, 8192, 4096, 900, 128, 1.0, nl.bfloat16, True, False, True, True, False, 0, (644e6, None)],
        [2, 1, 8192, 8192, 4096, 900, 128, 1.0, nl.bfloat16, True, True, True, True, False, 0, (644e6, None)],
        [2, 1, 20480, 20480, 4096, 4096 - 512, 128, 1.0, nl.bfloat16, True, False, False, True, False, 0, (228e7, None)],
        [2, 1, 20480, 20480, 4096, 4096 - 512, 128, 1.0, nl.bfloat16, True, False, True, True, False, 0, (233e7, None)],
        [2, 1, 20480, 20480, 4096, 4096 - 512, 128, 1.0, nl.bfloat16, True, True, True, True, False, 0, (236e7, None)],

        # d > 128 support (prefix caching)
        [2, 2, 2048, 2048, 1024, 512, 192, 1.0, nl.bfloat16, True, False, False, False, False, 0, None],
        [2, 1, 4096, 4096, 2048, 1543, 256, 1.0, nl.bfloat16, True, False, False, True, False, 0, None],
        [2, 2, 8192, 8192, 4096, 900, 256, 1.0, nl.bfloat16, True, True, True, True, False, 0, None],
        [1, 3, 12288, 12288, 512, 500, 256, 1.0, nl.bfloat16, False, False, False, False, False, 0, None],
        [2, 1, 16384, 16384, 1024, 512, 512, 1.0, nl.bfloat16, True, False, False, True, False, 0, None],
        [2, 2, 6144, 6144, 2048, 1024, 512, 1.0, nl.bfloat16, True, True, True, True, False, 0, None],

        # Gemma4 sliding attention configs (d=256, nheads=32, nkv=16, swa=1024, prefix caching)
        [2, 2, 4096, 4096, 2048, 2048 - 45, 256, 1.0, nl.bfloat16, True, False, False, False, False, 0, None],
        [2, 2, 4096, 4096, 2048, 2048 - 45, 256, 1.0, nl.bfloat16, True, False, False, True, False, 1024, None],
        [2, 2, 8192, 8192, 2048, 1543, 256, 1.0, nl.bfloat16, True, False, False, True, False, 0, None],
        [2, 2, 8192, 8192, 2048, 1543, 256, 1.0, nl.bfloat16, True, False, True, True, False, 0, None],
        [2, 2, 8192, 8192, 2048, 1543, 256, 1.0, nl.bfloat16, True, True, True, True, False, 0, None],
        [2, 2, 4096, 4096, 512, 400, 256, 1.0, nl.bfloat16, True, False, False, True, False, 1024, None],
        [2, 2, 6144, 6144, 1024, 512, 256, 1.0, nl.bfloat16, True, False, False, True, False, 1024, None],
        [2, 1, 16384, 16384, 2048, 2048 - 512, 256, 1.0, nl.bfloat16, True, False, False, True, False, 0, None],
        [2, 1, 16384, 16384, 2048, 2048 - 512, 256, 1.0, nl.bfloat16, True, False, True, True, False, 0, None],
    ]
    # fmt: on

    @pytest_parametrize(
        attention_cte_no_cp_vnc_apc_klr_unit_params,
        attention_cte_no_cp_vnc_apc_klr_unit_perms,
        abbrevs=_ATTN_CTE_ABBREVS,
    )
    def test_attention_cte_no_cp_vnc_apc_klr_unit(
        self,
        test_manager: Orchestrator,
        collector: IMetricsCollector,
        platform_target: Platforms,
        vnc_degree,
        bs,
        seqlen_kv,
        seqlen_q,
        prior_len,
        prior_used_len,
        d,
        softmax_scale,
        dtype,
        causal_mask,
        tp_q,
        tp_k,
        tp_out,
        sink,
        sliding_window,
        tpbSgCyclesSum,
    ):
        compiler_args = CompilerArgs(logical_nc_config=vnc_degree, platform_target=platform_target)
        self.run_attention_cte_test(
            test_manager=test_manager,
            compiler_args=compiler_args,
            collector=collector,
            bool_dims={
                CAUSAL_MASK_DIM_NAME: causal_mask,
                TP_Q_DIM_NAME: tp_q,
                TP_OUT_DIM_NAME: tp_out,
                TP_K_DIM_NAME: tp_k,
                SINK_DIM_NAME: sink,
            },
            bs=bs,
            bs_kv=bs,
            cache_softmax=False,
            cp_degree=None,
            d=d,
            dtype=dtype,
            seqlen_kv=seqlen_kv,
            seqlen_kv_prior=prior_len,
            seqlen_q=seqlen_q,
            sliding_window=sliding_window,
            softmax_scale=softmax_scale,
            cp_rank_id=None,
            use_cp=False,
            prior_used_len=prior_used_len,
        )

    # fmt: off
    attention_cte_allow_vector_exp_unit_params = \
        "vnc_degree, bs, seqlen_kv, seqlen_q, prior_len, prior_used_len, d, softmax_scale, dtype, causal_mask, tp_q, tp_k, tp_out"
    attention_cte_allow_vector_exp_unit_perms = [
        # d=128 causal, without and with prior KV
        [2, 1, 4096, 4096, None, None, 128, 1.0, nl.bfloat16, True, False, False, True],
        [2, 1, 4096, 4096, 2048, 1543, 128, 1.0, nl.bfloat16, True, False, False, True],
    ]
    # fmt: on

    @pytest.mark.parametrize("allow_vector_exp", [True, False])
    @pytest_parametrize(
        attention_cte_allow_vector_exp_unit_params,
        attention_cte_allow_vector_exp_unit_perms,
        abbrevs=_ATTN_CTE_ABBREVS,
    )
    def test_attention_cte_allow_vector_exp_unit(
        self,
        test_manager: Orchestrator,
        collector: IMetricsCollector,
        platform_target: Platforms,
        vnc_degree,
        bs,
        seqlen_kv,
        seqlen_q,
        prior_len,
        prior_used_len,
        d,
        softmax_scale,
        dtype,
        causal_mask,
        tp_q,
        tp_k,
        tp_out,
        allow_vector_exp,
    ):
        compiler_args = CompilerArgs(logical_nc_config=vnc_degree, platform_target=platform_target)
        self.run_attention_cte_test(
            test_manager=test_manager,
            compiler_args=compiler_args,
            collector=collector,
            bool_dims={
                CAUSAL_MASK_DIM_NAME: causal_mask,
                TP_Q_DIM_NAME: tp_q,
                TP_OUT_DIM_NAME: tp_out,
                TP_K_DIM_NAME: tp_k,
                SINK_DIM_NAME: False,
            },
            bs=bs,
            bs_kv=bs,
            cache_softmax=False,
            cp_degree=None,
            d=d,
            dtype=dtype,
            seqlen_kv=seqlen_kv,
            seqlen_kv_prior=prior_len,
            seqlen_q=seqlen_q,
            sliding_window=0,
            softmax_scale=softmax_scale,
            cp_rank_id=None,
            use_cp=False,
            prior_used_len=prior_used_len,
            allow_vector_exp=allow_vector_exp,
        )

    # fmt: off
    attention_cte_fp32_out_unit_params = \
        "vnc_degree, bs, seqlen_kv, seqlen_q, prior_len, prior_used_len, d, cache_softmax, tp_out"
    attention_cte_fp32_out_unit_perms = [
        pytest.param(2, 1, 512, 512, None, None, 128, True, False, marks=pytest.mark.fast),
        pytest.param(2, 1, 512, 512, 256, 200, 128, False, True, marks=pytest.mark.fast),
    ]
    # fmt: on

    @pytest_parametrize(
        attention_cte_fp32_out_unit_params, attention_cte_fp32_out_unit_perms, abbrevs=_ATTN_CTE_ABBREVS
    )
    def test_attention_cte_fp32_out_unit(
        self,
        test_manager: Orchestrator,
        collector: IMetricsCollector,
        platform_target: Platforms,
        vnc_degree,
        bs,
        seqlen_kv,
        seqlen_q,
        prior_len,
        prior_used_len,
        d,
        cache_softmax,
        tp_out,
    ):
        """bf16 inputs with a float32 output, the form attention_bwd needs for training."""
        compiler_args = CompilerArgs(logical_nc_config=vnc_degree, platform_target=platform_target)
        self.run_attention_cte_test(
            test_manager=test_manager,
            compiler_args=compiler_args,
            collector=collector,
            bool_dims={
                CAUSAL_MASK_DIM_NAME: True,
                TP_Q_DIM_NAME: False,
                TP_OUT_DIM_NAME: tp_out,
                TP_K_DIM_NAME: False,
                SINK_DIM_NAME: False,
            },
            bs=bs,
            bs_kv=bs,
            cache_softmax=cache_softmax,
            cp_degree=None,
            d=d,
            dtype=nl.bfloat16,
            seqlen_kv=seqlen_kv,
            seqlen_kv_prior=prior_len,
            seqlen_q=seqlen_q,
            sliding_window=0,
            softmax_scale=1.0,
            cp_rank_id=None,
            use_cp=False,
            prior_used_len=prior_used_len,
            out_dtype=nl.float32,
        )

    # fmt: off
    attention_cte_no_cp_vnc_param_unit_params = \
        "vnc_degree, bs, seqlen_kv, seqlen_q, d, softmax_scale, dtype, causal_mask, tp_q, tp_out, sink, sliding_window, tpbSgCyclesSum"
    attention_cte_no_cp_vnc_param_unit_perms = [
        [2, 1, 8192, 8192, 64, 0.125, np.float32, False, True, False, False, 0, (520e6, None)],
        [2, 1, 8192, 4096, 64, 0.125, np.float32, False, True, False, False, 0, (296e6, None)],
        [2, 1, 4096, 8192, 64, 0.125, np.float32, False, True, False, False, 0, (313e6, None)],
        [2, 1, 8192, 32768, 64, 0.125, np.float32, False, True, False, False, 0, (187e7, None)],
        [2, 1, 8192, 8192, 64, 1.0, np.float32, True, True, False, False, 0, (343e6, None)],
        # dhead=128 configs for real-world usecases

        [2, 1, 8192, 8192, 128, 1.0, np.float32, True, True, False, False, 0, (352e6, None)],
        [2, 1, 8192, 8192, 128, 1.0, np.float32, True, False, False, False, 0, (363e6, None)],
        [2, 3, 8192, 8192, 128, 1.0, np.float32, True, False, False, False, 0, (903e6, None)],
        [2, 3, 8192, 8192, 128, 1.0, np.float32, False, False, False, False, 0, (149e7, None)],

        # [2, 1, 32768, 32768, 64, 0.125, np.float32, False, True, False, False, 0, (735e7, None)], # TODO: NKIFE-518
        # Same case as above but BF16
        [2, 1, 32768, 32768, 64, 1.0, nl.bfloat16, True, True, False, False, 0, (427e7, None)],
        # Batch > 1
        [2, 4, 8192, 2048, 64, 0.125, np.float32, False, True, False, False, 0, (560e6, None)],
        [2, 3, 2048, 1024, 128, 0.125, nl.bfloat16, False, False, False, False, 0, (115e6, None)],
        # Test if single core works
        [1, 3, 2048, 1024, 128, 0.125, nl.bfloat16, False, False, False, False, 0, (155e6, None)],
        # Config from Llama3 405B - key difference is tp_out = True. Not tested in other configs.
        [2, 3, 8192, 8192, 128, 1.0, nl.bfloat16, True, False, True, False, 0, (916e6, None)],
        [2, 2, 16*1024, 16*1024, 128, 1.0, nl.bfloat16, True, False, True, False, 0, (211e7, None)],
        [2, 2, 1024, 1024, 128, 1.0, nl.bfloat16, True, False, True, False, 0, (71e6, None)],
        [2, 2, 512, 512, 128, 1.0, nl.bfloat16, True, False, True, False, 0, (55e6, None)],
        # Llama3 70B 64 Q head with TP==64 + LNC2. So each LNC processes 1 Q head.
        [2, 1, 1024, 1024, 128, 1.0, nl.bfloat16, True, False, True, False, 0, (59e6, None)],
        [2, 1, 256, 256, 128, 1.0, nl.bfloat16, True, False, True, False, 0, (43e6, None)],
        [2, 1, 512, 512, 128, 1.0, nl.bfloat16, True, False, True, False, 0, (52e6, None)],
        # Smaller dhead
        [2, 2, 1024, 1024, 64, 1.0, nl.bfloat16, True, False, True, False, 0, (69e6, None)],
        # Long seqlen with TP out enabled
        # [2, 2, 32*1024, 32*1024, 128, 1.0, nl.bfloat16, True, False, True, False, 0, (765e7, None)], # TODO: NKIFE-518
        # Enable both TP settings
        [2, 2, 1024, 1024, 128, 1.0, nl.bfloat16, True, True, True, False, 0, (69e6, None)],
        # Vision encoder
        [2, 2, 577, 577, 88, 1.0, nl.bfloat16, False, True, False, False, 0, (56e6, None)],
        [2, 2, 577, 577, 88, 1.0, np.float32, False, True, False, False, 0, (56e6, None)],

        # Test TP-Q, packed load and q dtype =/!= load_dtype
        [2, 2, 729, 729, 128, 1.0, nl.bfloat16, True, True, True, False, 0, (60e6, None)],
        [2, 3, 729, 729, 128, 1.0, nl.bfloat16, True, True, True, False, 0, (82e6, None)],
        [2, 3, 729, 729, 128, 1.0, nl.float32, True, True, True, False, 0, (82e6, None)],

        # Liger, with sink, July 15, 2025
        [2, 3, 8192, 8192, 64, 1.0, nl.bfloat16, True, False, False, True, 0, (900e6, None)], # sink, no swa
        [2, 1, 10240, 10240, 64, 1.0, nl.bfloat16, True, False, False, True, 0, (495e6, None)], # sink, no swa, flash
        [2, 3, 8192, 8192, 64, 1.0, nl.bfloat16, False, False, False, True, 0, (145e7, None)],

        # SWA attention (with sink)
        [2, 1, 8192, 8192, 64, 1.0, nl.bfloat16, False, False, False, True, 0, (524e6, None)],
        [2, 1, 8192, 8192, 64, 1.0, nl.bfloat16, True, False, False, True, 0, (354e6, None)],
        [2, 1, 8192, 8192, 64, 1.0, nl.bfloat16, True, False, False, True, 128, (135e6, None)],

        # Liger TP8 perf configuration (with and without SWA)
        [2, 8, 10240, 10240, 64, 1.0, nl.bfloat16, True, False, True, True, 0, (336e7, 263e7)],
        [2, 8, 10240, 10240, 64, 1.0, nl.bfloat16, True, False, True, True, 128, (894e6, 770e6)],
        [2, 8, 10240, 10240, 64, 1.0, nl.bfloat16, True, True, True, True, 0, (338e7, 263e7)],
        [2, 8, 10240, 10240, 64, 1.0, nl.bfloat16, True, True, True, True, 128, (905e6, 770e6)],

        # Liger-like configuration length sweep test for lengths (only use 2 heads to minimize test time)
        [2, 2, 2048, 2048, 64, 1.0, nl.bfloat16, True, False, True, True, 0, (103e6, None)],
        [2, 2, 2048, 2048, 64, 1.0, nl.bfloat16, True, False, True, True, 128, (78e6, None)],
        [2, 2, 4096, 4096, 64, 1.0, nl.bfloat16, True, False, True, True, 0, (211e6, None)],
        [2, 2, 4096, 4096, 64, 1.0, nl.bfloat16, True, False, True, True, 128, (125e6, None)],
        [2, 2, 8192, 8192, 64, 1.0, nl.bfloat16, True, False, True, True, 0, (596e6, None)],
        [2, 2, 8192, 8192, 64, 1.0, nl.bfloat16, True, False, True, True, 128, (211e6, None)],
        [2, 2, 16384, 16384, 64, 1.0, nl.bfloat16, True, False, True, True, 0, (211e7, None)],
        [2, 2, 16384, 16384, 64, 1.0, nl.bfloat16, True, False, True, True, 128, (583e6, None)],
        # [2, 2, 32768, 32768, 64, 1.0, nl.bfloat16, True, False, True, True, 0, (None, None)], # TODO: NKIFE-518
        [2, 2, 32768, 32768, 64, 1.0, nl.bfloat16, True, False, True, True, 128, (156e7, None)],

        # d > 128 support
        # Gemma4 sliding: d=256, swa=1024
        [2, 2, 16384, 16384, 256, 1.0, nl.bfloat16, True, False, True, False, 1024, None],
        [2, 2, 8192, 8192, 256, 1.0, nl.bfloat16, True, False, False, True, 0, None],
        [2, 2, 12288, 12288, 256, 1.0, nl.bfloat16, True, False, True, True, 128, None],
        # Gemma4 sliding: d=256, swa=1024, varied seqlens
        [2, 2, 4096, 4096, 256, 1.0, nl.bfloat16, True, False, True, False, 1024, None],
        [2, 2, 6144, 6144, 256, 1.0, nl.bfloat16, True, False, False, True, 1024, None],
        # Gemma4 global: d=512, no swa, with sink
        [2, 2, 16384, 16384, 512, 1.0, nl.bfloat16, True, False, True, True, 0, None],
        [2, 2, 8192, 8192, 512, 1.0, nl.bfloat16, True, False, False, False, 0, None],
        # Qwen3.6: d=256, causal, no swa
        [2, 2, 16384, 16384, 256, 1.0, nl.bfloat16, True, False, False, False, 0, None],
        [2, 2, 9216, 9216, 256, 1.0, nl.bfloat16, True, False, True, False, 0, None],
        # d=512 + SWA
        [2, 2, 4096, 4096, 512, 1.0, nl.bfloat16, True, False, True, False, 1024, None],
        [2, 2, 4096, 4096, 512, 1.0, nl.bfloat16, True, False, False, True, 128, None],
    ]
    # fmt: on

    @pytest_parametrize(
        attention_cte_no_cp_vnc_param_unit_params, attention_cte_no_cp_vnc_param_unit_perms, abbrevs=_ATTN_CTE_ABBREVS
    )
    def test_attention_cte_no_cp_vnc_unit(
        self,
        test_manager: Orchestrator,
        collector: IMetricsCollector,
        platform_target: Platforms,
        vnc_degree,
        bs,
        seqlen_kv,
        seqlen_q,
        d,
        softmax_scale,
        dtype,
        causal_mask,
        tp_q,
        tp_out,
        sink,
        sliding_window,
        tpbSgCyclesSum,
    ):
        compiler_args = CompilerArgs(platform_target=platform_target)
        self.run_attention_cte_test(
            test_manager=test_manager,
            compiler_args=compiler_args,
            collector=collector,
            bool_dims={
                CAUSAL_MASK_DIM_NAME: causal_mask,
                TP_Q_DIM_NAME: tp_q,
                TP_OUT_DIM_NAME: tp_out,
                TP_K_DIM_NAME: False,
                SINK_DIM_NAME: sink,
            },
            bs=bs,
            bs_kv=bs,
            cache_softmax=False,
            cp_degree=None,
            d=d,
            dtype=dtype,
            seqlen_kv=seqlen_kv,
            seqlen_kv_prior=None,
            seqlen_q=seqlen_q,
            sliding_window=sliding_window,
            softmax_scale=softmax_scale,
            cp_rank_id=None,
            use_cp=False,
        )

    # fmt: off
    attention_cte_no_cp_vnc_gqa_unit_params = \
        "vnc_degree, bs, bs_kv, seqlen_kv, seqlen_q, prior_len, prior_used_len, d, softmax_scale, dtype, causal_mask, tp_q, tp_k, tp_out, sink, sliding_window, tpbSgCyclesSum"
    attention_cte_no_cp_vnc_gqa_unit_perms = [
        # test different values of vnc_degree, bs and bs_kv
        [2, 1, 1, 2048, 2048, 1024, 512, 128, 1.0, nl.bfloat16, False, False, False, True, False, 0, (104e6, None)],
        [2, 2, 1, 2048, 2048, 1024, 512, 128, 1.0, nl.bfloat16, True, False, False, True, False, 0, (125e6, None)],
        [2, 2, 2, 2048, 2048, 1024, 512, 128, 1.0, nl.bfloat16, True, False, False, True, False, 0, (126e6, None)],
        [2, 9, 3, 2048, 2048, None, None, 128, 1.0, nl.bfloat16, True, False, False, True, False, 0, (332e6, None)],
        [2, 5, 1, 2048, 2048, 1024, 512, 128, 1.0, nl.bfloat16, True, False, False, True, False, 0, (259e6, None)],
        [2, 5, 1, 2048, 2048, 1024, 512, 128, 1.0, nl.bfloat16, False, False, False, True, False, 0, (316e6, None)],
        [1, 9, 3, 2048, 2048, 1024, 512, 128, 1.0, nl.bfloat16, True, False, False, True, False, 0, (777e6, None)],
        [1, 4, 2, 2048, 2048, 1024, 512, 128, 1.0, nl.bfloat16, False, False, False, True, False, 0, (440e6, None)],
        [1, 1, 1, 2048, 2048, 1024, 512, 128, 1.0, nl.bfloat16, False, False, False, True, False, 0, (130e6, None)],

        # play with tp_q/k/out
        [2, 9, 3, 2048, 2048, 1024, 512, 128, 1.0, nl.bfloat16, True, False, False, True, False, 0, (431e6, None)],
        [2, 9, 3, 2048, 2048, 1024, 512, 128, 1.0, nl.bfloat16, True, False, True, True, False, 0, (465e6, None)],
        [2, 9, 3, 2048, 2048, 1024, 512, 128, 1.0, nl.bfloat16, True, True, False, True, False, 0, (448e6, None)],

        # Liger TP8 configuration (with and without SWA)
        [2, 8, 1, 10240, 10240, None, None, 64, 1.0, nl.bfloat16, True, True, True, True, True, 0, (344e7, 282e7)],
        [2, 8, 1, 10240, 10240, None, None, 64, 1.0, nl.bfloat16, True, True, True, True, True, 128, (963e6, 795e6)],
        [2, 8, 1, 10240, 10240, None, None, 64, 1.0, np.float32, True, True, True, True, True, 0, (None, None)],
        [2, 8, 1, 10240, 10240, None, None, 64, 1.0, np.float32, True, True, True, True, True, 128, (None, None)],
        # [2, 8, 1, 16384, 16384, None, None, 64, 1.0, nl.bfloat16, True, True, True, True, True, 0, (None, None)], # TODO: NKIFE-518
        [2, 8, 1, 16384, 16384, None, None, 64, 1.0, nl.bfloat16, True, True, True, True, True, 128, (224e7, None)],
        [2, 8, 1, 4096, 4096, 2048, 2048-45, 64, 1.0, nl.bfloat16, True, False, False, True, True, 0, (118e7, None)],
        [2, 8, 1, 8192, 8192, 4096, 4096-512, 64, 1.0, nl.bfloat16, True, False, True, True, True, 0, (448e7, None)],
        [2, 8, 1, 4096, 4096, 2048, 2048-513, 64, 1.0, nl.bfloat16, True, False, False, True, True, 128, (735e6, None)],
        [2, 8, 1, 6144, 6144, 512, 400, 64, 1.0, nl.bfloat16, True, False, False, True, True, 128, (751e6, None)],
        [2, 8, 1, 8192, 8192, 128, 100, 64, 1.0, nl.bfloat16, True, False, True, True, True, 128, (105e7, None)],

        # d > 128 support (GQA)
        # Gemma4 sliding: GQA=2 (32/16), d=256
        [2, 4, 2, 6144, 6144, None, None, 192, 1.0, nl.bfloat16, True, False, False, False, False, 0, None],
        [2, 8, 1, 16384, 16384, None, None, 256, 1.0, nl.bfloat16, True, False, False, True, False, 0, None],
        # Gemma4 global: GQA=8 (32/4), d=512, with sink
        [2, 8, 1, 12288, 12288, None, None, 256, 1.0, nl.bfloat16, True, True, True, True, True, 0, None],
        # Qwen3.6: GQA=8 (16/2), d=256, SWA
        [2, 8, 1, 8192, 8192, 512, 400, 256, 1.0, nl.bfloat16, True, False, False, True, True, 128, None],
        [2, 4, 1, 16384, 16384, None, None, 512, 1.0, nl.bfloat16, True, False, False, False, False, 0, None],
        [2, 8, 1, 9216, 9216, None, None, 512, 1.0, nl.bfloat16, True, False, False, True, False, 0, None],
    ]
    # fmt: on

    @pytest_parametrize(
        attention_cte_no_cp_vnc_gqa_unit_params, attention_cte_no_cp_vnc_gqa_unit_perms, abbrevs=_ATTN_CTE_ABBREVS
    )
    def test_attention_cte_no_cp_vnc_gqa_unit(
        self,
        test_manager: Orchestrator,
        collector: IMetricsCollector,
        platform_target: Platforms,
        vnc_degree,
        bs,
        bs_kv,
        seqlen_kv,
        seqlen_q,
        prior_len,
        prior_used_len,
        d,
        softmax_scale,
        dtype,
        causal_mask,
        tp_q,
        tp_k,
        tp_out,
        sink,
        sliding_window,
        tpbSgCyclesSum,
    ):
        compiler_args = CompilerArgs(logical_nc_config=vnc_degree, platform_target=platform_target)
        self.run_attention_cte_test(
            test_manager=test_manager,
            compiler_args=compiler_args,
            collector=collector,
            bool_dims={
                CAUSAL_MASK_DIM_NAME: causal_mask,
                TP_Q_DIM_NAME: tp_q,
                TP_OUT_DIM_NAME: tp_out,
                TP_K_DIM_NAME: tp_k,
                SINK_DIM_NAME: sink,
            },
            bs=bs,
            bs_kv=bs_kv,
            cache_softmax=False,
            cp_degree=None,
            d=d,
            dtype=dtype,
            seqlen_kv=seqlen_kv,
            seqlen_kv_prior=prior_len,
            seqlen_q=seqlen_q,
            sliding_window=sliding_window,
            softmax_scale=softmax_scale,
            cp_rank_id=None,
            use_cp=False,
            prior_used_len=prior_used_len,
        )

    # fmt: off
    attention_cte_no_cp_vnc_barameter_params = \
        "vnc_degree, bs, bs_kv, seqlen_kv, seqlen_q, prior_len, prior_used_len, d, softmax_scale, dtype, causal_mask, tp_q, tp_k, tp_out, sink, sliding_window, tpbSgCyclesSum"
    attention_cte_no_cp_vnc_barometer_perms = [
        [1, 3, 1, 12345, 12345, None, None, 127, 1.0, nl.bfloat16, True, True, True, False, True, 128, (140e7, None)],
        [2, 3, 1, 12345, 12345, 1233, 412, 127, 1.0, nl.float32, True, False, True, True, True, 128, (117e7, None)],
        [2, 3, 1, 12345, 12345, 1233, 412, 127, 1.0, nl.bfloat16, True, True, False, True, True, 1024, (133e7, None)],
        [2, 3, 1, 12345, 12345, 1233, 412, 127, 1.0, nl.bfloat16, False, False, False, False, False, 0, (367e7, None)],
        [2, 3, 1, 12345, 12345, 1233, 412, 127, 1.0, nl.bfloat16, True, True, True, True, True, 0, (241e7, None)],
        [2, 8, 4, 16384, 16384, None, None, 64, 0.125, nl.bfloat16, True, True, True, True, True, 0, (856e7, None)],
        [2, 3, 3, 24576, 24576, 123, 0, 128, 1.0, nl.bfloat16, True, True, True, True, False, 23, (221e7, None)],
        [2, 2, 2, 10240, 10240, None, None, 128, 1.0, nl.float32, False, True, True, True, False, 0, None],

        # d > 128 support (barometer)
        [2, 3, 1, 6144, 6144, None, None, 192, 1.0, nl.bfloat16, True, False, False, False, False, 0, None],
        [2, 3, 1, 16384, 16384, None, None, 256, 1.0, nl.bfloat16, True, True, True, True, False, 0, None],
        [2, 3, 1, 12288, 12288, 1024, 512, 256, 1.0, nl.bfloat16, True, False, False, True, False, 0, None],
        [2, 3, 1, 9216, 9216, None, None, 256, 1.0, nl.bfloat16, True, False, False, True, True, 1024, None],
        [1, 3, 1, 8192, 8192, None, None, 512, 1.0, nl.bfloat16, True, False, False, False, False, 0, None],
        [2, 3, 1, 16384, 16384, None, None, 512, 1.0, nl.bfloat16, True, False, False, True, False, 0, None],
    ]
    # fmt: on

    @pytest_parametrize(
        attention_cte_no_cp_vnc_barameter_params, attention_cte_no_cp_vnc_barometer_perms, abbrevs=_ATTN_CTE_ABBREVS
    )
    def test_attention_cte_no_cp_vnc_barometer_unit(
        self,
        test_manager: Orchestrator,
        collector: IMetricsCollector,
        platform_target: Platforms,
        vnc_degree,
        bs,
        bs_kv,
        seqlen_kv,
        seqlen_q,
        prior_len,
        prior_used_len,
        d,
        softmax_scale,
        dtype,
        causal_mask,
        tp_q,
        tp_k,
        tp_out,
        sink,
        sliding_window,
        tpbSgCyclesSum,
    ):
        compiler_args = CompilerArgs(logical_nc_config=vnc_degree, platform_target=platform_target)
        self.run_attention_cte_test(
            test_manager=test_manager,
            compiler_args=compiler_args,
            collector=collector,
            bool_dims={
                CAUSAL_MASK_DIM_NAME: causal_mask,
                TP_Q_DIM_NAME: tp_q,
                TP_OUT_DIM_NAME: tp_out,
                TP_K_DIM_NAME: tp_k,
                SINK_DIM_NAME: sink,
            },
            bs=bs,
            bs_kv=bs_kv,
            cache_softmax=False,
            cp_degree=None,
            d=d,
            dtype=dtype,
            seqlen_kv=seqlen_kv,
            seqlen_kv_prior=prior_len,
            seqlen_q=seqlen_q,
            sliding_window=sliding_window,
            softmax_scale=softmax_scale,
            cp_rank_id=None,
            use_cp=False,
            prior_used_len=prior_used_len,
        )

    # fmt: off
    attention_cte_cp_apc_klr_params = \
        "bs, q_seqlen_partial, kv_seqlen, kv_seqlen_prior, kv_prior_used_len, d, softmax_scale, dtype, tp_q, tp_k, tp_out, cp_rank_id, cp_degree, sink, sliding_window, qor"
    attention_cte_cp_apc_klr_perms = [
        # 4-512-1024 (prior 512)
        [4, 512, 1024, 512, 256, 128, 1.0, nl.bfloat16, True, False, False, 0, 2, False, 0, 87e6],
        [4, 512, 1024, 512, 256, 128, 1.0, nl.bfloat16, True, False, False, 1, 2, False, 0, 87e6],
        # 3-512-8192 (prior 2047, different tp_q/tp_k/tp_out settings)
        [3, 512, 8192, 2047, 0, 128, 1.0, nl.bfloat16, True, False, False, 0, 16, False, 0, 278e6],
        [3, 512, 8192, 2047, 1024, 128, 1.0, nl.bfloat16, False, True, False, 6, 16, False, 0, 269e6],
        [3, 512, 8192, 2047, 2046, 128, 1.0, nl.bfloat16, True, False, True, 13, 16, False, 0, 276e6],

        # GPT-OSS, sliding window attention with attention sinks
        [3, 2048, 4096, 2000, 1950, 64, 1.0, nl.bfloat16, True, False, False, 0, 2, True, 0, 357e6],
        [3, 2048, 4096, 4096, 4096, 64, 1.0, nl.bfloat16, True, False, False, 0, 2, True, 256, 404e6],
        [1, 2048, 2048, 1024, 0, 64, 1.0, nl.bfloat16, True, False, False, 0, 1, True, 512, 111e6],
        [3, 2048, 4096, 450, 1, 64, 1.0, nl.bfloat16, True, True, True, 0, 2, True, 256, 278e6],
        [4, 640, 10240, 4096, 3500, 64, 1.0, nl.bfloat16, True, True, False, 13, 16, True, 0, 431e6],
        [4, 640, 10240, 2045, 234, 64, 1.0, nl.bfloat16, True, True, False, 13, 16, True, 128, 151e6],
        [10, 1024, 16384, 4096, 3244, 128, 1.0, nl.bfloat16, True, False, False, 12, 16, False, 0, 198e7],
        [10, 1024, 16384, 4096, 1244, 128, 1.0, nl.bfloat16, True, True, False, 12, 16, False, 128, 706e6],

        # d > 128 support
        [4, 512, 8192, 512, 256, 256, 1.0, nl.bfloat16, True, False, False, 0, 16, False, 0, None],
        [3, 1024, 16384, 2047, 1024, 256, 1.0, nl.bfloat16, True, False, True, 1, 16, False, 0, None],
        [3, 2048, 4096, 4096, 4096, 256, 1.0, nl.bfloat16, True, False, False, 0, 2, True, 1024, None],
    ]
    # fmt: on

    @pytest_parametrize(attention_cte_cp_apc_klr_params, attention_cte_cp_apc_klr_perms, abbrevs=_ATTN_CTE_ABBREVS)
    @pytest.mark.parametrize("cp_strided_q_slicing", [False, True])
    def test_attention_cte_cp_apc_klr_unit(
        self,
        test_manager: Orchestrator,
        collector: IMetricsCollector,
        platform_target: Platforms,
        bs,
        q_seqlen_partial,
        kv_seqlen,
        kv_seqlen_prior,
        kv_prior_used_len,
        d,
        softmax_scale,
        dtype,
        tp_q,
        tp_k,
        tp_out,
        cp_rank_id,
        cp_degree,
        sink,
        sliding_window,
        qor,
        cp_strided_q_slicing,
    ):
        compiler_args = CompilerArgs(platform_target=platform_target)
        self.run_attention_cte_test(
            test_manager=test_manager,
            compiler_args=compiler_args,
            collector=collector,
            bool_dims={
                CAUSAL_MASK_DIM_NAME: True,
                TP_Q_DIM_NAME: tp_q,
                TP_OUT_DIM_NAME: tp_out,
                TP_K_DIM_NAME: tp_k,
                SINK_DIM_NAME: sink,
            },
            bs=bs,
            bs_kv=bs,
            cache_softmax=False,
            cp_degree=cp_degree,
            d=d,
            dtype=dtype,
            seqlen_kv=kv_seqlen,
            seqlen_kv_prior=kv_seqlen_prior,
            prior_used_len=kv_prior_used_len,
            seqlen_q=q_seqlen_partial,
            sliding_window=sliding_window,
            softmax_scale=softmax_scale,
            cp_rank_id=cp_rank_id,
            use_cp=True,
            cp_strided_q_slicing=cp_strided_q_slicing,
        )

    # fmt: off
    attention_cte_cp_bk_klr_params = \
        "bs, q_seqlen_partial, kv_seqlen, d, softmax_scale, dtype, tp_q, tp_k, tp_out, cp_rank_id, cp_degree, sink, sliding_window, qor"
    attention_cte_cp_bk_klr_perms = [
        # 4-512-1024
        [4, 512, 1024, 128, 1.0, nl.bfloat16, True, False, False, 0, 2, False, 0, 77e6],
        [4, 512, 1024, 128, 1.0, nl.bfloat16, True, False, False, 1, 2, False, 0, 77e6],
        # 4-512-4096
        [4, 512, 4096, 128, 1.0, nl.bfloat16, True, False, False, 0, 8, False, 0, 147e6],
        [4, 512, 4096, 128, 1.0, nl.bfloat16, True, False, False, 7, 8, False, 0, 147e6],
        # 4-256-4096
        [8, 256, 4096, 128, 1.0, nl.float32, True, False, True, 3, 16, False, 0, 200e6],
        # 10-512-8192
        [10, 512, 8192, 128, 1.0, nl.bfloat16, True, False, False, 6, 16, False, 0, 530e6],
        [10, 512, 8192, 128, 1.0, nl.bfloat16, True, False, False, 13, 16, False, 0, 530e6],
        # 10-640-10k
        [10, 640, 10240, 128, 1.0, nl.bfloat16, True, False, False, 4, 16, False, 0, 725e6],
        [10, 640, 10240, 128, 1.0, nl.bfloat16, True, False, False, 11, 16, False, 0, 725e6],
        # 10-1024-16k
        [10, 1024, 16384, 128, 1.0, nl.bfloat16, True, False, False, 12, 16, False, 0, 155e7],
        # 10-2048-32k
        [10, 2048, 32768, 128, 1.0, nl.bfloat16, True, False, False, 12, 16, False, 0, 527e7],
        # 10-8192-128k
        # [10, 8192, 131072, 128, 1.0, nl.bfloat16, True, False, False, 12, 16, False, 0, None], #TODO: trace time support
        # Odd batch size
        [3, 512, 8192, 128, 1.0, nl.bfloat16, True, False, False, 13, 16, False, 0, 233e6],

        # Liger, sliding window attention with attention sinks
        [4, 640, 10240, 64, 1.0, nl.bfloat16, True, False, False, 15, 16, True, 0, 306e6], # perf ref, no swa
        [4, 640, 10240, 64, 1.0, nl.bfloat16, True, False, False, 1, 16, True, 128, 92e6],
        [4, 640, 10240, 64, 1.0, nl.bfloat16, True, False, False, 13, 16, True, 128, 92e6],
        # Liger, sliding window attention with attention sinks with K in [bs, kv_seqlen, d] layout (tp_k in kernel)
        [4, 640, 10240, 64, 1.0, nl.bfloat16, True, True, False, 15, 16, True, 0, 298e6], # perf ref, no swa
        [4, 640, 10240, 64, 1.0, nl.bfloat16, True, True, False, 1, 16, True, 128, 105e6],
        [4, 640, 10240, 64, 1.0, nl.bfloat16, True, True, False, 13, 16, True, 128, 105e6],
        # Functional test for swa + sink
        [3, 2048, 4096, 64, 1.0, nl.bfloat16, True, False, False, 0, 2, True, 0, 263e6],
        [3, 2048, 4096, 64, 1.0, nl.bfloat16, True, False, False, 0, 2, True, 256, 212e6],
        [1, 2048, 2048, 64, 1.0, nl.bfloat16, True, False, False, 0, 1, True, 512, 95e6],
        # SWA + CP + tp_k, cp_strided_q_slicing=False variant -> dynamic-offset K load
        # (arcs 2597/2635/2637/2692/2694/2696); sliding_window=128 leaves partial final sub-transposes.
        [1, 512, 1024, 64, 1.0, nl.bfloat16, True, True, False, 0, 2, False, 128, None],

        # d > 128 support (CP without prefix caching)
        [4, 1024, 16384, 192, 1.0, nl.bfloat16, True, False, False, 0, 16, False, 0, None],
        [10, 640, 10240, 256, 1.0, nl.bfloat16, True, False, False, 4, 16, False, 0, None],
        [4, 512, 8192, 256, 1.0, nl.bfloat16, True, False, True, 3, 16, False, 0, None],
        [3, 2048, 4096, 256, 1.0, nl.bfloat16, True, False, False, 0, 2, True, 256, None],
        [10, 1024, 16384, 512, 1.0, nl.bfloat16, True, False, False, 12, 16, False, 0, None],
        [4, 640, 10240, 512, 1.0, nl.bfloat16, True, False, True, 4, 16, False, 0, None],
    ]
    # fmt: on

    @pytest_parametrize(attention_cte_cp_bk_klr_params, attention_cte_cp_bk_klr_perms, abbrevs=_ATTN_CTE_ABBREVS)
    @pytest.mark.parametrize("cp_strided_q_slicing", [False, True])
    def test_attention_cte_cp_bk_klr_unit(
        self,
        test_manager: Orchestrator,
        collector: IMetricsCollector,
        platform_target: Platforms,
        bs,
        q_seqlen_partial,
        kv_seqlen,
        d,
        softmax_scale,
        dtype,
        tp_q,
        tp_k,
        tp_out,
        cp_rank_id,
        cp_degree,
        sink,
        sliding_window,
        qor,
        cp_strided_q_slicing,
    ):
        compiler_args = CompilerArgs(platform_target=platform_target)
        self.run_attention_cte_test(
            test_manager=test_manager,
            compiler_args=compiler_args,
            collector=collector,
            bool_dims={
                CAUSAL_MASK_DIM_NAME: True,
                TP_Q_DIM_NAME: tp_q,
                TP_OUT_DIM_NAME: tp_out,
                TP_K_DIM_NAME: tp_k,
                SINK_DIM_NAME: sink,
            },
            bs=bs,
            bs_kv=bs,
            cache_softmax=False,
            cp_degree=cp_degree,
            d=d,
            dtype=dtype,
            seqlen_kv=kv_seqlen,
            seqlen_kv_prior=None,
            seqlen_q=q_seqlen_partial,
            sliding_window=sliding_window,
            softmax_scale=softmax_scale,
            cp_rank_id=cp_rank_id,
            use_cp=True,
            cp_strided_q_slicing=cp_strided_q_slicing,
        )

    # fmt: off
    attention_cte_cp_gqa_klr_params = \
        "bs, bs_kv, q_seqlen_partial, kv_seqlen, kv_seqlen_prior, kv_prior_used_len, d, softmax_scale, dtype, tp_q, tp_k, tp_out, cp_rank_id, cp_degree, sink, sliding_window, qor"
    attention_cte_cp_gqa_klr_perms = [
        # 512-1024 (prior 512)
        [1, 1, 512, 1024, 512, 256, 128, 1.0, nl.bfloat16, True, False, False, 0, 2, False, 0, 60e6],
        [2, 1, 512, 1024, 512, 256, 128, 1.0, nl.bfloat16, True, False, False, 1, 2, False, 0, 62e6],
        [2, 2, 512, 1024, 512, 256, 128, 1.0, nl.bfloat16, True, False, False, 1, 2, False, 0, 62e6],
        [9, 3, 512, 1024, 512, 256, 128, 1.0, nl.bfloat16, True, False, False, 0, 2, False, 0, 176e6],
        [5, 1, 512, 1024, 512, 256, 128, 1.0, nl.bfloat16, True, False, False, 1, 2, False, 0, 117e6],

        # 512-8192 (prior 2047, different tp_q/tp_k/tp_out settings)
        [9, 3, 512, 8192, 2047, 1024, 128, 1.0, nl.bfloat16, True, False, False, 0, 16, False, 0, 660e6],
        [9, 3, 512, 8192, None, None, 128, 1.0, nl.bfloat16, True, False, False, 12, 16, False, 0, 529e6],
        [9, 3, 512, 8192, 2047, 1024, 128, 1.0, nl.bfloat16, True, True, False, 4, 16, False, 0, 615e6],
        [9, 3, 512, 8192, 2047, 1024, 128, 1.0, nl.bfloat16, True, True, True, 6, 16, False, 0, 599e6],
        [9, 3, 512, 8192, 2047, 1024, 128, 1.0, nl.bfloat16, True, True, True, 7, 16, True, 0, None],
        [9, 3, 512, 8192, 2047, 1024, 128, 1.0, nl.bfloat16, True, True, True, 10, 16, True, 128, None],
        [9, 3, 512, 8192, 2047, 1024, 128, 1.0, nl.float32, True, True, True, 7, 16, True, 0, None],
        [9, 3, 512, 8192, 2047, 1024, 128, 1.0, nl.float32, True, True, True, 10, 16, True, 128, None],

        # GPT-OSS, sliding window attention with attention sinks
        [16, 2, 1024, 16384, 4096, 3244, 128, 1.0, nl.bfloat16, True, False, False, 12, 16, False, 0, 315e7],
        [16, 2, 1024, 16384, 4096, 3244, 128, 1.0, nl.bfloat16, True, False, False, 12, 16, False, 128, 942e6],

        # perf reference from non-GQA mode, with and without SWA
        [4, 1, 640, 10240, None, None, 64, 1.0, nl.bfloat16, True, True, False, 15, 16, True, 0, 298e6],
        [4, 1, 640, 10240, None, None, 64, 1.0, nl.bfloat16, True, True, False, 11, 16, True, 128, 106e6],

        # d > 128 support (CP + GQA)
        # Gemma4 GQA=2, d=256
        [4, 2, 512, 8192, 512, 256, 192, 1.0, nl.bfloat16, True, False, False, 0, 16, False, 0, None],
        [9, 3, 1024, 16384, 2047, 1024, 256, 1.0, nl.bfloat16, True, False, False, 6, 16, False, 0, None],
        # Qwen3.6 GQA=8, d=256
        [8, 1, 640, 10240, None, None, 256, 1.0, nl.bfloat16, True, False, True, 4, 16, False, 0, None],
        [4, 1, 1024, 16384, None, None, 256, 1.0, nl.bfloat16, True, False, False, 11, 16, True, 128, None],
        # Gemma4 global GQA=8, d=512
        [8, 1, 512, 8192, None, None, 512, 1.0, nl.bfloat16, True, False, False, 0, 16, False, 0, None],
        [9, 3, 1024, 16384, 2047, 1024, 512, 1.0, nl.bfloat16, True, False, True, 4, 16, False, 0, None],
    ]
    # fmt: on

    @pytest_parametrize(attention_cte_cp_gqa_klr_params, attention_cte_cp_gqa_klr_perms, abbrevs=_ATTN_CTE_ABBREVS)
    @pytest.mark.parametrize("cp_strided_q_slicing", [False, True])
    def test_attention_cte_cp_gqa_klr_unit(
        self,
        test_manager: Orchestrator,
        collector: IMetricsCollector,
        platform_target: Platforms,
        bs,
        bs_kv,
        q_seqlen_partial,
        kv_seqlen,
        kv_seqlen_prior,
        kv_prior_used_len,
        d,
        softmax_scale,
        dtype,
        tp_q,
        tp_k,
        tp_out,
        cp_rank_id,
        cp_degree,
        sink,
        sliding_window,
        qor,
        cp_strided_q_slicing,
    ):
        compiler_args = CompilerArgs(platform_target=platform_target)
        self.run_attention_cte_test(
            test_manager=test_manager,
            compiler_args=compiler_args,
            collector=collector,
            bool_dims={
                CAUSAL_MASK_DIM_NAME: True,
                TP_Q_DIM_NAME: tp_q,
                TP_OUT_DIM_NAME: tp_out,
                TP_K_DIM_NAME: tp_k,
                SINK_DIM_NAME: sink,
            },
            bs=bs,
            bs_kv=bs_kv,
            cache_softmax=False,
            cp_degree=cp_degree,
            d=d,
            dtype=dtype,
            seqlen_kv=kv_seqlen,
            seqlen_kv_prior=kv_seqlen_prior,
            prior_used_len=kv_prior_used_len,
            seqlen_q=q_seqlen_partial,
            sliding_window=sliding_window,
            softmax_scale=softmax_scale,
            cp_rank_id=cp_rank_id,
            use_cp=True,
            cp_strided_q_slicing=cp_strided_q_slicing,
        )

    # fmt: off
    attention_cte_cp_barometer_klr_params = \
        "bs, bs_kv, q_seqlen_partial, kv_seqlen, kv_seqlen_prior, kv_prior_used_len, d, softmax_scale, dtype, tp_q, tp_k, tp_out, cp_rank_id, cp_degree, sink, sliding_window, qor"
    attention_cte_cp_barometer_klr_perms = [
        [2, 1, 729, 14580, None, None, 64, 1.0, nl.float32, True, True, True, 19, 20, True, 0, 319e6],
        pytest.param(3, 3, 729, 14580, 123, 1, 127, 1.0, nl.bfloat16, True, False, True, 1, 20, True, 0, 462e6, marks=pytest.mark.fast),
        [4, 1, 640, 10240, None, None, 128, 1.0, nl.bfloat16, True, True, True, 7, 16, False, 128, 104e6],
        [4, 1, 640, 10240, 2044, 123, 128, 1.0, nl.bfloat16, True, True, True, 5, 16, True, 121, 159e6],
        [4, 2, 640, 10240, 1245, 142, 64, 1.0, nl.bfloat16, False, False, False, 11, 16, False, 1024, 155e6],

        # d > 128 support (CP barometer)
        [4, 1, 1024, 16384, None, None, 192, 1.0, nl.bfloat16, True, False, False, 4, 16, False, 0, None],
        [4, 1, 640, 10240, 512, 256, 256, 1.0, nl.bfloat16, True, False, False, 1, 16, False, 0, None],
        [10, 1, 1024, 16384, None, None, 256, 1.0, nl.bfloat16, True, False, True, 12, 16, False, 0, None],
        [3, 1, 2048, 6144, None, None, 256, 1.0, nl.bfloat16, True, False, False, 0, 2, True, 1024, None],
        [4, 1, 640, 10240, None, None, 512, 1.0, nl.bfloat16, True, False, False, 4, 16, False, 0, None],
        [10, 1, 1024, 16384, 1024, 512, 512, 1.0, nl.bfloat16, True, False, True, 12, 16, False, 0, None],
    ]
    # fmt: on

    @pytest_parametrize(
        attention_cte_cp_barometer_klr_params, attention_cte_cp_barometer_klr_perms, abbrevs=_ATTN_CTE_ABBREVS
    )
    @pytest.mark.parametrize("cp_strided_q_slicing", [False, True])
    def test_attention_cte_cp_barometer_klr_unit(
        self,
        test_manager: Orchestrator,
        collector: IMetricsCollector,
        platform_target: Platforms,
        bs,
        bs_kv,
        q_seqlen_partial,
        kv_seqlen,
        kv_seqlen_prior,
        kv_prior_used_len,
        d,
        softmax_scale,
        dtype,
        tp_q,
        tp_k,
        tp_out,
        cp_rank_id,
        cp_degree,
        sink,
        sliding_window,
        qor,
        cp_strided_q_slicing,
    ):
        compiler_args = CompilerArgs(platform_target=platform_target)
        self.run_attention_cte_test(
            test_manager=test_manager,
            compiler_args=compiler_args,
            collector=collector,
            bool_dims={
                CAUSAL_MASK_DIM_NAME: True,
                TP_Q_DIM_NAME: tp_q,
                TP_OUT_DIM_NAME: tp_out,
                TP_K_DIM_NAME: tp_k,
                SINK_DIM_NAME: sink,
            },
            bs=bs,
            bs_kv=bs_kv,
            cache_softmax=False,
            cp_degree=cp_degree,
            d=d,
            dtype=dtype,
            seqlen_kv=kv_seqlen,
            seqlen_kv_prior=kv_seqlen_prior,
            prior_used_len=kv_prior_used_len,
            seqlen_q=q_seqlen_partial,
            sliding_window=sliding_window,
            softmax_scale=softmax_scale,
            cp_rank_id=cp_rank_id,
            use_cp=True,
            cp_strided_q_slicing=cp_strided_q_slicing,
        )

    @staticmethod
    def sweep_attention_cte_config(sliding_window=False, prefix_caching=False, context_parallel=False):
        """
        Returns BoundedRange objects for attention_cte parameters.
        Use with @pytest.mark.coverage_parametrize and filter_attention_cte_combinations.
        """
        config = {}

        # Core parameters
        config[BATCH_DIM_NAME] = BoundedRange(
            np.random.choice(range(1, _MAX_BS + 1), size=2, replace=False), boundary_values=[]
        )
        config[GQA_FACTOR_DIM_NAME] = BoundedRange(
            np.random.choice(range(1, _MAX_BS + 1), size=2, replace=False), boundary_values=[]
        )
        config[D_DIM_NAME] = BoundedRange(np.random.choice(range(1, _MAX_HEAD_DIM + 1), size=2), boundary_values=[])
        config[SEQLEN_KV_DIM_NAME] = BoundedRange(
            np.random.choice(range(1, _MAX_SEQLEN + 1), size=4), boundary_values=[]
        )

        # Bool dims
        config[TP_Q_DIM_NAME] = BoundedRange([0, 1], boundary_values=[])
        config[TP_K_DIM_NAME] = BoundedRange([0, 1], boundary_values=[])
        config[TP_OUT_DIM_NAME] = BoundedRange([0, 1], boundary_values=[])
        config[SINK_DIM_NAME] = BoundedRange([0, 1], boundary_values=[])

        # Dtype (0=bfloat16, 1=float16, 2=float32)
        config[DTYPE_DIM_NAME] = BoundedRange([0, 1, 2], boundary_values=[])

        # Causal mask depends on context_parallel/sliding_window
        if not (context_parallel or sliding_window):
            config[CAUSAL_MASK_DIM_NAME] = BoundedRange([0, 1], boundary_values=[])
        else:
            config[CAUSAL_MASK_DIM_NAME] = BoundedRange([1], boundary_values=[])

        # Context parallel or regular seqlen_q
        if context_parallel:
            config[CP_DEGREE_DIM_NAME] = BoundedRange(
                [
                    2**n
                    for n in filter(
                        lambda n: _MIN_GLOBAL_CP_DEGREE <= 2**n <= _MAX_GLOBAL_CP_DEGREE,
                        range(_MIN_GLOBAL_CP_DEGREE - 1, _MAX_GLOBAL_CP_DEGREE),
                    )
                ],
                boundary_values=[],
            )
            config[CP_STRIDED_Q_DIM_NAME] = BoundedRange([0, 1], boundary_values=[])
        else:
            config[SEQLEN_Q_DIM_NAME] = BoundedRange(
                np.random.choice(range(1, _MAX_SEQLEN + 1), size=4, replace=False), boundary_values=[]
            )

        # Optional features
        if sliding_window:
            config[SLIDING_WINDOW_DIM_NAME] = BoundedRange(
                np.random.choice(_MAX_SEQLEN + 1, size=4), boundary_values=[]
            )

        if prefix_caching:
            config[SEQLEN_KV_PRIOR_DIM_NAME] = BoundedRange(
                np.random.choice(range(1, _MAX_SEQLEN + 1), size=4), boundary_values=[]
            )

        return config

    # Global state for reproducible random sampling
    _max_tests: int | None = None
    _sample_seed: int = 42
    _sample_rate: float = 1.0

    @classmethod
    def set_test_limit(cls, max_tests=None, seed=42):
        """Set maximum number of test combinations to run with reproducible sampling.

        Args:
            max_tests: Maximum number of tests to run (None for unlimited)
            seed: Random seed for reproducible sampling

        Example:
            # Limit to 100 tests with reproducible sampling
            TestRangedAttentionCTEKernels.set_test_limit(max_tests=100, seed=42)
        """
        cls._max_tests = max_tests
        cls._sample_seed = seed
        # Estimate sample rate (rough heuristic: ~10k valid combinations with pairs coverage)
        if max_tests:
            cls._sample_rate = min(1.0, max_tests / 10000.0)

    def filter_attention_cte_combinations(
        bs,
        gqa,
        d,
        s_kv,
        tp_q,
        tp_k,
        tp_out,
        sink,
        dtype,
        causal,
        s_q=None,
        cp_deg=None,
        cp_strided=None,
        sw=None,
        s_kv_prior=None,
    ):
        """Filter invalid parameter combinations for attention_cte tests with reproducible random sampling."""
        # GQA factor validation
        if gqa == 0 or gqa > _MAX_BS:
            return FilterResult.REDUNDANT

        # Batch size must be divisible by GQA factor for GQA case
        if gqa > 1 and bs % gqa != 0:
            return FilterResult.REDUNDANT

        # Determine actual seqlen_q
        if cp_deg:
            actual_seqlen_q = s_kv // cp_deg
        elif s_q:
            actual_seqlen_q = s_q
        else:
            actual_seqlen_q = s_kv

        # Sequence length validation
        if actual_seqlen_q > _MAX_SEQLEN or s_kv > _MAX_SEQLEN:
            return FilterResult.INVALID

        # Reproducible random sampling
        sample_rate = TestRangedAttentionCTEKernels._sample_rate
        if sample_rate < 1.0:
            import hashlib

            # Create deterministic hash from all parameters
            param_str = f"{bs}_{gqa}_{d}_{s_kv}_{tp_q}_{tp_k}_{tp_out}_{sink}_{dtype}_{causal}_{s_q}_{cp_deg}_{cp_strided}_{sw}_{s_kv_prior}"
            seed = TestRangedAttentionCTEKernels._sample_seed
            hash_val = int(hashlib.md5(f"{seed}_{param_str}".encode()).hexdigest(), 16)

            # Use hash to decide if we keep this combination
            threshold = int(sample_rate * 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF)
            if hash_val > threshold:
                return FilterResult.REDUNDANT

        return FilterResult.VALID

    @staticmethod
    def make_limited_filter(max_samples=20, seed=42):
        """Create a filter function that limits to max_samples using reproducible random sampling."""

        def limited_filter(
            bs,
            gqa,
            d,
            s_kv,
            tp_q,
            tp_k,
            tp_out,
            sink,
            dtype,
            causal,
            s_q=None,
            cp_deg=None,
            cp_strided=None,
            sw=None,
            s_kv_prior=None,
        ):
            # First apply standard validation
            result = TestRangedAttentionCTEKernels.filter_attention_cte_combinations(
                bs, gqa, d, s_kv, tp_q, tp_k, tp_out, sink, dtype, causal, s_q, cp_deg, cp_strided, sw, s_kv_prior
            )
            if result != FilterResult.VALID:
                return result

            # Then apply sampling
            import hashlib

            param_str = f"{bs}_{gqa}_{d}_{s_kv}_{tp_q}_{tp_k}_{tp_out}_{sink}_{dtype}_{causal}_{s_q}_{cp_deg}_{cp_strided}_{sw}_{s_kv_prior}"
            hash_val = int(hashlib.md5(f"{seed}_{param_str}".encode()).hexdigest(), 16)

            # Keep approximately max_samples out of every 10000 valid combinations
            sample_rate = max_samples / 10000.0
            threshold = int(sample_rate * 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF)
            if hash_val > threshold:
                return FilterResult.REDUNDANT

            return FilterResult.VALID

        return limited_filter

    @pytest.mark.coverage_parametrize(
        **sweep_attention_cte_config(),
        filter=lambda *args, **kwargs: TestRangedAttentionCTEKernels.make_limited_filter(max_samples=20, seed=1)(
            *args, **kwargs
        ),
        coverage="pairs",
    )
    @pytest.mark.parametrize("softmax_scale", [0.125, 1.0])
    def test_ranged_attn_cte_sweep_nocp(
        self,
        test_manager: Orchestrator,
        collector: IMetricsCollector,
        platform_target: Platforms,
        softmax_scale,
        bs,
        gqa,
        d,
        s_kv,
        s_q,
        tp_q,
        tp_k,
        tp_out,
        sink,
        dtype,
        causal,
        is_negative_test_case,
    ):
        if is_negative_test_case:
            pytest.skip("Negative test cases not implemented")

        # Map dtype index to actual dtype
        dtype_map = {0: nl.bfloat16, 1: np.float16, 2: np.float32}
        dtype = dtype_map[dtype]

        # Calculate bs_kv based on GQA factor
        bs_kv = bs // gqa if bs % gqa == 0 else bs

        compiler_args = CompilerArgs(platform_target=platform_target)

        self.run_attention_cte_test(
            test_manager=test_manager,
            compiler_args=compiler_args,
            collector=collector,
            bool_dims={
                CAUSAL_MASK_DIM_NAME: bool(causal),
                TP_Q_DIM_NAME: bool(tp_q),
                TP_OUT_DIM_NAME: bool(tp_out),
                TP_K_DIM_NAME: bool(tp_k),
                SINK_DIM_NAME: bool(sink),
            },
            bs=bs,
            bs_kv=bs_kv,
            cache_softmax=False,
            cp_degree=None,
            d=d,
            dtype=dtype,
            seqlen_kv=s_kv,
            seqlen_kv_prior=None,
            seqlen_q=s_q,
            sliding_window=0,
            softmax_scale=softmax_scale,
            cp_rank_id=None,
            use_cp=False,
            cp_strided_q_slicing=False,
        )

    @pytest.mark.coverage_parametrize(
        **sweep_attention_cte_config(sliding_window=True),
        filter=lambda *args, **kwargs: TestRangedAttentionCTEKernels.make_limited_filter(max_samples=20, seed=2)(
            *args, **kwargs
        ),
        coverage="pairs",
    )
    def test_ranged_attn_cte_sweep_nocp_swa(
        self,
        test_manager: Orchestrator,
        collector: IMetricsCollector,
        platform_target: Platforms,
        bs,
        gqa,
        d,
        s_kv,
        s_q,
        tp_q,
        tp_k,
        tp_out,
        sink,
        dtype,
        causal,
        sw,
        is_negative_test_case,
    ):
        if is_negative_test_case:
            pytest.skip("Negative test cases not implemented")

        test_options = {
            BATCH_DIM_NAME: bs,
            GQA_FACTOR_DIM_NAME: gqa,
            D_DIM_NAME: d,
            SEQLEN_KV_DIM_NAME: s_kv,
            SEQLEN_Q_DIM_NAME: s_q,
            TP_Q_DIM_NAME: tp_q,
            TP_K_DIM_NAME: tp_k,
            TP_OUT_DIM_NAME: tp_out,
            SINK_DIM_NAME: sink,
            DTYPE_DIM_NAME: dtype,
            CAUSAL_MASK_DIM_NAME: causal,
            SLIDING_WINDOW_DIM_NAME: sw,
        }

        compiler_args = CompilerArgs(platform_target=platform_target)
        self.run_range_attention_cte_test(
            test_manager=test_manager,
            compiler_args=compiler_args,
            test_options=test_options,
            collector=collector,
            lnc_degree=compiler_args.logical_nc_config,
            softmax_scale=1.0,
            skip_no_causal=True,
        )

    @pytest.mark.coverage_parametrize(
        **sweep_attention_cte_config(prefix_caching=True),
        filter=lambda *args, **kwargs: TestRangedAttentionCTEKernels.make_limited_filter(max_samples=20, seed=3)(
            *args, **kwargs
        ),
        coverage="pairs",
    )
    def test_ranged_attn_cte_sweep_nocp_pc(
        self,
        test_manager: Orchestrator,
        collector: IMetricsCollector,
        platform_target: Platforms,
        bs,
        gqa,
        d,
        s_kv,
        s_q,
        tp_q,
        tp_k,
        tp_out,
        sink,
        dtype,
        causal,
        s_kv_prior,
        is_negative_test_case,
    ):
        if is_negative_test_case:
            pytest.skip("Negative test cases not implemented")

        test_options = {
            BATCH_DIM_NAME: bs,
            GQA_FACTOR_DIM_NAME: gqa,
            D_DIM_NAME: d,
            SEQLEN_KV_DIM_NAME: s_kv,
            SEQLEN_Q_DIM_NAME: s_q,
            TP_Q_DIM_NAME: tp_q,
            TP_K_DIM_NAME: tp_k,
            TP_OUT_DIM_NAME: tp_out,
            SINK_DIM_NAME: sink,
            DTYPE_DIM_NAME: dtype,
            CAUSAL_MASK_DIM_NAME: causal,
            SEQLEN_KV_PRIOR_DIM_NAME: s_kv_prior,
        }

        compiler_args = CompilerArgs(platform_target=platform_target)
        self.run_range_attention_cte_test(
            test_manager=test_manager,
            compiler_args=compiler_args,
            test_options=test_options,
            collector=collector,
            lnc_degree=compiler_args.logical_nc_config,
            softmax_scale=1.0,
        )

    @pytest.mark.coverage_parametrize(
        **sweep_attention_cte_config(sliding_window=True, prefix_caching=True),
        filter=lambda *args, **kwargs: TestRangedAttentionCTEKernels.make_limited_filter(max_samples=20, seed=4)(
            *args, **kwargs
        ),
        coverage="pairs",
    )
    @pytest.mark.parametrize("lnc_degree", [1, 2])
    def test_ranged_attn_cte_sweep_nocp_pc_swa(
        self,
        test_manager: Orchestrator,
        collector: IMetricsCollector,
        platform_target: Platforms,
        lnc_degree,
        bs,
        gqa,
        d,
        s_kv,
        s_q,
        tp_q,
        tp_k,
        tp_out,
        sink,
        dtype,
        causal,
        sw,
        s_kv_prior,
        is_negative_test_case,
    ):
        if is_negative_test_case:
            pytest.skip("Negative test cases not implemented")

        test_options = {
            BATCH_DIM_NAME: bs,
            GQA_FACTOR_DIM_NAME: gqa,
            D_DIM_NAME: d,
            SEQLEN_KV_DIM_NAME: s_kv,
            SEQLEN_Q_DIM_NAME: s_q,
            TP_Q_DIM_NAME: tp_q,
            TP_K_DIM_NAME: tp_k,
            TP_OUT_DIM_NAME: tp_out,
            SINK_DIM_NAME: sink,
            DTYPE_DIM_NAME: dtype,
            CAUSAL_MASK_DIM_NAME: causal,
            SLIDING_WINDOW_DIM_NAME: sw,
            SEQLEN_KV_PRIOR_DIM_NAME: s_kv_prior,
        }

        compiler_args = CompilerArgs(logical_nc_config=lnc_degree, platform_target=platform_target)
        self.run_range_attention_cte_test(
            test_manager=test_manager,
            compiler_args=compiler_args,
            test_options=test_options,
            collector=collector,
            lnc_degree=lnc_degree,
            softmax_scale=1.0,
            skip_no_causal=True,
        )

    @pytest.mark.coverage_parametrize(
        **sweep_attention_cte_config(context_parallel=True),
        filter=lambda *args, **kwargs: TestRangedAttentionCTEKernels.make_limited_filter(max_samples=20, seed=5)(
            *args, **kwargs
        ),
        coverage="pairs",
    )
    def test_ranged_attn_cte_sweep_cp(
        self,
        test_manager: Orchestrator,
        collector: IMetricsCollector,
        platform_target: Platforms,
        bs,
        gqa,
        d,
        s_kv,
        tp_q,
        tp_k,
        tp_out,
        sink,
        dtype,
        causal,
        cp_deg,
        cp_strided,
        is_negative_test_case,
    ):
        if is_negative_test_case:
            pytest.skip("Negative test cases not implemented")

        test_options = {
            BATCH_DIM_NAME: bs,
            GQA_FACTOR_DIM_NAME: gqa,
            D_DIM_NAME: d,
            SEQLEN_KV_DIM_NAME: s_kv,
            TP_Q_DIM_NAME: tp_q,
            TP_K_DIM_NAME: tp_k,
            TP_OUT_DIM_NAME: tp_out,
            SINK_DIM_NAME: sink,
            DTYPE_DIM_NAME: dtype,
            CAUSAL_MASK_DIM_NAME: causal,
            CP_DEGREE_DIM_NAME: cp_deg,
            CP_STRIDED_Q_DIM_NAME: cp_strided,
        }

        compiler_args = CompilerArgs(platform_target=platform_target)
        self.run_range_attention_cte_test(
            test_manager=test_manager,
            compiler_args=compiler_args,
            test_options=test_options,
            collector=collector,
            lnc_degree=compiler_args.logical_nc_config,
            softmax_scale=1.0,
            skip_no_causal=True,
        )

    @pytest.mark.coverage_parametrize(
        **sweep_attention_cte_config(context_parallel=True, sliding_window=True),
        filter=lambda *args, **kwargs: TestRangedAttentionCTEKernels.make_limited_filter(max_samples=20, seed=6)(
            *args, **kwargs
        ),
        coverage="pairs",
    )
    def test_ranged_attn_cte_sweep_cp_swa(
        self,
        test_manager: Orchestrator,
        collector: IMetricsCollector,
        platform_target: Platforms,
        bs,
        gqa,
        d,
        s_kv,
        tp_q,
        tp_k,
        tp_out,
        sink,
        dtype,
        causal,
        cp_deg,
        cp_strided,
        sw,
        is_negative_test_case,
    ):
        if is_negative_test_case:
            pytest.skip("Negative test cases not implemented")

        test_options = {
            BATCH_DIM_NAME: bs,
            GQA_FACTOR_DIM_NAME: gqa,
            D_DIM_NAME: d,
            SEQLEN_KV_DIM_NAME: s_kv,
            TP_Q_DIM_NAME: tp_q,
            TP_K_DIM_NAME: tp_k,
            TP_OUT_DIM_NAME: tp_out,
            SINK_DIM_NAME: sink,
            DTYPE_DIM_NAME: dtype,
            CAUSAL_MASK_DIM_NAME: causal,
            CP_DEGREE_DIM_NAME: cp_deg,
            CP_STRIDED_Q_DIM_NAME: cp_strided,
            SLIDING_WINDOW_DIM_NAME: sw,
        }

        compiler_args = CompilerArgs(platform_target=platform_target)
        self.run_range_attention_cte_test(
            test_manager=test_manager,
            compiler_args=compiler_args,
            test_options=test_options,
            collector=collector,
            lnc_degree=compiler_args.logical_nc_config,
            softmax_scale=1.0,
            skip_no_causal=True,
        )

    @pytest.mark.coverage_parametrize(
        **sweep_attention_cte_config(context_parallel=True, prefix_caching=True),
        filter=lambda *args, **kwargs: TestRangedAttentionCTEKernels.make_limited_filter(max_samples=20, seed=7)(
            *args, **kwargs
        ),
        coverage="pairs",
    )
    def test_ranged_attn_cte_sweep_cp_pc(
        self,
        test_manager: Orchestrator,
        collector: IMetricsCollector,
        platform_target: Platforms,
        bs,
        gqa,
        d,
        s_kv,
        tp_q,
        tp_k,
        tp_out,
        sink,
        dtype,
        causal,
        cp_deg,
        cp_strided,
        s_kv_prior,
        is_negative_test_case,
    ):
        if is_negative_test_case:
            pytest.skip("Negative test cases not implemented")

        test_options = {
            BATCH_DIM_NAME: bs,
            GQA_FACTOR_DIM_NAME: gqa,
            D_DIM_NAME: d,
            SEQLEN_KV_DIM_NAME: s_kv,
            TP_Q_DIM_NAME: tp_q,
            TP_K_DIM_NAME: tp_k,
            TP_OUT_DIM_NAME: tp_out,
            SINK_DIM_NAME: sink,
            DTYPE_DIM_NAME: dtype,
            CAUSAL_MASK_DIM_NAME: causal,
            CP_DEGREE_DIM_NAME: cp_deg,
            CP_STRIDED_Q_DIM_NAME: cp_strided,
            SEQLEN_KV_PRIOR_DIM_NAME: s_kv_prior,
        }

        compiler_args = CompilerArgs(platform_target=platform_target)
        self.run_range_attention_cte_test(
            test_manager=test_manager,
            compiler_args=compiler_args,
            test_options=test_options,
            collector=collector,
            lnc_degree=compiler_args.logical_nc_config,
            softmax_scale=1.0,
            skip_no_causal=True,
        )

    @pytest.mark.coverage_parametrize(
        **sweep_attention_cte_config(context_parallel=True, prefix_caching=True, sliding_window=True),
        filter=lambda *args, **kwargs: TestRangedAttentionCTEKernels.make_limited_filter(max_samples=20, seed=8)(
            *args, **kwargs
        ),
        coverage="pairs",
    )
    @pytest.mark.parametrize("lnc_degree", [1, 2])
    def test_ranged_attn_cte_sweep_cp_pc_swa(
        self,
        test_manager: Orchestrator,
        collector: IMetricsCollector,
        platform_target: Platforms,
        lnc_degree,
        bs,
        gqa,
        d,
        s_kv,
        tp_q,
        tp_k,
        tp_out,
        sink,
        dtype,
        causal,
        cp_deg,
        cp_strided,
        sw,
        s_kv_prior,
        is_negative_test_case,
    ):
        if is_negative_test_case:
            pytest.skip("Negative test cases not implemented")

        test_options = {
            BATCH_DIM_NAME: bs,
            GQA_FACTOR_DIM_NAME: gqa,
            D_DIM_NAME: d,
            SEQLEN_KV_DIM_NAME: s_kv,
            TP_Q_DIM_NAME: tp_q,
            TP_K_DIM_NAME: tp_k,
            TP_OUT_DIM_NAME: tp_out,
            SINK_DIM_NAME: sink,
            DTYPE_DIM_NAME: dtype,
            CAUSAL_MASK_DIM_NAME: causal,
            CP_DEGREE_DIM_NAME: cp_deg,
            CP_STRIDED_Q_DIM_NAME: cp_strided,
            SLIDING_WINDOW_DIM_NAME: sw,
            SEQLEN_KV_PRIOR_DIM_NAME: s_kv_prior,
        }

        compiler_args = CompilerArgs(logical_nc_config=lnc_degree, platform_target=platform_target)
        self.run_range_attention_cte_test(
            test_manager=test_manager,
            compiler_args=compiler_args,
            test_options=test_options,
            collector=collector,
            lnc_degree=lnc_degree,
            softmax_scale=1.0,
            skip_no_causal=True,
        )

    # fmt: off
    attn_cte_sweep_manual_nocp_params = \
        "bs, gqa_factor, seqlen_kv, seqlen_kv_prior, prior_used_len, seqlen_q, d, sliding_window, causal_mask, tp_q, tp_k, tp_out, sink"
    attn_cte_sweep_manual_nocp_perms = [
    # BATCH, GQA_FACTOR, SEQLEN_KV,  SEQLEN_KV_PRIOR,  PRIOR_USED_LEN,  SEQLEN_Q,  D,  SLIDING_WINDOW, CAUSAL_MASK,  TP_Q, TP_K, TP_OUT, SINK
      [4,     2,          15000,      1092,             1000,           16384,    128,  0,            True,         True, True, True,   True],
      [2,     1,          32768,      None,             None,           32768,    64,   1,            True,         True,False, False,  False],
      [1,     1,          32768,      None,             None,           32768,    128,  2,            True,         False,True, False,  False],
      [2,     1,          32768,      None,             None,           32768,    128,  3,            True,         False,False,True,   False],
      [1,     1,          32768,      None,             None,           32768,    64,   128,          True,         False,False,False,  True],
      [2,     1,          32768,      None,             None,           32768,    64,   2048,         True,         False,False,False,  False],
      [1,     1,          16384,      16384,            0,              16384,    128,  0,            False,        True, False,True,   True],
      [1,     1,          16384,      16384,            15873,          16384,    128,  1,            True,         True, True, False,  True],
      [2,     2,          123,        30909,            30000,          123,      128,  0,            True,         False,True, False,  True],
      pytest.param(2,     1,          123,        30909,            1,              123,      128,  10000,        True,         True, True, True,   False, marks=pytest.mark.fast),
    ]

    # Slow-compile cases
    attn_cte_sweep_manual_nocp_perms_slow = [
      [2,     2,          32768,      None,             None,           32768,    128,  0,            False,        False,False,False,  False],
      [8,     2,          16384,      None,             None,           16384,    128,  0,            True,         True, True, True,   True],
    ]
    # fmt: on

    attn_cte_sweep_manual_nocp_perms_all = attn_cte_sweep_manual_nocp_perms + attn_cte_sweep_manual_nocp_perms_slow

    @pytest_parametrize(
        attn_cte_sweep_manual_nocp_params, attn_cte_sweep_manual_nocp_perms_all, abbrevs=_ATTN_CTE_ABBREVS
    )
    @pytest.mark.parametrize("lnc_degree", [2])  # keep lnc 2 onlt
    @pytest.mark.parametrize("cache_softmax", [True])  # keep only cache_softmax true case
    def test_ranged_attn_cte_sweep_nocp_manual(
        self,
        test_manager: Orchestrator,
        collector: IMetricsCollector,
        platform_target: Platforms,
        bs,
        gqa_factor,
        seqlen_kv,
        seqlen_kv_prior,
        prior_used_len,
        seqlen_q,
        d,
        sliding_window,
        causal_mask,
        tp_q,
        tp_k,
        tp_out,
        sink,
        lnc_degree,
        cache_softmax,
    ):
        is_negative_test_case = False
        if seqlen_q % 128 != 0 and cache_softmax:
            is_negative_test_case = True
        compiler_args = CompilerArgs(logical_nc_config=lnc_degree, platform_target=platform_target)
        with assert_negative_test_case(is_negative_test_case):
            self.run_attention_cte_test(
                test_manager=test_manager,
                compiler_args=compiler_args,
                collector=collector,
                bool_dims={
                    CAUSAL_MASK_DIM_NAME: causal_mask,
                    TP_Q_DIM_NAME: tp_q,
                    TP_OUT_DIM_NAME: tp_out,
                    TP_K_DIM_NAME: tp_k,
                    SINK_DIM_NAME: sink,
                },
                bs=bs,
                bs_kv=bs // gqa_factor,
                cache_softmax=cache_softmax,
                cp_degree=None,
                d=d,
                dtype=nl.bfloat16,
                seqlen_kv=seqlen_kv,
                seqlen_kv_prior=seqlen_kv_prior,
                prior_used_len=prior_used_len,
                seqlen_q=seqlen_q,
                sliding_window=sliding_window,
                softmax_scale=1.0,
                cp_rank_id=None,
                use_cp=False,
            )

    # fmt: off
    attn_cte_sweep_manual_cp_params = \
        "bs, gqa_factor, seqlen_kv, seqlen_kv_prior, prior_used_len, cp_degree, cp_rank_id, d, sliding_window, causal_mask, tp_q, tp_k, tp_out, sink"
    attn_cte_sweep_manual_cp_perms = [
    # BATCH, GQA_FACTOR, SEQLEN_KV,  SEQLEN_KV_PRIOR,  PRIOR_USED_LEN,  CP_DEGREE, CP_RANK_ID,  D,  SLIDING_WINDOW, CAUSAL_MASK,  TP_Q, TP_K, TP_OUT, SINK
      [2,     1,          32768,      None,             None,           8,          0,          128,  1024,         True,         True, False,True,   True],
      [2,     2,          32768,      None,             None,           32,         16,         128,  0,            True,         True, True, False,  True],
      pytest.param(1,     1,          32768,      None,             None,           32,         10,         128,  0,            True,         False,False,False,  False, marks=pytest.mark.fast),
      pytest.param(1,     1,          32768,      None,             None,           32,         31,         128,  2,            True,         False,False,False,  False, marks=pytest.mark.fast),
      pytest.param(1,     1,          32768,      None,             None,           32,         31,         128,  127,          True,         True, True, True,   False, marks=pytest.mark.fast),
      pytest.param(2,     2,          32768,      None,             None,           32,         13,         128,  30000,        True,         True, True, True,   False, marks=pytest.mark.fast),
    ]
    attn_cte_sweep_manual_cp_perms_slow = [
      [2,     2,          32768,      None,             None,           2,          1,          128,  0,            True,         False,True, True,   True],
      [3,     3,          25600,      5000,             4500,           5,          2,          63,   128,          True,         False,False,False,  False],
      [3,     3,          17000,      15000,            500,            17,         16,         127,  0,            True,         True, True, True,   True],
    ]
    # fmt: on

    attn_cte_sweep_manual_cp_perms_all = attn_cte_sweep_manual_cp_perms + attn_cte_sweep_manual_cp_perms_slow

    @pytest_parametrize(attn_cte_sweep_manual_cp_params, attn_cte_sweep_manual_cp_perms_all, abbrevs=_ATTN_CTE_ABBREVS)
    @pytest.mark.parametrize("lnc_degree", [1, 2])
    @pytest.mark.parametrize("cp_strided_q_slicing", [False, True])
    @pytest.mark.parametrize("cache_softmax", [False, True])
    def test_ranged_attn_cte_sweep_cp_manual(
        self,
        test_manager: Orchestrator,
        collector: IMetricsCollector,
        platform_target: Platforms,
        bs,
        gqa_factor,
        seqlen_kv,
        seqlen_kv_prior,
        prior_used_len,
        cp_degree,
        cp_rank_id,
        d,
        sliding_window,
        causal_mask,
        tp_q,
        tp_k,
        tp_out,
        sink,
        lnc_degree,
        cp_strided_q_slicing,
        cache_softmax,
    ):
        seqlen_q = seqlen_kv // cp_degree
        is_negative_test_case = False
        if seqlen_q % 128 != 0 and cache_softmax:
            is_negative_test_case = True
        compiler_args = CompilerArgs(logical_nc_config=lnc_degree, platform_target=platform_target)
        with assert_negative_test_case(is_negative_test_case):
            self.run_attention_cte_test(
                test_manager=test_manager,
                compiler_args=compiler_args,
                collector=collector,
                bool_dims={
                    CAUSAL_MASK_DIM_NAME: causal_mask,
                    TP_Q_DIM_NAME: tp_q,
                    TP_OUT_DIM_NAME: tp_out,
                    TP_K_DIM_NAME: tp_k,
                    SINK_DIM_NAME: sink,
                },
                bs=bs,
                bs_kv=bs // gqa_factor,
                cache_softmax=cache_softmax,
                cp_degree=cp_degree,
                d=d,
                dtype=nl.bfloat16,
                seqlen_kv=seqlen_kv,
                seqlen_kv_prior=seqlen_kv_prior,
                prior_used_len=prior_used_len,
                seqlen_q=seqlen_q,
                sliding_window=sliding_window,
                softmax_scale=1.0,
                cp_rank_id=cp_rank_id,
                use_cp=True,
                cp_strided_q_slicing=cp_strided_q_slicing,
            )

    # fmt: off
    attention_cte_seq_pack_unit_params = "lnc_degree, bs, bs_kv, seqlen, d, softmax_scale, dtype, causal_mask, tp_q, tp_k, tp_out, sliding_window, n_packed_sequences"
    attention_cte_seq_pack_unit_perms = [
        # ── No causal mask (MHA) ──────────────────────────────────────────
        [1, 1, 1, 2048, 96,  1.0, np.float32,   False, True,  False, False, 0,   4],
        [1, 1, 1, 2048, 96,  1.0, np.float32,   False, True,  False, False, 0,   8],
        [1, 1, 1, 4096, 128, 1.0, nl.bfloat16,  False, False, False, True,  0,   4],
        [2, 2, 2, 2048, 96,  1.0, nl.bfloat16,  False, False, False, True,  0,   4],

        # ── With causal mask (MHA) ────────────────────────────────────────
        [1, 1, 1, 2048, 96,  1.0, np.float32,   True,  True,  False, False, 0,   4],
        [1, 1, 1, 2048, 96,  1.0, np.float32,   True,  True,  False, False, 0,   8],
        [1, 1, 1, 512,  128, 1.0, nl.bfloat16,  True,  False, False, True,  0,   4],
        [2, 2, 2, 2048, 96,  1.0, nl.bfloat16,  True,  False, False, True,  0,   4],

        # ── GQA (bs_kv < bs) ─────────────────────────────────────────────
        [1, 4, 1, 2048, 128, 1.0, nl.bfloat16,  False, False, False, True,  0,   4],
        [1, 4, 1, 2048, 128, 1.0, nl.bfloat16,  True,  True,  False, False, 0,   4],
        [2, 6, 2, 2048, 96,  1.0, nl.bfloat16,  True,  False, False, True,  0,   4],

        # ── SWA (sliding_window > 0, requires causal_mask) ────────────────
        [1, 1, 1, 2048, 96,  1.0, np.float32,   True,  True,  False, False, 512, 4],
        [1, 1, 1, 2048, 128, 1.0, nl.bfloat16,  True,  False, False, True,  256, 4],

        # ── GQA + SWA ────────────────────────────────────────────────────
        [1, 4, 1, 2048, 128, 1.0, nl.bfloat16,  True,  False, False, True,  512, 4],
        [2, 4, 2, 2048, 96,  1.0, nl.bfloat16,  True,  True,  False, False, 256, 4],

        # ── VE GQA ───────────────────────────────────────────────────────
        [1, 2, 1, 2048, 128, 1.0, nl.bfloat16,  False, True,  False, False, 0,   4],
        [1, 4, 1, 2048, 128, 1.0, nl.bfloat16,  False, True,  False, True,  0,   4],
        [1, 4, 2, 2048, 128, 1.0, nl.bfloat16,  False, False, False, True,  0,   4],
        [1, 6, 2, 1024, 96,  1.0, nl.bfloat16,  False, True,  False, False, 0,   4],
        [1, 9, 3, 2048, 128, 1.0, nl.bfloat16,  False, True,  True,  True,  0,   4],
        [2, 4, 1, 2048, 128, 1.0, nl.bfloat16,  False, True,  False, True,  0,   4],
        [2, 6, 2, 2048, 96,  1.0, nl.bfloat16,  False, True,  False, False, 0,   8],
        [2, 8, 1, 4096, 128, 1.0, nl.bfloat16,  False, True,  True,  True,  0,   4],

        # ── VE Vision (Llama4 / ViT-like) ────────────────────────────────
        [2, 1, 1, 4096,  128, 1.0, nl.bfloat16, False, True,  False, True,  0,   4],
        [2, 1, 1, 10240, 128, 1.0, nl.bfloat16, False, True,  False, True,  0,   4],
        [2, 1, 1, 10240, 128, 1.0, nl.bfloat16, False, False, False, False, 0,   8],
        [2, 2, 1, 4096,  128, 1.0, nl.bfloat16, False, True,  False, True,  0,   4],
        [2, 8, 1, 4096,  128, 1.0, nl.bfloat16, False, True,  False, True,  0,   4],
        [2, 8, 1, 4096,  128, 1.0, nl.bfloat16, False, True,  True,  True,  0,   4],
        [2, 2, 2, 896,   128, 1.0, nl.bfloat16, False, True,  True,  True,  0,   4],
        [2, 3, 3, 896,   128, 1.0, nl.bfloat16, False, True,  True,  True,  0,   4],

        # ── VE Many packed sequences ─────────────────────────────────────
        [1, 1, 1, 2048, 128, 1.0, nl.bfloat16,  False, True,  False, False, 0,   16],
        [1, 1, 1, 2048, 128, 1.0, nl.bfloat16,  False, True,  False, False, 0,   32],
        [1, 1, 1, 4096, 128, 1.0, nl.bfloat16,  False, True,  False, True,  0,   16],
        [2, 1, 1, 4096, 128, 1.0, nl.bfloat16,  False, True,  False, True,  0,   32],
        [2, 2, 2, 2048, 96,  1.0, nl.bfloat16,  False, False, False, False, 0,   16],

        # ── d > 128 support ──────────────────────────────────────────────
        [1, 1, 1, 2048, 256, 1.0, nl.bfloat16,  True,  False, False, False, 0,   4],
        [1, 1, 1, 2048, 256, 1.0, nl.bfloat16,  False, False, False, True,  0,   4],
        [1, 1, 1, 2048, 256, 1.0, nl.bfloat16,  True,  False, False, True,  128, 4],
        [1, 1, 1, 2048, 512, 1.0, nl.bfloat16,  True,  False, False, False, 0,   4],
        [1, 1, 1, 2048, 512, 1.0, nl.bfloat16,  False, False, False, True,  0,   4],
    ]
    # fmt: on

    @pytest_parametrize(
        attention_cte_seq_pack_unit_params, attention_cte_seq_pack_unit_perms, abbrevs=_ATTN_CTE_ABBREVS
    )
    def test_attention_cte_seq_pack_unit(
        self,
        test_manager: Orchestrator,
        collector: IMetricsCollector,
        platform_target: Platforms,
        lnc_degree,
        bs,
        bs_kv,
        seqlen,
        d,
        softmax_scale,
        dtype,
        causal_mask,
        tp_q,
        tp_k,
        tp_out,
        sliding_window,
        n_packed_sequences,
    ):
        np.random.seed(42)
        compiler_args = CompilerArgs(logical_nc_config=lnc_degree, platform_target=platform_target)
        self.run_attention_cte_test(
            test_manager=test_manager,
            compiler_args=compiler_args,
            collector=collector,
            bool_dims={
                CAUSAL_MASK_DIM_NAME: causal_mask,
                TP_Q_DIM_NAME: tp_q,
                TP_OUT_DIM_NAME: tp_out,
                TP_K_DIM_NAME: tp_k,
                SINK_DIM_NAME: False,
            },
            bs=bs,
            bs_kv=bs_kv,
            cache_softmax=False,
            cp_degree=None,
            d=d,
            dtype=dtype,
            seqlen_kv=seqlen,
            seqlen_kv_prior=None,
            seqlen_q=seqlen,
            sliding_window=sliding_window,
            softmax_scale=softmax_scale,
            cp_rank_id=None,
            use_cp=False,
            n_packed_sequences=n_packed_sequences,
        )

    # ── Position bias tests ──

    @pytest.mark.parametrize(
        "bs, seqlen, d, causal_mask",
        [
            (1, 256, 64, True),
            pytest.param(1, 256, 64, False, marks=pytest.mark.fast),
            (2, 256, 64, True),
            pytest.param(1, 512, 128, True, marks=pytest.mark.fast),
            (1, 1024, 128, True),
            (1, 2048, 128, True),
            (1, 4096, 128, True),
            (1, 8192, 128, True),
            # Non-power-of-2 segment size
            (1, 1536, 128, True),
        ],
        ids=[
            "causal_s256_d64",
            "nocausal_s256_d64",
            "bs2_causal_s256_d64",
            "causal_s512_d128",
            "causal_s1024_d128",
            "causal_s2048_d128",
            "causal_s4096_d128",
            "causal_s8192_d128",
            "causal_s1536_d128",
        ],
    )
    def test_attention_cte_position_bias_dense(
        self,
        test_manager: Orchestrator,
        collector: IMetricsCollector,
        platform_target: Platforms,
        bs,
        seqlen,
        d,
        causal_mask,
    ):
        """Dense ``position_bias``: ``(bs, seqlen_q, seqlen_kv)`` bias added to QK
        before scaling + masking. Exercises the static affine_select path (causal
        and non-causal)."""
        if platform_target.is_trn3():
            pytest.xfail("NKI-2105: nc_matmul(accumulate=True) broken on trn3")
        np.random.seed(42)
        compiler_args = CompilerArgs(platform_target=platform_target)

        # Keep bias small so it doesn't dominate QK and amplify bf16 error at
        # long sequences.
        position_bias = np_random_sample()(shape=(bs, seqlen, seqlen), dtype=nl.bfloat16) * 0.01

        def input_generator(test_config):
            return build_attention_cte_input(
                bs=bs,
                bs_kv=bs,
                d=d,
                dtype=nl.bfloat16,
                seqlen_q=seqlen,
                seqlen_kv=seqlen,
                is_prefix_caching=False,
                seqlen_kv_prior=None,
                prior_used_len=None,
                tp_q=True,
                tp_k=False,
                tp_out=False,
                sink=False,
                softmax_scale=1.0,
                causal_mask=causal_mask,
                sliding_window=0,
                use_cp=False,
                cp_strided_q_slicing=False,
                cp_degree=None,
                cp_rank_id=None,
                cache_softmax=False,
                position_bias=position_bias,
            )

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=attention_cte,
            torch_ref=torch_ref_wrapper(attention_cte_torch_ref),
            kernel_input_generator=input_generator,
            output_tensor_descriptor=_output_tensors,
            collector=collector,
        )
        framework.run_test(
            test_config=None,
            compiler_args=compiler_args,
            rtol=2e-2,
            atol=1e-5,
        )

    @pytest.mark.parametrize(
        "bs, seqlen, d, lnc, tp_k, causal_mask, dtype, bias_scale",
        [
            # Small-bias controls (the scale the other position_bias tests use).
            (16, 128, 32, 2, True, False, np.float32, 0.01),
            (8, 128, 32, 1, True, False, np.float32, 0.01),
            # O(1-10) bias, batch tiled across the launch grid.
            pytest.param(16, 128, 32, 2, True, False, np.float32, 5.0, marks=pytest.mark.fast),
            (16, 128, 32, 1, True, False, np.float32, 5.0),
            (8, 128, 32, 2, True, False, np.float32, 5.0),
            pytest.param(8, 128, 32, 1, True, False, np.float32, 5.0, marks=pytest.mark.fast),
            (16, 128, 32, 2, True, False, nl.bfloat16, 5.0),
            # O(1-10) bias, single batch line, other head dims / K layouts / masks.
            (1, 128, 64, 2, True, False, np.float32, 5.0),
            (1, 128, 128, 2, False, True, np.float32, 5.0),
            (2, 256, 32, 2, True, False, np.float32, 5.0),
            (16, 256, 64, 2, True, True, nl.bfloat16, 5.0),
            (1, 1024, 128, 2, False, True, nl.bfloat16, 5.0),
        ],
        ids=[
            "bs16_lnc2_s128_d32_fp32_bias0.01",
            "bs8_lnc1_s128_d32_fp32_bias0.01",
            "bs16_lnc2_s128_d32_fp32_bias5",
            "bs16_lnc1_s128_d32_fp32_bias5",
            "bs8_lnc2_s128_d32_fp32_bias5",
            "bs8_lnc1_s128_d32_fp32_bias5",
            "bs16_lnc2_s128_d32_bf16_bias5",
            "bs1_lnc2_s128_d64_fp32_bias5",
            "bs1_lnc2_s128_d128_causal_fp32_bias5",
            "bs2_lnc2_s256_d32_fp32_bias5",
            "bs16_lnc2_s256_d64_causal_bf16_bias5",
            "bs1_lnc2_s1024_d128_causal_bf16_bias5",
        ],
    )
    def test_attention_cte_position_bias_dense_large_bias(
        self,
        test_manager: Orchestrator,
        collector: IMetricsCollector,
        platform_target: Platforms,
        bs,
        seqlen,
        d,
        lnc,
        tp_k,
        causal_mask,
        dtype,
        bias_scale,
    ):
        """Dense ``position_bias`` with O(1-10) magnitude. At x0.01 an error in how the bias
        reaches the scores stays under rtol, so these cases use a bias that is comparable to
        QK, a non-unit softmax scale, and batches tiled across the launch grid."""
        if platform_target.is_trn3():
            pytest.xfail("NKI-2105: nc_matmul(accumulate=True) broken on trn3")
        np.random.seed(42)
        compiler_args = CompilerArgs(platform_target=platform_target, logical_nc_config=lnc)
        softmax_scale = 1.0 if causal_mask else 1.0 / math.sqrt(d)
        rng = np.random.default_rng(1234)
        bias = rng.standard_normal((bs, seqlen, seqlen)).astype(np.float32) * bias_scale
        position_bias = bias if dtype == np.float32 else dt.static_cast(bias, dtype)

        def input_generator(test_config):
            return build_attention_cte_input(
                bs=bs,
                bs_kv=bs,
                d=d,
                dtype=dtype,
                seqlen_q=seqlen,
                seqlen_kv=seqlen,
                is_prefix_caching=False,
                seqlen_kv_prior=None,
                prior_used_len=None,
                tp_q=True,
                tp_k=tp_k,
                tp_out=False,
                sink=False,
                softmax_scale=softmax_scale,
                causal_mask=causal_mask,
                sliding_window=0,
                use_cp=False,
                cp_strided_q_slicing=False,
                cp_degree=None,
                cp_rank_id=None,
                cache_softmax=False,
                position_bias=position_bias,
            )

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=attention_cte,
            torch_ref=torch_ref_wrapper(attention_cte_torch_ref),
            kernel_input_generator=input_generator,
            output_tensor_descriptor=_output_tensors,
            collector=collector,
        )
        framework.run_test(
            test_config=None,
            compiler_args=compiler_args,
            rtol=2e-2,
            atol=1e-5,
        )

    @pytest.mark.parametrize(
        "bs, seqlen, d, sliding_window, bias_scale",
        [
            (1, 256, 64, 128, 0.01),
            (1, 512, 128, 128, 0.01),
            (1, 1024, 128, 128, 0.01),
            (1, 2048, 128, 128, 0.01),
            (1, 4096, 128, 128, 0.01),
            (1, 8192, 128, 128, 0.01),
            (1, 1536, 128, 128, 0.01),
            (1, 256, 64, 128, 5.0),
            (2, 512, 128, 128, 5.0),
        ],
        ids=[
            "swa_s256_d64_sw128",
            "swa_s512_d128_sw128",
            "swa_s1024_d128_sw128",
            "swa_s2048_d128_sw128",
            "swa_s4096_d128_sw128",
            "swa_s8192_d128_sw128",
            "swa_s1536_d128_sw128",
            "swa_s256_d64_sw128_bias5",
            "swa_bs2_s512_d128_sw128_bias5",
        ],
    )
    def test_attention_cte_position_bias_dense_swa(
        self,
        test_manager: Orchestrator,
        collector: IMetricsCollector,
        platform_target: Platforms,
        bs,
        seqlen,
        d,
        sliding_window,
        bias_scale,
    ):
        """Dense ``position_bias`` with sliding-window attention — exercises the
        dynamic range_select mask path."""
        if platform_target.is_trn3():
            pytest.xfail("NKI-2105: nc_matmul(accumulate=True) broken on trn3")
        np.random.seed(42)
        compiler_args = CompilerArgs(platform_target=platform_target)

        position_bias = np_random_sample()(shape=(bs, seqlen, seqlen), dtype=nl.bfloat16) * bias_scale

        def input_generator(test_config):
            return build_attention_cte_input(
                bs=bs,
                bs_kv=bs,
                d=d,
                dtype=nl.bfloat16,
                seqlen_q=seqlen,
                seqlen_kv=seqlen,
                is_prefix_caching=False,
                seqlen_kv_prior=None,
                prior_used_len=None,
                tp_q=True,
                tp_k=False,
                tp_out=False,
                sink=False,
                softmax_scale=1.0,
                causal_mask=True,
                sliding_window=sliding_window,
                use_cp=False,
                cp_strided_q_slicing=False,
                cp_degree=None,
                cp_rank_id=None,
                cache_softmax=False,
                position_bias=position_bias,
            )

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=attention_cte,
            torch_ref=torch_ref_wrapper(attention_cte_torch_ref),
            kernel_input_generator=input_generator,
            output_tensor_descriptor=_output_tensors,
            collector=collector,
        )
        framework.run_test(
            test_config=None,
            compiler_args=compiler_args,
            rtol=2e-2,
            atol=1e-5,
        )

    @pytest.mark.parametrize(
        "bs, seqlen, seqlen_prior, prior_used_len, d, bias_scale",
        [
            pytest.param(1, 256, 512, 256, 64, 0.01, marks=pytest.mark.fast),
            (1, 384, 512, 256, 64, 0.01),
            (1, 512, 512, 512, 128, 0.01),
            (1, 1024, 512, 512, 128, 0.01),
            (1, 1536, 1024, 768, 128, 0.01),
            (1, 2048, 1024, 512, 128, 0.01),
            (1, 4096, 2048, 1024, 128, 0.01),
            (1, 8192, 4096, 4096, 128, 0.01),
            (1, 256, 512, 256, 64, 5.0),
            (2, 512, 512, 512, 128, 5.0),
        ],
        ids=[
            "pc_s256_prior512_pul256_d64",
            "pc_s384_prior512_pul256_d64",
            "pc_s512_prior512_pul512_d128",
            "pc_s1024_prior512_pul512_d128",
            "pc_s1536_prior1024_pul768_d128",
            "pc_s2048_prior1024_pul512_d128",
            "pc_s4096_prior2048_pul1024_d128",
            "pc_s8192_prior4096_pul4096_d128",
            "pc_s256_prior512_pul256_d64_bias5",
            "pc_bs2_s512_prior512_pul512_d128_bias5",
        ],
    )
    def test_attention_cte_position_bias_dense_prefix_caching(
        self,
        test_manager: Orchestrator,
        collector: IMetricsCollector,
        platform_target: Platforms,
        bs,
        seqlen,
        seqlen_prior,
        prior_used_len,
        d,
        bias_scale,
    ):
        """Dense ``position_bias`` laid out in the kernel's padded
        ``[prior_padded | active]`` KV layout."""
        if platform_target.is_trn3():
            pytest.xfail("NKI-2105: nc_matmul(accumulate=True) broken on trn3")
        np.random.seed(42)
        compiler_args = CompilerArgs(platform_target=platform_target)

        from nkilib.core.utils.allocator import align_to

        seqlen_kv_total = align_to(seqlen_prior, 512) + seqlen
        position_bias = np_random_sample()(shape=(bs, seqlen, seqlen_kv_total), dtype=nl.bfloat16) * bias_scale

        def input_generator(test_config):
            return build_attention_cte_input(
                bs=bs,
                bs_kv=bs,
                d=d,
                dtype=nl.bfloat16,
                seqlen_q=seqlen,
                seqlen_kv=seqlen,
                is_prefix_caching=True,
                seqlen_kv_prior=seqlen_prior,
                prior_used_len=prior_used_len,
                tp_q=True,
                tp_k=False,
                tp_out=False,
                sink=False,
                softmax_scale=1.0,
                causal_mask=True,
                sliding_window=0,
                use_cp=False,
                cp_strided_q_slicing=False,
                cp_degree=None,
                cp_rank_id=None,
                cache_softmax=False,
                position_bias=position_bias,
            )

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=attention_cte,
            torch_ref=torch_ref_wrapper(attention_cte_torch_ref),
            kernel_input_generator=input_generator,
            output_tensor_descriptor=_output_tensors,
            collector=collector,
        )
        framework.run_test(
            test_config=None,
            compiler_args=compiler_args,
            rtol=2e-2,
            atol=1e-5,
        )

    @staticmethod
    def _k_rank_blocks(k, k_blocks):
        """(bs_kv, d, seqlen) K stored as [k_blocks, bs_kv, d, seqlen / k_blocks] (what an all-gather of
        (bs_kv, d, seqlen / k_blocks) shards over k_blocks ranks produces), viewed as (bs_kv, d, seqlen)."""
        bs_kv, d, seqlen = k.shape
        blocks = k.reshape(bs_kv, d, k_blocks, seqlen // k_blocks).transpose(2, 0, 1, 3)
        return np.ascontiguousarray(blocks).reshape(bs_kv, d, seqlen)

    @pytest.mark.parametrize(
        "bs, bs_kv, seqlen_q, seqlen_kv, seqlen_prior, prior_used_len, d, k_blocks, causal_mask, cache_softmax",
        [
            # one chunk all-gathered over 16 ranks, one section
            (10, 10, 384, 4320, 0, 0, 128, 16, False, False),
            # a cached chunk as the prior + the new chunk, both rank-blocked, one section
            pytest.param(10, 10, 384, 4320, 4320, 4320, 128, 16, False, True, marks=pytest.mark.fast),
            # three flash sections whose boundaries fall inside rank blocks
            pytest.param(10, 10, 384, 4320, 12960, 12960, 128, 16, False, False, marks=pytest.mark.fast),
            # queries not padded to a multiple of 128
            pytest.param(2, 2, 288, 4320, 0, 0, 128, 16, False, False, marks=pytest.mark.fast),
            # causal, 4 ranks
            (2, 2, 2048, 2048, 0, 0, 128, 4, True, False),
            # causal with 32 query groups: rank-blocked K copies, but one copy per V tile
            (2, 2, 4096, 4096, 0, 0, 128, 4, True, False),
            # GQA, d = 64
            (8, 2, 512, 4096, 0, 0, 64, 8, False, True),
            # two flash sections at block boundaries
            (1, 1, 1024, 16384, 0, 0, 128, 8, False, False),
            # part of the prior used
            (1, 1, 512, 2048, 4096, 3000, 128, 8, False, False),
        ],
        ids=[
            "kb16_s384_kv4320",
            "kb16_s384_prior4320_kv4320_cache",
            "kb16_s384_prior12960_kv4320",
            "kb16_s288_kv4320",
            "kb4_causal_s2048",
            "kb4_causal_s4096",
            "kb8_gqa4_s512_kv4096_d64_cache",
            "kb8_s1024_kv16384",
            "kb8_s512_prior4096_pul3000_kv2048",
        ],
    )
    def test_attention_cte_k_blocks(
        self,
        test_manager: Orchestrator,
        collector: IMetricsCollector,
        platform_target: Platforms,
        bs,
        bs_kv,
        seqlen_q,
        seqlen_kv,
        seqlen_prior,
        prior_used_len,
        d,
        k_blocks,
        causal_mask,
        cache_softmax,
    ):
        """K and K prior in rank-blocked memory (``k_blocks``), read without a permute. The torch
        reference restores the plain key order, so the expected values are those of the plain layout."""
        np.random.seed(42)
        compiler_args = CompilerArgs(platform_target=platform_target)
        is_prefix_caching = seqlen_prior > 0

        def input_generator(test_config):
            kernel_input = build_attention_cte_input(
                bs=bs,
                bs_kv=bs_kv,
                d=d,
                dtype=nl.bfloat16,
                seqlen_q=seqlen_q,
                seqlen_kv=seqlen_kv,
                is_prefix_caching=is_prefix_caching,
                seqlen_kv_prior=seqlen_prior if is_prefix_caching else None,
                prior_used_len=prior_used_len if is_prefix_caching else None,
                tp_q=True,
                tp_k=False,
                tp_out=False,
                sink=False,
                softmax_scale=1.0,
                causal_mask=causal_mask,
                sliding_window=0,
                use_cp=False,
                cp_strided_q_slicing=False,
                cp_degree=None,
                cp_rank_id=None,
                cache_softmax=cache_softmax,
            )
            kernel_input["k"] = self._k_rank_blocks(kernel_input["k"], k_blocks)
            if is_prefix_caching:
                kernel_input["k_prior"] = self._k_rank_blocks(kernel_input["k_prior"], k_blocks)
            kernel_input["k_blocks"] = k_blocks
            return kernel_input

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=attention_cte,
            torch_ref=torch_ref_wrapper(attention_cte_torch_ref),
            kernel_input_generator=input_generator,
            output_tensor_descriptor=_output_tensors,
            collector=collector,
        )
        framework.run_test(
            test_config=None,
            compiler_args=compiler_args,
            rtol=2e-2,
            atol=1e-5,
        )

    @staticmethod
    def _v_token_major(v):
        """(bs_kv, seqlen, d) V stored token-major, [seqlen, bs_kv, d] (what an all-gather of (seqlen / B, bs_kv, d)
        shards over B sequence-parallel ranks produces), viewed as (bs_kv, seqlen, d)."""
        bs_kv, seqlen, d = v.shape
        return np.ascontiguousarray(v.transpose(1, 0, 2)).reshape(bs_kv, seqlen, d)

    @pytest.mark.parametrize(
        "bs, bs_kv, seqlen_q, seqlen_kv, seqlen_prior, prior_used_len, d, k_blocks, tp_out, causal_mask, cache_softmax",
        [
            # one chunk all-gathered over 16 ranks (K rank-blocked too), one section: grouped V copies
            (10, 10, 384, 4320, 0, 0, 128, 16, False, False, False),
            # a cached chunk as the prior + the new chunk, one section
            (10, 10, 384, 4320, 4320, 4320, 128, 16, False, False, True),
            # three flash sections
            (10, 10, 384, 4320, 12960, 12960, 128, 1, False, False, False),
            # queries not padded to a multiple of 128
            (2, 2, 288, 4320, 0, 0, 128, 1, False, False, False),
            # causal
            (2, 2, 2048, 2048, 0, 0, 128, 1, False, True, False),
            # causal with 32 query groups: one copy per V tile
            (2, 2, 4096, 4096, 0, 0, 128, 1, False, True, False),
            # GQA, d = 64
            (8, 2, 512, 4096, 0, 0, 64, 1, False, False, True),
            # transposed output (tp_out): one copy per V tile
            pytest.param(4, 4, 512, 2048, 0, 0, 128, 1, True, False, False, marks=pytest.mark.fast),
            # part of the prior used
            (1, 1, 512, 2048, 4096, 3000, 128, 1, False, False, False),
        ],
        ids=[
            "vtm_kb16_s384_kv4320",
            "vtm_kb16_s384_prior4320_kv4320_cache",
            "vtm_s384_prior12960_kv4320",
            "vtm_s288_kv4320",
            "vtm_causal_s2048",
            "vtm_causal_s4096",
            "vtm_gqa4_s512_kv4096_d64_cache",
            "vtm_tpout_s512_kv2048",
            "vtm_s512_prior4096_pul3000_kv2048",
        ],
    )
    def test_attention_cte_v_token_major(
        self,
        test_manager: Orchestrator,
        collector: IMetricsCollector,
        platform_target: Platforms,
        bs,
        bs_kv,
        seqlen_q,
        seqlen_kv,
        seqlen_prior,
        prior_used_len,
        d,
        k_blocks,
        tp_out,
        causal_mask,
        cache_softmax,
    ):
        """V and V prior in token-major memory (``v_token_major``), read without a permute, in some cases with
        K rank-blocked too, as a context-parallel caller passes both. The torch reference restores the plain
        layouts, so the expected values are those of plain-layout attention."""
        np.random.seed(42)
        compiler_args = CompilerArgs(platform_target=platform_target)
        is_prefix_caching = seqlen_prior > 0

        def input_generator(test_config):
            kernel_input = build_attention_cte_input(
                bs=bs,
                bs_kv=bs_kv,
                d=d,
                dtype=nl.bfloat16,
                seqlen_q=seqlen_q,
                seqlen_kv=seqlen_kv,
                is_prefix_caching=is_prefix_caching,
                seqlen_kv_prior=seqlen_prior if is_prefix_caching else None,
                prior_used_len=prior_used_len if is_prefix_caching else None,
                tp_q=True,
                tp_k=False,
                tp_out=tp_out,
                sink=False,
                softmax_scale=1.0,
                causal_mask=causal_mask,
                sliding_window=0,
                use_cp=False,
                cp_strided_q_slicing=False,
                cp_degree=None,
                cp_rank_id=None,
                cache_softmax=cache_softmax,
            )
            kernel_input["v"] = self._v_token_major(kernel_input["v"])
            if is_prefix_caching:
                kernel_input["v_prior"] = self._v_token_major(kernel_input["v_prior"])
            kernel_input["v_token_major"] = True
            if k_blocks > 1:
                kernel_input["k"] = self._k_rank_blocks(kernel_input["k"], k_blocks)
                if is_prefix_caching:
                    kernel_input["k_prior"] = self._k_rank_blocks(kernel_input["k_prior"], k_blocks)
                kernel_input["k_blocks"] = k_blocks
            return kernel_input

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=attention_cte,
            torch_ref=torch_ref_wrapper(attention_cte_torch_ref),
            kernel_input_generator=input_generator,
            output_tensor_descriptor=_output_tensors,
            collector=collector,
        )
        framework.run_test(
            test_config=None,
            compiler_args=compiler_args,
            rtol=2e-2,
            atol=1e-5,
        )

    @pytest.mark.parametrize(
        "bs, bs_kv, seqlen_q, seqlen_kv, seqlen_prior, d, causal_mask, sliding_window, cache_softmax, cp_layouts",
        [
            # a 4320-key cached chunk (its last K tile partial) + the new chunk, one section
            pytest.param(10, 10, 384, 4320, 4320, 128, False, 0, True, False, marks=pytest.mark.fast),
            # the same with K rank-blocked and V token-major, as a context-parallel caller passes them
            pytest.param(10, 10, 384, 4320, 4320, 128, False, 0, True, True, marks=pytest.mark.fast),
            # causal over the active keys
            (4, 4, 2048, 2048, 2048, 128, True, 0, False, False),
            # GQA, d = 64, two flash sections
            (8, 2, 512, 4096, 8192, 64, False, 0, False, False),
            # sliding window: the prior keeps its range_select mask
            (2, 2, 1024, 1024, 1536, 128, True, 256, False, False),
        ],
        ids=[
            "pfull_s384_prior4320_kv4320_cache",
            "pfull_kb16_vtm_s384_prior4320_kv4320_cache",
            "pfull_causal_s2048_prior2048",
            "pfull_gqa4_s512_prior8192_kv4096_d64",
            "pfull_swa256_s1024_prior1536",
        ],
    )
    def test_attention_cte_prior_full(
        self,
        test_manager: Orchestrator,
        collector: IMetricsCollector,
        platform_target: Platforms,
        bs,
        bs_kv,
        seqlen_q,
        seqlen_kv,
        seqlen_prior,
        d,
        causal_mask,
        sliding_window,
        cache_softmax,
        cp_layouts,
    ):
        """Prefix caching with the whole prior used (``prior_full``): the prior's K tiles skip the dynamic
        prior_used_len mask, so the expected values are those of the masked call."""
        np.random.seed(42)
        compiler_args = CompilerArgs(platform_target=platform_target)

        def input_generator(test_config):
            kernel_input = build_attention_cte_input(
                bs=bs,
                bs_kv=bs_kv,
                d=d,
                dtype=nl.bfloat16,
                seqlen_q=seqlen_q,
                seqlen_kv=seqlen_kv,
                is_prefix_caching=True,
                seqlen_kv_prior=seqlen_prior,
                prior_used_len=seqlen_prior,
                tp_q=True,
                tp_k=False,
                tp_out=False,
                sink=False,
                softmax_scale=1.0,
                causal_mask=causal_mask,
                sliding_window=sliding_window,
                use_cp=False,
                cp_strided_q_slicing=False,
                cp_degree=None,
                cp_rank_id=None,
                cache_softmax=cache_softmax,
            )
            kernel_input["prior_full"] = True
            if cp_layouts:
                kernel_input["k"] = self._k_rank_blocks(kernel_input["k"], 16)
                kernel_input["k_prior"] = self._k_rank_blocks(kernel_input["k_prior"], 16)
                kernel_input["v"] = self._v_token_major(kernel_input["v"])
                kernel_input["v_prior"] = self._v_token_major(kernel_input["v_prior"])
                kernel_input["k_blocks"] = 16
                kernel_input["v_token_major"] = True
            return kernel_input

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=attention_cte,
            torch_ref=torch_ref_wrapper(attention_cte_torch_ref),
            kernel_input_generator=input_generator,
            output_tensor_descriptor=_output_tensors,
            collector=collector,
        )
        framework.run_test(
            test_config=None,
            compiler_args=compiler_args,
            rtol=2e-2,
            atol=1e-5,
        )

    # ── Banded position bias ──
    # Column layout requirements (matches the kernel's validation):
    #   left pad  >= _Q_GRP_SZ - 1 = 127  (shear undershoot guard)
    #   right pad >= _K_TILE_SZ - 1 = 511 (shear overshoot guard)
    _BANDED_LEFT_PAD = 127
    _BANDED_RIGHT_PAD = 511

    @staticmethod
    def _dense_active_to_banded(
        dense_active: np.ndarray,  # [bs, seqlen_q, seqlen_k_active]
        active_band_width: int,
        active_origin: int,
    ) -> np.ndarray:
        """Pack a dense active-region bias into banded layout.

        ``banded[b, q, j] = dense_active[b, q, q + j + active_origin]`` when in-range,
        zero outside. Returns ``[bs, seqlen_q, active_band_width]``.
        """
        bs, seqlen_q, seqlen_k_active = dense_active.shape
        out = np.zeros((bs, seqlen_q, active_band_width), dtype=dense_active.dtype)
        for q in range(seqlen_q):
            for j in range(active_band_width):
                k = q + j + active_origin
                if 0 <= k < seqlen_k_active:
                    out[:, q, j] = dense_active[:, q, k]
        return out

    @classmethod
    def _pack_banded(
        cls,
        bs: int,
        seqlen_q: int,
        seqlen_k_active: int,
        seqlen_k_prior_padded: int,
        prior_band_width: int,
        active_band_width: int,
        active_origin: int,
        dense_full: np.ndarray,  # [bs, seqlen_q, prior_padded + active]
    ):
        """Build the padded banded bias tensor expected by ``attention_cte``.

        Returns ``(banded, active_offset, total_band_cols)`` where the last axis of
        ``banded`` is laid out as:
          [0, prior_band_width)                                : rectangular prior band
          [prior_band_width, active_offset)                    : zero left-pad
          [active_offset, active_offset + active_band_width)   : sheared active band
          [active_offset + active_band_width, total_band_cols) : zero right-pad
        """
        active_offset = prior_band_width + cls._BANDED_LEFT_PAD
        total_band_cols = active_offset + active_band_width + cls._BANDED_RIGHT_PAD

        banded = np.zeros((bs, seqlen_q, total_band_cols), dtype=dense_full.dtype)

        if prior_band_width > 0:
            banded[:, :, :prior_band_width] = dense_full[:, :, :prior_band_width]

        active_full = dense_full[:, :, seqlen_k_prior_padded : seqlen_k_prior_padded + seqlen_k_active]
        banded[:, :, active_offset : active_offset + active_band_width] = cls._dense_active_to_banded(
            active_full, active_band_width, active_origin
        )

        return banded, active_offset, total_band_cols

    @pytest.mark.parametrize(
        "bs, bs_kv, seqlen, d, sliding_window, prior_band_width, seqlen_prior, prior_used_len, use_sink, bias_scale",
        [
            # SWA only (no prior band, no prefix caching).
            (1, None, 256, 64, 128, 0, None, None, False, 0.01),
            (1, None, 512, 128, 128, 0, None, None, False, 0.01),
            (2, None, 256, 64, 128, 0, None, None, False, 0.01),
            # SWA + prefix caching (prior band active).
            (1, None, 256, 64, 128, 128, 128, 128, False, 0.01),
            (1, None, 256, 64, 128, 128, 128, 64, False, 0.01),
            pytest.param(1, None, 256, 64, 128, 128, 128, 0, False, 0.01, marks=pytest.mark.fast),
            # GQA + sinks.
            pytest.param(4, 2, 256, 64, 128, 128, 128, 128, True, 0.01, marks=pytest.mark.fast),
            (4, 2, 256, 64, 128, 128, 128, 64, True, 0.01),
            # Production scale.
            (1, None, 1024, 128, 128, 0, None, None, False, 0.01),
            (1, None, 2048, 128, 128, 0, None, None, False, 0.01),
            (1, None, 4096, 128, 128, 0, None, None, False, 0.01),
            (1, None, 8192, 128, 128, 0, None, None, False, 0.01),
            # Prior band spans two 512 K-tiles with a narrow band -> banded prior
            # out-of-band (return False) + partial-band memset arcs (3562/3567/3737).
            pytest.param(1, None, 256, 64, 128, 128, 640, 600, False, 0.01, marks=pytest.mark.fast),
            (1, None, 256, 64, 128, 0, None, None, False, 5.0),
            (1, None, 256, 64, 128, 128, 128, 64, False, 5.0),
            (4, 2, 256, 64, 128, 128, 128, 128, True, 5.0),
        ],
        ids=[
            "swa_s256_d64",
            "swa_s512_d128",
            "swa_bs2_s256_d64",
            "swa_prefix_s256_prior128_pul128",
            "swa_prefix_s256_prior128_pul64",
            "swa_prefix_s256_prior128_pul0",
            "gqa_sink_swa_prefix_s256_pul128",
            "gqa_sink_swa_prefix_s256_pul64",
            "swa_s1024_d128",
            "swa_s2048_d128",
            "swa_s4096_d128",
            "swa_s8192_d128",
            "swa_prefix_prior_oob_s256_prior640_pul600",
            "swa_s256_d64_bias5",
            "swa_prefix_s256_prior128_pul64_bias5",
            "gqa_sink_swa_prefix_s256_pul128_bias5",
        ],
    )
    def test_attention_cte_position_bias_banded(
        self,
        test_manager: Orchestrator,
        collector: IMetricsCollector,
        platform_target: Platforms,
        bs,
        bs_kv,
        seqlen,
        d,
        sliding_window,
        prior_band_width,
        seqlen_prior,
        prior_used_len,
        use_sink,
        bias_scale,
    ):
        """Banded ``position_bias`` with causal SWA. Builds the banded tensor from
        an equivalent dense bias (zeroed outside the band) so both kernel and
        reference compute the same thing.

        The kernel gets the banded tensor + ``bias_band_params``; the torch ref
        gets the equivalent dense bias (since the reference operates on dense
        tensors only)."""
        self._run_position_bias_banded(
            test_manager,
            collector,
            platform_target,
            bs=bs,
            bs_kv=bs_kv,
            seqlen=seqlen,
            d=d,
            sliding_window=sliding_window,
            prior_band_width=prior_band_width,
            seqlen_prior=seqlen_prior,
            prior_used_len=prior_used_len,
            use_sink=use_sink,
            bias_scale=bias_scale,
            active_band_width=sliding_window,
        )

    @pytest.mark.fast
    def test_attention_cte_position_bias_banded_prior_only(
        self,
        test_manager: Orchestrator,
        collector: IMetricsCollector,
        platform_target: Platforms,
    ):
        """Banded ``position_bias`` with an empty active band: only prior K tiles carry bias."""
        self._run_position_bias_banded(
            test_manager,
            collector,
            platform_target,
            bs=1,
            bs_kv=None,
            seqlen=256,
            d=64,
            sliding_window=128,
            prior_band_width=128,
            seqlen_prior=128,
            prior_used_len=128,
            use_sink=False,
            bias_scale=0.01,
            active_band_width=0,
        )

    def _run_position_bias_banded(
        self,
        test_manager: Orchestrator,
        collector: IMetricsCollector,
        platform_target: Platforms,
        *,
        bs,
        bs_kv,
        seqlen,
        d,
        sliding_window,
        prior_band_width,
        seqlen_prior,
        prior_used_len,
        use_sink,
        bias_scale,
        active_band_width,
    ):
        """Run attention_cte with a banded bias built from an equivalent dense bias zeroed outside the band."""
        if platform_target.is_trn3():
            pytest.xfail("NKI-2105: nc_matmul(accumulate=True) broken on trn3")
        np.random.seed(42)
        compiler_args = CompilerArgs(platform_target=platform_target)

        from nkilib.core.utils.allocator import align_to

        bs_kv_actual = bs_kv if bs_kv is not None else bs
        assert bs % bs_kv_actual == 0, f"bs={bs} must be a multiple of bs_kv={bs_kv_actual}"

        active_origin = -(active_band_width - 1)  # column (active_band_width-1) == diagonal (causal SWA)

        is_prefix_caching = seqlen_prior is not None
        seqlen_k_prior_padded = align_to(seqlen_prior, 512) if is_prefix_caching else 0
        seqlen_kv_total = seqlen_k_prior_padded + seqlen

        # Build a dense bias in the kernel's padded layout, then zero-fill outside
        # the band so the banded repacking is lossless; pack the banded tensor.
        dense_f32 = (
            np.asarray(
                np_random_sample()(shape=(bs, seqlen, seqlen_kv_total), dtype=nl.bfloat16),
                dtype=np.float32,
            )
            * bias_scale
        )

        # Zero prior padding past prior_band_width.
        if prior_band_width < seqlen_k_prior_padded:
            dense_f32[:, :, prior_band_width:seqlen_k_prior_padded] = 0.0
        # Zero active outside [q + active_origin, q + active_origin + active_band_width).
        for q_idx in range(seqlen):
            k_lo = q_idx + 0 + active_origin
            k_hi = q_idx + active_band_width + active_origin
            active_start = seqlen_k_prior_padded
            k_lo_clamped = max(k_lo, 0)
            k_hi_clamped = min(k_hi, seqlen)
            dense_f32[:, q_idx, active_start : active_start + k_lo_clamped] = 0.0
            dense_f32[:, q_idx, active_start + k_hi_clamped : active_start + seqlen] = 0.0

        dense_bf16 = dt.static_cast(dense_f32, nl.bfloat16)

        banded_f32, active_offset, _total = self._pack_banded(
            bs=bs,
            seqlen_q=seqlen,
            seqlen_k_active=seqlen,
            seqlen_k_prior_padded=seqlen_k_prior_padded,
            prior_band_width=prior_band_width,
            active_band_width=active_band_width,
            active_origin=active_origin,
            dense_full=dense_f32,
        )
        banded_bf16 = dt.static_cast(banded_f32, nl.bfloat16)

        bias_band_params = {
            "prior_band_width": prior_band_width,
            "active_offset": active_offset,
            "active_band_width": active_band_width,
            "active_origin": active_origin,
        }

        # Kernel inputs: banded bias.
        def input_generator(test_config):
            inputs = build_attention_cte_input(
                bs=bs,
                bs_kv=bs_kv_actual,
                d=d,
                dtype=nl.bfloat16,
                seqlen_q=seqlen,
                seqlen_kv=seqlen,
                is_prefix_caching=is_prefix_caching,
                seqlen_kv_prior=seqlen_prior,
                prior_used_len=prior_used_len,
                tp_q=True,
                tp_k=False,
                tp_out=False,
                sink=use_sink,
                softmax_scale=1.0,
                causal_mask=True,
                sliding_window=sliding_window,
                use_cp=False,
                cp_strided_q_slicing=False,
                cp_degree=None,
                cp_rank_id=None,
                cache_softmax=False,
                position_bias=banded_bf16,
                bias_layout="banded",
                bias_band_params=bias_band_params,
            )
            return inputs

        # Reference sees the equivalent dense bias; the kernel-only knobs are
        # accepted (and ignored) by ``attention_cte_torch_ref``. Use an explicit
        # signature (no **kwargs) so ``torch_ref_wrapper``'s kernel/ref signature
        # check passes. Promote the dense bias to a torch tensor to match the
        # wrapper's numpy->torch conversion path.
        import torch as _torch  # local import to avoid adding a module-level dep

        dense_bias_torch_input = _torch.from_numpy(np.asarray(dense_bf16, dtype=np.float32))

        def _torch_ref_dense(
            q,
            k,
            v,
            scale,
            causal_mask,
            k_prior,
            v_prior,
            prior_used_len,
            sink,
            sliding_window,
            tp_q,
            tp_k,
            tp_out,
            cache_softmax,
            softmax_dtype,
            mm_out_dtype,
            cp_offset,
            global_cp_deg,
            cp_strided_q_slicing,
            bound_min,
            bound_max,
            position_bias,
            bias_layout,
            bias_band_params,
            cp_striped_input=False,
            skip_output_normalization=False,
            allow_vector_exp=True,
            out_dtype=None,
            k_blocks=1,
            v_token_major=False,
            prior_full=False,
        ):
            return attention_cte_torch_ref(
                q=q,
                k=k,
                v=v,
                scale=scale,
                causal_mask=causal_mask,
                k_prior=k_prior,
                v_prior=v_prior,
                prior_used_len=prior_used_len,
                sink=sink,
                sliding_window=sliding_window,
                tp_q=tp_q,
                tp_k=tp_k,
                tp_out=tp_out,
                cache_softmax=cache_softmax,
                softmax_dtype=softmax_dtype,
                mm_out_dtype=mm_out_dtype,
                cp_offset=cp_offset,
                global_cp_deg=global_cp_deg,
                cp_strided_q_slicing=cp_strided_q_slicing,
                bound_min=bound_min,
                bound_max=bound_max,
                cp_striped_input=cp_striped_input,
                skip_output_normalization=skip_output_normalization,
                # Replace banded bias with the equivalent dense bias for the reference.
                position_bias=dense_bias_torch_input,
                k_blocks=k_blocks,
                v_token_major=v_token_major,
                prior_full=prior_full,
            )

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=attention_cte,
            torch_ref=torch_ref_wrapper(_torch_ref_dense),
            kernel_input_generator=input_generator,
            output_tensor_descriptor=_output_tensors,
            collector=collector,
        )
        framework.run_test(
            test_config=None,
            compiler_args=compiler_args,
            rtol=2e-2,
            atol=1e-5,
        )


@pytest_marks(["attention", "cte", "model", "mx"])
@final
class TestAttentionCteModel:
    """Model-driven tests for Attention CTE kernel, organized by tier."""

    _ATTN_MODEL_PARAMS = "bs, gqa_factor, seqlen_kv, seqlen_kv_prior, prior_used_len, cp_degree, cp_rank_id, d, sliding_window, causal_mask, tp_q, tp_k, tp_out, sink"

    _OPTIMAL_PARAMS, _OPTIMAL_IDS = (
        prepare_model_parametrize({ModelTestType.OPTIMAL: attention_cte_model_configs.get(ModelTestType.OPTIMAL, [])})
        if attention_cte_model_configs
        else ([], [])
    )

    def _run_model_test(self, **kwargs):
        """Common test logic for model tiers."""
        test_manager = kwargs["test_manager"]
        collector = kwargs["collector"]
        platform_target = kwargs["platform_target"]
        bs = kwargs["bs"]
        gqa_factor = kwargs["gqa_factor"]
        seqlen_kv = kwargs["seqlen_kv"]
        cp_degree = kwargs["cp_degree"]
        cp_rank_id = kwargs["cp_rank_id"]
        d = kwargs["d"]
        sliding_window = kwargs["sliding_window"]

        seqlen_q = seqlen_kv // cp_degree
        use_cp = cp_degree > 1
        cp_strided_q_slicing = cp_degree > 1
        compiler_args = CompilerArgs(logical_nc_config=2, platform_target=platform_target)
        TestRangedAttentionCTEKernels().run_attention_cte_test(
            test_manager=test_manager,
            compiler_args=compiler_args,
            collector=collector,
            bool_dims={
                CAUSAL_MASK_DIM_NAME: kwargs["causal_mask"],
                TP_Q_DIM_NAME: kwargs["tp_q"],
                TP_K_DIM_NAME: kwargs["tp_k"],
                TP_OUT_DIM_NAME: kwargs["tp_out"],
                SINK_DIM_NAME: kwargs["sink"],
            },
            bs=bs,
            bs_kv=bs // gqa_factor,
            cache_softmax=False,
            cp_degree=cp_degree,
            d=d,
            dtype=nl.bfloat16,
            seqlen_kv=seqlen_kv,
            seqlen_kv_prior=kwargs["seqlen_kv_prior"],
            prior_used_len=kwargs["prior_used_len"],
            seqlen_q=seqlen_q,
            sliding_window=sliding_window,
            softmax_scale=1.0,
            cp_rank_id=cp_rank_id,
            use_cp=use_cp,
            cp_strided_q_slicing=cp_strided_q_slicing,
        )

    @pytest.mark.optimal
    @pytest.mark.parametrize(_ATTN_MODEL_PARAMS, _OPTIMAL_PARAMS, ids=_OPTIMAL_IDS)
    def test_optimal(
        self,
        test_manager: Orchestrator,
        collector: IMetricsCollector,
        platform_target: Platforms,
        bs,
        gqa_factor,
        seqlen_kv,
        seqlen_kv_prior,
        prior_used_len,
        cp_degree,
        cp_rank_id,
        d,
        sliding_window,
        causal_mask,
        tp_q,
        tp_k,
        tp_out,
        sink,
    ):
        """OPTIMAL: Performance-optimized model configs."""
        kwargs = {k: v for k, v in locals().items() if k != "self"}
        self._run_model_test(**kwargs)
