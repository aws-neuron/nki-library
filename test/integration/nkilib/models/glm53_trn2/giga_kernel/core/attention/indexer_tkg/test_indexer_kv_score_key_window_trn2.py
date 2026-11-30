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

"""The indexer score over two complementary key windows against the whole-range score, bit for bit.

This is how the two programs of an LNC2 launch split a rank's keys: each scores one half, and only one
writes this step's keys into the cache. The step's own positions straddle the split, so the exact-mode
current-key overlay is exercised on both sides of it. The whole-range arm is also checked against the
torch reference, so windows that agree with a wrong whole still fail.
"""

from typing import Any

import ml_dtypes
import nki
import nki.language as nl
import numpy as np
import numpy.typing as npt
import pytest
from nkilib.models.glm53_trn2.giga_kernel.core.attention.indexer_tkg.indexer_kv_score import indexer_kv_score
from nkilib.models.glm53_trn2.giga_kernel.core.attention.indexer_tkg.indexer_torch import (
    indexer_kv_score_torch_ref,
    indexer_residency_mask_np,
)
from typing_extensions import override

from test.utils.common_dataclasses import (
    CompilerArgs,
    CustomValidator,
    CustomValidatorWithOutputTensorData,
    InferenceArgs,
    Platforms,
)
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

TOKENS = 8
HIDDEN = 512
NUM_HEADS = 32
HEAD_DIM = 128
ROPE_DIM = 64
NORM_EPS = 1e-6
BF16 = ml_dtypes.bfloat16


@nki.jit
def _whole_and_windows(
    q: nl.NkiTensor,
    hidden_states: nl.NkiTensor,
    wk: nl.NkiTensor,
    k_norm_weight: nl.NkiTensor,
    k_norm_bias: nl.NkiTensor,
    weights_proj: nl.NkiTensor,
    cos: nl.NkiTensor,
    sin: nl.NkiTensor,
    k_cache_whole: nl.NkiTensor,
    k_cache_windows: nl.NkiTensor,
    new_slot_mapping: nl.NkiTensor,
    positions: nl.NkiTensor,
    mask_add: nl.NkiTensor,
    num_heads: int,
    rope_dim: int,
    key_base: int,
    norm_eps: float,
):
    """The whole-range score, then the same keys as two windows of which only the first writes."""
    common = {
        "q": q,
        "hidden_states": hidden_states,
        "wk": wk,
        "k_norm_weight": k_norm_weight,
        "k_norm_bias": k_norm_bias,
        "weights_proj": weights_proj,
        "cos": cos,
        "sin": sin,
        "new_slot_mapping": new_slot_mapping,
        "positions": positions,
        "mask_add": mask_add,
        "num_heads": num_heads,
        "rope_dim": rope_dim,
        "key_base": key_base,
        "norm_eps": norm_eps,
    }
    half = k_cache_whole.shape[0] // 2
    scores_whole, cache_whole = indexer_kv_score(k_cache=k_cache_whole, **common)
    scores_lo, _ = indexer_kv_score(k_cache=k_cache_windows, key_start=0, key_count=half, **common)
    scores_hi, cache_windows = indexer_kv_score(
        k_cache=k_cache_windows, key_start=half, key_count=half, write_key_cache=False, **common
    )
    return scores_whole, scores_lo, scores_hi, cache_whole, cache_windows


def _whole_and_windows_ref(
    q,
    hidden_states,
    wk,
    k_norm_weight,
    k_norm_bias,
    weights_proj,
    cos,
    sin,
    k_cache_whole,
    k_cache_windows,
    new_slot_mapping,
    positions,
    mask_add,
    num_heads,
    rope_dim,
    key_base,
    norm_eps,
):
    del k_cache_windows
    ref = indexer_kv_score_torch_ref(
        q=q,
        hidden_states=hidden_states,
        wk=wk,
        k_norm_weight=k_norm_weight,
        k_norm_bias=k_norm_bias,
        weights_proj=weights_proj,
        cos=cos,
        sin=sin,
        k_cache=k_cache_whole,
        new_slot_mapping=new_slot_mapping,
        positions=positions,
        mask_add=mask_add,
        num_heads=num_heads,
        rope_dim=rope_dim,
        key_base=key_base,
        norm_eps=norm_eps,
    )
    half = k_cache_whole.shape[0] // 2
    scores = ref["index_scores"]
    return {
        "scores_whole": scores,
        "scores_lo": scores[:, 0:half],
        "scores_hi": scores[:, half:],
        "cache_whole": ref["k_cache"],
        "cache_windows": ref["k_cache"],
    }


windows_ref = torch_ref_wrapper(_whole_and_windows_ref)


@pytest.mark.platforms(exclude=[platform for platform in Platforms if platform != Platforms.TRN2])
@pytest.mark.parametrize("num_keys", [pytest.param(16384, marks=pytest.mark.fast), 131072])
def test_indexer_kv_score_key_windows(test_manager: Orchestrator, num_keys: int, platform_target: Platforms):
    rng = np.random.default_rng(42)
    # This step's positions straddle the window boundary, so each window owns some current keys.
    base = num_keys // 2 - TOKENS // 2

    def rand(shape, std=0.05):
        return np.asarray(rng.normal(scale=std, size=shape), BF16)

    def build(_config):
        positions = np.arange(base, base + TOKENS, dtype=np.int32)
        cache = rand((num_keys, HEAD_DIM))
        return {
            "q": rand((TOKENS, NUM_HEADS * HEAD_DIM)),
            "hidden_states": rand((TOKENS, HIDDEN)),
            "wk": rand((HIDDEN, HEAD_DIM)),
            "k_norm_weight": np.ones((1, HEAD_DIM), dtype=np.float32),
            "k_norm_bias": np.zeros((1, HEAD_DIM), dtype=np.float32),
            "weights_proj": rand((HIDDEN, NUM_HEADS)),
            "cos": np.ones((TOKENS, ROPE_DIM // 2), dtype=np.float32),
            "sin": np.zeros((TOKENS, ROPE_DIM // 2), dtype=np.float32),
            "k_cache_whole.must_alias_input": cache.copy(),
            "k_cache_windows.must_alias_input": cache.copy(),
            "new_slot_mapping": positions.copy(),
            "positions": positions,
            "mask_add": indexer_residency_mask_np(positions, 0, num_keys, TOKENS),
            "num_heads": NUM_HEADS,
            "rope_dim": ROPE_DIM,
            "key_base": 0,
            "norm_eps": NORM_EPS,
        }

    def output_tensor_descriptor(ki):
        cache = ki["k_cache_whole.must_alias_input"]
        return {
            "scores_whole": np.zeros((TOKENS, num_keys), dtype=BF16),
            "scores_lo": np.zeros((TOKENS, num_keys // 2), dtype=BF16),
            "scores_hi": np.zeros((TOKENS, num_keys // 2), dtype=BF16),
            "cache_whole": np.zeros_like(cache),
            "cache_windows": np.zeros_like(cache),
        }

    def comparator(golden, output_tensors):
        seen: dict[str, np.ndarray] = {}

        def as_u16(name: str, arr) -> np.ndarray:
            return np.ascontiguousarray(arr).view(np.uint16).reshape(output_tensors[name].shape)

        def windows_match() -> bool:
            if not {"scores_whole", "scores_lo", "scores_hi"} <= seen.keys():
                return True
            joined = np.concatenate([seen["scores_lo"], seen["scores_hi"]], axis=1)
            mismatch = int(np.count_nonzero(joined != seen["scores_whole"]))
            print(f"[scores] windows vs whole: {mismatch}/{joined.size} bf16 differ")
            return mismatch == 0

        def validator_for(name: str):
            class WindowValidator(CustomValidator):
                @override
                def validate(self, inference_output: npt.NDArray[Any]) -> bool:
                    seen[name] = as_u16(name, inference_output)
                    ok = True
                    if name == "scores_whole":
                        got = seen[name].view(BF16).astype(np.float64).reshape(-1)
                        ref = golden[name]
                        ref = ref.float().numpy() if hasattr(ref, "float") else np.asarray(ref, np.float32)
                        want = ref.astype(BF16).astype(np.float64).reshape(-1)
                        live = want > -1e29
                        rel = np.linalg.norm(got[live] - want[live]) / max(np.linalg.norm(want[live]), 1e-30)
                        masked_ok = bool((got[~live] <= -1e29).all())
                        print(f"[{name}] rel err vs torch {rel:.3e} masked_ok={masked_ok}")
                        ok = rel < 2e-2 and masked_ok
                    if name.startswith("cache") and {"cache_whole", "cache_windows"} <= seen.keys():
                        mismatch = int(np.count_nonzero(seen["cache_whole"] != seen["cache_windows"]))
                        print(f"[cache] windows vs whole: {mismatch} bf16 differ")
                        ok = mismatch == 0
                    return ok and windows_match()

            return WindowValidator

        return {
            name: CustomValidatorWithOutputTensorData(
                validator=validator_for(name), output_ndarray=output_tensors[name]
            )
            for name in output_tensors
        }

    UnitTestFramework(
        test_manager=test_manager,
        kernel_entry=_whole_and_windows,
        torch_ref=windows_ref,
        kernel_input_generator=build,
        output_tensor_descriptor=output_tensor_descriptor,
    ).run_test(
        test_config=None,
        compiler_args=CompilerArgs(logical_nc_config=1, platform_target=platform_target),
        rtol=0,
        atol=0,
        inference_args=InferenceArgs(enable_determinism_check=False, num_runs=1),
        custom_comparator=comparator,
    )
