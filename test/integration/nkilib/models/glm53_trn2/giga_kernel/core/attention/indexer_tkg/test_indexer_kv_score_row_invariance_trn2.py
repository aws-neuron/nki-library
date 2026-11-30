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

"""Trn2 regression test for exact-indexer row isolation.

The production decode has one real row followed by seven filler rows.  With only
row 0 owning a current cache slot, changing the filler positions must not change
row 0's score or any cache byte.
"""

from typing import Any

import ml_dtypes
import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np
import numpy.typing as npt
import pytest
import torch
from nkilib.models.glm53_trn2.giga_kernel.core.attention.indexer_tkg.indexer_kv_score import indexer_kv_score
from nkilib.models.glm53_trn2.giga_kernel.core.attention.indexer_tkg.indexer_topk_local import (
    indexer_topk_local,
)
from nkilib.models.glm53_trn2.giga_kernel.core.attention.indexer_tkg.indexer_torch import (
    indexer_kv_score_torch_ref,
    indexer_residency_mask_np,
    indexer_topk_local_torch_ref,
)
from typing_extensions import override

from test.utils.common_dataclasses import (
    CompilerArgs,
    CustomValidator,
    CustomValidatorWithOutputTensorData,
    InferenceArgs,
    Platforms,
)
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

TOKENS = 8
HIDDEN = 512
NUM_HEADS = 32
HEAD_DIM = 128
ROPE_DIM = 64
NUM_KEYS = 4096
TOPK = 128
CURRENT_POSITION = 4063
KEY_BASE = 0
NORM_EPS = 1e-6
BF16 = ml_dtypes.bfloat16


@nki.jit
def _paired_exact_indexer_kv_score(
    q: nl.NkiTensor,
    hidden_states: nl.NkiTensor,
    wk: nl.NkiTensor,
    k_norm_weight: nl.NkiTensor,
    k_norm_bias: nl.NkiTensor,
    weights_proj: nl.NkiTensor,
    cos: nl.NkiTensor,
    sin: nl.NkiTensor,
    k_cache_constant: nl.NkiTensor,
    k_cache_sequential: nl.NkiTensor,
    new_slot_mapping: nl.NkiTensor,
    positions_constant: nl.NkiTensor,
    positions_sequential: nl.NkiTensor,
    mask_add: nl.NkiTensor,
    num_heads: int,
    rope_dim: int,
    key_base: int,
    topk: int,
    norm_eps: float = 1e-6,
) -> tuple[
    nl.NkiTensor,
    nl.NkiTensor,
    nl.NkiTensor,
    nl.NkiTensor,
    nl.NkiTensor,
    nl.NkiTensor,
    nl.NkiTensor,
    nl.NkiTensor,
]:
    """Run both position arms through one compiled exact-indexer component."""
    scores_constant, cache_constant = indexer_kv_score(
        q=q,
        hidden_states=hidden_states,
        wk=wk,
        k_norm_weight=k_norm_weight,
        k_norm_bias=k_norm_bias,
        weights_proj=weights_proj,
        cos=cos,
        sin=sin,
        k_cache=k_cache_constant,
        new_slot_mapping=new_slot_mapping,
        positions=positions_constant,
        mask_add=mask_add,
        num_heads=num_heads,
        rope_dim=rope_dim,
        key_base=key_base,
        norm_eps=norm_eps,
    )
    scores_sequential, cache_sequential = indexer_kv_score(
        q=q,
        hidden_states=hidden_states,
        wk=wk,
        k_norm_weight=k_norm_weight,
        k_norm_bias=k_norm_bias,
        weights_proj=weights_proj,
        cos=cos,
        sin=sin,
        k_cache=k_cache_sequential,
        new_slot_mapping=new_slot_mapping,
        positions=positions_sequential,
        mask_add=mask_add,
        num_heads=num_heads,
        rope_dim=rope_dim,
        key_base=key_base,
        norm_eps=norm_eps,
    )
    values_constant, selected_constant = indexer_topk_local(scores_constant, topk, key_base)
    values_sequential, selected_sequential = indexer_topk_local(scores_sequential, topk, key_base)

    values_constant_out = nl.ndarray(values_constant.shape, dtype=values_constant.dtype, buffer=nl.shared_hbm)
    values_sequential_out = nl.ndarray(values_sequential.shape, dtype=values_sequential.dtype, buffer=nl.shared_hbm)
    selected_constant_out = nl.ndarray(
        selected_constant.shape,
        dtype=selected_constant.dtype,
        buffer=nl.shared_hbm,
    )
    selected_sequential_out = nl.ndarray(
        selected_sequential.shape,
        dtype=selected_sequential.dtype,
        buffer=nl.shared_hbm,
    )
    nisa.dma_copy(dst=values_constant_out, src=values_constant)
    nisa.dma_copy(dst=values_sequential_out, src=values_sequential)
    nisa.dma_copy(dst=selected_constant_out, src=selected_constant)
    nisa.dma_copy(dst=selected_sequential_out, src=selected_sequential)

    return (
        scores_constant,
        scores_sequential,
        values_constant_out,
        values_sequential_out,
        selected_constant_out,
        selected_sequential_out,
        cache_constant,
        cache_sequential,
    )


def _paired_exact_indexer_kv_score_torch_ref(
    q: torch.Tensor,
    hidden_states: torch.Tensor,
    wk: torch.Tensor,
    k_norm_weight: torch.Tensor,
    k_norm_bias: torch.Tensor,
    weights_proj: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    k_cache_constant: torch.Tensor,
    k_cache_sequential: torch.Tensor,
    new_slot_mapping: torch.Tensor,
    positions_constant: torch.Tensor,
    positions_sequential: torch.Tensor,
    mask_add: torch.Tensor,
    num_heads: int,
    rope_dim: int,
    key_base: int,
    topk: int,
    norm_eps: float = 1e-6,
) -> dict[str, torch.Tensor]:
    """Torch oracle for the two exact-indexer arms."""
    common: dict[str, Any] = {
        "q": q,
        "hidden_states": hidden_states,
        "wk": wk,
        "k_norm_weight": k_norm_weight,
        "k_norm_bias": k_norm_bias,
        "weights_proj": weights_proj,
        "cos": cos,
        "sin": sin,
        "new_slot_mapping": new_slot_mapping,
        "mask_add": mask_add,
        "num_heads": num_heads,
        "rope_dim": rope_dim,
        "key_base": key_base,
        "norm_eps": norm_eps,
    }
    constant = indexer_kv_score_torch_ref(
        k_cache=k_cache_constant,
        positions=positions_constant,
        **common,
    )
    sequential = indexer_kv_score_torch_ref(
        k_cache=k_cache_sequential,
        positions=positions_sequential,
        **common,
    )
    selected_constant = indexer_topk_local_torch_ref(constant["index_scores"], topk, key_base)
    selected_sequential = indexer_topk_local_torch_ref(sequential["index_scores"], topk, key_base)
    return {
        "scores_constant": constant["index_scores"],
        "scores_sequential": sequential["index_scores"],
        "values_constant": selected_constant["cand_values"],
        "values_sequential": selected_sequential["cand_values"],
        "selected_constant": selected_constant["cand_positions"],
        "selected_sequential": selected_sequential["cand_positions"],
        "cache_constant": constant["k_cache"],
        "cache_sequential": sequential["k_cache"],
    }


paired_ref = torch_ref_wrapper(_paired_exact_indexer_kv_score_torch_ref)


def _random_bf16(rng: np.random.Generator, shape: tuple[int, ...], std: float = 0.05) -> np.ndarray:
    return np.asarray(rng.normal(scale=std, size=shape), BF16)


def _build_inputs() -> dict:
    rng = np.random.default_rng(42)

    q = _random_bf16(rng, (TOKENS, NUM_HEADS * HEAD_DIM))
    hidden_states = _random_bf16(rng, (TOKENS, HIDDEN))
    q[1:] = 0
    hidden_states[1:] = 0

    cache = _random_bf16(rng, (NUM_KEYS, HEAD_DIM))
    slots = np.full(TOKENS, -1, dtype=np.int32)
    slots[0] = CURRENT_POSITION - KEY_BASE

    return {
        "q": q,
        "hidden_states": hidden_states,
        "wk": _random_bf16(rng, (HIDDEN, HEAD_DIM)),
        "k_norm_weight": np.ones((1, HEAD_DIM), dtype=np.float32),
        "k_norm_bias": np.zeros((1, HEAD_DIM), dtype=np.float32),
        "weights_proj": _random_bf16(rng, (HIDDEN, NUM_HEADS)),
        "cos": np.ones((TOKENS, ROPE_DIM // 2), dtype=np.float32),
        "sin": np.zeros((TOKENS, ROPE_DIM // 2), dtype=np.float32),
        "k_cache_constant.must_alias_input": cache.copy(),
        "k_cache_sequential.must_alias_input": cache.copy(),
        "new_slot_mapping": slots,
        "positions_constant": np.full(TOKENS, CURRENT_POSITION, dtype=np.int32),
        "positions_sequential": np.arange(
            CURRENT_POSITION,
            CURRENT_POSITION + TOKENS,
            dtype=np.int32,
        ),
        # Both arms start at CURRENT_POSITION, so one residency mask serves them.
        "mask_add": indexer_residency_mask_np([CURRENT_POSITION], KEY_BASE, NUM_KEYS, TOKENS),
        "num_heads": NUM_HEADS,
        "rope_dim": ROPE_DIM,
        "key_base": KEY_BASE,
        "topk": TOPK,
        "norm_eps": NORM_EPS,
    }


@pytest_test_metadata(name="GLM53 exact indexer row invariance on Trn2")
@pytest_marks(["attention", "indexer", "dsa", "tkg", "glm53"])
class TestGlm53ExactIndexerRowInvarianceTrn2:
    @pytest.mark.fast
    @pytest.mark.platforms(exclude=[platform for platform in Platforms if platform != Platforms.TRN2])
    def test_row0_is_invariant_to_filler_positions(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
    ) -> None:
        """Compare constant and sequential filler positions bit-for-bit in one NEFF."""

        def output_tensor_descriptor(kernel_inputs):
            score = np.zeros((TOKENS, NUM_KEYS), dtype=BF16)
            snake = (TOKENS, 16, TOPK // 16)
            cache = np.zeros_like(kernel_inputs["k_cache_constant.must_alias_input"])
            return {
                "scores_constant": score.copy(),
                "scores_sequential": score.copy(),
                "values_constant": np.zeros(snake, dtype=BF16),
                "values_sequential": np.zeros(snake, dtype=BF16),
                "selected_constant": np.zeros(snake, dtype=np.int32),
                "selected_sequential": np.zeros(snake, dtype=np.int32),
                "cache_constant": cache.copy(),
                "cache_sequential": cache.copy(),
            }

        def comparator(_golden_dict, output_tensors):
            seen: dict[str, bytes] = {}
            score_row_bytes = NUM_KEYS * np.dtype(BF16).itemsize
            score_elements = NUM_KEYS
            cache_elements = NUM_KEYS * HEAD_DIM

            def check_exact_pair(kind: str) -> bool:
                constant_name = f"{kind}_constant"
                sequential_name = f"{kind}_sequential"
                if constant_name not in seen or sequential_name not in seen:
                    return True

                constant = seen[constant_name]
                sequential = seen[sequential_name]
                if kind == "scores":
                    constant = constant[:score_row_bytes]
                    sequential = sequential[:score_row_bytes]
                    elements = score_elements
                    label = "row0 score"
                else:
                    elements = cache_elements
                    label = "updated cache"

                const_u16 = np.frombuffer(constant, dtype=np.uint16)
                seq_u16 = np.frombuffer(sequential, dtype=np.uint16)
                mismatch = np.flatnonzero(const_u16 != seq_u16)
                print(f"{label}: bit_equal={mismatch.size == 0} mismatched_bf16={mismatch.size}/{elements}")
                if mismatch.size:
                    first = int(mismatch[0])
                    print(
                        f"{label}: first mismatch at bf16 element {first}: "
                        f"0x{int(const_u16[first]):04x} vs 0x{int(seq_u16[first]):04x}"
                    )
                return mismatch.size == 0

            def check_topk() -> bool:
                required = {
                    "scores_constant",
                    "scores_sequential",
                    "values_constant",
                    "values_sequential",
                    "selected_constant",
                    "selected_sequential",
                }
                if not required.issubset(seen):
                    return True

                score = np.frombuffer(seen["scores_constant"][:score_row_bytes], dtype=BF16)
                values = {
                    arm: np.frombuffer(seen[f"values_{arm}"][: TOPK * np.dtype(BF16).itemsize], dtype=BF16)
                    for arm in ("constant", "sequential")
                }
                selected = {
                    arm: np.frombuffer(
                        seen[f"selected_{arm}"][: TOPK * np.dtype(np.int32).itemsize],
                        dtype=np.int32,
                    )
                    for arm in ("constant", "sequential")
                }

                score_f32 = np.asarray(score, np.float32)
                boundary = float(np.sort(score_f32)[-TOPK])
                must_select = set(np.flatnonzero(score_f32 > boundary).tolist())
                tie_count = int((score_f32 == boundary).sum())
                value_multiset_equal = np.array_equal(
                    np.sort(np.asarray(values["constant"], np.float32)),
                    np.sort(np.asarray(values["sequential"], np.float32)),
                )

                ok = value_multiset_equal
                sets: dict[str, set[int]] = {}
                for arm in ("constant", "sequential"):
                    pos = np.asarray(selected[arm], np.int64) - KEY_BASE
                    in_range = bool(((pos >= 0) & (pos < NUM_KEYS)).all())
                    distinct = np.unique(pos).size == TOPK
                    paired = in_range and np.array_equal(
                        np.asarray(values[arm], np.float32),
                        score_f32[pos],
                    )
                    sets[arm] = set(pos.tolist())
                    above_kept = must_select.issubset(sets[arm])
                    below_taken = in_range and bool((score_f32[pos] < boundary).any())
                    print(
                        f"local top-k {arm}: in_range={in_range} distinct={distinct} "
                        f"value_score_paired={paired} above_boundary_kept={above_kept} "
                        f"below_boundary_taken={below_taken}"
                    )
                    ok = ok and in_range and distinct and paired and above_kept and not below_taken

                overlap = len(sets["constant"] & sets["sequential"])
                print(
                    f"local top-k row0: value_multiset_equal={value_multiset_equal} "
                    f"position_overlap={overlap}/{TOPK} boundary={boundary:.7g} tie_count={tie_count}"
                )
                return ok

            def validator_for(name: str):
                class PairValidator(CustomValidator):
                    @override
                    def validate(self, inference_output: npt.NDArray[Any]) -> bool:
                        seen[name] = np.ascontiguousarray(inference_output).tobytes()
                        exact_ok = True
                        if name.startswith("scores"):
                            exact_ok = check_exact_pair("scores")
                        elif name.startswith("cache"):
                            exact_ok = check_exact_pair("cache")
                        return exact_ok and check_topk()

                return PairValidator

            return {
                name: CustomValidatorWithOutputTensorData(
                    validator=validator_for(name),
                    output_ndarray=output_tensors[name],
                )
                for name in output_tensors
            }

        UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=_paired_exact_indexer_kv_score,
            torch_ref=paired_ref,
            kernel_input_generator=lambda _config: _build_inputs(),
            output_tensor_descriptor=output_tensor_descriptor,
        ).run_test(
            test_config=None,
            compiler_args=CompilerArgs(logical_nc_config=2, platform_target=platform_target),
            rtol=0,
            atol=0,
            inference_args=InferenceArgs(enable_determinism_check=False, num_runs=1),
            custom_comparator=comparator,
        )
