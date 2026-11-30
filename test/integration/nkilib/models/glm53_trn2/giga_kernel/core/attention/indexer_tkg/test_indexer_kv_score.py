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
    _rope_leading,
    indexer_kv_score_torch_ref,
    indexer_residency_mask_np,
    indexer_topk_local_torch_ref,
)
from typing_extensions import override

from test.integration.nkilib.models.glm53_trn2.giga_kernel.core.attention.indexer_tkg.test_indexer_utils import (
    ABBREVS,
    GLM53_HIDDEN,
    INDEX_HEAD_DIM,
    INDEX_N_HEADS,
    KEYS_LOCAL,
    NORM_EPS,
    QK_ROPE,
    TOKENS,
    rand,
    rope_tables,
)
from test.utils.common_dataclasses import (
    TKG_INFERENCE_ARGS,
    CompilerArgs,
    CustomValidator,
    CustomValidatorWithOutputTensorData,
    Platforms,
)
from test.utils.pytest_parametrize import pytest_parametrize
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

score_ref = torch_ref_wrapper(indexer_kv_score_torch_ref)


@nki.jit
def _indexer_kv_score_topk(
    q: nl.NkiTensor,
    hidden_states: nl.NkiTensor,
    wk: nl.NkiTensor,
    k_norm_weight: nl.NkiTensor,
    k_norm_bias: nl.NkiTensor,
    weights_proj: nl.NkiTensor,
    cos: nl.NkiTensor,
    sin: nl.NkiTensor,
    k_cache: nl.NkiTensor,
    new_slot_mapping: nl.NkiTensor,
    positions: nl.NkiTensor,
    mask_add: nl.NkiTensor,
    num_heads: int,
    rope_dim: int,
    key_base: int,
    topk: int,
    norm_eps: float = 1e-6,
) -> tuple[nl.NkiTensor, nl.NkiTensor, nl.NkiTensor]:
    """Focused composition matching the layer's score-to-local-top-k boundary."""
    index_scores, k_cache = indexer_kv_score(
        q,
        hidden_states,
        wk,
        k_norm_weight,
        k_norm_bias,
        weights_proj,
        cos,
        sin,
        k_cache,
        new_slot_mapping,
        positions,
        mask_add,
        num_heads,
        rope_dim,
        key_base,
        norm_eps,
    )
    cand_values, cand_positions = indexer_topk_local(index_scores, topk, key_base)
    cand_values_out = nl.ndarray(cand_values.shape, dtype=cand_values.dtype, buffer=nl.shared_hbm)
    cand_positions_out = nl.ndarray(cand_positions.shape, dtype=cand_positions.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=cand_values_out, src=cand_values)
    nisa.dma_copy(dst=cand_positions_out, src=cand_positions)
    return cand_values_out, cand_positions_out, k_cache


def _indexer_kv_score_topk_torch_ref(
    q: torch.Tensor,
    hidden_states: torch.Tensor,
    wk: torch.Tensor,
    k_norm_weight: torch.Tensor,
    k_norm_bias: torch.Tensor,
    weights_proj: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    k_cache: torch.Tensor,
    new_slot_mapping: torch.Tensor,
    positions: torch.Tensor,
    mask_add: torch.Tensor,
    num_heads: int,
    rope_dim: int,
    key_base: int,
    topk: int,
    norm_eps: float = 1e-6,
) -> dict[str, torch.Tensor]:
    scored = indexer_kv_score_torch_ref(
        q,
        hidden_states,
        wk,
        k_norm_weight,
        k_norm_bias,
        weights_proj,
        cos,
        sin,
        k_cache,
        new_slot_mapping,
        positions,
        mask_add,
        num_heads,
        rope_dim,
        key_base,
        norm_eps,
    )
    selected = indexer_topk_local_torch_ref(scored["index_scores"], topk, key_base)
    return {
        "cand_values": selected["cand_values"],
        "cand_positions": selected["cand_positions"],
        "k_cache": scored["k_cache"],
    }


score_topk_ref = torch_ref_wrapper(_indexer_kv_score_topk_torch_ref)


def _hf_layout_vectors() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return interleaved input pairs plus HF-half-packed and interleaved outputs."""
    even = np.resize(np.array([-1.0, 1.0, -1.0], dtype=np.float32), QK_ROPE // 2)
    odd = np.resize(np.array([-1.0, 1.0, 1.0], dtype=np.float32), QK_ROPE // 2)
    interleaved_input = np.stack((even, odd), axis=-1).reshape(QK_ROPE)
    hf_half_packed = np.concatenate((even, odd))
    return interleaved_input, hf_half_packed, interleaved_input.copy()


def _preloaded_hf_cache_inputs(dtype=np.float32) -> dict:
    """One HF-layout winner, one interleaved-layout decoy, and exactly 128 positive HF matches."""
    tokens, hidden, num_keys, topk = 1, 512, 512, 128
    interleaved_input, hf_half_packed, interleaved_output = _hf_layout_vectors()

    q = np.zeros((tokens, INDEX_HEAD_DIM), dtype=np.float32)
    q[0, :QK_ROPE] = interleaved_input

    cache = np.zeros((num_keys, INDEX_HEAD_DIM), dtype=np.float32)
    cache[0, :QK_ROPE] = hf_half_packed
    cache[1, :QK_ROPE] = 1.25 * interleaved_output
    scales = np.linspace(0.9, 0.1, 127, dtype=np.float32)
    cache[2:129, :QK_ROPE] = scales[:, None] * hf_half_packed[None, :]
    cache[129:, :QK_ROPE] = -hf_half_packed

    return {
        "q": q.astype(dtype),
        "hidden_states": np.ones((tokens, hidden), dtype=dtype),
        "wk": np.zeros((hidden, INDEX_HEAD_DIM), dtype=dtype),
        "k_norm_weight": np.ones((1, INDEX_HEAD_DIM), dtype=np.float32),
        "k_norm_bias": np.zeros((1, INDEX_HEAD_DIM), dtype=np.float32),
        "weights_proj": np.full((hidden, 1), 1.0 / hidden, dtype=dtype),
        "cos": np.ones((tokens, QK_ROPE // 2), dtype=np.float32),
        "sin": np.zeros((tokens, QK_ROPE // 2), dtype=np.float32),
        "k_cache": cache.astype(dtype),
        "new_slot_mapping": np.full(tokens, -1, dtype=np.int32),
        "positions": np.array([num_keys], dtype=np.int32),
        "mask_add": indexer_residency_mask_np([num_keys], 0, num_keys, tokens),
        "num_heads": 1,
        "rope_dim": QK_ROPE,
        "key_base": 0,
        "topk": topk,
        "norm_eps": NORM_EPS,
    }


def test_indexer_rope_uses_hf_half_packed_output_layout() -> None:
    """HF reads interleaved pairs but concatenates the rotated even and odd halves."""
    x = torch.tensor([[[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]]])
    cos = torch.tensor([[[0.8, 0.6, 0.0, -0.6]]])
    sin = torch.tensor([[[0.6, 0.8, 1.0, 0.8]]])

    even, odd = x[..., :8:2], x[..., 1:8:2]
    even_rotated = even * cos - odd * sin
    odd_rotated = odd * cos + even * sin
    hf_half_packed = torch.cat((even_rotated, odd_rotated, x[..., 8:]), dim=-1)
    interleaved_output = torch.cat(
        (torch.stack((even_rotated, odd_rotated), dim=-1).flatten(-2), x[..., 8:]),
        dim=-1,
    )

    actual = _rope_leading(x, cos, sin, rope_dim=8)
    torch.testing.assert_close(actual, hf_half_packed, rtol=0, atol=0)
    assert not torch.equal(actual, interleaved_output)


def test_preloaded_hf_layout_cache_controls_score_and_topk() -> None:
    """The updated oracle matches the HF cache winner; the former permutation selects the decoy."""
    inputs = _preloaded_hf_cache_inputs()
    tensor_inputs: dict[str, Any] = {
        name: torch.from_numpy(value).to(torch.bfloat16)
        if isinstance(value, np.ndarray)
        and value.dtype.kind == "f"
        and name not in {"cos", "sin", "k_norm_weight", "k_norm_bias", "mask_add"}
        else torch.from_numpy(value)
        if isinstance(value, np.ndarray)
        else value
        for name, value in inputs.items()
    }
    topk = tensor_inputs.pop("topk")
    scored = indexer_kv_score_torch_ref(**tensor_inputs)
    selected = indexer_topk_local_torch_ref(scored["index_scores"], topk, inputs["key_base"])

    values = selected["cand_values"].reshape(-1).float()
    positions = selected["cand_positions"].reshape(-1)
    assert int(positions[torch.argmax(values)]) == 0
    assert float(scored["index_scores"][0, 1]) == 0.0

    _, hf_half_packed, interleaved_output = _hf_layout_vectors()
    cache = inputs["k_cache"].astype(np.float32)
    wrong_scores = np.maximum(interleaved_output @ cache[:, :QK_ROPE].T, 0.0)
    assert int(np.argmax(wrong_scores)) == 1
    assert float(hf_half_packed @ interleaved_output) < 0.0


@pytest_test_metadata(name="GLM53 DSA Indexer HF Cache Layout")
@pytest_marks(["attention", "indexer", "dsa", "topk", "tkg", "glm53"])
class TestGlm53IndexerHfCacheLayout:
    @pytest.mark.platforms(exclude=[platform for platform in Platforms if platform != Platforms.TRN2])
    def test_preloaded_hf_layout_cache_score_and_topk_device(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
    ) -> None:
        """Run the layer's score-to-local-top-k composition against a preloaded HF-layout cache."""

        def build(_config):
            inputs = _preloaded_hf_cache_inputs(np.dtype("bfloat16"))
            inputs["k_cache.must_alias_input"] = inputs.pop("k_cache")
            return inputs

        def output_tensor_descriptor(ki):
            topk = ki["topk"]
            snake = (1, 16, topk // 16)
            return {
                "cand_values": np.zeros(snake, dtype=ki["q"].dtype),
                "cand_positions": np.zeros(snake, dtype=np.int32),
                "k_cache": np.zeros_like(ki["k_cache.must_alias_input"]),
            }

        def comparator(golden_dict, output_tensors):
            golden_values = np.asarray(golden_dict["cand_values"]).astype(np.float32).reshape(-1)
            golden_positions = np.asarray(golden_dict["cand_positions"]).astype(np.int64).reshape(-1)
            expected_pairs = {
                int(position): float(value) for value, position in zip(golden_values, golden_positions, strict=True)
            }
            seen: dict[str, np.ndarray] = {}

            def check_pairs() -> bool:
                if set(seen) != {"values", "positions"}:
                    return True
                values = seen["values"]
                positions = seen["positions"]
                expected_positions = np.array(sorted(expected_pairs), dtype=np.int64)
                if not np.array_equal(np.sort(positions), expected_positions):
                    print(f"selected positions {np.sort(positions)} != expected {expected_positions}")
                    return False
                if 1 in positions or 0 not in positions:
                    print("HF-layout winner 0 must be selected and interleaved-layout decoy 1 must be absent")
                    return False
                for value, position in zip(values, positions, strict=True):
                    if not np.isclose(value, expected_pairs[int(position)], rtol=3e-2, atol=1e-2):
                        print(f"position {position} carries {value}, expected {expected_pairs[int(position)]}")
                        return False
                return int(positions[np.argmax(values)]) == 0

            class ValuesValidator(CustomValidator):
                @override
                def validate(self, inference_output: npt.NDArray[Any]) -> bool:
                    values = np.ascontiguousarray(inference_output)
                    if values.size != 128 and values.itemsize == 1:
                        values = values.view(ml_dtypes.bfloat16)
                    seen["values"] = values.astype(np.float32).reshape(-1)
                    return check_pairs()

            class PositionsValidator(CustomValidator):
                @override
                def validate(self, inference_output: npt.NDArray[Any]) -> bool:
                    positions = np.ascontiguousarray(inference_output)
                    if positions.size != 128 and positions.itemsize == 1:
                        positions = positions.view(np.int32)
                    seen["positions"] = positions.astype(np.int64).reshape(-1)
                    return check_pairs()

            expected_cache = np.asarray(golden_dict["k_cache"]).astype(np.float32)

            class CacheValidator(CustomValidator):
                @override
                def validate(self, inference_output: npt.NDArray[Any]) -> bool:
                    cache = np.ascontiguousarray(inference_output)
                    if cache.size != expected_cache.size and cache.itemsize == 1:
                        cache = cache.view(ml_dtypes.bfloat16)
                    return bool(np.array_equal(cache.astype(np.float32).reshape(expected_cache.shape), expected_cache))

            return {
                "cand_values": CustomValidatorWithOutputTensorData(
                    validator=ValuesValidator,
                    output_ndarray=output_tensors["cand_values"],
                ),
                "cand_positions": CustomValidatorWithOutputTensorData(
                    validator=PositionsValidator,
                    output_ndarray=output_tensors["cand_positions"],
                ),
                "k_cache": CustomValidatorWithOutputTensorData(
                    validator=CacheValidator,
                    output_ndarray=output_tensors["k_cache"],
                ),
            }

        UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=_indexer_kv_score_topk,
            torch_ref=score_topk_ref,
            kernel_input_generator=build,
            output_tensor_descriptor=output_tensor_descriptor,
        ).run_test(
            test_config=None,
            compiler_args=CompilerArgs(logical_nc_config=1, platform_target=platform_target),
            rtol=3e-2,
            atol=1e-2,
            inference_args=TKG_INFERENCE_ARGS,
            custom_comparator=comparator,
        )


# fmt: off
SCORE_PARAM_NAMES = "tokens, hidden, n_heads, num_keys, key_base, live_keys, dtype"
SCORE_PARAMS = [
    # tokens, hidden, n_heads, num_keys, key_base, live_keys, dtype
    #
    # 1. The production shape, on key-shard rank 1 of 4. Every local key precedes this step, so the
    #    whole quarter is scored and none of it is masked.
    (TOKENS, GLM53_HIDDEN, INDEX_N_HEADS, KEYS_LOCAL, KEYS_LOCAL, KEYS_LOCAL, "bfloat16"),
    # 2. Same shape with HALF the range masked, which is the state of the last live shard mid-sequence.
    #    Exercises the residency clamp against a real boundary rather than an all-keep degenerate case.
    (TOKENS, GLM53_HIDDEN, INDEX_N_HEADS, KEYS_LOCAL, KEYS_LOCAL, KEYS_LOCAL // 2, "bfloat16"),
    # 3. Small shape: the score, LayerNorm, RoPE and head reduce with everything shrunk but head_dim,
    #    which stays 128 because it is the score's contraction and fills the PE rows exactly.
    (2, 512, 4, 512, 0, 512, "bfloat16"),
    # 4. NOTHING live on this shard, so every key is clamped. Verifies the mask cannot leave a real
    #    score behind and that the sentinel is uniform.
    (2, 512, 4, 512, 4096, 0, "bfloat16"),
    # 5. One head, the degenerate case of the head-weighted reduction.
    (2, 512, 1, 512, 0, 512, "bfloat16"),
]
# fmt: on

SCORE_ALL_PARAMS = [pytest.param(*c, marks=pytest.mark.fast) for c in SCORE_PARAMS]


@pytest_marks(["attention", "indexer", "dsa", "tkg", "glm53"])
class TestGlm53IndexerKvScore:
    @pytest.mark.platforms(exclude=[platform for platform in Platforms if platform != Platforms.TRN2])
    @pytest_parametrize(SCORE_PARAM_NAMES, SCORE_ALL_PARAMS, abbrevs=ABBREVS)
    def test_indexer_kv_score(
        self,
        test_manager: Orchestrator,
        tokens: int,
        hidden: int,
        n_heads: int,
        num_keys: int,
        key_base: int,
        live_keys: int,
        dtype,
        platform_target,
    ):
        """Key projection, LayerNorm, RoPE, cache write, score and head reduce (see SCORE_PARAMS)."""
        np.random.seed(42)
        np_dtype = np.dtype(dtype)

        def build(_config):
            cos, sin = rope_tables(tokens, QK_ROPE)
            # base_position is where this step's own tokens start. Keys at or above it are NOT scored,
            # because mla_decode_attention appends this step's keys out of band.
            base_position = key_base + live_keys
            positions = (base_position + np.arange(tokens)).astype(np.int32)
            # This step's keys land on rows the shard owns, so the write path is actually exercised
            # rather than skipped by every negative slot.
            slots = (np.arange(tokens) % num_keys).astype(np.int32)
            return {
                "q": rand((tokens, n_heads * INDEX_HEAD_DIM), np_dtype),
                "hidden_states": rand((tokens, hidden), np_dtype),
                "wk": rand((hidden, INDEX_HEAD_DIM), np_dtype),
                "k_norm_weight": rand((1, INDEX_HEAD_DIM), np.float32, std=0.1) + 1.0,
                "k_norm_bias": rand((1, INDEX_HEAD_DIM), np.float32, std=0.1),
                "weights_proj": rand((hidden, n_heads), np_dtype),
                "cos": cos,
                "sin": sin,
                "k_cache.must_alias_input": rand((num_keys, INDEX_HEAD_DIM), np_dtype),
                "new_slot_mapping": slots,
                "positions": positions,
                "mask_add": indexer_residency_mask_np(positions, key_base, num_keys, tokens),
                "num_heads": n_heads,
                "rope_dim": QK_ROPE,
                "key_base": key_base,
                "norm_eps": NORM_EPS,
            }

        def output_tensor_descriptor(ki):
            cache = ki["k_cache.must_alias_input"]
            return {
                "index_scores": np.zeros((tokens, num_keys), dtype=ki["q"].dtype),
                "k_cache": np.zeros(cache.shape, dtype=cache.dtype),
            }

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=indexer_kv_score,
            torch_ref=score_ref,
            kernel_input_generator=build,
            output_tensor_descriptor=output_tensor_descriptor,
        )
        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(logical_nc_config=1, platform_target=platform_target),
            rtol=3e-2,
            atol=1e-2,
            inference_args=TKG_INFERENCE_ARGS,
        )


@pytest_marks(["attention", "indexer", "dsa", "tkg", "glm53"])
class TestGlm53IndexerKvScorePaddingRows:
    """Row 0 real, every other token row ZERO -- the shape decode actually runs.

    ``TestGlm53IndexerKvScore`` fills all ``tokens`` rows with random data, so no row is degenerate. In the
    model only one slot per sequence carries a token: the other ``spec - 1`` are padding whose residual is
    zero, so their normed hidden state is zero and so is ``w = hidden @ weights_proj``.

    That distinction is not cosmetic. Measured at 128 ranks on real weights and true positions, changing
    NOTHING but the padding slots: with them zero the real token keeps 1023 of its correct 2048 keys, and
    with the entry copied into them it keeps 2028. The two top-k stages were both shown clean under the
    same all-zero padding rows, and the other local sequence was shown innocent, which leaves this kernel's
    ``tokens``-row score computation as where the real row's answer picks up its dependence on the others.
    """

    @pytest.mark.platforms(exclude=[platform for platform in Platforms if platform != Platforms.TRN2])
    @pytest_parametrize(
        SCORE_PARAM_NAMES,
        [
            # The production shape on each key shard that holds live keys, and a small control.
            pytest.param(
                TOKENS, GLM53_HIDDEN, INDEX_N_HEADS, KEYS_LOCAL, 0, KEYS_LOCAL, "bfloat16", marks=pytest.mark.fast
            ),
            pytest.param(
                TOKENS,
                GLM53_HIDDEN,
                INDEX_N_HEADS,
                KEYS_LOCAL,
                KEYS_LOCAL,
                KEYS_LOCAL,
                "bfloat16",
                marks=pytest.mark.fast,
            ),
            pytest.param(8, 512, 4, 512, 0, 512, "bfloat16", marks=pytest.mark.fast),
        ],
        abbrevs=ABBREVS,
    )
    def test_kv_score_padding_rows(
        self,
        test_manager: Orchestrator,
        tokens: int,
        hidden: int,
        n_heads: int,
        num_keys: int,
        key_base: int,
        live_keys: int,
        dtype,
        platform_target,
    ):
        np.random.seed(42)
        np_dtype = np.dtype(dtype)

        def build(_config):
            cos, sin = rope_tables(tokens, QK_ROPE)
            base_position = key_base + live_keys
            positions = (base_position + np.arange(tokens)).astype(np.int32)
            # Negative for every row, matching the layer at a long context: this step's keys belong to a
            # different key shard, so nothing is written into the range being scored.
            slots = np.full(tokens, -1, dtype=np.int32)
            q = rand((tokens, n_heads * INDEX_HEAD_DIM), np_dtype)
            hs = rand((tokens, hidden), np_dtype)
            q[1:] = 0
            hs[1:] = 0
            return {
                "q": q,
                "hidden_states": hs,
                "wk": rand((hidden, INDEX_HEAD_DIM), np_dtype),
                "k_norm_weight": rand((1, INDEX_HEAD_DIM), np.float32, std=0.1) + 1.0,
                "k_norm_bias": rand((1, INDEX_HEAD_DIM), np.float32, std=0.1),
                "weights_proj": rand((hidden, n_heads), np_dtype),
                "cos": cos,
                "sin": sin,
                "k_cache.must_alias_input": rand((num_keys, INDEX_HEAD_DIM), np_dtype),
                "new_slot_mapping": slots,
                "positions": positions,
                "mask_add": indexer_residency_mask_np(positions, key_base, num_keys, tokens),
                "num_heads": n_heads,
                "rope_dim": QK_ROPE,
                "key_base": key_base,
                "norm_eps": NORM_EPS,
            }

        def output_tensor_descriptor(ki):
            cache = ki["k_cache.must_alias_input"]
            return {
                "index_scores": np.zeros((tokens, num_keys), dtype=ki["q"].dtype),
                "k_cache": np.zeros(cache.shape, dtype=cache.dtype),
            }

        UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=indexer_kv_score,
            torch_ref=score_ref,
            kernel_input_generator=build,
            output_tensor_descriptor=output_tensor_descriptor,
        ).run_test(
            test_config=None,
            compiler_args=CompilerArgs(logical_nc_config=1, platform_target=platform_target),
            rtol=3e-2,
            atol=1e-2,
            inference_args=TKG_INFERENCE_ARGS,
        )
