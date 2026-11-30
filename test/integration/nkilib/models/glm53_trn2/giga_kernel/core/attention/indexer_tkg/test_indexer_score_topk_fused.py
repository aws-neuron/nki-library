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

"""The fused indexer score, top-k and key-union merge against the stock score of the same keys.

Each LNC2 program scores one half of a rank's keys twice in one kernel: with the stock ``indexer_kv_score``
and with ``indexer_kv_score_topk_fused``, whose scan is the stock one. The fused pair must be the rank's
top-``topk`` of the stock scores. Keys tied with the ``topk``-th score may be either of the tied keys, so
the check compares the selected scores as a multiset and each selected position against its own score.
The stock scores are checked against the torch reference.
"""

from typing import Any

import ml_dtypes
import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np
import numpy.typing as npt
import pytest
from nkilib.models.glm53_trn2.giga_kernel.core.attention.indexer_tkg.indexer_kv_score import indexer_kv_score
from nkilib.models.glm53_trn2.giga_kernel.core.attention.indexer_tkg.indexer_score_topk_fused import (
    indexer_kv_score_topk_fused,
)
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
HIDDEN = 6144
NUM_HEADS = 32
HEAD_DIM = 128
ROPE_DIM = 64
NORM_EPS = 1e-6
MASKED = -1e29
BF16 = ml_dtypes.bfloat16
_TRN2_ONLY = [platform for platform in Platforms if platform != Platforms.TRN2]


@nki.jit
def _stock_and_fused_lnc2(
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
    topk: int,
    norm_eps: float,
):
    """Program ``p`` scores keys ``[p * N / 2, (p + 1) * N / 2)`` both ways; each publishes its own fused pair."""
    prg = nl.program_id(0)
    num_keys = k_cache.shape[0]
    half = num_keys // 2
    common = {
        "q": q,
        "hidden_states": hidden_states,
        "wk": wk,
        "k_norm_weight": k_norm_weight,
        "k_norm_bias": k_norm_bias,
        "weights_proj": weights_proj,
        "cos": cos,
        "sin": sin,
        "k_cache": k_cache,
        "new_slot_mapping": new_slot_mapping,
        "positions": positions,
        "mask_add": mask_add,
        "num_heads": num_heads,
        "rope_dim": rope_dim,
        "key_base": 0,
        "norm_eps": norm_eps,
        "key_start": prg * half,
        "key_count": half,
        "write_key_cache": False,
    }
    # As the gigakernel does: each program scores into its own private tensor of exactly its window, which
    # the score's row-major store needs, then publishes its half of the shared output.
    own_scores = nl.ndarray((TOKENS, half), dtype=nl.bfloat16, buffer=nl.private_hbm)
    indexer_kv_score(scores_out=own_scores, **common)
    scores = nl.ndarray((TOKENS, num_keys), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=scores[0:TOKENS, prg * half : (prg + 1) * half], src=own_scores)
    values, key_positions, _ = indexer_kv_score_topk_fused(topk=topk, prg_id=prg, pipe_id=0, **common)

    rows = TOKENS * 16
    columns = topk // 16
    out_values = nl.ndarray((2 * rows, columns), dtype=values.dtype, buffer=nl.shared_hbm)
    out_positions = nl.ndarray((2 * rows, columns), dtype=key_positions.dtype, buffer=nl.shared_hbm)
    values_sb = nl.ndarray((rows, columns), dtype=values.dtype, buffer=nl.sbuf)
    positions_sb = nl.ndarray((rows, columns), dtype=key_positions.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=values_sb, src=values.reshape((rows, columns)))
    nisa.dma_copy(dst=positions_sb, src=key_positions.reshape((rows, columns)))
    nisa.dma_copy(dst=out_values[prg * rows : (prg + 1) * rows, 0:columns], src=values_sb)
    nisa.dma_copy(dst=out_positions[prg * rows : (prg + 1) * rows, 0:columns], src=positions_sb)
    return scores, out_values, out_positions


def _stock_and_fused_ref(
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
    topk,
    norm_eps,
):
    """The torch scores; the pair outputs are validated against the device's own stock scores."""
    ref = indexer_kv_score_torch_ref(
        q=q,
        hidden_states=hidden_states,
        wk=wk,
        k_norm_weight=k_norm_weight,
        k_norm_bias=k_norm_bias,
        weights_proj=weights_proj,
        cos=cos,
        sin=sin,
        k_cache=k_cache,
        new_slot_mapping=new_slot_mapping,
        positions=positions,
        mask_add=mask_add,
        num_heads=num_heads,
        rope_dim=rope_dim,
        key_base=0,
        norm_eps=norm_eps,
        write_key_cache=False,
    )
    pairs = (2 * TOKENS * 16, topk // 16)
    return {
        "scores": ref["index_scores"],
        "out_values": np.zeros(pairs, dtype=np.float32),
        "out_positions": np.zeros(pairs, dtype=np.int32),
    }


stock_and_fused_ref = torch_ref_wrapper(_stock_and_fused_ref)


def _check_pairs(scores: np.ndarray, values: np.ndarray, positions: np.ndarray, topk: int) -> bool:
    """Each program's pair is the rank's top-``topk`` of ``scores``, up to keys tied at the threshold."""
    num_keys = scores.shape[1]
    ok = True
    for prg in range(2):
        for t in range(TOKENS):
            rows = slice((prg * TOKENS + t) * 16, (prg * TOKENS + t + 1) * 16)
            pos = positions[rows].reshape(-1)
            val = values[rows].reshape(-1)
            alive = pos >= 0
            got = pos[alive]
            live_scores = scores[t][scores[t] > MASKED]
            want = np.sort(live_scores)[::-1][: min(topk, live_scores.size)]
            where = f"program {prg} token {t}"
            if got.size != want.size or np.unique(got).size != got.size:
                print(f"{where}: {got.size} live, {np.unique(got).size} distinct, want {want.size}")
                ok = False
                continue
            if got.size and (got.min() < 0 or got.max() >= num_keys):
                print(f"{where}: a position is outside [0, {num_keys})")
                ok = False
                continue
            picked = scores[t][got]
            if not np.array_equal(val[alive], picked):
                print(f"{where}: {int((val[alive] != picked).sum())} values differ from the score at their position")
                ok = False
            if not np.array_equal(np.sort(picked), np.sort(want)):
                print(f"{where}: the selected scores are not the top-{want.size}")
                ok = False
    return ok


CASES = [
    pytest.param(16384, 512, marks=pytest.mark.fast, id="16k-cap512"),
    pytest.param(131072, 512, marks=[pytest.mark.fast, pytest.mark.skip_simulation], id="cp8-1m-cap512"),
    pytest.param(262144, 1024, marks=pytest.mark.skip_simulation, id="cp4-1m-cap1024"),
]


@pytest.mark.platforms(exclude=_TRN2_ONLY)
@pytest.mark.parametrize("num_keys, topk", CASES)
def test_indexer_score_topk_fused_matches_stock_score(
    test_manager: Orchestrator, platform_target: Platforms, num_keys: int, topk: int
) -> None:
    """One rank's 1M-context key window: 65536 keys a program at CP8, 131072 as the CP4 pair."""
    rng = np.random.default_rng(42)
    # This step's positions straddle the programs' boundary, so each program owns current keys.
    base = num_keys // 2 - TOKENS // 2

    def rand(shape, std=0.05):
        return np.asarray(rng.normal(scale=std, size=shape), BF16)

    def build(_config):
        positions = np.arange(base, base + TOKENS, dtype=np.int32)
        return {
            "q": rand((TOKENS, NUM_HEADS * HEAD_DIM)),
            "hidden_states": rand((TOKENS, HIDDEN)),
            "wk": rand((HIDDEN, HEAD_DIM)),
            "k_norm_weight": np.ones((1, HEAD_DIM), dtype=np.float32),
            "k_norm_bias": np.zeros((1, HEAD_DIM), dtype=np.float32),
            "weights_proj": rand((HIDDEN, NUM_HEADS)),
            "cos": np.ones((TOKENS, ROPE_DIM // 2), dtype=np.float32),
            "sin": np.zeros((TOKENS, ROPE_DIM // 2), dtype=np.float32),
            "k_cache": rand((num_keys, HEAD_DIM)),
            "new_slot_mapping": positions.copy(),
            "positions": positions,
            "mask_add": indexer_residency_mask_np(positions, 0, num_keys, TOKENS),
            "num_heads": NUM_HEADS,
            "rope_dim": ROPE_DIM,
            "topk": topk,
            "norm_eps": NORM_EPS,
        }

    pairs = (2 * TOKENS * 16, topk // 16)

    def output_tensor_descriptor(_ki):
        return {
            "scores": np.zeros((TOKENS, num_keys), dtype=BF16),
            "out_values": np.zeros(pairs, dtype=BF16),
            "out_positions": np.zeros(pairs, dtype=np.int32),
        }

    def comparator(golden, output_tensors):
        seen: dict[str, np.ndarray] = {}

        def as_array(name: str, raw, dtype) -> np.ndarray:
            arr = np.ascontiguousarray(raw)
            shape = output_tensors[name].shape
            if arr.size != int(np.prod(shape)):
                arr = arr.view(dtype)
            return arr.reshape(shape)

        def check_pairs() -> bool:
            if not {"scores", "out_values", "out_positions"} <= seen.keys():
                return True
            return _check_pairs(seen["scores"], seen["out_values"], seen["out_positions"], topk)

        def validator_for(name: str):
            class PairValidator(CustomValidator):
                @override
                def validate(self, inference_output: npt.NDArray[Any]) -> bool:
                    ok = True
                    if name == "scores":
                        got = as_array(name, inference_output, BF16).astype(np.float64)
                        ref = golden[name]
                        ref = ref.float().numpy() if hasattr(ref, "float") else np.asarray(ref, np.float32)
                        want = ref.astype(BF16).astype(np.float64)
                        live = want > MASKED
                        rel = np.linalg.norm(got[live] - want[live]) / max(np.linalg.norm(want[live]), 1e-30)
                        masked_ok = bool((got[~live] <= MASKED).all())
                        print(f"[scores] rel err vs torch {rel:.3e} masked_ok={masked_ok}")
                        ok = rel < 2e-2 and masked_ok
                        seen[name] = got.astype(np.float32)
                    elif name == "out_values":
                        seen[name] = as_array(name, inference_output, BF16).astype(np.float32)
                    else:
                        seen[name] = as_array(name, inference_output, np.int32).astype(np.int64)
                    return ok and check_pairs()

            return PairValidator

        return {
            name: CustomValidatorWithOutputTensorData(
                validator=validator_for(name), output_ndarray=output_tensors[name]
            )
            for name in output_tensors
        }

    UnitTestFramework(
        test_manager=test_manager,
        kernel_entry=_stock_and_fused_lnc2,
        torch_ref=stock_and_fused_ref,
        kernel_input_generator=build,
        output_tensor_descriptor=output_tensor_descriptor,
    ).run_test(
        test_config=None,
        compiler_args=CompilerArgs(logical_nc_config=2, platform_target=platform_target),
        rtol=0,
        atol=0,
        inference_args=InferenceArgs(enable_determinism_check=False, num_runs=1),
        custom_comparator=comparator,
    )
