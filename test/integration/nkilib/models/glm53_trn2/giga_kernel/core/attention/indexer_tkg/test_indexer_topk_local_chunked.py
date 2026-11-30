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

"""Stage 1 of the indexer top-k over a shard past the ``nisa.topk`` cap: chunk, select, merge."""

import os
from typing import Any

import ml_dtypes
import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np
import numpy.typing as npt
import pytest
from nkilib.models.glm53_trn2.giga_kernel.core.attention.indexer_tkg.indexer_constants import MASK_BOUND
from nkilib.models.glm53_trn2.giga_kernel.core.attention.indexer_tkg.indexer_topk_local_chunked import (
    indexer_topk_local_chunked,
)
from nkilib.models.glm53_trn2.giga_kernel.core.attention.indexer_tkg.indexer_torch import (
    indexer_topk_local_torch_ref,
)
from typing_extensions import override

from test.utils.common_dataclasses import (
    TKG_INFERENCE_ARGS,
    CompilerArgs,
    CustomValidator,
    CustomValidatorWithOutputTensorData,
    Platforms,
)
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

TOKENS = 8
TOPK = 2048
KEYS_1M_CP8 = 1048576 // 8
"""One key shard's width at a 1M context over 8 key ranks: four 32768-key chunks."""


@nki.jit
def indexer_topk_local_chunked_standalone(index_scores: nl.NkiTensor, topk: int, key_base: int):
    """The kernel with its outputs copied to shared HBM, which a top-level kernel must return.

    In the layer the outputs stay private: they feed the key-group gather directly, and at LNC1 the
    runtime rejects a collective whose source is shared HBM.
    """
    values, positions = indexer_topk_local_chunked(index_scores=index_scores, topk=topk, key_base=key_base)
    tokens, partitions, columns = values.shape
    out_values = nl.ndarray(values.shape, dtype=values.dtype, buffer=nl.shared_hbm)
    out_positions = nl.ndarray(positions.shape, dtype=positions.dtype, buffer=nl.shared_hbm)
    rows = tokens * partitions
    values_sb = nl.ndarray((rows, columns), dtype=values.dtype, buffer=nl.sbuf)
    positions_sb = nl.ndarray((rows, columns), dtype=positions.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=values_sb, src=values.reshape((rows, columns)))
    nisa.dma_copy(dst=positions_sb, src=positions.reshape((rows, columns)))
    nisa.dma_copy(dst=out_values.reshape((rows, columns)), src=values_sb)
    nisa.dma_copy(dst=out_positions.reshape((rows, columns)), src=positions_sb)
    return out_values, out_positions


def _local_ref(index_scores, topk: int, key_base: int):
    """``indexer_topk_local_torch_ref`` with exactly the kernel's arguments, as the framework requires."""
    return indexer_topk_local_torch_ref(index_scores, topk, key_base)


topk_ref = torch_ref_wrapper(_local_ref)


def _as_rows(raw, width: int, elem_dtype) -> np.ndarray:
    """Normalize a validator payload (possibly raw bytes) to ``[TOKENS, width]`` of ``elem_dtype``."""
    arr = np.ascontiguousarray(raw)
    if arr.size != TOKENS * width and arr.itemsize == 1:
        arr = arr.view(elem_dtype)
    return arr.reshape(TOKENS, width)


def _scores(mode: str, num_keys: int, rng: np.random.Generator) -> tuple[np.ndarray, list[int]]:
    """Score rows for one case, and how many live keys each row has (``num_keys`` unless sparse).

    * ``random``: N(0, 1) everywhere.
    * ``padding``: row 0 random, every other row identically zero, as decode's padding slots are.
    * ``sparse``: row ``r`` holds ``r + 1`` live keys straddling the first chunk boundary, every other
      key the mask sentinel -- a key shard early in a sequence, plus the boundary between chunks.
    * ``distinct``: each row's top-``TOPK`` pairwise distinct and planted across every chunk, so the
      selected SET is unique and must match exactly.
    """
    live = [num_keys] * TOKENS
    if mode in ("random", "padding"):
        rows = rng.normal(size=(TOKENS, num_keys)).astype(np.float32)
        if mode == "padding":
            rows[1:] = 0.0
    elif mode == "sparse":
        rows = np.full((TOKENS, num_keys), -MASK_BOUND, np.float32)
        boundary = num_keys // 4
        for row in range(TOKENS):
            live[row] = row + 1
            start = boundary - (row + 1) // 2
            rows[row, start : start + row + 1] = 1.0 + np.arange(row + 1, dtype=np.float32) / 128.0
    else:
        rows = np.full((TOKENS, num_keys), 0.5, np.float32)
        steps = 1.0 + np.arange(128) / 128.0
        winners = np.concatenate([2.0**b * steps for b in range(TOPK // 128)])[:TOPK]
        for row in range(TOKENS):
            rows[row, rng.choice(num_keys, size=TOPK, replace=False)] = rng.permutation(winners)
    return rows.astype(ml_dtypes.bfloat16), live


CASES = [
    pytest.param(KEYS_1M_CP8, 0, "random", marks=pytest.mark.fast, id="1m_cp8-random"),
    pytest.param(KEYS_1M_CP8, 3 * KEYS_1M_CP8, "distinct", marks=pytest.mark.fast, id="1m_cp8-distinct-base3"),
    pytest.param(KEYS_1M_CP8, 0, "padding", marks=pytest.mark.fast, id="1m_cp8-padding"),
    pytest.param(KEYS_1M_CP8, 7 * KEYS_1M_CP8, "sparse", marks=pytest.mark.fast, id="1m_cp8-sparse-base7"),
    pytest.param(65536, 0, "distinct", id="2chunk-distinct"),
]


@pytest_test_metadata(name="GLM53 DSA Indexer Local TopK chunked past the select cap")
@pytest_marks(["attention", "indexer", "dsa", "topk", "tkg", "glm53"])
class TestGlm53IndexerTopkLocalChunked:
    @pytest.mark.platforms(exclude=[platform for platform in Platforms if platform != Platforms.TRN2])
    @pytest.mark.parametrize("num_keys, key_base, mode", CASES)
    def test_indexer_topk_local_chunked(
        self,
        test_manager: Orchestrator,
        num_keys: int,
        key_base: int,
        mode: str,
        platform_target,
    ):
        """Selection, pairing, distinctness and liveness, checked against the scores themselves."""
        np.random.seed(42)
        scores, live = _scores(mode, num_keys, np.random.default_rng(42))
        scores_f32 = scores.astype(np.float32)

        def build(_config):
            return {"index_scores": scores, "topk": TOPK, "key_base": key_base}

        def output_tensor_descriptor(_ki):
            snake = (TOKENS, 16, TOPK // 16)
            return {
                "cand_values": np.zeros(snake, dtype=ml_dtypes.bfloat16),
                "cand_positions": np.zeros(snake, dtype=np.int32),
            }

        def _check(values: np.ndarray, positions: np.ndarray) -> bool:
            if os.environ.get("GLM53_TOPK_CHUNKED_MUTATE") == "1":
                # Negative control: the validators must reject outputs shifted by one key.
                positions = np.where(positions >= 0, positions + 1, positions)
            ok = True
            for row in range(TOKENS):
                pos = positions[row]
                alive = pos >= 0
                got = pos[alive]
                want_live = min(live[row], TOPK)
                top = np.sort(scores_f32[row])[::-1][:want_live]
                if got.size != want_live or got.size != np.unique(got).size:
                    print(f"row {row}: {got.size} live, {np.unique(got).size} distinct, want {want_live}")
                    ok = False
                    continue
                if got.size and (got.min() < key_base or got.max() >= key_base + num_keys):
                    print(f"row {row}: position out of [{key_base}, {key_base + num_keys})")
                    ok = False
                    continue
                picked = scores_f32[row][got - key_base]
                if not np.array_equal(np.sort(picked), np.sort(top)):
                    print(f"row {row}: selected scores are not the top-{want_live}")
                    ok = False
                if not np.array_equal(values[row][alive], picked):
                    mismatched = int((values[row][alive] != picked).sum())
                    print(f"row {row}: {mismatched} published values differ from the score at their position")
                    ok = False
            return ok

        def _comparator(_golden_dict, output_tensors):
            published = {}

            def _record(name: str, rows: np.ndarray) -> bool:
                # Whichever output is validated second checks the pair; the check needs both.
                published[name] = rows
                if len(published) < 2:
                    return True
                return _check(published["values"], published["positions"])

            class _ValuesValidator(CustomValidator):
                @override
                def validate(self, inference_output: npt.NDArray[Any]) -> bool:
                    return _record("values", _as_rows(inference_output, TOPK, ml_dtypes.bfloat16).astype(np.float32))

            class _PositionsValidator(CustomValidator):
                @override
                def validate(self, inference_output: npt.NDArray[Any]) -> bool:
                    return _record("positions", _as_rows(inference_output, TOPK, np.int32).astype(np.int64))

            return {
                "cand_values": CustomValidatorWithOutputTensorData(
                    validator=_ValuesValidator, output_ndarray=output_tensors["cand_values"]
                ),
                "cand_positions": CustomValidatorWithOutputTensorData(
                    validator=_PositionsValidator, output_ndarray=output_tensors["cand_positions"]
                ),
            }

        UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=indexer_topk_local_chunked_standalone,
            torch_ref=topk_ref,
            kernel_input_generator=build,
            output_tensor_descriptor=output_tensor_descriptor,
        ).run_test(
            test_config=None,
            compiler_args=CompilerArgs(logical_nc_config=1, platform_target=platform_target),
            rtol=3e-2,
            atol=1e-2,
            inference_args=TKG_INFERENCE_ARGS,
            custom_comparator=_comparator,
        )
