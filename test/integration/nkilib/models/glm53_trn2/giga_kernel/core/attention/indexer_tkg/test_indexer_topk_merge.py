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
import numpy as np
import numpy.typing as npt
import pytest
from nkilib.models.glm53_trn2.giga_kernel.core.attention.indexer_tkg.indexer_constants import MASK_BOUND
from nkilib.models.glm53_trn2.giga_kernel.core.attention.indexer_tkg.indexer_topk_merge import (
    indexer_topk_merge,
)
from nkilib.models.glm53_trn2.giga_kernel.core.attention.indexer_tkg.indexer_torch import (
    indexer_topk_merge_torch_ref,
)
from typing_extensions import override

from test.integration.nkilib.models.glm53_trn2.giga_kernel.core.attention.indexer_tkg.test_indexer_utils import (
    ABBREVS,
    INDEX_TOPK,
    KEY_SHARD,
    KEYS_LOCAL,
    TOKENS,
    rand,
)
from test.integration.nkilib.models.glm53_trn2.giga_kernel.kernel_test_utils import publish_shared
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

merge_ref = torch_ref_wrapper(indexer_topk_merge_torch_ref)


@nki.jit
def _topk_merge_published(
    cand_values,
    cand_positions,
    topk: int,
    publish_key_major: bool = False,
    positions_out=None,
    positions_km_out=None,
    rows_contiguous: bool = False,
    split_program: int = -1,
):
    """``indexer_topk_merge`` with its private selection published to shared HBM."""
    positions = indexer_topk_merge(
        cand_values,
        cand_positions,
        topk,
        publish_key_major=publish_key_major,
        positions_out=positions_out,
        positions_km_out=positions_km_out,
        rows_contiguous=rows_contiguous,
        split_program=split_program,
    )
    return publish_shared(positions)


# fmt: off
MERGE_PARAM_NAMES = "tokens, degree, topk, dtype"
MERGE_PARAMS = [
    # tokens, degree, topk, dtype
    #
    # 1. The production shape: four key shards each offering 2048, merged to the global 2048. n = 8192
    #    is what makes key4 cheaper than key8 -- stage 2's size is degree * topk.
    (TOKENS, KEY_SHARD, INDEX_TOPK, "bfloat16"),
    # 2. Eight shards, so n = 16384 -- the key8 grid, kept as the comparison point.
    (TOKENS, 8, INDEX_TOPK, "bfloat16"),
    # 3. Small shape.
    (2, KEY_SHARD, 256, "bfloat16"),
    # 4. Eight query tokens, the row capacity of one nisa.topk issue.
    (8, KEY_SHARD, 256, "bfloat16"),
    # 5. A single shard, so the merge degenerates to a permutation of its input and any lost or
    #    duplicated slot is immediately visible.
    (2, 1, 256, "bfloat16"),
    # 6. The DSA attention layer's operating point: 8 tokens, degree 4, topk 128. At this topk the
    #    indirect position gather runs at per_partition = 1, which no other row exercises.
    (8, 4, 128, "bfloat16"),
]
# fmt: on

MERGE_ALL_PARAMS = [pytest.param(*c, marks=pytest.mark.fast) for c in MERGE_PARAMS]


@pytest_test_metadata(name="GLM53 DSA Indexer TopK Merge")
@pytest_marks(["attention", "indexer", "dsa", "topk", "tkg", "glm53"])
class TestGlm53IndexerTopkMerge:
    @pytest.mark.platforms(exclude=[platform for platform in Platforms if platform != Platforms.TRN2])
    @pytest_parametrize(MERGE_PARAM_NAMES, MERGE_ALL_PARAMS, abbrevs=ABBREVS)
    def test_indexer_topk_merge(
        self,
        test_manager: Orchestrator,
        tokens: int,
        degree: int,
        topk: int,
        dtype,
        platform_target,
    ):
        """Stage 2 of the context-parallel top-k (see MERGE_PARAMS)."""
        np.random.seed(42)
        np_dtype = np.dtype(dtype)
        n_cand = degree * topk
        k_cols = topk // 16

        # Built outside build() so the comparator can look a selected position's score back up.
        # Positions are DISTINCT across the whole concatenation, as they are in reality: the shards own
        # disjoint key ranges. That is what makes the position -> score map well defined.
        _flat = np.arange(tokens * n_cand, dtype=np.int64).reshape(tokens, n_cand)
        _positions = ((_flat % KEYS_LOCAL) + (np.arange(n_cand) // topk) * KEYS_LOCAL).astype(np.int32)
        _values = rand((tokens, n_cand), np_dtype, std=1.0)

        def build(_config):
            return {
                "cand_values": _values,
                "cand_positions": _positions,
                "topk": topk,
            }

        def output_tensor_descriptor(ki):
            return {"topk_positions": np.zeros((tokens, 16, k_cols), dtype=np.int32)}

        def _comparator(golden_dict, output_tensors):
            """
            Compare the selected SCORES, not the selected positions.

            Neither the slot order nor the position set is well defined at the threshold: the ranking
            key is bfloat16, whose ~8-bit mantissa leaves a wide tie group, and ``nisa.topk`` breaks
            ties however it likes. Two correct implementations can therefore return different positions
            -- measured at 1 and 5 of 2048 here. What IS well defined is the multiset of selected
            SCORES, and comparing it still fails a kernel that picks a genuinely worse key, since a
            lower score cannot match. Distinctness, count and the score lookup together are what catch
            a wrong snake inverse or a misaddressed gather.
            """
            golden = np.asarray(golden_dict["topk_positions"]).astype(np.int64).reshape(tokens, topk)
            score_of = [
                dict(zip(_positions[r].tolist(), _values[r].astype(np.float32).tolist(), strict=True))
                for r in range(tokens)
            ]

            class _PositionSetValidator(CustomValidator):
                @override
                def validate(self, inference_output: npt.NDArray[Any]) -> bool:
                    arr = np.ascontiguousarray(inference_output)
                    if arr.size != tokens * topk and arr.itemsize == 1:
                        arr = arr.view(np.int32)
                    got = arr.astype(np.int64).reshape(tokens, topk)
                    for row in range(tokens):
                        live = got[row][got[row] >= 0]
                        if live.size != np.unique(live).size:
                            print(f"row {row}: duplicate positions among {live.size} live slots")
                            return False
                        want = golden[row][golden[row] >= 0]
                        if live.size != want.size:
                            print(f"row {row}: {live.size} live slots, golden has {want.size}")
                            return False
                        got_scores = np.sort([score_of[row][int(p)] for p in live])
                        want_scores = np.sort([score_of[row][int(p)] for p in want])
                        if not np.allclose(got_scores, want_scores, rtol=3e-2, atol=1e-2):
                            worst = int(np.argmax(np.abs(got_scores - want_scores)))
                            print(
                                f"row {row}: selected scores differ, worst {got_scores[worst]} vs {want_scores[worst]}"
                            )
                            return False
                    return True

            return {
                "topk_positions": CustomValidatorWithOutputTensorData(
                    validator=_PositionSetValidator, output_ndarray=output_tensors["topk_positions"]
                )
            }

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=_topk_merge_published,
            torch_ref=merge_ref,
            kernel_input_generator=build,
            output_tensor_descriptor=output_tensor_descriptor,
        )
        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(logical_nc_config=1, platform_target=platform_target),
            rtol=3e-2,
            atol=1e-2,
            inference_args=TKG_INFERENCE_ARGS,
            custom_comparator=_comparator,
        )


@pytest_marks(["attention", "indexer", "dsa", "topk", "tkg", "glm53"])
class TestGlm53IndexerTopkMergeRealDistribution:
    """The merge on the score distribution the SHIPPING model actually produces, which the arms above miss.

    ``TestGlm53IndexerTopkMerge`` draws its candidates from ``N(0, 1)``: both signs, well separated, and
    every candidate live. The real layer hands stage 2 something quite different, and measured on the
    20260910 capture at layer 6 it is:

    * every live score NEGATIVE and tightly packed -- about -25 to -35, which in bfloat16 is roughly 200
      distinct values over 4096 candidates, with tie groups up to 150; and
    * HALF the candidates dead, because the indexer's key shard is contiguous and at a 65536-position
      context only two of the four shards hold any resident key at all, so 4096 slots carry -MASK_BOUND.

    On real weights at 128 ranks the merge keeps only 1008 of the 2014 candidates strictly above the true
    2048th-place score and takes 1007 that are strictly below, while never selecting a dead slot -- the
    signature of a value path that resolves a 1e30 gap and a sign change but not a 10-unit gap at magnitude
    30. Both properties are reproduced here on one rank with no weights, no checkpoint and no capture.

    The gate is deliberately sharper than the arm above. Comparing the selected score MULTISET tolerates
    any tie-breaking, which is right, but it also passes a kernel that swaps a -25 for a -35 as long as the
    two multisets happen to align; so this arm additionally counts how many selected candidates are
    strictly above the boundary and requires all but the tie group.
    """

    @pytest.mark.platforms(exclude=[platform for platform in Platforms if platform != Platforms.TRN2])
    @pytest_parametrize(
        "tokens, degree, topk, live_shards, other_rows",
        [
            # The shipping point: 8 tokens, 4 shards of 2048, only shards 0 and 1 resident.
            pytest.param(TOKENS, KEY_SHARD, INDEX_TOPK, 2, "random", marks=pytest.mark.fast),
            # All four shards resident, so the dead half is not what carries the result.
            pytest.param(TOKENS, KEY_SHARD, INDEX_TOPK, 4, "random", marks=pytest.mark.fast),
            # ROW 0 REAL, EVERY OTHER ROW ALL-ZERO. This is the shipping decode shape: one real token in
            # slot 0 and `spec - 1` padding slots whose query is zero, so their scores are identically
            # 0.0 for every key -- a 32768-way tie sharing ONE 128-partition nisa.topk tile with row 0.
            # Measured at 128 ranks: with the padding zeroed the real token keeps 1023 of the correct
            # 2048 keys, and with the padding filled it keeps 2028. Nothing else differs, so row 0's
            # answer depends on the other bands' contents.
            pytest.param(TOKENS, KEY_SHARD, INDEX_TOPK, 2, "zero_rows", marks=pytest.mark.fast),
        ],
        abbrevs=ABBREVS,
    )
    def test_merge_dense_negative_scores(
        self,
        test_manager: Orchestrator,
        tokens: int,
        degree: int,
        topk: int,
        live_shards: int,
        other_rows: str,
        platform_target,
    ):
        np.random.seed(42)
        n_cand = degree * topk
        k_cols = topk // 16

        _flat = np.arange(tokens * n_cand, dtype=np.int64).reshape(tokens, n_cand)
        _positions = ((_flat % KEYS_LOCAL) + (np.arange(n_cand) // topk) * KEYS_LOCAL).astype(np.int32)
        # Dense NEGATIVE live scores, then the mask sentinel on the shards that own no resident key.
        _values = (-30.0 + np.random.default_rng(42).normal(scale=2.0, size=(tokens, n_cand))).astype(np.float32)
        _values[:, live_shards * topk :] = -MASK_BOUND
        if other_rows == "zero_rows":
            # Exactly what a padding token slot produces: w = hidden @ weights_proj is zero, so every
            # live score is 0.0. The dead shards keep the sentinel, as the residency mask still applies.
            _values[1:, : live_shards * topk] = 0.0
        _values = np.asarray(_values, ml_dtypes.bfloat16)
        n_live = min(live_shards, degree) * topk
        # PER ROW, because every row draws its own scores: one row's threshold says nothing about
        # another's, and using row 0's for all of them reports failures that are not there.
        _bound, _above, _tied = [], [], []
        for r in range(tokens):
            lv = np.asarray(_values[r, :n_live], np.float32)
            bnd = float(np.sort(lv)[::-1][topk - 1])
            _bound.append(bnd)
            _above.append(int((lv > bnd).sum()))
            _tied.append(int((lv == bnd).sum()))
        print(
            f"\n[merge] tokens={tokens} degree={degree} topk={topk} live={n_live} "
            f"distinct_bf16={np.unique(np.asarray(_values[0, :n_live], np.float32)).size} "
            f"boundary[0]={_bound[0]:.4f} strictly_above={_above} tied={_tied}"
        )

        def build(_config):
            return {"cand_values": _values, "cand_positions": _positions, "topk": topk}

        def output_tensor_descriptor(ki):
            return {"topk_positions": np.zeros((tokens, 16, k_cols), dtype=np.int32)}

        def _comparator(golden_dict, output_tensors):
            score_of = [
                dict(zip(_positions[r].tolist(), np.asarray(_values[r], np.float32).tolist(), strict=True))
                for r in range(tokens)
            ]

            class _RankValidator(CustomValidator):
                @override
                def validate(self, inference_output: npt.NDArray[Any]) -> bool:
                    arr = np.ascontiguousarray(inference_output)
                    if arr.size != tokens * topk and arr.itemsize == 1:
                        arr = arr.view(np.int32)
                    got = arr.astype(np.int64).reshape(tokens, topk)
                    ok = True
                    for row in range(tokens):
                        live = got[row][got[row] >= 0]
                        sc = np.array([score_of[row][int(p)] for p in live], np.float32)
                        bnd, n_ab = _bound[row], _above[row]
                        above = int((sc > bnd).sum())
                        below = int((sc < bnd).sum())
                        dead = int((sc <= -0.5 * MASK_BOUND).sum())
                        print(
                            f"  row{row}: live={live.size} distinct={np.unique(live).size} "
                            f"above={above}/{n_ab} below={below} dead={dead}"
                        )
                        # Every candidate strictly above this row's boundary must be selected; only the
                        # tie group at the boundary is free, and a dead slot is never a legal choice.
                        if dead or below or above < n_ab:
                            print(
                                f"  row {row} FAILS: kept {above} of {n_ab} above-boundary, "
                                f"took {below} below, {dead} dead"
                            )
                            ok = False
                    return ok

            return {
                "topk_positions": CustomValidatorWithOutputTensorData(
                    validator=_RankValidator, output_ndarray=output_tensors["topk_positions"]
                )
            }

        UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=_topk_merge_published,
            torch_ref=merge_ref,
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
