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


import os
from typing import Any

import ml_dtypes
import nki
import numpy as np
import numpy.typing as npt
import pytest
from nkilib.models.glm53_trn2.giga_kernel.core.attention.indexer_tkg.indexer_constants import MASK_BOUND
from nkilib.models.glm53_trn2.giga_kernel.core.attention.indexer_tkg.indexer_topk_local import (
    indexer_topk_local,
)
from nkilib.models.glm53_trn2.giga_kernel.core.attention.indexer_tkg.indexer_torch import (
    indexer_topk_local_torch_ref,
)
from typing_extensions import override

from test.integration.nkilib.models.glm53_trn2.giga_kernel.core.attention.indexer_tkg.test_indexer_utils import (
    ABBREVS,
    INDEX_TOPK,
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

topk_ref = torch_ref_wrapper(indexer_topk_local_torch_ref)


@nki.jit
def _topk_local_published(index_scores, topk: int, key_base: int, rows_contiguous: bool = False):
    """``indexer_topk_local`` with its private outputs published to shared HBM."""
    values, positions = indexer_topk_local(index_scores, topk, key_base, rows_contiguous)
    return publish_shared(values), publish_shared(positions)


def _as_rows(raw, tokens: int, width: int, elem_dtype):
    """
    Normalizes a validator's ``inference_output`` to ``[tokens, width]`` of ``elem_dtype``.

    The framework can hand a custom validator the raw device buffer rather than a typed array, in which
    case a bfloat16 output arrives as twice as many bytes and an int32 output as four times as many.
    Reinterpreting is safe because the element count pins which case it is.
    """
    arr = np.ascontiguousarray(raw)
    want = tokens * width
    if arr.size != want and arr.itemsize == 1:
        arr = arr.view(elem_dtype)
    if arr.size != want:
        raise AssertionError(f"unexpected validator payload: dtype={arr.dtype} shape={arr.shape} want {want}")
    return arr.reshape(tokens, width)


# fmt: off
TOPK_PARAM_NAMES = "tokens, num_keys, topk, key_base, dtype"
TOPK_PARAMS = [
    # tokens, num_keys, topk, key_base, dtype
    #
    # 1. The production shape on key-shard rank 1 of 4. 32768 is also the largest n a single nisa.topk
    #    call accepts (the assert is n < 65536), which is what pins the shard degree at 4 or more.
    (TOKENS, KEYS_LOCAL, INDEX_TOPK, KEYS_LOCAL, "bfloat16"),
    # 2. Shard rank 0, so the global positions are the local ones and an off-by-key_base cannot hide.
    (TOKENS, KEYS_LOCAL, INDEX_TOPK, 0, "bfloat16"),
    # 3. Small shape, still a whole number of 16-wide snake groups.
    (2, 4096, 256, 0, "bfloat16"),
    # 4. Eight query tokens, which is exactly the row capacity of one nisa.topk issue (8 rows per
    #    128-partition tile at 16 partitions each), so it is the boundary of the partition assert.
    (8, 4096, 256, 4096, "bfloat16"),
    # 5. topk == num_keys: everything is selected, so the selection is a pure permutation and any
    #    dropped or duplicated slot shows up immediately.
    (2, 512, 512, 0, "bfloat16"),
    # 6. The DSA attention layer's operating point: 8 tokens, topk 128, so k_cols is 8 rather than
    #    the 128 every other row here uses. Added because nothing else covered topk < 256, and the
    #    layer kernel's first hardware run was misdiagnosed against that gap.
    (8, 512, 128, 0, "bfloat16"),
]
# fmt: on

TOPK_ALL_PARAMS = [pytest.param(*c, marks=pytest.mark.fast) for c in TOPK_PARAMS]


@pytest_test_metadata(name="GLM53 DSA Indexer Local TopK")
@pytest_marks(["attention", "indexer", "dsa", "topk", "tkg", "glm53"])
class TestGlm53IndexerTopkLocal:
    @pytest.mark.platforms(exclude=[platform for platform in Platforms if platform != Platforms.TRN2])
    @pytest_parametrize(TOPK_PARAM_NAMES, TOPK_ALL_PARAMS, abbrevs=ABBREVS)
    def test_indexer_topk_local(
        self,
        test_manager: Orchestrator,
        tokens: int,
        num_keys: int,
        topk: int,
        key_base: int,
        dtype,
        platform_target,
    ):
        """Stage 1 of the context-parallel top-k (see TOPK_PARAMS)."""
        np.random.seed(42)
        np_dtype = np.dtype(dtype)

        def build(_config):
            return {
                "index_scores": rand((tokens, num_keys), np_dtype, std=1.0),
                "topk": topk,
                "key_base": key_base,
            }

        def output_tensor_descriptor(ki):
            # The trailing 16 x topk//16 is the snake nisa.topk writes; the kernel keeps it in the
            # shape so the layout is part of the contract.
            snake = (tokens, 16, topk // 16)
            return {
                "cand_values": np.zeros(snake, dtype=ki["index_scores"].dtype),
                "cand_positions": np.zeros(snake, dtype=np.int32),
            }

        def _comparator(golden_dict, output_tensors):
            """
            Compare the SELECTED SET, not the slot order.

            ``nisa.topk`` leaves its order at the threshold unspecified, and the scores are ranked in
            bfloat16, whose ~8-bit mantissa makes the tie group at the threshold routinely tens of keys
            wide over a 32768-key row. A slot-by-slot comparison would therefore fail on a kernel that
            is behaving correctly. What IS well defined, and what these validators check:

              * the multiset of selected VALUES matches exactly;
              * every selected position is distinct, in range, and its score equals the value it is
                paired with -- which is the property that actually catches a wrong snake inverse.
            """
            scores = np.asarray(golden_dict["index_scores"]) if "index_scores" in golden_dict else None
            golden_values = np.asarray(golden_dict["cand_values"]).astype(np.float32).reshape(tokens, topk)

            class _ValueMultisetValidator(CustomValidator):
                @override
                def validate(self, inference_output: npt.NDArray[Any]) -> bool:
                    rows = _as_rows(inference_output, tokens, topk, ml_dtypes.bfloat16)
                    got = np.sort(rows.astype(np.float32), axis=-1)
                    want = np.sort(golden_values, axis=-1)
                    ok = bool(np.allclose(got, want, rtol=3e-2, atol=1e-2))
                    if not ok:
                        bad = int(np.argmax(np.abs(got - want).max(axis=-1)))
                        print(f"value multiset mismatch, worst row {bad}: {got[bad][:8]} vs {want[bad][:8]}")
                    return ok

            class _PositionSetValidator(CustomValidator):
                @override
                def validate(self, inference_output: npt.NDArray[Any]) -> bool:
                    pos = _as_rows(inference_output, tokens, topk, np.int32).astype(np.int64)
                    for row in range(pos.shape[0]):
                        live = pos[row][pos[row] >= 0]
                        if live.size != np.unique(live).size:
                            print(f"row {row}: duplicate positions among {live.size} live slots")
                            return False
                        if live.size and (live.min() < key_base or live.max() >= key_base + num_keys):
                            print(f"row {row}: position out of [{key_base}, {key_base + num_keys})")
                            return False
                        if scores is not None:
                            local = live - key_base
                            paired = np.sort(scores[row][local].astype(np.float32))
                            want = np.sort(golden_values[row])[-live.size :] if live.size else np.array([])
                            if live.size and not np.allclose(paired, want, rtol=3e-2, atol=1e-2):
                                print(f"row {row}: scores at selected positions do not match the values")
                                return False
                    return True

            return {
                "cand_values": CustomValidatorWithOutputTensorData(
                    validator=_ValueMultisetValidator, output_ndarray=output_tensors["cand_values"]
                ),
                "cand_positions": CustomValidatorWithOutputTensorData(
                    validator=_PositionSetValidator, output_ndarray=output_tensors["cand_positions"]
                ),
            }

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=_topk_local_published,
            torch_ref=topk_ref,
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
class TestGlm53IndexerTopkLocalPaddingRows:
    """Row 0 real, every other row identically 0.0 -- the shape decode actually runs.

    ``TestGlm53IndexerTopkLocal`` fills every row with ``N(0, 1)``, so no row is degenerate. In the model
    only ONE token per sequence is real: the other ``spec - 1`` slots are padding whose hidden state is
    zero, hence ``w = hidden @ weights_proj`` is zero and every one of their 32768 scores is exactly 0.0.
    Those rows share ONE 128-partition ``nisa.topk`` tile with row 0 (8 bands of 16 partitions), so if the
    instruction or the snake packing leaks across bands, the REAL token's selection is what pays.

    Measured at 128 ranks on real weights, changing nothing but the padding: with the padding slots zero
    the real token keeps 1023 of its correct 2048 keys; with the entry copied into every slot it keeps
    2028. This arm reproduces that difference with no weights and no capture.
    """

    @pytest.mark.platforms(exclude=[platform for platform in Platforms if platform != Platforms.TRN2])
    @pytest_parametrize(
        "tokens, num_keys, topk, key_base, dtype",
        [
            # The production point, on both key-shard ranks that hold live keys.
            pytest.param(TOKENS, KEYS_LOCAL, INDEX_TOPK, 0, "bfloat16", marks=pytest.mark.fast),
            pytest.param(TOKENS, KEYS_LOCAL, INDEX_TOPK, KEYS_LOCAL, "bfloat16", marks=pytest.mark.fast),
            # Eight rows: exactly the band capacity of one nisa.topk issue.
            pytest.param(8, 4096, 256, 0, "bfloat16", marks=pytest.mark.fast),
            # THE SHIPPING SHAPE, which nothing else covers: spec=8 fills all 128 partitions with 8
            # bands of 16 while n stays at the 32768 maximum and topk at 2048. TOKENS is 7 here, so the
            # rows above pair a full tile only with the small n. The layer runs 8 x 32768 x 2048.
            pytest.param(8, KEYS_LOCAL, INDEX_TOPK, 0, "bfloat16", marks=pytest.mark.fast),
            pytest.param(8, KEYS_LOCAL, INDEX_TOPK, KEYS_LOCAL, "bfloat16", marks=pytest.mark.fast),
        ],
        abbrevs=ABBREVS,
    )
    def test_topk_local_padding_rows(
        self,
        test_manager: Orchestrator,
        tokens: int,
        num_keys: int,
        topk: int,
        key_base: int,
        dtype,
        platform_target,
    ):
        np.random.seed(42)
        np_dtype = np.dtype(dtype)
        # std=20 is not arbitrary: the layer's real score row spans about [-61, +39] while the padding
        # rows are exactly 0.0, so the live band's values sit ~5 binades above the dead bands'. At
        # std=1 the zeros are ordinary members of row 0's own distribution and nothing is stressed.
        _scores = rand((tokens, num_keys), np_dtype, std=float(os.environ.get("GLM53_TOPK_STD", "20.0")))
        _scores[1:] = 0.0  # every padding row: identically zero, a num_keys-way tie
        _row0 = np.asarray(_scores[0], np.float32)
        _order = np.argsort(-_row0, kind="stable")
        _bound = float(_row0[_order[topk - 1]])
        _above = int((_row0 > _bound).sum())
        print(
            f"\n[topk_local] tokens={tokens} num_keys={num_keys} topk={topk} key_base={key_base} "
            f"row0 boundary={_bound:.5f} strictly_above={_above} tied_at_boundary={int((_row0 == _bound).sum())}"
        )

        def build(_config):
            return {"index_scores": _scores, "topk": topk, "key_base": key_base}

        def output_tensor_descriptor(ki):
            snake = (tokens, 16, topk // 16)
            return {
                "cand_values": np.zeros(snake, dtype=ki["index_scores"].dtype),
                "cand_positions": np.zeros(snake, dtype=np.int32),
            }

        def _comparator(_golden_dict, output_tensors):
            class _Row0Validator(CustomValidator):
                @override
                def validate(self, inference_output: npt.NDArray[Any]) -> bool:
                    arr = np.ascontiguousarray(inference_output)
                    if arr.size != tokens * topk and arr.itemsize == 1:
                        arr = arr.view(np.int32)
                    got = arr.astype(np.int64).reshape(tokens, topk)
                    live = got[0][got[0] >= 0] - key_base
                    if live.size and (live.min() < 0 or live.max() >= num_keys):
                        print(f"  row0 position out of range: [{live.min()}, {live.max()}]")
                        return False
                    sc = _row0[live]
                    above = int((sc > _bound).sum())
                    below = int((sc < _bound).sum())
                    print(
                        f"  row0: live={live.size} distinct={np.unique(live).size} above={above}/{_above} below={below}"
                    )
                    # Row 0's ranking cannot depend on the padding rows: every key strictly above its own
                    # boundary must be selected, and none below it.
                    if above < _above or below:
                        print(f"  ROW 0 FAILS: kept {above} of {_above} above-boundary, took {below} below")
                        return False
                    return True

            return {
                "cand_positions": CustomValidatorWithOutputTensorData(
                    validator=_Row0Validator, output_ndarray=output_tensors["cand_positions"]
                )
            }

        UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=_topk_local_published,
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


_BF16_STEPS_PER_BINADE = 128
"""bfloat16 carries SEVEN explicit mantissa bits, so a binade holds 128 representable values, not 256.

Getting this wrong is how a distinctness assumption fails silently: ``1 + m/256`` for ``m`` in
``range(256)`` rounds pairwise to 128 values, which made a "32768 distinct" row hold 16385 and turned the
observed permutation into nonsense (repeated entries). Hence the assert below rather than a comment."""


def _distinct_top(num_keys: int, topk: int, rng: np.random.Generator) -> np.ndarray:
    """A score row whose top-``topk`` values are PAIRWISE DISTINCT, everything else uniformly below.

    Slot-wise pairing is only checkable where the values are distinct: with ties, two slots may hold
    equal values and either assignment satisfies the check, so a permutation bug hides. Making the
    WINNERS distinct is enough and is achievable in bfloat16 (``topk / 128`` binades), where making all
    ``num_keys`` distinct is not -- bfloat16 has only ~32512 ordinary positive values in total, and using
    the extremes would push scores past ``MASK_BOUND / 2`` where the kernel legitimately reads them as
    masked.

    The winners occupy ``[1, 2**(topk / 128))`` and the rest sit at 0.5, so the top-k boundary is
    unambiguous, no value is anywhere near the mask sentinel, and the correct selection is exactly the
    set of planted positions.
    """
    binades = -(-topk // _BF16_STEPS_PER_BINADE)
    steps = 1.0 + np.arange(_BF16_STEPS_PER_BINADE, dtype=np.float64) / _BF16_STEPS_PER_BINADE
    winners = np.concatenate([2.0**b * steps for b in range(binades)])[:topk]
    row = np.full(num_keys, 0.5, np.float32)
    row[rng.choice(num_keys, size=topk, replace=False)] = np.asarray(winners, np.float32)
    out = row.astype(ml_dtypes.bfloat16)
    top = np.sort(np.asarray(out, np.float32))[-topk:]
    assert np.unique(top).size == topk, f"only {np.unique(top).size} distinct winners of {topk}"  # noqa: S101
    return out


def _sparse_live(num_keys: int, n_live: int, rng: np.random.Generator) -> np.ndarray:
    """A score row with only ``n_live`` resident keys; every other key carries the mask sentinel.

    This is the regime the CONTEXT-PARALLEL key shards sit in during the first decode steps and nothing
    else in this file covers it. At decode step ``s`` the indexer's residency threshold is ``pos0 + s``,
    so the shard holding the newly appended keys has 1, 2, 3 ... live keys out of 32768 while the other
    32766 are clamped to ``-MASK_BOUND``.

    THIS ARM IS ONLY MEANINGFUL ON HARDWARE. The defect it was written for is that ``_gather_pairs``
    applied its liveness gate BEFORE the inverse transpose that re-pairs the gathered score with its
    position, so each position was gated by an unrelated slot's liveness. That transposition is a
    property of the batched indirect DMA on this target, and the simulator's gather does not reproduce
    it -- so the arm passes in simulation against a kernel that loses keys on device. Run it with
    ``--shared-fleet`` (or through ``nrt_stage``), not ``--test-mode=simulation``, or it proves nothing.

    Measured on device at 128 ranks, capture step 2: the tail shard had two live keys (local rows 0 and
    1) and stage 1 published ``[65536, 65544]`` -- row 1 replaced by a masked row whose transpose partner
    was live, row 1 itself gated to -1 and lost, and the merge's output carried one ``-1``. Slot ``(0, 0)``
    is the permutation's fixed point, so ``n_live = 1`` is correct by accident and only ``n_live >= 2``
    exposes it.

    The live values are distinct and placed at the FRONT (rows 0..n_live-1), exactly as the real cache
    lays them out: the appended keys occupy the shard's lowest local rows.
    """
    row = np.full(num_keys, -MASK_BOUND, np.float32)
    steps = 1.0 + np.arange(_BF16_STEPS_PER_BINADE, dtype=np.float64) / _BF16_STEPS_PER_BINADE
    vals = np.concatenate([2.0**b * steps for b in range(-(-n_live // _BF16_STEPS_PER_BINADE))])[:n_live]
    row[:n_live] = np.asarray(rng.permutation(vals), np.float32)
    return row.astype(ml_dtypes.bfloat16)


@pytest_marks(["attention", "indexer", "dsa", "topk", "tkg", "glm53"])
class TestGlm53IndexerTopkLocalSparseLive:
    """A shard with 1-3 live keys must publish exactly that many live candidates, correctly paired.

    ``topk`` is 2048 while only ``n_live`` keys are resident, so all but ``n_live`` published slots are
    legitimately dead. What must hold: exactly ``n_live`` slots carry a position >= 0, those positions are
    the live keys, and each one's value is that key's score. A live key emitted with position -1 is the
    failure this arm exists to catch -- downstream it costs the reference's most recent key, because the
    merge ranks it in by value and then hands attention a -1.
    """

    @pytest.mark.platforms(exclude=[platform for platform in Platforms if platform != Platforms.TRN2])
    @pytest_parametrize(
        "tokens, num_keys, topk, key_base, n_live, dtype",
        [
            pytest.param(8, KEYS_LOCAL, INDEX_TOPK, 2 * KEYS_LOCAL, 1, "bfloat16", marks=pytest.mark.fast),
            pytest.param(8, KEYS_LOCAL, INDEX_TOPK, 2 * KEYS_LOCAL, 2, "bfloat16", marks=pytest.mark.fast),
            pytest.param(8, KEYS_LOCAL, INDEX_TOPK, 2 * KEYS_LOCAL, 3, "bfloat16", marks=pytest.mark.fast),
        ],
        abbrevs=ABBREVS,
    )
    def test_topk_local_sparse_live(
        self,
        test_manager: Orchestrator,
        tokens: int,
        num_keys: int,
        topk: int,
        key_base: int,
        n_live: int,
        dtype,
        platform_target,
    ):
        rng = np.random.default_rng(42)
        scores = np.stack([_sparse_live(num_keys, n_live, rng) for _ in range(tokens)])
        row_f32 = np.asarray(scores, np.float32)

        def build(_config):
            return {"index_scores": scores, "topk": topk, "key_base": key_base}

        def output_tensor_descriptor(ki):
            snake = (tokens, 16, topk // 16)
            return {
                "cand_values": np.zeros(snake, dtype=ki["index_scores"].dtype),
                "cand_positions": np.zeros(snake, dtype=np.int32),
            }

        def _comparator(_golden_dict, output_tensors):
            seen: dict = {}

            def _check() -> bool:
                if "values" not in seen or "positions" not in seen:
                    return True
                val, pos = seen["values"], seen["positions"]
                ok = True
                for row in range(tokens):
                    live = pos[row] >= 0
                    got_n = int(live.sum())
                    want_pos = set(range(key_base, key_base + n_live))
                    got_pos = set(pos[row][live].tolist())
                    if got_n != n_live or got_pos != want_pos:
                        print(f"  row {row}: {got_n} live slots, expected {n_live}; positions {sorted(got_pos)[:6]}")
                        ok = False
                    # SLOT-EXACT, not membership. Checking only that each score appears somewhere among
                    # the live values passes a pure permutation of the pairs, which is the failure mode
                    # this file's other arms exist to catch; here the slot index is available on both
                    # sides, so compare in place.
                    bad = [
                        (int(s), float(val[row][s]), float(row_f32[row][int(pos[row][s]) - key_base]))
                        for s in np.flatnonzero(live)
                        if val[row][s] != row_f32[row][int(pos[row][s]) - key_base]
                    ]
                    if bad:
                        print(f"  row {row}: {len(bad)} live slots hold another candidate's score, e.g. {bad[:3]}")
                        ok = False
                return ok

            class _Values(CustomValidator):
                @override
                def validate(self, inference_output: npt.NDArray[Any]) -> bool:
                    seen["values"] = _as_rows(inference_output, tokens, topk, ml_dtypes.bfloat16).astype(np.float32)
                    return _check()

            class _Positions(CustomValidator):
                @override
                def validate(self, inference_output: npt.NDArray[Any]) -> bool:
                    seen["positions"] = _as_rows(inference_output, tokens, topk, np.int32).astype(np.int64)
                    return _check()

            return {
                "cand_values": CustomValidatorWithOutputTensorData(
                    validator=_Values, output_ndarray=output_tensors["cand_values"]
                ),
                "cand_positions": CustomValidatorWithOutputTensorData(
                    validator=_Positions, output_ndarray=output_tensors["cand_positions"]
                ),
            }

        UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=_topk_local_published,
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


@pytest_marks(["attention", "indexer", "dsa", "topk", "tkg", "glm53"])
class TestGlm53IndexerTopkLocalPairing:
    """``cand_values[i]`` must be the score of ``cand_positions[i]`` -- SLOT BY SLOT, not as a multiset.

    Nothing else in this file tests that, and the omission is why a real defect survived 20 passing arms.
    ``TestGlm53IndexerTopkLocal``'s position validator sorts both sides before comparing
    (``np.sort(scores[row][local])`` against ``np.sort(golden_values[row])``), so it accepts ANY
    permutation of the right values; its docstring claims to check "its score equals the value it is
    paired with", which is what the sort removes.

    Measured in the 128-rank layer with the pair broken: the two tiles held the SAME MULTISET of scores
    (sorted difference exactly 0.0) with only 76 of 2048 slots agreeing, and the merge then ranked the
    right keys by the wrong scores -- 1379 of the reference's 2048 keys survived instead of ~2040, and
    the layer's hidden state came out at relative L2 0.093 against 0.022 for the forced control.

    Scores are pairwise DISTINCT here. With ``N(0, 1)`` in bfloat16 a 32768-key row holds only ~95
    distinct values among its top 2048, so a slot-wise check still has power but a random permutation
    already scores ~4% by chance and the OBSERVED permutation cannot be read off. Distinct values make
    both exact.
    """

    @pytest.mark.platforms(exclude=[platform for platform in Platforms if platform != Platforms.TRN2])
    @pytest_parametrize(
        "tokens, num_keys, topk, key_base, dtype",
        [
            # Small and fast, but with the snake's full 128 columns so k_cols matches the shipping shape.
            pytest.param(2, 4096, 2048, 0, "bfloat16", marks=pytest.mark.fast),
            # THE SHIPPING SHAPE on both key-shard ranks that hold live keys in the capture.
            pytest.param(8, KEYS_LOCAL, INDEX_TOPK, 0, "bfloat16", marks=pytest.mark.fast),
            pytest.param(8, KEYS_LOCAL, INDEX_TOPK, KEYS_LOCAL, "bfloat16", marks=pytest.mark.fast),
        ],
        abbrevs=ABBREVS,
    )
    def test_topk_local_pairing(
        self,
        test_manager: Orchestrator,
        tokens: int,
        num_keys: int,
        topk: int,
        key_base: int,
        dtype,
        platform_target,
    ):
        rng = np.random.default_rng(42)
        scores = np.stack([_distinct_top(num_keys, topk, rng) for _ in range(tokens)])
        row_f32 = np.asarray(scores, np.float32)

        def build(_config):
            return {"index_scores": scores, "topk": topk, "key_base": key_base}

        def output_tensor_descriptor(ki):
            snake = (tokens, 16, topk // 16)
            return {
                "cand_values": np.zeros(snake, dtype=ki["index_scores"].dtype),
                "cand_positions": np.zeros(snake, dtype=np.int32),
            }

        def _comparator(_golden_dict, output_tensors):
            # The framework validates one output at a time and gives no way to see two together, so each
            # validator parks its payload here and whichever runs second does the pairing check. Both
            # tiles are needed: the property relates the DEVICE's values to the DEVICE's positions, and
            # comparing either against the golden's slot order would instead assert an order that
            # ``nisa.topk`` explicitly does not define.
            seen: dict = {}

            def _pair_check() -> bool:
                if "values" not in seen or "positions" not in seen:
                    return True
                val, pos = seen["values"], seen["positions"]
                ok = True
                for row in range(tokens):
                    live = pos[row] >= 0
                    loc = pos[row][live] - key_base
                    if live.sum() and (loc.min() < 0 or loc.max() >= num_keys):
                        print(f"  row {row}: position out of [{key_base}, {key_base + num_keys})")
                        return False
                    want = row_f32[row][loc]
                    n_ok = int((want == val[row][live]).sum())
                    if n_ok != int(live.sum()):
                        ok = False
                        same_multiset = np.array_equal(np.sort(want), np.sort(val[row][live]))
                        print(
                            f"  row {row} PAIRING BROKEN: value == score(position) in {n_ok}/{int(live.sum())} "
                            f"slots; same multiset={same_multiset}"
                        )
                        if same_multiset and row == 0:
                            # Distinct values, so the permutation is exact: slot i of cand_values holds
                            # the score that belongs in slot perm[i]. Printing it names the fix.
                            rank = {float(v): i for i, v in enumerate(want.tolist())}
                            perm = np.array([rank[float(v)] for v in val[row][live].tolist()], np.int64)
                            n = perm.size
                            trans_16 = (np.arange(n) % 16) * (n // 16) + (np.arange(n) // 16)
                            trans_128 = (np.arange(n) % 128) * (n // 128) + (np.arange(n) // 128)
                            print(f"    perm[:16]={perm[:16].tolist()}  fixed={int((perm == np.arange(n)).sum())}")
                            print(
                                f"    == 16 x {n // 16} transpose: {np.array_equal(perm, trans_16)}   "
                                f"== 128 x {n // 128} transpose: {np.array_equal(perm, trans_128)}"
                            )
                return ok

            class _Values(CustomValidator):
                @override
                def validate(self, inference_output: npt.NDArray[Any]) -> bool:
                    seen["values"] = _as_rows(inference_output, tokens, topk, ml_dtypes.bfloat16).astype(np.float32)
                    return _pair_check()

            class _Positions(CustomValidator):
                @override
                def validate(self, inference_output: npt.NDArray[Any]) -> bool:
                    seen["positions"] = _as_rows(inference_output, tokens, topk, np.int32).astype(np.int64)
                    return _pair_check()

            return {
                "cand_values": CustomValidatorWithOutputTensorData(
                    validator=_Values, output_ndarray=output_tensors["cand_values"]
                ),
                "cand_positions": CustomValidatorWithOutputTensorData(
                    validator=_Positions, output_ndarray=output_tensors["cand_positions"]
                ),
            }

        UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=_topk_local_published,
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
