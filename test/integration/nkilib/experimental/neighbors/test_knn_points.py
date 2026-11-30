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

"""Tests for the exact k-nearest-neighbour kernel using UnitTestFramework."""

from typing import Any, final

import nki.language as nl
import numpy as np
import numpy.typing as npt
import pytest
from nkilib.experimental.neighbors.knn_points import knn_points
from nkilib.experimental.neighbors.knn_points_torch import knn_points_torch_ref

from test.utils.common_dataclasses import CompilerArgs, CustomValidator, CustomValidatorWithOutputTensorData, Platforms
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

# Squared distances may differ from the fp64 reference by this share of the cloud's spread (mean |p - c|^2 +
# mean |q - c|^2 about the point mean c): the kernel's fp32 |q|^2 + |p|^2 - 2 q.p after centering.
_DIST_TOL = 1e-5


def generate_knn_inputs(batch, n_queries, n_points, dims, self_query, dist, dtype, seed):
    """
    Queries [B, M, D] and points [B, N, D] in dtype. dist: unit (uniform [0, 1)^D), normal, dup (a coarse grid:
    many equal distances), far (the unit cube offset by 100 per coordinate), sub (queries a random subset of the
    points), sortsub (unit points sorted along x, queries among the last 5%: their neighbours crowd a few blocks),
    sphere (unit vectors: every point is equally far from the origin). Self queries are the points themselves
    (M = N).
    """
    rng = np.random.default_rng(seed)
    if dist in ("normal", "sphere"):
        pts = rng.standard_normal((batch, n_points, dims))
    elif dist == "dup":
        pts = np.floor(rng.random((batch, n_points, dims)) * 6) / 6
    else:
        pts = rng.random((batch, n_points, dims))
    if dist == "far":
        pts = pts + 100.0
    if dist == "sortsub":
        pts = np.asarray(pts, dtype=np.float64)
        pts = np.take_along_axis(pts, np.argsort(pts[:, :, 0], axis=1)[:, :, None], axis=1)
    if dist == "sphere":
        pts = pts / np.linalg.norm(pts, axis=-1, keepdims=True)
    pts = pts.astype(np.float32).astype(dtype)
    if self_query:
        qs = pts.copy()
    elif dist == "sub":
        qs = np.stack([pts[b, rng.permutation(n_points)[:n_queries]] for b in range(batch)])
    elif dist == "sortsub":
        qs = np.stack([pts[b, n_points - 1 - rng.permutation(n_points // 20)[:n_queries]] for b in range(batch)])
    elif dist in ("normal", "sphere"):
        qs = rng.standard_normal((batch, n_queries, dims))
        if dist == "sphere":
            qs = qs / np.linalg.norm(qs, axis=-1, keepdims=True)
        qs = qs.astype(np.float32).astype(dtype)
    else:
        qs = rng.random((batch, n_queries, dims))
        if dist == "far":
            qs = qs + 100.0
        qs = qs.astype(np.float32).astype(dtype)
    return np.ascontiguousarray(qs), np.ascontiguousarray(pts)


def _as_array(raw, dtype, shape):
    """A kernel output handed to a custom validator (raw bytes) as an array."""
    return np.frombuffer(np.asarray(raw).tobytes(), dtype=dtype).reshape(shape)


def _knn_comparator(inputs, k):
    """
    Tie-robust checks of the two outputs against the fp64 reference: the distances match the reference's k smallest
    and ascend; the indices are in range and distinct per query, and the exact distances of the points they name
    are the reference's k smallest (any of several equally near points may be returned).
    """

    def comparator(golden, output_tensors):
        q = inputs["queries"].astype(np.float64)
        p = inputs["points"].astype(np.float64)
        B, M, _ = q.shape
        N = p.shape[1]
        center = p.mean(axis=1, keepdims=True)
        spread = ((p - center) ** 2).sum(-1).mean() + ((q - center) ** 2).sum(-1).mean()
        tol = _DIST_TOL * max(spread, 1e-30)
        ref = np.asarray(golden["dists"], dtype=np.float64)

        class _Dists(CustomValidator):
            def validate(self, inference_output: npt.NDArray[Any]) -> bool:
                d = _as_array(inference_output, np.float32, (B, M, k)).astype(np.float64)
                err = float(np.abs(d - ref).max())
                ascending = bool((np.diff(d, axis=-1) >= -tol).all())
                self._print_with_log(f"dists: max |d - ref| = {err:.3e} (tol {tol:.3e}), ascending = {ascending}")
                return err <= tol and ascending

        class _Idx(CustomValidator):
            def validate(self, inference_output: npt.NDArray[Any]) -> bool:
                idx = _as_array(inference_output, np.int32, (B, M, k)).astype(np.int64)
                in_range = bool(((idx >= 0) & (idx < N)).all())
                srt = np.sort(idx, axis=-1)
                distinct = bool((srt[..., 1:] != srt[..., :-1]).all()) if k > 1 else True
                idx = np.clip(idx, 0, N - 1)
                picked = np.take_along_axis(p, idx.reshape(B, M * k, 1), axis=1).reshape(B, M, k, -1)
                exact = np.sort(((q[:, :, None, :] - picked) ** 2).sum(-1), axis=-1)
                err = float(np.abs(exact - ref).max())
                self._print_with_log(
                    f"idx: in range = {in_range}, distinct = {distinct}, max |exact - ref| = {err:.3e} (tol {tol:.3e})"
                )
                return in_range and distinct and err <= tol

        return {
            "dists": CustomValidatorWithOutputTensorData(validator=_Dists, output_ndarray=output_tensors["dists"]),
            "idx": CustomValidatorWithOutputTensorData(validator=_Idx, output_ndarray=output_tensors["idx"]),
        }

    return comparator


# The kernel rejects every target but trn2 while tracing.
_UNSUPPORTED_PLATFORMS = [platform for platform in Platforms if platform != Platforms.TRN2]

# fmt: off
KNN_PARAM_NAMES = "batch, n_queries, n_points, dims, k, self_query, dist, dtype, lnc"
KNN_PARAMS = [
    (1, 200, 300, 3, 8, False, "unit", nl.float32, 1),
    (2, 1000, 1000, 3, 16, True, "unit", nl.float32, 2),
    (2, 1000, 1000, 3, 16, True, "unit", nl.float32, 1),
    (2, 1500, 700, 3, 3, False, "unit", nl.float32, 2),
    (2, 1500, 700, 3, 3, False, "unit", nl.float32, 1),
    # 64 and 128 features: the fp32 score path, one and two contraction blocks
    pytest.param(2, 1024, 1024, 64, 20, True, "normal", nl.float32, 2, marks=pytest.mark.fast),
    (2, 1024, 1024, 64, 20, True, "normal", nl.float32, 1),
    (1, 300, 500, 128, 20, False, "normal", nl.float32, 1),
    (1, 256, 2048, 3, 32, False, "unit", nl.float32, 1),
    # many equal distances; k close to N with padding bins; a cloud far from the origin; one query; D = 1
    (1, 512, 512, 3, 8, True, "dup", nl.float32, 2),
    (1, 512, 512, 3, 8, True, "dup", nl.float32, 1),
    (1, 130, 100, 3, 64, False, "unit", nl.float32, 1),
    (1, 1024, 1024, 3, 16, True, "far", nl.float32, 2),
    (1, 1024, 1024, 3, 16, True, "far", nl.float32, 1),
    (3, 1, 50, 3, 5, False, "unit", nl.float32, 1),
    (2, 300, 400, 1, 4, False, "normal", nl.float32, 2),
    (2, 300, 400, 1, 4, False, "normal", nl.float32, 1),
    (5, 17, 1, 3, 1, False, "unit", nl.float32, 1),
    # k up to 128: every point a neighbour (k = N = 100, so the k8 best bins are the candidates), k = 128, and the
    # KeOps benchmark's 10^4 x 10^4 at k = 100 (800 candidates: the score gather is split at 512 indices)
    (1, 130, 100, 3, 100, False, "unit", nl.float32, 1),
    (2, 1000, 3000, 3, 128, False, "normal", nl.float32, 2),
    (2, 1000, 3000, 3, 128, False, "normal", nl.float32, 1),
    (1, 10000, 10000, 3, 100, False, "normal", nl.float32, 2),
    (1, 10000, 10000, 3, 100, False, "normal", nl.float32, 1),
    # 16-bit inputs
    pytest.param(2, 1000, 1000, 3, 16, True, "unit", nl.bfloat16, 2, marks=pytest.mark.fast),
    pytest.param(2, 1000, 1000, 3, 16, True, "unit", nl.bfloat16, 1, marks=pytest.mark.fast),
    (1, 600, 900, 3, 10, False, "normal", nl.float16, 1),
    # application layers: DGCNN EdgeConv, PointNet++ feature propagation (three_nn), Point-MAE grouping,
    # Point Transformer (16k points: a single-buffered loop and segments of 32 query tiles)
    (32, 1024, 1024, 3, 20, True, "unit", nl.float32, 2),
    (32, 1024, 1024, 3, 20, True, "unit", nl.float32, 1),
    (16, 8192, 2048, 3, 3, False, "unit", nl.float32, 2),
    (16, 8192, 2048, 3, 3, False, "unit", nl.float32, 1),
    (32, 64, 1024, 3, 32, False, "sub", nl.float32, 2),
    (32, 64, 1024, 3, 32, False, "sub", nl.float32, 1),
    (1, 16384, 16384, 3, 16, True, "unit", nl.float32, 2),
    (1, 16384, 16384, 3, 16, True, "unit", nl.float32, 1),
    (2, 5000, 6000, 3, 24, False, "normal", nl.float32, 1),
    # bf16 split rows filling one contraction block (6 D + 3 = 123 of 128 rows) and spanning two (D = 32)
    (1, 1024, 1024, 20, 20, True, "normal", nl.float32, 2),
    (1, 1024, 1024, 20, 20, True, "normal", nl.float32, 1),
    (1, 1024, 1024, 32, 20, True, "normal", nl.float32, 2),
    (1, 1024, 1024, 32, 20, True, "normal", nl.float32, 1),
    # streamed path: blocks of points in a device loop and a tail block, the running results merged per block;
    # two batches, split rows over two blocks (D = 25), fp32 rows (D = 100, 784), k = 128, 16-bit inputs, and point
    # rows too large for the resident path at small N (D = 1000)
    (1, 300, 20000, 3, 8, False, "normal", nl.float32, 2),
    pytest.param(1, 300, 20000, 3, 8, False, "normal", nl.float32, 1, marks=pytest.mark.fast),
    (2, 300, 20000, 3, 8, False, "unit", nl.float32, 1),
    (1, 500, 40000, 25, 10, False, "normal", nl.float32, 2),
    (1, 500, 40000, 25, 10, False, "normal", nl.float32, 1),
    (1, 256, 30000, 100, 16, False, "normal", nl.float32, 1),
    (1, 200, 20000, 784, 5, False, "normal", nl.float32, 2),
    (1, 200, 20000, 784, 5, False, "normal", nl.float32, 1),
    (1, 300, 50000, 3, 128, False, "normal", nl.float32, 2),
    (1, 300, 50000, 3, 128, False, "normal", nl.float32, 1),
    (1, 300, 20000, 3, 8, False, "normal", nl.bfloat16, 2),
    (1, 300, 20000, 3, 8, False, "normal", nl.bfloat16, 1),
    (1, 300, 1000, 1000, 8, False, "normal", nl.float32, 1),
    pytest.param(2, 4096, 30000, 100, 8, False, "normal", nl.float32, 1, id="precomputed_rows"),
    pytest.param(2, 4096, 24576, 100, 8, False, "normal", nl.float32, 1, id="precomputed_rows_no_tail"),
    pytest.param(1, 300, 32768, 3, 8, False, "normal", nl.float32, 1, id="no_tail_block"),
    # streamed fast blocks (k = 100, 17 blocks: 32 bins per block after the first 13), and sorted points whose
    # neighbours crowd the last blocks, so the exactness check streams the segment again with full selections
    (1, 300, 140000, 3, 100, False, "normal", nl.float32, 2),
    (1, 300, 140000, 3, 100, False, "normal", nl.float32, 1),
    (1, 300, 140000, 3, 100, False, "sortsub", nl.float32, 1),
    # streamed threshold-union blocks (k <= 16, from block 1.6 k): partial query groups (3 + 2 tiles per program),
    # k = 1 from block 2, two batches, k = 16, a far cloud, 16-bit inputs, two and one PE row tiles (D = 5, 12), one
    # threshold row (D = 10), unit vectors with padding query slots (a padding query ties with every point), and
    # sorted points whose neighbours overflow the slots, so the segment streams again in full
    (1, 600, 200000, 3, 10, False, "normal", nl.float32, 2),
    pytest.param(1, 600, 200000, 3, 10, False, "normal", nl.float32, 1, marks=pytest.mark.fast),
    (1, 1000, 140000, 3, 1, False, "unit", nl.float32, 1),
    (2, 300, 100000, 3, 4, False, "normal", nl.float32, 2),
    (2, 300, 100000, 3, 4, False, "normal", nl.float32, 1),
    (1, 300, 300000, 3, 16, False, "unit", nl.float32, 2),
    (1, 300, 300000, 3, 16, False, "unit", nl.float32, 1),
    (1, 300, 140000, 3, 4, False, "far", nl.float32, 1),
    (1, 300, 100000, 3, 1, False, "normal", nl.bfloat16, 2),
    (1, 300, 100000, 3, 1, False, "normal", nl.bfloat16, 1),
    (1, 300, 200000, 5, 8, False, "normal", nl.float32, 2),
    (1, 300, 200000, 5, 8, False, "normal", nl.float32, 1),
    (1, 300, 200000, 12, 8, False, "normal", nl.float32, 1),
    (1, 1000, 200000, 10, 4, False, "normal", nl.float32, 2),
    (1, 1000, 200000, 10, 4, False, "normal", nl.float32, 1),
    (1, 1000, 140000, 10, 1, False, "sphere", nl.float32, 1),
    (1, 300, 140000, 3, 4, False, "sphere", nl.float32, 2),
    (1, 300, 140000, 3, 4, False, "sphere", nl.float32, 1),
    (1, 300, 140000, 3, 8, False, "sortsub", nl.float32, 1),
    pytest.param(1, 100, 200000, 12, 8, False, "normal", nl.float32, 1, id="packed_flags_one_row_tile"),
    # large k (one-tile groups from block 0.4 k, each query merging its 16 best slot points): after full blocks
    # only (k = 24), after fast blocks (k = 50, 100, 128; one threshold row at D = 10), and sorted points, whose
    # marked segment streams again in full
    (1, 300, 200000, 3, 24, False, "normal", nl.float32, 2),
    (1, 300, 200000, 3, 24, False, "normal", nl.float32, 1),
    (1, 300, 400000, 3, 50, False, "normal", nl.float32, 2),
    (1, 300, 400000, 3, 50, False, "normal", nl.float32, 1),
    (1, 300, 600000, 3, 100, False, "normal", nl.float32, 1),
    (1, 300, 500000, 10, 128, False, "unit", nl.float32, 2),
    (1, 300, 500000, 10, 128, False, "unit", nl.float32, 1),
    (1, 300, 400000, 3, 50, False, "sortsub", nl.float32, 1),
]

# Calls the kernel rejects while tracing: (..., expected error message fragment).
KNN_VALIDATION_ERROR_PARAMS = [
    (1, 10, 5, 3, 8, False, "unit", nl.float32, 1, "k must be in"),
    (1, 10, 200, 3, 129, False, "unit", nl.float32, 1, "k must be in"),
    (1, 65537, 100, 3, 4, False, "unit", nl.float32, 1, "queries per batch"),
    (1, 10, 100, 8192, 4, False, "normal", nl.float32, 1, "do not fit in SBUF"),
]

# A small valid call, for the target check (the arguments of _run_knn after the platform).
_TARGET_CHECK_CALL = (1, 64, 100, 3, 4, False, "unit", nl.float32, 1)
# fmt: on


@pytest_test_metadata(name="KnnPoints")
@pytest_marks(["neighbors", "knn"])
@pytest.mark.platforms(exclude=_UNSUPPORTED_PLATFORMS)
@final
class TestKnnPointsKernel:
    """Test class for the exact k-nearest-neighbour kernel using UnitTestFramework."""

    def _run_knn(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        batch: int,
        n_queries: int,
        n_points: int,
        dims: int,
        k: int,
        self_query: bool,
        dist: str,
        dtype,
        lnc: int,
    ) -> None:
        """Run a knn_points test against the fp64 torch reference with tie-robust checks."""
        n_queries = n_points if self_query else n_queries
        inputs = {}

        def input_generator(test_config):
            queries, points = generate_knn_inputs(
                batch, n_queries, n_points, dims, self_query, dist, dtype, seed=n_points * 7 + k
            )
            inputs["queries"] = queries.astype(np.float32)
            inputs["points"] = points.astype(np.float32)
            return {"queries": queries, "points": points, "k": k}

        def output_tensors(kernel_input):
            return {
                "dists": np.zeros((batch, n_queries, k), dtype=np.float32),
                "idx": np.zeros((batch, n_queries, k), dtype=np.int32),
            }

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=knn_points,
            torch_ref=torch_ref_wrapper(knn_points_torch_ref),
            kernel_input_generator=input_generator,
            output_tensor_descriptor=output_tensors,
        )
        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(logical_nc_config=lnc, platform_target=platform_target),
            custom_comparator=_knn_comparator(inputs, k),
        )

    @pytest.mark.parametrize(KNN_PARAM_NAMES, KNN_PARAMS)
    def test_knn_points(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        batch: int,
        n_queries: int,
        n_points: int,
        dims: int,
        k: int,
        self_query: bool,
        dist: str,
        dtype,
        lnc: int,
    ) -> None:
        """k nearest neighbours of point clouds and feature sets against the fp64 reference."""
        self._run_knn(test_manager, platform_target, batch, n_queries, n_points, dims, k, self_query, dist, dtype, lnc)

    @pytest.mark.parametrize(KNN_PARAM_NAMES + ", error_match", KNN_VALIDATION_ERROR_PARAMS)
    def test_knn_points_validation_errors(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        batch: int,
        n_queries: int,
        n_points: int,
        dims: int,
        k: int,
        self_query: bool,
        dist: str,
        dtype,
        lnc: int,
        error_match: str,
    ) -> None:
        """
        Unsupported calls are rejected by input validation. The kernel_assert fires during tracing, which the test
        framework re-raises wrapped in a CompilationException, so this matches on the message.
        """
        with pytest.raises(Exception, match=error_match):
            self._run_knn(
                test_manager, platform_target, batch, n_queries, n_points, dims, k, self_query, dist, dtype, lnc
            )

    @pytest.mark.fast
    @pytest.mark.platforms(exclude=[Platforms.TRN2])
    def test_knn_points_rejects_other_targets(self, test_manager: Orchestrator, platform_target: Platforms) -> None:
        """The kernel is validated on trn2 only; any other target is rejected while tracing."""
        with pytest.raises(Exception, match="supports trn2"):
            self._run_knn(test_manager, platform_target, *_TARGET_CHECK_CALL)
