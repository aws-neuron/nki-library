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

"""knn_points plans and its two-stage selection, checked on the host without running a kernel."""

import itertools

import nki
import nki.language as nl
import numpy as np
import pytest
from nkilib_src.nkilib.experimental.neighbors.knn_points import (
    _knn_sbuf_bytes,
    _knn_sparse_sbuf_bytes,
    _knn_stream_sbuf_bytes,
    _plan_knn,
    _plan_knn_stream,
)

_P_MAX = 128
_MAX8_ELEMS = 16384
# nl.tile_size.total_available_sbuf_size while tracing for trn2 (the host simulator reports a larger partition)
_TRN2_SBUF_BYTES = 212984


def _on_host(decide):
    """Run decide() under a simulator backend (nl.tile_size needs one) and return its result."""
    result = {}

    def traced():
        result["value"] = decide()
        return nl.ndarray(shape=(1, 1), dtype=nl.float32, buffer=nl.shared_hbm)

    nki.simulate(traced)()
    return result["value"]


def _plan(M, N, D, k):
    return _on_host(lambda: _plan_knn(M, N, D, k))


def _budget():
    """The SBUF bytes per partition the kernel may use on trn2."""
    return min(_TRN2_SBUF_BYTES, _on_host(lambda: nl.tile_size.total_available_sbuf_size))


# (M, N, D, k): the integration test's layers, the application shapes (DGCNN EdgeConv, PointNet++ feature
# propagation, Point-MAE grouping, Point Transformer) and the edges of the supported range.
_LAYERS = [
    (200, 300, 3, 8),
    (1000, 1000, 3, 16),
    (1500, 700, 3, 3),
    (1024, 1024, 64, 20),
    (256, 2048, 3, 32),
    (130, 100, 3, 64),
    (300, 500, 128, 20),
    (1, 50, 3, 5),
    (300, 400, 1, 4),
    (1024, 1024, 3, 20),
    (8192, 2048, 3, 3),
    (64, 1024, 3, 32),
    (16384, 16384, 3, 16),
    (8192, 8192, 3, 8),
    (4096, 4096, 3, 16),
    (16384, 16384, 3, 64),
    (10000, 10000, 3, 100),
    (16384, 16384, 3, 128),
    (100, 100, 3, 100),  # k bins of one point hold fewer than k8 values: the k8 best bins are candidates
    (1024, 1024, 20, 20),  # the largest D whose split rows fit in one contraction block
    (1024, 1024, 32, 20),  # split rows over two blocks
    (1024, 1024, 43, 20),  # fp32 rows
    (5, 1, 3, 1),
    (128, 64, 3, 64),
]


@pytest.mark.parametrize("M, N, D, k", _LAYERS)
def test_plan_limits(M, N, D, k):
    """Bins and candidates hold at least k8 values each, every max8 read fits, bins tile the PSUM chunks."""
    plan = _plan(M, N, D, k)
    k8 = -(-k // 8) * 8
    assert plan.k8 == k8
    assert plan.n_pad == -(-N // _P_MAX) * _P_MAX and plan.t_points == plan.n_pad // _P_MAX
    assert plan.t_queries == -(-M // _P_MAX)
    assert plan.bin_size in (1, 2, 4, 8, 16, 32, 64, 128)  # a power of two dividing every chunk (128 columns)
    assert plan.n_bins * plan.bin_size == plan.n_pad
    assert k8 <= plan.n_bins <= _MAX8_ELEMS and plan.n_bins >= 8
    assert plan.n_sel == (k if k * plan.bin_size >= k8 else k8)
    assert plan.n_cand == plan.n_sel * plan.bin_size and k8 <= plan.n_cand <= _MAX8_ELEMS
    # bf16 split rows while they take at most twice the contraction blocks of the fp32 rows: D <= 42
    assert plan.split == (-(-(6 * D + 3) // _P_MAX) <= 2 * -(-(D + 1) // _P_MAX))
    assert plan.split == (D <= 42)
    assert plan.rows == (6 * D + 3 if plan.split else D + 1)
    assert plan.n_row_blocks == -(-plan.rows // _P_MAX)
    assert plan.chunks == -(-plan.n_pad // 512)
    assert plan.n_buf in (1, 2)


# (M, N, D, k, bin size, double-buffered): choices of the measured cost model, for the layers the bin size
# matters most on. With a large N the GpSimd gather (one group per 512 score columns, growing with the
# candidates) sets the time, so the bins stay small; with a small N the max8 rounds over the bins do.
_CHOICES = [
    (4096, 4096, 3, 16, 8, True),
    (16384, 16384, 3, 16, 8, False),  # the double-buffered score rows would not fit in SBUF
    (8192, 8192, 3, 8, 8, True),
    (1024, 1024, 3, 20, 8, True),
    (8192, 2048, 3, 3, 32, True),
]


@pytest.mark.parametrize("M, N, D, k, bin_size, double", _CHOICES)
def test_plan_choices(M, N, D, k, bin_size, double):
    plan = _plan(M, N, D, k)
    assert plan.bin_size == bin_size
    assert (plan.n_buf == 2) == double


def test_supported_point_clouds_fit():
    """Every point-cloud call in the documented range (D = 3, N, M up to 16384, k up to 128) fits in SBUF."""
    budget = _budget()
    sizes = (1, 100, 1000, 4096, 16384)
    for M, N, k in itertools.product(sizes, sizes, (1, 3, 16, 20, 32, 64, 100, 128)):
        if k <= N:
            plan = _plan(M, N, 3, k)
            assert _knn_sbuf_bytes(plan, 3, k, plan.n_buf) <= budget, f"M={M} N={N} k={k}"


def test_large_features_are_rejected():
    """The resident path rejects a batch whose point rows do not fit (estimate over the SBUF size)."""
    plan = _plan(128, 16384, 512, 4)
    assert _knn_sbuf_bytes(plan, 512, 4, 1) > _budget()


def _stream_plan(M, N, D, k, work_tiles):
    return _on_host(lambda: _plan_knn_stream(M, N, D, k, work_tiles, _TRN2_SBUF_BYTES))


# (M, N, D, k, query tiles per program): the public benchmark shapes of the streamed path (KeOps R^D b-e and
# S^{D-1}, ann-benchmarks MNIST and GloVe, DGL's MNIST kNN graphs at LNC=2), the integration test's streamed layers,
# the smallest streamed block, and threshold-union layouts.
_STREAM_LAYERS = [
    (10000, 10**6, 3, 10, 40),
    (10000, 10**6, 3, 100, 40),
    (10000, 10**6, 10, 10, 40),
    (10000, 10**6, 100, 100, 40),
    (10000, 10**7, 100, 10, 40),
    (10000, 60000, 784, 10, 40),
    (10000, 60000, 784, 100, 40),
    (10000, 1183514, 25, 10, 40),
    (10000, 1183514, 100, 100, 40),
    (1000, 1000, 784, 8, 4),
    (50000, 50000, 784, 64, 196),
    (300, 20000, 3, 8, 3),
    (500, 40000, 25, 10, 4),
    (300, 50000, 3, 128, 3),
    (200, 600, 1000, 8, 2),
    # threshold-union blocks: k = 1 with one threshold row (D = 10), and two PE row tiles (D = 5); large k after
    # full blocks only (k = 24) or after fast blocks
    (10000, 10**6, 10, 1, 40),
    (300, 200000, 5, 8, 2),
    (300, 200000, 3, 24, 3),
    (10000, 10**6, 3, 50, 40),
    (10000, 10**6, 10, 128, 40),
    (300, 600000, 3, 100, 3),
]


@pytest.mark.parametrize("M, N, D, k, work_tiles", _STREAM_LAYERS)
def test_stream_plan_limits(M, N, D, k, work_tiles):
    """Blocks of whole 512-column chunks that cover [0, N) once (the tail block's overlap is skipped), bins and
    candidates (plus the running results) within one max8 read, and an SBUF estimate within trn2's budget."""
    splan = _stream_plan(M, N, D, k, work_tiles)
    tile = splan.tile
    nb = tile.n_pad
    k8 = -(-k // 8) * 8
    assert nb % 512 == 0 and nb <= N and tile.chunks == nb // 512 and tile.t_points == nb // _P_MAX
    assert splan.n_full == N // nb
    if N % nb:
        assert splan.tail_start == N - nb and splan.tail_skip == splan.n_full * nb - splan.tail_start
        assert 0 < splan.tail_skip < nb
    else:
        assert splan.tail_start == -1 and splan.tail_skip == 0
    assert tile.n_bins * tile.bin_size == nb and k8 <= tile.n_bins <= _MAX8_ELEMS
    assert tile.n_cand == tile.n_sel * tile.bin_size and tile.n_cand + k8 <= _MAX8_ELEMS
    assert 1 <= splan.seg_tiles <= work_tiles
    if splan.fast is not None:
        # large k: fast blocks select 32 bins of the same layout, after enough full blocks
        fast = splan.fast
        assert k8 > 32 and 0 < splan.fast_from < splan.n_full
        assert fast.n_sel == 32 and fast.bin_size == tile.bin_size and fast.n_bins == tile.n_bins
        assert fast.n_cand == 32 * tile.bin_size <= tile.n_cand and fast.k8 == k8 and fast.n_buf == tile.n_buf
    if splan.precompute:
        assert -(-work_tiles // splan.seg_tiles) > 1  # rows built once pay off only with several segments
    est = _on_host(lambda: _knn_stream_sbuf_bytes(tile, D, k, splan.seg_tiles, splan.precompute))
    sp = splan.sparse
    if sp is not None:
        # threshold-union blocks: split rows in one block, the flag rows (score rows, then three bf16 threshold rows,
        # or one with the wider margin) within one PE row tile, column groups covering the block once, after dense
        # blocks (large k: one-tile groups, after the fast blocks if any)
        assert tile.split and tile.n_row_blocks == 1 and not splan.precompute
        assert (sp.tau_rows, sp.margin) in ((3, 2.0**-16), (1, 2.0**-8))
        assert sp.rows_tau == tile.rows + sp.tau_rows and sp.rows_tau <= sp.tile_rows
        assert sp.n_rt * sp.tile_rows == _P_MAX and sp.n_rt * sp.width == nb and sp.width % _P_MAX == 0
        assert sp.group == (4 if k8 <= 16 else 1) and sp.slots == 512
        assert 2 <= sp.from_block < splan.n_full and sp.from_block == max(2, int(1.6 * k * sp.group / 4))
        if splan.fast is not None:
            assert splan.fast_from < sp.from_block and splan.fast.n_pad == nb
        est += _on_host(
            lambda: _knn_sparse_sbuf_bytes(tile, sp.slots, splan.seg_tiles, sp.rows_tau, sp.n_rt, sp.width, sp.group)
        )
    assert est <= _TRN2_SBUF_BYTES, f"{est} bytes per partition"


# (M, N, D, k, query tiles per program, expected (PE row tiles, first threshold-union block) or None)
_SPARSE_LAYERS = [
    (10000, 10**6, 3, 1, 40, (4, 2)),
    (10000, 10**6, 3, 10, 40, (4, 16)),
    (600, 200000, 3, 10, 3, (4, 16)),
    (300, 300000, 3, 16, 2, (4, 25)),
    (300, 200000, 5, 8, 2, (2, 12)),
    (300, 200000, 12, 8, 1, (1, 12)),
    (10000, 10**6, 10, 1, 40, (2, 2)),  # 63 score rows and one threshold row in a 64-row tile
    (10000, 10**6, 10, 10, 40, (2, 16)),
    # k > 16: one-tile groups from block 0.4 k
    (300, 200000, 3, 24, 3, (4, 9)),
    (10000, 10**6, 3, 50, 40, (4, 20)),
    (10000, 10**6, 3, 100, 40, (4, 40)),
    (10000, 10**6, 10, 128, 40, (2, 51)),
    (300, 50000, 3, 128, 3, None),  # too few blocks
    (10000, 1183514, 25, 10, 40, None),  # split rows over two contraction blocks
    (300, 20000, 3, 8, 3, None),  # too few blocks
]


@pytest.mark.parametrize("M, N, D, k, work_tiles, expected", _SPARSE_LAYERS)
def test_sparse_plan_choices(M, N, D, k, work_tiles, expected):
    """Threshold-union blocks once 1.6 k blocks (k > 16, one-tile groups: 0.4 k) have run: the smallest PE row tile
    (32, 64 or 128 partitions) that holds the score rows and the threshold rows."""
    sp = _stream_plan(M, N, D, k, work_tiles).sparse
    if expected is None:
        assert sp is None
    else:
        assert sp is not None and (sp.n_rt, sp.from_block) == expected


def _threshold_union_top_k(q, p, k, nb, from_block, slots, margin, top=0):
    """
    The streamed selection with threshold-union blocks in numpy, on the kernel's scores s = 2 q.p - |p|^2: exact
    merges for the first from_block blocks, then per block only the points whose score beats tau' = tau - margin *
    (2 |q|^2 - tau) for at least one query (tau: each query's running k-th score before the block, as the kernel's
    threshold rows hold it), at most `slots` of them, merged with the running k8. top > 0 (large k): each query
    merges only its `top` best slot points, and a query whose top-th best slot point beats its new k-th score marks
    the segment (another slot point could belong to its top k). Returns (scores, columns, the exact scores, the
    largest number of flagged points of a block, marked).
    """
    k8 = -(-k // 8) * 8
    qn = (q * q).sum(1)
    run_v = np.full((q.shape[0], k8), -np.inf)
    run_i = np.zeros((q.shape[0], k8), dtype=np.int64)
    exact = np.full((q.shape[0], k), -np.inf)
    most = 0
    marked = False
    for start in range(0, p.shape[0] - nb + 1, nb):
        s = 2.0 * q @ p[start : start + nb].T - (p[start : start + nb] ** 2).sum(1)[None, :]
        exact = -np.sort(-np.concatenate([exact, s], axis=1), axis=1)[:, :k]
        cols = np.arange(nb)
        sparse = start // nb >= from_block
        if sparse:
            tau = run_v[:, k - 1 : k]
            flagged = (s > tau - margin * (2.0 * qn[:, None] - tau)).any(axis=0)
            most = max(most, int(flagged.sum()))
            cols = cols[flagged][:slots]
        sv = s[:, cols]
        si = np.broadcast_to(cols + start, sv.shape)
        if sparse and top:
            best = np.argsort(-sv, axis=1, kind="stable")[:, :top]
            sv = np.take_along_axis(sv, best, axis=1)
            si = np.take_along_axis(si, best, axis=1)
        vals = np.concatenate([sv, run_v], axis=1)
        ids = np.concatenate([si, run_i], axis=1)
        order = np.argsort(-vals, axis=1, kind="stable")[:, :k8]
        run_v = np.take_along_axis(vals, order, axis=1)
        run_i = np.take_along_axis(ids, order, axis=1)
        if sparse and top and sv.shape[1] == top:
            marked = marked or bool((sv[:, top - 1] > run_v[:, k - 1]).any())
    return run_v[:, :k], run_i[:, :k], exact, most, marked


@pytest.mark.parametrize("k, n_blocks", [(1, 8), (4, 10), (10, 20)])
def test_threshold_union_holds_the_top_k(k, n_blocks):
    """Merging only the points that beat some query's (stale, less a margin) k-th score keeps the exact top k: a
    point that ends in a top k beats every earlier k-th score of that query. With randomly ordered points, every
    block's flagged points fit the 512 slots once 1.6 k blocks have run."""
    nb = 8192
    rng = np.random.default_rng(k * 1000 + n_blocks)
    p = rng.standard_normal((nb * n_blocks, 3))
    q = rng.standard_normal((512, 3))
    vals, cols, exact, most, _ = _threshold_union_top_k(q, p, k, nb, max(2, int(1.6 * k)), 512, 2.0**-16)
    np.testing.assert_array_equal(vals, exact)
    picked = 2.0 * (q[:, None, :] * p[cols]).sum(-1) - (p[cols] ** 2).sum(-1)
    np.testing.assert_allclose(picked, vals, rtol=0, atol=1e-12)
    assert most <= 512, f"{most} flagged points in a block"


@pytest.mark.parametrize("k, n_blocks", [(24, 12), (50, 24), (100, 44)])
def test_threshold_union_top_slots_hold_the_top_k(k, n_blocks):
    """Large k (groups of one 128-query tile from block 0.4 k): merging only each query's 16 best slot points keeps
    the exact top k when no query is marked. With randomly ordered points, no query is marked and every block's
    flagged points fit the 512 slots."""
    nb = 8192
    rng = np.random.default_rng(k * 1000 + n_blocks)
    p = rng.standard_normal((nb * n_blocks, 3))
    q = rng.standard_normal((128, 3))
    vals, cols, exact, most, marked = _threshold_union_top_k(q, p, k, nb, int(0.4 * k), 512, 2.0**-16, 16)
    assert not marked and most <= 512, f"{most} flagged points in a block"
    np.testing.assert_array_equal(vals, exact)
    picked = 2.0 * (q[:, None, :] * p[cols]).sum(-1) - (p[cols] ** 2).sum(-1)
    np.testing.assert_allclose(picked, vals, rtol=0, atol=1e-12)


def test_threshold_union_top_slots_mark_a_cluster():
    """A block with more than 16 new top-k points of one query (a cluster around it) marks the segment: the 16 best
    slot points alone would miss the others."""
    k = 50
    nb = 8192
    rng = np.random.default_rng(7)
    p = rng.standard_normal((nb * 24, 3))
    q = rng.standard_normal((128, 3))
    p[22 * nb : 22 * nb + 40] = q[0] + 1e-3 * rng.standard_normal((40, 3))
    vals, _, exact, most, marked = _threshold_union_top_k(q, p, k, nb, 20, 512, 2.0**-16, 16)
    assert marked and most <= 512
    assert (vals[0] != exact[0]).any()
    vals, _, exact, _, _ = _threshold_union_top_k(q, p, k, nb, 20, 512, 2.0**-16)
    np.testing.assert_array_equal(vals, exact)


def _streamed_top_k(scores, k, bin_size, nb):
    """The streamed selection in numpy: per block of nb columns (the tail block ends at n and skips the columns the
    full blocks covered), the two-stage candidates of the block, then the k8 best of those and the running k8."""
    n_q, n = scores.shape
    k8 = -(-k // 8) * 8
    n_sel = k if k * bin_size >= k8 else k8
    run_v = np.full((n_q, k8), -np.inf)
    run_i = np.zeros((n_q, k8), dtype=np.int64)
    starts = list(range(0, n - nb + 1, nb))
    skips = [0] * len(starts)
    if n % nb:
        starts.append(n - nb)
        skips.append(len(skips) * nb - (n - nb))
    for start, skip in zip(starts, skips, strict=True):
        block = scores[:, start : start + nb].copy()
        block[:, :skip] = -1e38  # masked like padding
        bin_max = block.reshape(n_q, nb // bin_size, bin_size).max(axis=2)
        best_bins = np.argsort(-bin_max, axis=1, kind="stable")[:, :n_sel]
        cols = (best_bins[:, :, None] * bin_size + np.arange(bin_size)).reshape(n_q, -1)
        vals = np.concatenate([np.take_along_axis(block, cols, axis=1), run_v], axis=1)
        ids = np.concatenate([cols + start, run_i], axis=1)
        order = np.argsort(-vals, axis=1, kind="stable")[:, :k8]
        run_v = np.take_along_axis(vals, order, axis=1)
        run_i = np.take_along_axis(ids, order, axis=1)
    return run_v[:, :k], run_i[:, :k]


@pytest.mark.parametrize(
    "n, k, bin_size, nb, levels",
    [(20000, 8, 16, 4096, 0), (12000, 100, 8, 4096, 0), (9000, 20, 8, 2048, 5), (4096, 3, 32, 1024, 0)],
)
def test_streamed_merge_holds_the_top_k(n, k, bin_size, nb, levels):
    """The running k8 results merged with each block's candidates end as the k largest scores of all n columns,
    with distinct columns that carry those scores, also with ties and with a tail block overlapping the last full
    block."""
    rng = np.random.default_rng(n + k + nb + levels)
    if levels:
        scores = rng.integers(0, levels, size=(128, n)).astype(np.float64)
    else:
        scores = rng.standard_normal((128, n))
    vals, cols = _streamed_top_k(scores, k, bin_size, nb)
    np.testing.assert_array_equal(vals, -np.sort(-scores, axis=1)[:, :k])
    assert (np.sort(cols, axis=1)[:, 1:] != np.sort(cols, axis=1)[:, :-1]).all()
    np.testing.assert_array_equal(np.take_along_axis(np.asarray(scores, dtype=np.float64), cols, axis=1), vals)


def _two_stage_top_k(scores, k, bin_size):
    """The kernel's selection in numpy: the k bins with the largest maxima, then the top k of their points."""
    n_q, n = scores.shape
    bin_max = scores.reshape(n_q, n // bin_size, bin_size).max(axis=2)
    best_bins = np.argsort(-bin_max, axis=1, kind="stable")[:, :k]
    cand = (best_bins[:, :, None] * bin_size + np.arange(bin_size)).reshape(n_q, -1)
    cand_scores = np.take_along_axis(scores, cand, axis=1)
    order = np.argsort(-cand_scores, axis=1, kind="stable")[:, :k]
    return np.take_along_axis(cand_scores, order, axis=1), np.take_along_axis(cand, order, axis=1)


@pytest.mark.parametrize(
    "n, k, bin_size, levels",
    [(1024, 20, 8, 0), (4096, 16, 16, 0), (512, 64, 2, 0), (1024, 20, 8, 6), (2048, 3, 32, 4), (256, 32, 8, 2)],
)
def test_k_best_bins_hold_the_top_k(n, k, bin_size, levels):
    """
    The k bins with the largest maxima hold the k largest scores, also with ties (levels > 0 draws scores from that
    many values, so bin maxima and scores tie): the selected scores equal the k largest, and the columns are
    distinct and carry those scores.
    """
    rng = np.random.default_rng(n * 131 + k * 7 + bin_size + levels)
    if levels:
        scores = rng.integers(0, levels, size=(128, n)).astype(np.float64)
    else:
        scores = rng.standard_normal((128, n))
    vals, cols = _two_stage_top_k(scores, k, bin_size)
    expected = -np.sort(-scores, axis=1)[:, :k]
    np.testing.assert_array_equal(vals, expected)
    assert (np.sort(cols, axis=1)[:, 1:] != np.sort(cols, axis=1)[:, :-1]).all()
    np.testing.assert_array_equal(np.take_along_axis(np.asarray(scores, dtype=np.float64), cols, axis=1), vals)
