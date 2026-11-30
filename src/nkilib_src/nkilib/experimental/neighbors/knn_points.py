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

"""Exact k-nearest-neighbour search: distance tiles on the tensor engine and a two-stage delegate top-k."""

import nki
import nki.isa as nisa
import nki.language as nl

from ...core.utils.kernel_assert import kernel_assert
from ...core.utils.kernel_helpers import div_ceil, get_ceil_aligned_size, get_verified_program_sharding_info

_P_MAX = 128
_PSUM_COLS = 512  # fp32 columns of one PSUM bank
_MAX8_ELEMS = 16384  # elements per partition that one max8 / nc_match_replace8 reads
# Indices per nc_n_gather. On trn2 a gather of more indices returned wrong values from the second 512-element
# window of its data for some tiles (k = 96-128 at N = 10000, 768-1024 candidates), so larger gathers are split.
_GATHER_INDICES = 512
_MAX_K = 128
_MAX_POINTS = 16384  # resident path: a query tile's score row over all N points stays in SBUF (64 KiB)
_MAX_STREAM_POINTS = 1 << 24  # streamed path: global point indices stay exact in the fp32 index arithmetic
_MAX_QUERIES = 65536
_STREAM_BLOCKS = (8192, 4096, 2048, 1024, 512)  # points per streamed block (whole 512-column chunks)
_STREAM_SEGMENTS = (64, 48, 40, 32, 24, 16, 12, 8, 6, 4, 2, 1)  # query tiles per streamed segment
_NEG = -3.0e38  # replaces the values already selected
_PAD_NORM = 1.0e38  # |p|^2 of the padding points: their scores sit near -1e38, below every real score
_TRANSPOSES_PER_PSUM = 4
_SCORE_PSUM_BUFS = 4  # PSUM banks the score matmuls rotate through, so the tensor engine can run ahead
_SEGMENT_TILES = 32  # query tiles whose query rows and results are held at once (bounds their SBUF)
_DOUBLE_BUFFER_SHARE = 0.8  # double-buffer the tile loop when the estimate fills at most this share of SBUF
# Per 128-query tile costs on trn2 (ns, measured with neuron-explorer), for the bin size choice in _plan_knn.
_V_BINMAX = 680  # VectorE: bin maxima of one 512-column PSUM chunk
_V_ROUND = 470  # VectorE: fixed part of one max8 + nc_match_replace8 round
_V_ELEM = 2.1  # VectorE: per element a round reads
_V_MISC = 1000  # VectorE: candidate columns and distances (streamed: also the merge copies and the index offset)
_G_LOAD = 625  # GpSimd: one 512-element group of an nc_n_gather (buffer load and fixed gather cost)
_G_INDEX = 3.0  # GpSimd: per gathered element per group
# Streamed path estimates for _plan_knn_stream (ns, measured on trn2): one tensor engine pass of a 512-column score
# matmul (bf16; an fp32 matmul takes two), and the rows of 128 block points.
_PE_PASS = 590
_FP32_PASSES = 2.3  # bf16 passes an fp32 matmul over one 128-row block costs
_P_BLOCK = 300  # per 128 points: load and PSUM evacuation
_P_COORD = 3.3  # per 128 points and coordinate: centering and norms
_P_ROW = 5  # per 128 points and contraction row: transposes and row copies
_SINGLE_BUFFER_COST = 1.4  # a single-buffered tile loop runs the selection and the next scores less in parallel
_STREAM_SINGLE_SHARE = 0.9  # streamed path: a single-buffered plan may fill this share of SBUF (estimate margin)
_ROWS_DMA_BYTES_PER_NS = 80  # streamed path: HBM -> SBUF bytes per ns when loading precomputed point rows
_MAX_SCRATCH_BYTES = 1 << 31  # streamed path: largest HBM scratch of precomputed point rows
_FAST_ROUNDS = 4  # streamed path, large k: max8 rounds over the bins of a block once the running results are tight
_FAST_ENTRY = 8  # ... from the block after which about this many points per block still beat the k-th score
_FAST_MAX_SEGMENTS = 8  # ... for at most this many segments per program (each adds a fallback copy of the code)
# Streamed path, split rows in one block: threshold-union blocks (see _sparse_block).
_SPARSE_SLOTS = 512  # points of a block rescored per query group (more flagged points: the segment streams again)
_SPARSE_GROUP = 4  # query tiles per flag pass (their queries on the free axis of one PSUM bank), k <= 16
_SPARSE_TOP = 16  # large k (one-tile groups): the slot points a tile merges per block (marked when the 16th beats k)
_SPARSE_VEC_SHARE1 = 0.625  # one-tile groups: PSUM banks of the flag pass reduced on the vector engine (rest: scalar)
_SPARSE_ORDER1 = ("A", "Cs", "B2", "B1", "T", "Csel")  # one-tile groups: program order of a step (see _sparse_block)
_SPARSE_ENTRY = 1.6  # threshold-union blocks from block _SPARSE_ENTRY * k (about 512 k / j flagged points in block j)
# Threshold-union costs per flag reduction (one 128 x 512 PSUM bank) and per query group (ns, measured on trn2): the
# vector engine's max reduce, the scalar engine's relu-sum activation and accumulator read, and the rest of a group's
# work on each engine (slots, threshold rows; the vector engine also runs the merge rounds, per k8 / 8).
_V_FLAG = 687
_S_FLAG = 885
_V_GROUP = 9200
_V_GROUP_ROUND = 5500
_S_GROUP = 4800
_SPARSE_MARGIN = 2.0**-16  # flag threshold margin, relative to 2 |q|^2 - tau (covers three bf16 parts of tau)
_SPARSE_MARGIN1 = 2.0**-8  # ... with one bf16 threshold row (2^-9 rounding)
_TAU_ROWS = 3  # contraction rows of the threshold: bf16 parts of m - tau (queries) against 1.0 (points)
_SPARSE_PER_PARTITION = 16  # flagged points per partition (of the 64 at one tile position) a block can take
_FAR_NORM = 1.0e30  # |p|^2 of the far point an empty slot gathers (its score is -1e30)
_SPARSE_MIN_BLOCK = 4096  # smallest block of threshold-union blocks
_FLAG_PSUM_BUFS = 4  # PSUM banks of the flag pass (one per PE row tile, so the row-tiled matmuls run in parallel)


@nki.jit
def knn_points(queries: nl.NkiTensor, points: nl.NkiTensor, k: int) -> tuple[nl.NkiTensor, nl.NkiTensor]:
    """
    Exact k nearest neighbours (squared Euclidean distance) of every query among the points of its batch.

    The query-point scores s = 2 q.p - |p|^2 (so |q - p|^2 = |q|^2 - s, and the largest scores are the nearest
    points) come from the tensor engine: 128 queries on the output partitions, 512 points on the free axis per
    matmul. For D <= 42 the coordinates are split into three bf16 parts and the significant part products are laid
    out on contraction rows (for D <= 20 the otherwise idle rows of one block), so full-rate bf16 matmuls give
    fp32-accurate scores. The top k of each 128-query score tile is found in two stages without a pass per 8
    results over all N scores: the vector engine reduces the PSUM tile to bin maxima (delegates) while the scalar
    engine copies it to SBUF; the k bins with the largest maxima hold the top k scores (any score above the k-th
    largest bin maximum lies in a bin with a larger maximum), so max8 / nc_match_replace8 rounds pick those bins,
    GpSimd nc_n_gather calls (512 indices each at most) fetch their k * b scores (k8 * b when k * b < k8), and the
    same rounds over the candidates give the k results in descending score order. When SBUF allows, the tile loop
    is double-buffered: a tile's gather and second stage overlap the next tile's scores.

    Resident path (N <= 16384, the batch's point rows in SBUF): each query tile scores all N points at once.
    Streamed path (larger N, or point rows too large for SBUF): the points pass through SBUF in blocks of up to 8192
    (a device loop, so the instruction count does not grow with N) while a segment of query tiles keeps its running
    k8 best (score, index) pairs in SBUF; per block and tile, those pairs join the block's candidates in the second
    stage's rounds. For k > 32, once the running results are tight, only the 32 best bins of a block become candidates;
    a tile whose next bin maximum beats its k-th score marks the segment, which then streams again with full
    selections, so the results stay exact. With fp32 rows and several segments, the blocks' point rows are built
    once per batch into an HBM scratch that every segment loads.
    Threshold-union blocks (streamed, split rows in one contraction block): once few points of a block can
    still enter any top k, a block runs per group of 4 query tiles as (A) a flag pass: matmuls with the block's 128
    points on the output partitions and the group's 512 queries on the free axis, whose extra contraction rows
    subtract each query's running k-th score (less a margin), so the PSUM-evacuating engines reduce over the queries
    to one flag per point; the block's rows sit in column groups on the PE row tiles (4 groups of 32 partitions for
    D <= 4), so the flag matmuls of 4 point tiles run in parallel; (B) the flagged points compacted into 512 slots
    on every partition (prefix sums and a broadcast on the tensor engine) and their rows gathered once for the
    group, each partition from its own column group only (a zero column for the others), the rescoring contraction
    summing the groups; (C) per tile, a 512-column matmul rescoring the slot points and one merge with the running
    results. A block with more flagged points than the slots hold marks the segment, which streams again in full.
    For k > 16 the groups hold one query tile (the flag matmuls of 4 point tiles fill one PSUM bank, reduced at
    once), and each query merges only its 16 best slot points; a query whose 16th best slot point beats its new
    k-th score marks the segment.

    Intended Usage Range:
        B: 1-64
        M: 1-65536 queries per batch
        N: 1-16777216 points per batch (resident up to 16384; streamed blocks of at least 512 points)
        D: 1-2048 (point clouds: 3), within SBUF (_knn_sbuf_bytes, _knn_stream_sbuf_bytes)
        k: 1-128, k <= N

    Dimensions:
        B: Batch size
        M: Queries per batch
        N: Points per batch
        D: Coordinates (feature size)

    Args:
        queries (nl.NkiTensor): [B, M, D], query coordinates on HBM (float32, bfloat16 or float16).
        points (nl.NkiTensor): [B, N, D], point coordinates on HBM, the dtype of queries.
        k (int): Number of neighbours per query.

    Returns:
        dists (nl.NkiTensor): [B, M, k] float32, squared distances to the k nearest points, ascending.
        idx (nl.NkiTensor): [B, M, k] int32, the indices of those points in [0, N).

    Notes:
        - Supported on trn2 (NeuronCore-v3) only.
        - The squared distance is |q'|^2 + |p'|^2 - 2 q'.p' in fp32, with q' and p' relative to the batch's point
          mean (so clouds far from the origin keep their accuracy); points whose distances differ by less than
          about 1e-6 * |p'|^2 may come out in either order, and equal distances in any order.
        - Resident path: the point rows of a batch (N x (6 D + 3) bf16, or N x (D + 1) fp32 for large D), one
          segment's query rows and one score row per query tile fit in SBUF. Otherwise the streamed path runs, and
          calls whose smallest block does not fit are rejected.
        - LNC=2: the (batch, query tile) work items are split into two contiguous ranges.
        - Angular (cosine) neighbours: pass unit-length vectors; their Euclidean order is the cosine order.

    Pseudocode:
        for batch, query tiles of this program:
            P[r, n] = rows of point n (bf16 parts or fp32 coordinates, then -|p|^2 parts)   # TensorE transposes
            Q[r, q] = rows of query q (2 * coordinate parts, then the -1 multipliers of the norm parts)
            for query tile of 128 queries:                       # double-buffered: tile t's gather || tile t+1
                for chunk of 512 points:
                    psum = Q[:, tile]^T @ P[:, chunk]                 # scores
                    bmax[:, chunk bins] = max over each bin of psum  # VectorE
                    sc[:, chunk] = psum                              # ScalarE
                bins = top_k(bmax)                                   # max8 / nc_match_replace8 rounds
                cand = bins[0:n_sel] * b + j                         # n_sel * b columns (n_sel = k or k8)
                vals, pos = top_k(gather(sc, cand))                  # GpSimd gathers of <= 512, then the rounds
                idx = gather(cand, pos); dists = max(|q|^2 - vals, 0)
        streamed: for segment of tiles: run = (-inf, 0) per tile
                  for block of points (device loop):  P = rows of the block (built, or loaded from the scratch)
                      for tile: cand, cs as above over the block (k > 32, late blocks: the 32 best bins only,
                                    marked = marked or max(bins left out) > run.vals[k - 1] after the merge)
                                cand += block start
                                run, pos = top_k8([cs, run.vals]); run.idx = gather([cand, run.idx], pos)
                  (k <= 16, late blocks) for group of 4 tiles (software-pipelined):
                      flag[p] = max over the group's queries q of (score(q, p) - tau'(q))  # row-tiled matmuls
                      slots = compact(points with flag > 0)                  # marked if more than 512
                      for tile: run = top_k8([scores(tile, slots), run])
                  if any marked: stream the segment again with full selections
                  dists = max(|q|^2 - run.vals[:k], 0); idx = run.idx[:k]
    """
    _validate_knn_inputs(queries, points, k)
    B, M, D = queries.shape
    N = points.shape[1]
    dists = nl.ndarray((B, M, k), dtype=nl.float32, buffer=nl.shared_hbm)
    idx = nl.ndarray((B, M, k), dtype=nl.int32, buffer=nl.shared_hbm)
    _, n_prgs, prg_id = get_verified_program_sharding_info("knn_points", (0, 1))
    total = B * div_ceil(M, _P_MAX)
    per_prg = div_ceil(total, n_prgs)
    work_start = min(total, per_prg * prg_id)
    work_end = min(total, work_start + per_prg)
    resident = N <= _MAX_POINTS
    if resident:
        plan = _plan_knn(M, N, D, k)
        resident = _knn_sbuf_bytes(plan, D, k, 1) <= nl.tile_size.total_available_sbuf_size
    if resident:
        if work_start < work_end:
            _knn_resident(queries, points, dists, idx, k, plan, work_start, work_end)
    else:
        splan = _plan_knn_stream(M, N, D, k, per_prg)
        if work_start < work_end:
            _knn_streamed(queries, points, dists, idx, k, splan, work_start, work_end)
    return dists, idx


class _KnnPlan(nl.NKIObject):
    """Layout and selection parameters of one knn_points call, or of one streamed block (see _plan_knn)."""

    def __init__(
        self,
        split: bool,
        rows: int,
        n_row_blocks: int,
        k8: int,
        bin_size: int,
        n_bins: int,
        n_sel: int,
        n_cand: int,
        n_pad: int,
        t_points: int,
        t_queries: int,
        chunks: int,
        n_buf: int,
    ):
        self.split = split  # True: coordinates in three bf16 parts (bf16 matmuls); False: fp32 matmuls
        self.rows = rows  # contraction rows of the score matmul
        self.n_row_blocks = n_row_blocks  # matmuls per 512-column chunk (the rows over blocks of 128)
        self.k8 = k8  # k rounded up to a multiple of 8 (one max8 round per 8)
        self.bin_size = bin_size  # point columns per delegate bin
        self.n_bins = n_bins
        self.n_sel = n_sel  # bins whose points are candidates: k, or k8 when k bins hold fewer than k8 points
        self.n_cand = n_cand  # candidate columns per query: the points of the n_sel best bins, n_sel * bin_size
        self.n_pad = n_pad  # point columns, N (or the streamed block) rounded up to a multiple of 128
        self.t_points = t_points  # point blocks of 128, n_pad // 128
        self.t_queries = t_queries  # query tiles per batch, ceil(M / 128)
        self.chunks = chunks  # 512-column score chunks per query tile
        self.n_buf = n_buf  # 2: the tile loop is double-buffered (a tile's gather overlaps the next tile's scores)


class _KnnSparsePlan(nl.NKIObject):
    """Threshold-union blocks of a streamed call (see _sparse_block)."""

    def __init__(
        self,
        from_block: int,
        slots: int,
        group: int,
        rows_tau: int,
        tau_rows: int,
        margin: float,
        n_rt: int,
        tile_rows: int,
        width: int,
        vec_share: float,
    ):
        self.from_block = from_block  # first full block that runs as a threshold-union block
        self.slots = slots  # flagged points rescored per (block, query group)
        self.group = group  # query tiles per flag pass
        self.rows_tau = rows_tau  # contraction rows of the flag pass: the score rows, then the threshold rows
        self.tau_rows = tau_rows  # threshold rows: bf16 parts of each query's threshold (3, or 1 to fit a row tile)
        self.margin = margin  # threshold margin, relative to 2 |q|^2 - tau (covers the bf16 parts of the threshold)
        self.n_rt = n_rt  # PE row tiles of the flag pass (4: the matmuls of four point tiles run in parallel)
        self.tile_rows = tile_rows  # partitions per row tile; the block layout holds n_rt groups of point columns
        self.width = width  # point columns per group (a group's gather table: width columns, then a zero column)
        self.vec_share = vec_share  # share of the flag reductions on the vector engine (the rest: scalar engine)


class _KnnStreamPlan(nl.NKIObject):
    """Block and segment sizes of a streamed knn_points call (see _plan_knn_stream)."""

    def __init__(
        self,
        tile: _KnnPlan,
        n_full: int,
        tail_start: int,
        tail_skip: int,
        seg_tiles: int,
        fast: _KnnPlan | None,
        fast_from: int,
        precompute: bool,
        sparse: _KnnSparsePlan | None = None,
    ):
        self.tile = tile  # _KnnPlan of one block of tile.n_pad points: rows, bins, candidates and buffering
        self.n_full = n_full  # full blocks [j * n_pad, (j + 1) * n_pad), streamed by a device loop
        self.tail_start = tail_start  # first point of the tail block (N - n_pad), or -1 when n_pad divides N
        self.tail_skip = tail_skip  # leading points of the tail block that the full blocks already covered
        self.seg_tiles = seg_tiles  # query tiles whose running results stay in SBUF while the points stream past
        # large k: from block fast_from on, the _KnnPlan fast selects only _FAST_ROUNDS * 8 bins per block (None: off)
        self.fast = fast
        self.fast_from = fast_from
        # True: the blocks' point rows are built once per batch into an HBM scratch, which every segment streams
        self.precompute = precompute
        self.sparse = sparse  # _KnnSparsePlan of the threshold-union blocks, or None


def _score_layout(D: int):
    """
    (split, rows, n_row_blocks) of the score matmul: the 6 D + 3 bf16 split rows when they need at most twice the
    128-row contraction blocks of the D + 1 fp32 rows (D <= 42), else the fp32 rows. On trn2 an fp32 matmul over a
    block runs as two passes with heavier weight loads (about 2.3 bf16 passes measured), so two bf16 blocks still win.
    """
    split = div_ceil(6 * D + 3, _P_MAX) <= 2 * div_ceil(D + 1, _P_MAX)
    rows = 6 * D + 3 if split else D + 1
    return split, rows, div_ceil(rows, _P_MAX)


def _choose_bins(n_pad: int, k: int, merge: int):
    """
    The delegate bin size for score rows of n_pad columns (see _plan_knn) and the slower engine's estimated ns per
    128-query tile; 0 when no bin size fits. merge = 1 when the second stage's rounds also read the k8 running results
    of a streamed segment.
    """
    k8 = get_ceil_aligned_size(k, 8)
    chunks = div_ceil(n_pad, _PSUM_COLS)
    rounds = k8 // 8
    best_b = 0
    best_cost = 0.0
    best_sum = 0.0
    for b in (1, 2, 4, 8, 16, 32, 64, 128):
        n_bins = n_pad // b
        n_cand = _selected_bins(k, k8, b) * b
        n_second = n_cand + merge * k8  # elements the second stage's rounds read
        if n_bins >= k8 and n_bins >= 8 and n_bins <= _MAX8_ELEMS and n_second <= _MAX8_ELEMS:
            vec = _V_BINMAX * chunks + rounds * (2 * _V_ROUND + _V_ELEM * (n_bins + n_second)) + _V_MISC * (1 + merge)
            # each gather of at most _GATHER_INDICES candidates loads every 512-column group of the score row
            gathers = div_ceil(n_cand, _GATHER_INDICES)
            gps = (
                chunks * (gathers * _G_LOAD + _G_INDEX * n_cand)
                + div_ceil(n_second, _PSUM_COLS) * _G_LOAD
                + _G_INDEX * (k + merge * (k8 - k))
            )
            cost = max(vec, gps)
            if best_b == 0 or cost < best_cost or (cost == best_cost and vec + gps < best_sum):
                best_b = b
                best_cost = cost
                best_sum = vec + gps
    return best_b, best_cost


def _plan_knn(M: int, N: int, D: int, k: int) -> _KnnPlan:
    """
    Choose the score precision path, the delegate bin size and the tile loop buffering of the resident path.

    Score precision: every coordinate is split into three bf16 parts (x = x1 + x2 + x3 to within 2^-24), and the six
    significant part products of each coordinate, plus the three parts of |p|^2, sit on their own contraction rows:
    bf16 matmuls (full tensor engine rate) give the score to fp32 accuracy. For D <= 20 the 6 D + 3 rows fit in the
    otherwise idle rows of one 128-row contraction block, one pass instead of the two (plus heavier weight loads) of
    an fp32 matmul; up to D = 42 they take two blocks, still fewer passes. Larger D use fp32 matmuls over D + 1 rows.

    Bin size b (a power of two dividing 128): the vector engine reads the n_pad scores once for the bin maxima, then
    k8 / 8 max8 rounds over the n_pad / b bin maxima and k8 / 8 rounds over the n_sel * b points of the n_sel best
    bins (n_sel = k, or k8 when k bins hold fewer than k8 points, so the rounds always find k8 candidates); the
    GpSimd gather of those scores costs one group per 512 score columns, growing with the gathered count. The loop
    is double-buffered when it fits, so the slower of the two engines sets the time: b minimises it (measured
    per-tile costs), keeping at least k8 bins and every max8 read within 16384 elements.
    """
    k8 = get_ceil_aligned_size(k, 8)
    n_pad = get_ceil_aligned_size(N, _P_MAX)
    split, rows, n_row_blocks = _score_layout(D)
    chunks = div_ceil(n_pad, _PSUM_COLS)
    best_b, _ = _choose_bins(n_pad, k, 0)
    kernel_assert(best_b > 0, f"knn_points: no delegate bin size fits N = {N}, k = {k}")
    t_queries = div_ceil(M, _P_MAX)
    n_sel = _selected_bins(k, k8, best_b)
    single = _KnnPlan(
        split,
        rows,
        n_row_blocks,
        k8,
        best_b,
        n_pad // best_b,
        n_sel,
        n_sel * best_b,
        n_pad,
        n_pad // _P_MAX,
        t_queries,
        chunks,
        1,
    )
    n_buf = 1
    if _knn_sbuf_bytes(single, D, k, 2) <= _DOUBLE_BUFFER_SHARE * nl.tile_size.total_available_sbuf_size:
        n_buf = 2
    return _KnnPlan(
        split,
        rows,
        n_row_blocks,
        k8,
        best_b,
        n_pad // best_b,
        n_sel,
        n_sel * best_b,
        n_pad,
        n_pad // _P_MAX,
        t_queries,
        chunks,
        n_buf,
    )


def _selected_bins(k: int, k8: int, b: int):
    """Bins whose points become candidates: the k best (they hold the top k scores), or the k8 best when k bins of
    b points hold fewer than the k8 values the second stage's max8 rounds take."""
    return k if k * b >= k8 else k8


def _knn_sbuf_bytes(plan: _KnnPlan, D: int, k: int, n_buf: int) -> int:
    """
    Estimated SBUF bytes per partition of the resident path: the point rows (moving operands), the query rows and
    results of one segment of at most _SEGMENT_TILES query tiles, the coordinate staging of the points and of one
    segment's queries, and the tile loop buffers (n_buf copies of the score row and of the candidates, the bin maxima
    and the selection temporaries).
    """
    dsz = 2 if plan.split else 4
    seg_tiles = min(plan.t_queries, _SEGMENT_TILES)
    mov = plan.n_row_blocks * plan.n_pad * dsz
    stat = plan.n_row_blocks * seg_tiles * _P_MAX * dsz
    staging = (plan.t_points + seg_tiles) * (D * (4 * 4 + 3 * 2) + plan.rows * dsz + 8)
    results = 2 * seg_tiles * k * 4
    loop = n_buf * (plan.n_pad + 2 * plan.n_cand) * 4 + (plan.n_bins + plan.n_cand + 4 * plan.k8 + 8 + _P_MAX) * 4
    return mov + stat + staging + results + loop


def _plan_knn_stream(M: int, N: int, D: int, k: int, work_tiles: int, sbuf_bytes: int = 0) -> _KnnStreamPlan:
    """
    Block size, segment size and buffering of the streamed path (N above 16384 points, or point rows of the whole
    batch too large for SBUF). The points stream through SBUF in blocks of nb points: a device loop over the N // nb
    full blocks, then (when nb does not divide N) one tail block ending at N whose leading points, already covered by
    the full blocks, are masked out. Each block is scored against a segment of seg_tiles query tiles; every tile keeps
    its k8 best (score, index) pairs, which compete with the block's candidates in the second stage's rounds. Among
    the (nb, seg_tiles, buffering) that fit in SBUF, picks the smallest estimate of
    blocks * (work_tiles * per-tile cost + segments * point rows of one block).
    work_tiles: query tiles of this program; sbuf_bytes: the SBUF budget per partition (0: the target's).
    """
    k8 = get_ceil_aligned_size(k, 8)
    split, rows, n_row_blocks = _score_layout(D)
    t_queries = div_ceil(M, _P_MAX)
    budget = sbuf_bytes
    if budget == 0:
        budget = nl.tile_size.total_available_sbuf_size
    best_nb = 0
    best_seg = 0
    best_buf = 0
    best_pre = False
    best_cost = 0.0
    for nb in _STREAM_BLOCKS:
        if nb <= N:
            b, sel_cost = _choose_bins(nb, k, 1)
            if b > 0:
                n_sel = _selected_bins(k, k8, b)
                chunks = nb // _PSUM_COLS
                passes = n_row_blocks if split else _FP32_PASSES * n_row_blocks
                pe = chunks * passes * _PE_PASS
                prep = (nb // _P_MAX) * (_P_BLOCK + _P_COORD * D + _P_ROW * rows)
                n_blocks = div_ceil(N, nb)
                # loading one block's precomputed rows from HBM
                rows_dma = n_row_blocks * _P_MAX * nb * (2 if split else 4) / _ROWS_DMA_BYTES_PER_NS
                for seg_max in _STREAM_SEGMENTS:
                    seg = min(seg_max, work_tiles)
                    n_seg = div_ceil(work_tiles, seg)
                    for n_buf in (2, 1):
                        tile = _KnnPlan(
                            split,
                            rows,
                            n_row_blocks,
                            k8,
                            b,
                            nb // b,
                            n_sel,
                            n_sel * b,
                            nb,
                            nb // _P_MAX,
                            t_queries,
                            chunks,
                            n_buf,
                        )
                        share = _DOUBLE_BUFFER_SHARE if n_buf == 2 else _STREAM_SINGLE_SHARE
                        for pre in (False, True):
                            # rows built once: for fp32 rows with several segments (measured: the bf16 split rows
                            # are cheaper to rebuild than to load)
                            # (and at most 2 GiB of scratch: a 5 GB scratch returned wrong rows on trn2)
                            scratch = n_row_blocks * _P_MAX * n_blocks * nb * 4
                            usable = not pre or (n_seg > 1 and not split and scratch <= _MAX_SCRATCH_BYTES)
                            if usable and _knn_stream_sbuf_bytes(tile, D, k, seg, pre) <= share * budget:
                                per_tile = max(sel_cost, pe)
                                if n_buf == 1:
                                    per_tile = per_tile * _SINGLE_BUFFER_COST
                                rows_cost = n_seg * prep
                                if pre:
                                    rows_cost = prep + n_seg * rows_dma
                                cost = n_blocks * (work_tiles * per_tile + rows_cost)
                                if best_nb == 0 or cost < best_cost:
                                    best_nb = nb
                                    best_seg = seg
                                    best_buf = n_buf
                                    best_pre = pre
                                    best_cost = cost
    kernel_assert(best_nb > 0, f"knn_points: N = {N} points of D = {D} coordinates do not fit in SBUF")
    b, _ = _choose_bins(best_nb, k, 1)
    n_sel = _selected_bins(k, k8, b)
    tile = _KnnPlan(
        split,
        rows,
        n_row_blocks,
        k8,
        b,
        best_nb // b,
        n_sel,
        n_sel * b,
        best_nb,
        best_nb // _P_MAX,
        t_queries,
        best_nb // _PSUM_COLS,
        best_buf,
    )
    n_full = N // best_nb
    # Large k: once the running k-th score is tight, a block rarely holds more than a few points above it (about
    # k / j after j blocks of randomly ordered points), so from block div_ceil(k, _FAST_ENTRY) on only the
    # _FAST_ROUNDS * 8 best bins of a block become candidates. Exact: a tile whose next bin maximum beats its k-th
    # score is marked, and a marked segment is streamed again in full.
    fast = None
    fast_from = div_ceil(k, _FAST_ENTRY)
    few_segments = div_ceil(work_tiles, best_seg) <= _FAST_MAX_SEGMENTS
    if k8 // 8 > _FAST_ROUNDS and fast_from < n_full and _FAST_ROUNDS * 8 * b <= tile.n_cand and few_segments:
        n_sel_fast = _FAST_ROUNDS * 8
        fast = _KnnPlan(
            split,
            rows,
            n_row_blocks,
            k8,
            b,
            best_nb // b,
            n_sel_fast,
            n_sel_fast * b,
            best_nb,
            best_nb // _P_MAX,
            t_queries,
            best_nb // _PSUM_COLS,
            best_buf,
        )
    # Small k, bf16 split rows in one contraction block: once few points of a block beat any query's k-th score,
    # full blocks from sparse_from on run as threshold-union blocks (see _sparse_block). Exact: a block whose
    # flagged points do not fit the slots marks the segment, which then streams again in full.
    # Their buffers may need a smaller block than the dense plan's: the flagged points of a block do not grow with
    # the block size (about k / j per query in block j of randomly ordered points), so the same block index starts
    # them.
    # Large k: groups of one query tile (about 128 k / j flagged points in block j), whose merge takes only the
    # _SPARSE_TOP best slot points of each query (a query with more above its k-th score marks the segment).
    sparse = None
    group = _SPARSE_GROUP
    if k8 > 16:
        group = 1
    sparse_from = max(2, int(_SPARSE_ENTRY * k * group / _SPARSE_GROUP))
    seg_g = min(best_seg, work_tiles)
    eligible = split and n_row_blocks == 1 and rows < _P_MAX and not best_pre
    if fast is not None:
        eligible = eligible and fast_from < sparse_from
    if eligible and few_segments and sparse_from < n_full:
        for nb_i in range(4):
            # the dense plan's block, double then single buffered (its few dense blocks), then half of it (not below
            # _SPARSE_MIN_BLOCK points: a block's fixed per-group costs then dominate)
            halved, single_buffered = divmod(nb_i, 2)
            nb = best_nb // (1 + halved)
            n_buf = 2 - single_buffered
            if sparse is None and nb >= _SPARSE_MIN_BLOCK and nb in _STREAM_BLOCKS:
                cand = tile
                if nb < best_nb or n_buf != best_buf:
                    cand = _stream_tile(split, rows, n_row_blocks, k, nb, t_queries, n_buf)
                tau_rows, n_rt, tile_rows, width = _sparse_layout(rows, nb)
                extra = _knn_sparse_sbuf_bytes(cand, _SPARSE_SLOTS, seg_g, rows + tau_rows, n_rt, width, group)
                fits = _knn_stream_sbuf_bytes(cand, D, k, seg_g) + extra <= _STREAM_SINGLE_SHARE * budget
                if cand.bin_size > 0 and fits:
                    margin = _SPARSE_MARGIN
                    if tau_rows == 1:
                        margin = _SPARSE_MARGIN1
                    rows_tau = rows + tau_rows
                    vec_share = _SPARSE_VEC_SHARE1  # one-tile groups: the share of the packed banks
                    if group > 1:
                        vec_share = _sparse_vec_share(nb // _P_MAX, k8)
                    sparse = _KnnSparsePlan(
                        sparse_from,
                        _SPARSE_SLOTS,
                        group,
                        rows_tau,
                        tau_rows,
                        margin,
                        n_rt,
                        tile_rows,
                        width,
                        vec_share,
                    )
                    if fast is not None and (nb < best_nb or n_buf != best_buf):
                        # the fast blocks before them, in the same block and buffering
                        n_sel_fast = _FAST_ROUNDS * 8
                        fast = _KnnPlan(
                            split,
                            rows,
                            n_row_blocks,
                            k8,
                            cand.bin_size,
                            cand.n_bins,
                            n_sel_fast,
                            n_sel_fast * cand.bin_size,
                            nb,
                            nb // _P_MAX,
                            t_queries,
                            nb // _PSUM_COLS,
                            n_buf,
                        )
                    tile = cand
    n_full, tail_points = divmod(N, tile.n_pad)
    tail_start = -1
    tail_skip = 0
    if tail_points > 0:
        tail_start = N - tile.n_pad
        tail_skip = n_full * tile.n_pad - tail_start
    return _KnnStreamPlan(tile, n_full, tail_start, tail_skip, best_seg, fast, fast_from, best_pre, sparse)


def _sparse_vec_share(n_flags: int, k8: int):
    """The share of a group's n_flags flag reductions on the vector engine that balances it with the scalar engine
    (the vector engine also runs the k8 / 8 merge rounds per tile), within [0.25, 0.6]."""
    v_fixed = _V_GROUP + _V_GROUP_ROUND * (k8 // 8)
    share = (_S_FLAG * n_flags + _S_GROUP - v_fixed) / ((_V_FLAG + _S_FLAG) * n_flags)
    return min(0.6, max(0.25, share))


def _stream_tile(split: bool, rows: int, n_row_blocks: int, k: int, nb: int, t_queries: int, n_buf: int):
    """The _KnnPlan of one streamed block of nb points (bin_size 0 when no bin size fits)."""
    k8 = get_ceil_aligned_size(k, 8)
    b, _ = _choose_bins(nb, k, 1)
    n_sel = k8
    if b > 0:
        n_sel = _selected_bins(k, k8, b)
    n_bins = 0
    if b > 0:
        n_bins = nb // b
    return _KnnPlan(
        split, rows, n_row_blocks, k8, b, n_bins, n_sel, n_sel * b, nb, nb // _P_MAX, t_queries, nb // _PSUM_COLS, n_buf
    )


def _row_tile(n_rows: int):
    """The smallest PE row tile (32, 64 or 128 partitions) that holds n_rows contraction rows."""
    tile_rows = _P_MAX
    if n_rows <= 32:
        tile_rows = 32
    elif n_rows <= 64:
        tile_rows = 64
    return tile_rows


def _sparse_layout(rows: int, nb: int):
    """
    (tau_rows, n_rt, tile_rows, width) of the block layout of a threshold-union block: the smallest PE row tile that
    holds the score rows and _TAU_ROWS threshold rows (or one threshold row, with the wider margin, when that needs a
    smaller tile), and n_rt = 128 / tile_rows groups of width = nb / n_rt point columns, group g on partitions
    g * tile_rows onwards.
    """
    t3 = _row_tile(rows + _TAU_ROWS)
    t1 = _row_tile(rows + 1)
    tau_rows = _TAU_ROWS
    tile_rows = t3
    if t1 < t3:
        tau_rows = 1
        tile_rows = t1
    n_rt = _P_MAX // tile_rows
    return tau_rows, n_rt, tile_rows, nb // n_rt


def _knn_sparse_sbuf_bytes(
    plan: _KnnPlan, slots: int, seg_tiles: int, rows_tau: int, n_rt: int, width: int, group: int = _SPARSE_GROUP
) -> int:
    """Estimated extra SBUF bytes per partition of the threshold-union blocks: the block's point-major rows and
    block layout, the replicated query rows and the rescoring stationaries, two sets of flags / slot rows / slot
    indices, one set of slot temporaries, the per-tile merge buffers and the constants."""
    L = slots
    k8 = plan.k8
    T = plan.t_points
    stride = rows_tau
    if n_rt > 1:
        stride = _P_MAX // n_rt
    rows = T * stride * 2 + (width + 2) * 2
    queries = seg_tiles * _P_MAX * 2 * 2
    double = 2 * (T * 4 + L * 2 + (L + group * k8) * 4)
    single = T * 4 + (_SPARSE_PER_PARTITION + 1) * 4 + 32 + L * 5 * 4
    if group == 1:
        # the deeper pipeline's third set of slot indices and second set of gather columns
        single = single + (L + k8) * 4 + L * 4
    tiles = group * ((L + k8) * 4 + k8 * 8 + (_SPARSE_TOP + k8) * 8 + _SPARSE_TOP * 4 + 4)
    consts = T * 4 + L * 8 + _P_MAX * 12 + 20
    misc = _PSUM_COLS * 2 + T * 4 + group * 16 + 64
    return rows + queries + double + single + tiles + consts + misc


def _knn_stream_sbuf_bytes(plan: _KnnPlan, D: int, k: int, seg_tiles: int, precompute: bool = False) -> int:
    """
    Estimated SBUF bytes per partition of the streamed path for the block plan: one block's point rows and their
    coordinate staging, one segment's query rows, query staging, running results and output staging, and the tile
    loop buffers (plan.n_buf copies of the block's score row and of the candidates extended by the running results).
    precompute: the coordinate staging is live only while the rows are built, before the segments.
    """
    dsz = 2 if plan.split else 4
    parts = 0
    if plan.split:
        parts = D * (3 * 2 + 2 * 4)  # three bf16 parts and two fp32 remainders per coordinate
    mov = plan.n_row_blocks * plan.n_pad * dsz
    point_staging = plan.t_points * (D * 4 * 3 + parts + plan.rows * dsz + 4 * 4)
    stat = plan.n_row_blocks * seg_tiles * _P_MAX * dsz
    query_staging = seg_tiles * (D * 4 * 4 + parts + plan.rows * dsz + 8)
    state = seg_tiles * (2 * plan.k8 + 2 * k + 2) * 4  # running results, outputs, query norms, exactness marks
    ext = plan.n_cand + plan.k8
    loop = plan.n_buf * (plan.n_pad + 2 * ext) * 4 + (plan.n_bins + 2 * plan.n_cand + 3 * plan.k8 + 8 + _P_MAX + D) * 4
    if precompute:
        return max(mov + point_staging + (_P_MAX + D) * 4, mov + stat + query_staging + state + loop)
    return mov + point_staging + stat + query_staging + state + loop


def _knn_resident(
    queries: nl.NkiTensor,
    points: nl.NkiTensor,
    dists: nl.NkiTensor,
    idx: nl.NkiTensor,
    k: int,
    plan: _KnnPlan,
    work_start: int,
    work_end: int,
):
    """The resident path over the (batch, query tile) work items [work_start, work_end) of this program."""
    M = queries.shape[1]
    D = queries.shape[2]
    N = points.shape[1]
    jrow = _cand_offsets(plan)
    ones = nl.ndarray((_P_MAX, _P_MAX), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    sc_bufs = _loop_buffers(plan.n_buf, plan.n_pad, nl.float32)
    cand_bufs = _loop_buffers(plan.n_buf, plan.n_cand, nl.int32)
    cs_bufs = _loop_buffers(plan.n_buf, plan.n_cand, nl.float32)
    ps_bufs = []
    for _ in range(_SCORE_PSUM_BUFS):
        ps_bufs.append(nl.ndarray((_P_MAX, _PSUM_COLS), dtype=nl.float32, buffer=nl.psum))
    bmax = nl.ndarray((_P_MAX, plan.n_bins), dtype=nl.float32, buffer=nl.sbuf)
    bsel = nl.ndarray((_P_MAX, plan.k8), dtype=nl.uint32, buffer=nl.sbuf)
    v8 = nl.ndarray((_P_MAX, 8), dtype=nl.float32, buffer=nl.sbuf)
    top = nl.ndarray((_P_MAX, plan.k8), dtype=nl.float32, buffer=nl.sbuf)
    pos = nl.ndarray((_P_MAX, plan.k8), dtype=nl.uint32, buffer=nl.sbuf)
    chunk_count = 0
    w = work_start
    while w < work_end:
        batch, t_lo = divmod(w, plan.t_queries)
        t_hi = min(plan.t_queries, t_lo + work_end - w)
        mov, center = _point_rows(points, batch, N, D, plan, ones)
        # segments of at most _SEGMENT_TILES query tiles share the batch's point rows
        for t0 in range(t_lo, t_hi, _SEGMENT_TILES):
            t1 = min(t_hi, t0 + _SEGMENT_TILES)
            n_tiles = t1 - t0
            stat, q_norm, _ = _query_rows(queries, batch, M, D, plan, t0, t1, center)
            d2_seg = nl.ndarray((_P_MAX, n_tiles * k), dtype=nl.float32, buffer=nl.sbuf)
            id_seg = nl.ndarray((_P_MAX, n_tiles * k), dtype=nl.int32, buffer=nl.sbuf)
            for i in range(n_tiles + plan.n_buf - 1):
                # software pipeline: the first stage of tile i, then the second stage of tile i - (n_buf - 1)
                if i < n_tiles:
                    s = i % plan.n_buf
                    _tile_candidates(
                        stat,
                        i * _P_MAX,
                        mov,
                        plan,
                        jrow,
                        ps_bufs,
                        chunk_count,
                        sc_bufs[s],
                        bmax,
                        bsel,
                        v8,
                        cand_bufs[s],
                        cs_bufs[s],
                    )
                    chunk_count = chunk_count + plan.chunks
                j = i - (plan.n_buf - 1)
                if j >= 0:
                    s = j % plan.n_buf
                    _tile_select(
                        cand_bufs[s],
                        cs_bufs[s],
                        top,
                        pos,
                        q_norm[0:_P_MAX, j : j + 1],
                        d2_seg[0:_P_MAX, j * k : (j + 1) * k],
                        id_seg[0:_P_MAX, j * k : (j + 1) * k],
                        plan,
                        k,
                    )
            _store_segment(dists, d2_seg, batch, M, plan.t_queries, t0, t1, k)
            _store_segment(idx, id_seg, batch, M, plan.t_queries, t0, t1, k)
        w = w + t_hi - t_lo


def _knn_streamed(
    queries: nl.NkiTensor,
    points: nl.NkiTensor,
    dists: nl.NkiTensor,
    idx: nl.NkiTensor,
    k: int,
    splan: _KnnStreamPlan,
    work_start: int,
    work_end: int,
):
    """The streamed path over the (batch, query tile) work items [work_start, work_end) of this program."""
    M = queries.shape[1]
    D = queries.shape[2]
    N = points.shape[1]
    plan = splan.tile
    k8 = plan.k8
    sp = splan.sparse
    ext = plan.n_cand + plan.k8  # the block's candidates, then the running results
    jrow = _cand_offsets(plan)
    ones = nl.ndarray((_P_MAX, _P_MAX), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    sc_bufs = _loop_buffers(plan.n_buf, plan.n_pad, nl.float32)
    cand_bufs = _loop_buffers(plan.n_buf, ext, nl.int32)
    cs_bufs = _loop_buffers(plan.n_buf, ext, nl.float32)
    sp_consts = None
    sp_bufs = None
    sp_misc = None
    if sp is not None:
        sp_consts = _sparse_consts(plan, sp, ones)
        sp_bufs = _sparse_buffers(plan, sp)
        tau_tmp = []
        for _ in range(3):
            tau_tmp.append(nl.ndarray((_P_MAX, sp.group), dtype=nl.float32, buffer=nl.sbuf))
        tau_tmp.append(nl.ndarray((_P_MAX, sp.group * _TAU_ROWS), dtype=nl.bfloat16, buffer=nl.sbuf))
        junk = nl.ndarray((_P_MAX, _PSUM_COLS), dtype=nl.bfloat16, buffer=nl.sbuf)
        junk_t = nl.ndarray((_P_MAX, plan.t_points), dtype=nl.float32, buffer=nl.sbuf)
        # the block's first point less one (slot ids are point columns plus one); written in the device loop, so
        # defined outside it
        cid_bias = nl.ndarray((_P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
        sp_misc = (tau_tmp, junk, junk_t, cid_bias)
    bmax = nl.ndarray((_P_MAX, plan.n_bins), dtype=nl.float32, buffer=nl.sbuf)
    bsel = nl.ndarray((_P_MAX, k8), dtype=nl.uint32, buffer=nl.sbuf)
    v8 = nl.ndarray((_P_MAX, 8), dtype=nl.float32, buffer=nl.sbuf)
    pos = nl.ndarray((_P_MAX, k8), dtype=nl.uint32, buffer=nl.sbuf)
    blk_i = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)  # first point of the block (DMA offset)
    blk_f = nl.ndarray((_P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)  # the same, added to the block's columns
    w = work_start
    while w < work_end:
        batch, t_lo = divmod(w, plan.t_queries)
        t_hi = min(plan.t_queries, t_lo + work_end - w)
        center = _stream_center(points, batch, N, D, splan, ones, blk_i)
        rows_hbm = None
        if splan.precompute:
            rows_hbm = _precompute_rows(points, batch, N, D, splan, center, blk_i)
        for t0 in range(t_lo, t_hi, splan.seg_tiles):
            t1 = min(t_hi, t0 + splan.seg_tiles)
            n_tiles = t1 - t0
            stat_rep = None
            qpm4 = None
            if sp is None:
                stat, q_norm, _ = _query_rows(queries, batch, M, D, plan, t0, t1, center)
            else:
                # the query rows replicated on every PE row tile (also the dense blocks' stationaries: their first
                # rows are the score rows), and the rescoring stationaries
                _, q_norm, qpm = _query_rows(queries, batch, M, D, plan, t0, t1, center, sp.rows_tau, False)
                qpm4, stat, stat_rep = _sparse_query_rows(qpm, n_tiles, plan, sp)
            run_v = nl.ndarray((_P_MAX, n_tiles * k8), dtype=nl.float32, buffer=nl.sbuf)
            run_i = nl.ndarray((_P_MAX, n_tiles * k8), dtype=nl.int32, buffer=nl.sbuf)
            bufs = (jrow, sc_bufs, bmax, bsel, v8, cand_bufs, cs_bufs, pos, run_v, run_i, blk_i, blk_f)
            seg = (points, batch, N, D, center, stat, rows_hbm)
            if sp is not None:
                # threshold-union blocks with an exactness check (large k: after fast blocks, with theirs; the
                # threshold-union blocks mark the first column); a marked segment streams again in full
                check = None
                dirty = nl.ndarray((_P_MAX, n_tiles), dtype=nl.float32, buffer=nl.sbuf)
                nisa.memset(dst=dirty, value=0.0)
                if splan.fast is not None:
                    check = (_loop_buffers(plan.n_buf, 1, nl.float32), dirty, k)
                qpad = _query_padding(n_tiles, plan.t_queries, M, t0)
                sseg = (
                    sp_consts,
                    sp_bufs,
                    stat_rep,
                    qpm4,
                    q_norm,
                    dirty[0:_P_MAX, 0:1],
                    k,
                    sp_misc[0],
                    sp_misc[1],
                    sp_misc[2],
                    sp_misc[3],
                    qpad,
                )
                _stream_segment(splan, seg, bufs, splan.fast, check, sseg)
                marked = _marked_count(dirty, ones)
                again = nisa.register_alloc()
                nisa.register_load(again, marked)

                def dense_again(cond):
                    _stream_segment(splan, seg, bufs, None, None)
                    nisa.memset(dst=marked, value=0)
                    nisa.register_load(cond, marked)
                    return cond

                nl.while_loop(again, dense_again)
            elif splan.fast is None:
                _stream_segment(splan, seg, bufs, None, None)
            else:
                # fast blocks with an exactness check; a marked segment streams again with full selections
                vnext_bufs = _loop_buffers(plan.n_buf, 1, nl.float32)
                dirty = nl.ndarray((_P_MAX, n_tiles), dtype=nl.float32, buffer=nl.sbuf)
                nisa.memset(dst=dirty, value=0.0)
                _stream_segment(splan, seg, bufs, splan.fast, (vnext_bufs, dirty, k))
                marked = _marked_count(dirty, ones)
                again = nisa.register_alloc()
                nisa.register_load(again, marked)

                def full_again(cond):
                    _stream_segment(splan, seg, bufs, None, None)
                    nisa.memset(dst=marked, value=0)
                    nisa.register_load(cond, marked)
                    return cond

                nl.while_loop(again, full_again)
            # distances |q|^2 - score of the k best (clamped at 0), and their indices
            d2_seg = nl.ndarray((_P_MAX, n_tiles * k), dtype=nl.float32, buffer=nl.sbuf)
            id_seg = nl.ndarray((_P_MAX, n_tiles * k), dtype=nl.int32, buffer=nl.sbuf)
            nisa.tensor_tensor(
                dst=d2_seg.reshape_dim(1, (n_tiles, k)),
                data1=q_norm.expand_dim(2).broadcast(2, k),
                data2=run_v.reshape_dim(1, (n_tiles, k8)).slice(dim=2, start=0, end=k, step=1),
                op=nl.subtract,
            )
            nisa.tensor_scalar(dst=d2_seg, data=d2_seg, op0=nl.maximum, operand0=0.0)
            nisa.tensor_copy(
                dst=id_seg.reshape_dim(1, (n_tiles, k)),
                src=run_i.reshape_dim(1, (n_tiles, k8)).slice(dim=2, start=0, end=k, step=1),
                engine=nisa.engine.gpsimd,
            )
            _store_segment(dists, d2_seg, batch, M, plan.t_queries, t0, t1, k)
            _store_segment(idx, id_seg, batch, M, plan.t_queries, t0, t1, k)
        w = w + t_hi - t_lo


def _stream_segment(
    splan: _KnnStreamPlan,
    seg: tuple,
    bufs: tuple,
    fast: _KnnPlan | None,
    check: tuple | None,
    sseg: tuple | None = None,
):
    """
    Stream every block of the batch's points past one segment of query tiles: the running results start empty, the
    full blocks run in device loops (with fast = None all of them use full selections; otherwise blocks from
    splan.fast_from on use the fast plan and the exactness check; with sseg, blocks from splan.sparse.from_block on
    run as threshold-union blocks, after the fast blocks if any), then the tail block.
    seg = (points, batch, N, D, center, stat, rows_hbm or None); bufs = (jrow, sc_bufs, bmax, bsel, v8, cand_bufs,
    cs_bufs, pos, run_v, run_i, blk_i, blk_f); sseg: see _sparse_block.
    """
    plan = splan.tile
    run_v, run_i, blk_i, blk_f = bufs[8], bufs[9], bufs[10], bufs[11]
    nisa.memset(dst=run_v, value=_NEG)
    nisa.memset(dst=run_i, value=0)
    nisa.memset(dst=blk_i, value=0)
    nisa.memset(dst=blk_f, value=0.0)

    def full_block(_):
        _stream_block(splan, seg, bufs, plan, None, -1)

    def fast_block(_):
        _stream_block(splan, seg, bufs, fast, check, -1)

    def sparse_block(_):
        _sparse_block(splan, seg, bufs, sseg)

    if sseg is not None:
        sp = splan.sparse
        if fast is None:
            nl.fori_loop(0, sp.from_block, full_block)
        else:
            nl.fori_loop(0, splan.fast_from, full_block)
            nl.fori_loop(splan.fast_from, sp.from_block, fast_block)
        # the threshold rows from the running results of the dense blocks
        n_tiles = run_v.shape[1] // plan.k8
        for g0 in range(0, n_tiles, sp.group):
            g1 = min(n_tiles, g0 + sp.group)
            _sparse_tau(run_v, sseg[4], sseg[11], sseg[3], seg[5], plan, sp, sseg[6], g0, g1, sseg[7])
        nl.fori_loop(sp.from_block, splan.n_full, sparse_block)
    elif fast is None:
        nl.fori_loop(0, splan.n_full, full_block)
    else:
        nl.fori_loop(0, splan.fast_from, full_block)
        nl.fori_loop(splan.fast_from, splan.n_full, fast_block)
    if splan.tail_start >= 0:
        nisa.memset(dst=blk_f, value=float(splan.tail_start))
        if fast is None:
            _stream_block(splan, seg, bufs, plan, None, splan.tail_start)
        else:
            _stream_block(splan, seg, bufs, fast, check, splan.tail_start)


def _stream_block(
    splan: _KnnStreamPlan, seg: tuple, bufs: tuple, block_plan: _KnnPlan, block_check: tuple | None, start: int
):
    """One block against the segment (see _stream_segment): start = -1 for the device-loop blocks (counter blk_i,
    then advanced), else the static first point of the tail block."""
    points, batch, N, D, center, stat, rows_hbm = seg
    jrow, sc_bufs, bmax, bsel, v8, cand_bufs, cs_bufs, pos, run_v, run_i, blk_i, blk_f = bufs
    plan = splan.tile
    if rows_hbm is not None:
        # the tail block's rows follow the full blocks' in the scratch
        mov = _load_rows(rows_hbm, plan, blk_i if start < 0 else None, splan.n_full * plan.n_pad)
    elif start < 0:
        mov = _block_rows(points, batch, N, D, plan, center, blk_i, 0, 0)
    else:
        mov = _block_rows(points, batch, N, D, plan, center, None, start, splan.tail_skip)
    # PSUM tiles of a device loop live inside its body
    _merge_block(
        stat,
        mov,
        block_plan,
        jrow,
        _score_psum(),
        sc_bufs,
        bmax,
        bsel,
        v8,
        cand_bufs,
        cs_bufs,
        pos,
        run_v,
        run_i,
        blk_f,
        block_check,
    )
    if start < 0:
        nisa.tensor_scalar(dst=blk_i, data=blk_i, op0=nl.add, operand0=plan.n_pad)
        nisa.tensor_scalar(dst=blk_f, data=blk_f, op0=nl.add, operand0=float(plan.n_pad))


def _marked_count(dirty: nl.NkiTensor, ones: nl.NkiTensor):
    """[1, 1] int32 count of the partitions with a mark in any tile of dirty ([128, tiles] of 0 / 1)."""
    per_partition = nl.ndarray((_P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=per_partition, op=nl.maximum, data=dirty, axis=1)
    ps = nl.ndarray((_P_MAX, _PSUM_COLS), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=ps[0:_P_MAX, 0:1], stationary=ones, moving=per_partition)
    count_f = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=count_f, src=ps[0:1, 0:1], engine=nisa.engine.vector)
    count = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=count, src=count_f, engine=nisa.engine.vector)
    return count


def _loop_buffers(n_buf: int, width: int, dt: nki.dtype):
    """n_buf buffers of width columns for the tile loop, as slices of one tensor: separate tensors whose uses do not
    overlap in program order may share an address, which serializes the double buffer (a tile's PSUM evacuation
    then waits for the previous tile's gather)."""
    whole = nl.ndarray((_P_MAX, n_buf * width), dtype=dt, buffer=nl.sbuf)
    bufs = []
    for s in range(n_buf):
        bufs.append(whole[0:_P_MAX, s * width : (s + 1) * width])
    return bufs


def _score_psum():
    """The PSUM banks the score matmuls rotate through."""
    ps_bufs = []
    for _ in range(_SCORE_PSUM_BUFS):
        ps_bufs.append(nl.ndarray((_P_MAX, _PSUM_COLS), dtype=nl.float32, buffer=nl.psum))
    return ps_bufs


def _merge_block(
    stat: list[nl.NkiTensor],
    mov: list[nl.NkiTensor],
    plan: _KnnPlan,
    jrow: nl.NkiTensor,
    ps_bufs: list[nl.NkiTensor],
    sc_bufs: list[nl.NkiTensor],
    bmax: nl.NkiTensor,
    bsel: nl.NkiTensor,
    v8: nl.NkiTensor,
    cand_bufs: list[nl.NkiTensor],
    cs_bufs: list[nl.NkiTensor],
    pos: nl.NkiTensor,
    run_v: nl.NkiTensor,
    run_i: nl.NkiTensor,
    blk_f: nl.NkiTensor,
    check: tuple | None = None,
):
    """One streamed block against every tile of the segment: the first stage of each tile over the block, then its
    merge with the tile's running results (software-pipelined like the resident tile loop). check (fast blocks):
    (vnext buffers, dirty [128, tiles], k) for the exactness test of _tile_merge."""
    k8 = plan.k8
    n_tiles = run_v.shape[1] // k8
    chunk_count = 0
    for i in range(n_tiles + plan.n_buf - 1):
        if i < n_tiles:
            s = i % plan.n_buf
            vnext = None
            if check is not None:
                vnext = check[0][s]
            _tile_candidates(
                stat,
                i * _P_MAX,
                mov,
                plan,
                jrow,
                ps_bufs,
                chunk_count,
                sc_bufs[s],
                bmax,
                bsel,
                v8,
                cand_bufs[s],
                cs_bufs[s],
                vnext,
            )
            chunk_count = chunk_count + plan.chunks
        j = i - (plan.n_buf - 1)
        if j >= 0:
            s = j % plan.n_buf
            tile_check = None
            if check is not None:
                tile_check = (check[0][s], check[1][0:_P_MAX, j : j + 1], check[2])
            _tile_merge(
                cand_bufs[s],
                cs_bufs[s],
                pos,
                run_v[0:_P_MAX, j * k8 : (j + 1) * k8],
                run_i[0:_P_MAX, j * k8 : (j + 1) * k8],
                blk_f,
                plan,
                tile_check,
            )


def _tile_merge(
    cand: nl.NkiTensor,
    cs: nl.NkiTensor,
    pos: nl.NkiTensor,
    run_v: nl.NkiTensor,
    run_i: nl.NkiTensor,
    blk_f: nl.NkiTensor,
    plan: _KnnPlan,
    check: tuple | None = None,
):
    """
    Second stage of one tile in a streamed segment: the block's candidates (cand holds block columns; adding the
    block's first point blk_f makes them point indices) and the tile's running k8 results compete in the same max8 /
    nc_match_replace8 rounds, and the k8 best become the running results, in descending score order.
    check (fast blocks): (vnext, dirty, k); dirty[:, 0] becomes 1 where the largest maximum vnext of the bins left out
    beats the new k-th score (a point of those bins could belong to the top k).
    """
    n_cand = plan.n_cand
    k8 = plan.k8
    ext = n_cand + k8
    # the offset add on the vector engine, whose rounds wait for the gather anyway (on the scalar engine the wait
    # blocks the next tile's PSUM evacuation; GpSimd arithmetic is ~10x slower); the short copies on GpSimd (~10x
    # faster than vector engine copies here)
    nisa.tensor_scalar(
        dst=cand[0:_P_MAX, 0:n_cand],
        data=cand[0:_P_MAX, 0:n_cand],
        op0=nl.add,
        operand0=blk_f,
        engine=nisa.engine.vector,
    )
    nisa.tensor_copy(dst=cs[0:_P_MAX, n_cand:ext], src=run_v, engine=nisa.engine.gpsimd)
    nisa.tensor_copy(dst=cand[0:_P_MAX, n_cand:ext], src=run_i, engine=nisa.engine.gpsimd)
    for r in range(k8 // 8):
        nisa.max8(dst=run_v[0:_P_MAX, r * 8 : (r + 1) * 8], src=cs[0:_P_MAX, 0:ext])
        nisa.nc_match_replace8(
            dst=cs[0:_P_MAX, 0:ext],
            data=cs[0:_P_MAX, 0:ext],
            vals=run_v[0:_P_MAX, r * 8 : (r + 1) * 8],
            imm=_NEG,
            dst_idx=pos[0:_P_MAX, r * 8 : (r + 1) * 8],
        )
    nisa.nc_n_gather(dst=run_i, data=cand[0:_P_MAX, 0:ext], indices=pos[0:_P_MAX, 0:k8])
    if check is not None:
        vnext, dirty, k = check
        nisa.scalar_tensor_tensor(
            dst=dirty, data=vnext, op0=nl.greater, operand0=run_v[0:_P_MAX, k - 1 : k], op1=nl.maximum, operand1=dirty
        )


def _query_padding(n_tiles: int, T: int, M: int, t0: int):
    """[128, n_tiles] fp32: -1e30 where query p * T + t0 + t of the blockwise layout (see _query_rows) is padding
    (index >= M), else 0."""
    idx_i = nl.ndarray((_P_MAX, n_tiles), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=idx_i, pattern=[[1, n_tiles]], offset=t0, channel_multiplier=T)
    idx_f = nl.ndarray((_P_MAX, n_tiles), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=idx_f, src=idx_i, engine=nisa.engine.vector)
    qpad = nl.ndarray((_P_MAX, n_tiles), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=qpad, data=idx_f, op0=nl.greater_equal, operand0=float(M), op1=nl.multiply, operand1=-1.0e30)
    return qpad


def _sparse_consts(plan: _KnnPlan, sp: _KnnSparsePlan, ones: nl.NkiTensor):
    """
    Constants of the threshold-union blocks: idp1[p, t] = t * 128 + p + 1 (fp32, a block point's column plus one),
    slot[p, s] = s (fp32), upper[p', p] = 1 where p' < p (bf16, exclusive prefix sums over the partitions), bf16
    ones, the fp32 ones, negoff[p] = -(1 + g * width) on the partitions of column group g (slot id + 1 to the
    group's gather column), and far (bf16 [128, 1]): the flag rows of a point with |p|^2 = _FAR_NORM (its first
    norm part, row 6 D, against the queries' -1) on the first group's partitions, which empty slots gather.
    """
    T = plan.t_points
    L = sp.slots
    idp1_i = nl.ndarray((_P_MAX, T), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=idp1_i, pattern=[[_P_MAX, T]], offset=1, channel_multiplier=1)
    idp1 = nl.ndarray((_P_MAX, T), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=idp1, src=idp1_i, engine=nisa.engine.vector)
    slot_i = nl.ndarray((_P_MAX, L), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=slot_i, pattern=[[1, L]], offset=0, channel_multiplier=0)
    slot = nl.ndarray((_P_MAX, L), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=slot, src=slot_i, engine=nisa.engine.vector)
    tri_i = nl.ndarray((_P_MAX, _P_MAX), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=tri_i, pattern=[[1, _P_MAX]], offset=0, channel_multiplier=-1)
    tri_f = nl.ndarray((_P_MAX, _P_MAX), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=tri_f, src=tri_i, engine=nisa.engine.vector)
    upper = nl.ndarray((_P_MAX, _P_MAX), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=upper, data=tri_f, op0=nl.greater, operand0=0.0)
    ones_b = nl.ndarray((_P_MAX, _P_MAX), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.memset(dst=ones_b, value=1.0)
    negoff = nl.ndarray((_P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    for g in range(sp.n_rt):
        p0 = g * sp.tile_rows
        nisa.memset(dst=negoff[p0 : p0 + sp.tile_rows, 0:1], value=-(1.0 + g * sp.width))
    nr_i = nl.ndarray((_P_MAX, 1), dtype=nl.int32, buffer=nl.sbuf)
    # the first of the three norm parts is row 6 D = plan.rows - 3
    nisa.iota(dst=nr_i, pattern=[[0, 1]], offset=-(plan.rows - 3), channel_multiplier=1)
    nr_f = nl.ndarray((_P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=nr_f, src=nr_i, engine=nisa.engine.vector)
    far = nl.ndarray((_P_MAX, 1), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=far, data=nr_f, op0=nl.equal, operand0=0.0, op1=nl.multiply, operand1=_FAR_NORM)
    return idp1, slot, upper, ones_b, ones, negoff, far


def _sparse_buffers(plan: _KnnPlan, sp: _KnnSparsePlan):
    """
    Buffers of the threshold-union blocks: (flags, urows, cand_set), lists of buffers a query group g uses at
    position g % len (slices of one tensor each); urows[:, s] = the rows of slot s, cand_set = the slot point indices,
    then the running indices of the group's tiles. One set of slot temporaries: (v, zz, cnt, cc, pre, ov, dl, gi,
    msel, gidx_i (a list, like the sets), gidx_u). Per tile of a group: (cs, pos, adj, ext2, ids2, tpos, v16), the
    merge scores and positions, and for
    large k the merged list of the best slot points and the running results, its indices, the best slots'
    positions and the 16th best slot score.
    """
    T = plan.t_points
    L = sp.slots
    k8 = plan.k8
    flags = _loop_buffers(2, T, nl.float32)
    urows = _loop_buffers(2, L, nl.bfloat16)
    # one-tile groups (deeper pipeline, see _sparse_block): three sets of slot indices, two of gather columns
    n_cand_sets = 2
    if sp.group == 1:
        n_cand_sets = 3
    cand_set = _loop_buffers(n_cand_sets, L + sp.group * k8, nl.int32)
    for s in range(2):
        # rows no gather writes stay 0 (the rescoring contraction reads all 128)
        nisa.memset(dst=urows[s], value=0.0)
    double = (flags, urows, cand_set)
    # separate int32 tensors (slices of one fp32 tensor with a min / max index made the k <= 16 blocks 15% slower)
    gidx_bufs = [nl.ndarray((_P_MAX, L), dtype=nl.int32, buffer=nl.sbuf)]
    if sp.group == 1:
        gidx_bufs.append(nl.ndarray((_P_MAX, L), dtype=nl.int32, buffer=nl.sbuf))
    zz = nl.ndarray((_P_MAX, _SPARSE_PER_PARTITION + 1), dtype=nl.float32, buffer=nl.sbuf)
    # the zero after a partition's largest flagged ids: the gather target of every slot outside its range
    nisa.memset(dst=zz, value=0.0)
    single = (
        nl.ndarray((_P_MAX, T), dtype=nl.float32, buffer=nl.sbuf),
        zz,
        nl.ndarray((_P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf),
        nl.ndarray((_P_MAX, 2), dtype=nl.bfloat16, buffer=nl.sbuf),
        nl.ndarray((_P_MAX, 3), dtype=nl.float32, buffer=nl.sbuf),
        nl.ndarray((_P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf),
        nl.ndarray((_P_MAX, L), dtype=nl.float32, buffer=nl.sbuf),
        nl.ndarray((_P_MAX, L), dtype=nl.uint32, buffer=nl.sbuf),
        nl.ndarray((_P_MAX, L), dtype=nl.float32, buffer=nl.sbuf),
        gidx_bufs,
        nl.ndarray((_P_MAX, L), dtype=nl.uint32, buffer=nl.sbuf),
    )
    cs = _loop_buffers(sp.group, L + k8, nl.float32)
    pos = _loop_buffers(sp.group, k8, nl.uint32)
    adj = _loop_buffers(sp.group, k8, nl.float32)
    ext2 = _loop_buffers(sp.group, _SPARSE_TOP + k8, nl.float32)
    ids2 = _loop_buffers(sp.group, _SPARSE_TOP + k8, nl.int32)
    tpos = _loop_buffers(sp.group, _SPARSE_TOP, nl.uint32)
    v16 = _loop_buffers(sp.group, 1, nl.float32)
    tiles = []
    for j in range(sp.group):
        tiles.append((cs[j], pos[j], adj[j], ext2[j], ids2[j], tpos[j], v16[j]))
    return double, single, tiles


def _sparse_query_rows(qpm: nl.NkiTensor, n_tiles: int, plan: _KnnPlan, sp: _KnnSparsePlan):
    """
    From the point-major query rows qpm [128, n_tiles * rows_tau]: qpm4[p, t * 128 + g * tile_rows + r] =
    qpm[p, t * rows_tau + r] (each query tile's rows copied onto every PE row tile g, zeros elsewhere), stat4 (its
    transposes: the flag pass's moving rows, also the dense blocks' stationaries) and stat_rep (the same without the
    threshold rows: the rescoring stationaries). Returns (qpm4, [stat4], stat_rep).
    """
    Rt = sp.rows_tau
    R = plan.rows
    qpm4 = nl.ndarray((_P_MAX, n_tiles * _P_MAX), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.memset(dst=qpm4, value=0.0)
    q4 = qpm4.reshape_dim(1, (n_tiles, sp.n_rt, sp.tile_rows))
    src = qpm.reshape_dim(1, (n_tiles, Rt)).expand_dim(2)
    for g in range(sp.n_rt):
        nisa.tensor_copy(
            dst=q4.slice(dim=2, start=g, end=g + 1, step=1).slice(dim=3, start=0, end=Rt, step=1),
            src=src,
            engine=nisa.engine.vector,
        )
    qpr = nl.ndarray((_P_MAX, n_tiles * _P_MAX), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=qpr, src=qpm4, engine=nisa.engine.vector)
    r4 = qpr.reshape_dim(1, (n_tiles, sp.n_rt, sp.tile_rows))
    nisa.memset(dst=r4.slice(dim=3, start=R, end=R + sp.tau_rows, step=1), value=0.0)
    stat4 = _transpose_rows(qpm4, _P_MAX, nl.bfloat16, plan, 0, n_tiles)[0]
    stat_rep = _transpose_rows(qpr, _P_MAX, nl.bfloat16, plan, 0, n_tiles)[0]
    return qpm4, [stat4], stat_rep


def _sparse_mov(
    points: nl.NkiTensor,
    batch: int,
    N: int,
    D: int,
    plan: _KnnPlan,
    sp: _KnnSparsePlan,
    center: nl.NkiTensor,
    blk_i: nl.NkiTensor,
    far: nl.NkiTensor,
):
    """
    The block layout of a threshold-union block (points [s, s + n_pad) of the batch, s = the device counter blk_i):
    mov4[g * tile_rows + r, c] = flag row r (score rows, then the threshold rows 1.0) of block point g * width + c,
    zeros on the other partitions of a row tile; column width all zeros (the gather target of slots outside the
    group) and column width + 1 the far point (empty slots). With n_rt > 1, one 128 x 128 transpose builds a column
    of all n_rt groups: the points load with their tiles interleaved by group (each group's point-major rows padded
    to tile_rows), so its input is contiguous.
    """
    T = plan.t_points
    n_rt = sp.n_rt
    Rt = sp.rows_tau
    W = sp.width
    stride = Rt
    P = Rt
    if n_rt > 1:
        stride = sp.tile_rows
        P = _P_MAX
    Tg = T // n_rt
    # tile slot u = i * n_rt + g holds point tile g * Tg + i, so the n_rt tiles of a transpose are contiguous
    x_raw = nl.ndarray((_P_MAX, T * D), dtype=nl.float32, buffer=nl.sbuf)
    pattern = [[D, _P_MAX], [_P_MAX * D, Tg], [Tg * _P_MAX * D, n_rt], [1, D]]
    src = _point_table(points).ap(pattern=pattern, offset=batch * N * D, scalar_offset=blk_i, indirect_dim=0)
    nisa.dma_copy(dst=x_raw.reshape_dim(1, (Tg, n_rt, D)), src=src)
    x = _center_rows(x_raw, T, D, center)
    norm = _sum_squares(x, T, D)
    rows, dt = _coord_rows(x, norm, T, D, plan, stride, sp.tau_rows)
    mov4 = nl.ndarray((_P_MAX, W + 2), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.memset(dst=mov4[0:_P_MAX, W : W + 1], value=0.0)
    nisa.tensor_copy(dst=mov4[0:_P_MAX, W + 1 : W + 2], src=far, engine=nisa.engine.vector)
    cw = n_rt * stride
    for c in range(div_ceil(Tg, _TRANSPOSES_PER_PSUM)):
        i0 = c * _TRANSPOSES_PER_PSUM
        n = min(_TRANSPOSES_PER_PSUM, Tg - i0)
        ps = nl.ndarray((_P_MAX, _TRANSPOSES_PER_PSUM * _P_MAX), dtype=dt, buffer=nl.psum)
        for i in range(n):
            nisa.nc_transpose(
                dst=ps[0:P, i * _P_MAX : (i + 1) * _P_MAX],
                data=rows[0:_P_MAX, (i0 + i) * cw : (i0 + i + 1) * cw],
                engine=nisa.engine.tensor,
            )
        nisa.tensor_copy(
            dst=mov4[0:P, i0 * _P_MAX : (i0 + n) * _P_MAX], src=ps[0:P, 0 : n * _P_MAX], engine=nisa.engine.scalar
        )
    return mov4


def _sparse_flags(
    mov4: nl.NkiTensor,
    stat: list[nl.NkiTensor],
    plan: _KnnPlan,
    sp: _KnnSparsePlan,
    q0: int,
    qw: int,
    ps_bufs: list[nl.NkiTensor],
    flags: nl.NkiTensor,
    junk: nl.NkiTensor,
):
    """
    flags[p, t] > 0 exactly when point t * 128 + p of the block scores above tau' (the running k-th score less the
    margin) of at least one query of the qw query columns from q0. The matmuls put the 128 points of a tile on the
    output partitions and the queries on the free axis; the threshold rows (1.0 for the points, the bf16 parts of
    -tau' for the queries) make each PSUM element s - tau'. With n_rt > 1 the matmuls of n_rt point tiles (one per
    column group) run on separate PE row tiles, in parallel. The reduction over the queries runs on the vector engine
    (max) or the scalar engine (relu sum) as it evacuates the PSUM bank.
    """
    T = plan.t_points
    n_rt = sp.n_rt
    tr = sp.tile_rows
    Rt = sp.rows_tau
    Tg = T // n_rt
    if qw <= _P_MAX:
        _sparse_flags_packed(mov4, stat, plan, sp, q0, qw, ps_bufs, flags, junk)
        return
    n = 0
    for i in range(Tg):
        for g in range(n_rt):
            t = g * Tg + i
            p0 = g * tr
            ps = ps_bufs[n % len(ps_bufs)]
            if n_rt > 1:
                nisa.nc_matmul(
                    dst=ps[0:_P_MAX, 0:qw],
                    stationary=mov4[p0 : p0 + Rt, i * _P_MAX : (i + 1) * _P_MAX],
                    moving=stat[0][p0 : p0 + Rt, q0 : q0 + qw],
                    accumulate=False,
                    tile_position=(p0, 0),
                    tile_size=(tr, _P_MAX),
                )
            else:
                nisa.nc_matmul(
                    dst=ps[0:_P_MAX, 0:qw],
                    stationary=mov4[0:Rt, i * _P_MAX : (i + 1) * _P_MAX],
                    moving=stat[0][0:Rt, q0 : q0 + qw],
                    accumulate=False,
                )
            if int((n + 1) * sp.vec_share) > int(n * sp.vec_share):
                nisa.tensor_reduce(dst=flags[0:_P_MAX, t : t + 1], op=nl.maximum, data=ps[0:_P_MAX, 0:qw], axis=1)
            else:
                nisa.activation(
                    dst=junk[0:_P_MAX, 0:qw],
                    op=nl.relu,
                    data=ps[0:_P_MAX, 0:qw],
                    reduce_op=nl.add,
                    reduce_res=flags[0:_P_MAX, t : t + 1],
                    reduce_cmd=nisa.reduce_cmd.reset_reduce,
                )
            n = n + 1


def _sparse_flags_packed(
    mov4: nl.NkiTensor,
    stat: list[nl.NkiTensor],
    plan: _KnnPlan,
    sp: _KnnSparsePlan,
    q0: int,
    qw: int,
    ps_bufs: list[nl.NkiTensor],
    flags: nl.NkiTensor,
    junk: nl.NkiTensor,
):
    """_sparse_flags for one query tile (qw = 128 columns, padding queries included): the matmuls of 4 consecutive
    point tiles of a column group fill one PSUM bank, which one vector engine reduce turns into their 4 flag
    columns; the scalar engine takes the other banks (sp.vec_share on the vector engine), one relu-sum activation
    per point tile."""
    T = plan.t_points
    n_rt = sp.n_rt
    tr = sp.tile_rows
    Rt = sp.rows_tau
    Tg = T // n_rt
    per_bank = _PSUM_COLS // _P_MAX
    for i in range(Tg):
        bank_idx, bank_slot = divmod(i, per_bank)
        for g in range(n_rt):
            p0 = g * tr
            bank = g + n_rt * bank_idx
            vec = int((bank + 1) * sp.vec_share) > int(bank * sp.vec_share)
            ps = ps_bufs[bank % len(ps_bufs)]
            c0 = bank_slot * _P_MAX
            if n_rt > 1:
                nisa.nc_matmul(
                    dst=ps[0:_P_MAX, c0 : c0 + qw],
                    stationary=mov4[p0 : p0 + Rt, i * _P_MAX : (i + 1) * _P_MAX],
                    moving=stat[0][p0 : p0 + Rt, q0 : q0 + qw],
                    accumulate=False,
                    tile_position=(p0, 0),
                    tile_size=(tr, _P_MAX),
                )
            else:
                nisa.nc_matmul(
                    dst=ps[0:_P_MAX, c0 : c0 + qw],
                    stationary=mov4[0:Rt, i * _P_MAX : (i + 1) * _P_MAX],
                    moving=stat[0][0:Rt, q0 : q0 + qw],
                    accumulate=False,
                )
            if not vec:
                t = g * Tg + i
                nisa.activation(
                    dst=junk[0:_P_MAX, 0:qw],
                    op=nl.relu,
                    data=ps[0:_P_MAX, c0 : c0 + qw],
                    reduce_op=nl.add,
                    reduce_res=flags[0:_P_MAX, t : t + 1],
                    reduce_cmd=nisa.reduce_cmd.reset_reduce,
                )
            elif bank_slot == per_bank - 1:
                t0 = g * Tg + i - (per_bank - 1)
                nisa.tensor_reduce(
                    dst=flags[0:_P_MAX, t0 : t0 + per_bank],
                    op=nl.maximum,
                    data=ps[0:_P_MAX, 0 : per_bank * _P_MAX].reshape_dim(1, (per_bank, _P_MAX)),
                    axis=2,
                )


def _sparse_slots(
    flags: nl.NkiTensor,
    urows: nl.NkiTensor,
    cand_set: nl.NkiTensor,
    gidx_i: nl.NkiTensor,
    single: tuple,
    consts: tuple,
    mov4: nl.NkiTensor,
    plan: _KnnPlan,
    sp: _KnnSparsePlan,
    ps: nl.NkiTensor,
    cid_bias: nl.NkiTensor,
    dirty: nl.NkiTensor,
    junk_t: nl.NkiTensor,
):
    """_sparse_slot_ids, then _sparse_slot_rows with the slot point indices (B of _sparse_block)."""
    _sparse_slot_ids(flags, None, gidx_i, single, consts, plan, sp, ps, cid_bias, dirty, junk_t)
    _sparse_slot_rows(urows, gidx_i, single, mov4, sp, (cand_set, ps, cid_bias))


def _sparse_slot_ids(
    flags: nl.NkiTensor,
    cand_set: nl.NkiTensor | None,
    gidx_i: nl.NkiTensor,
    single: tuple,
    consts: tuple,
    plan: _KnnPlan,
    sp: _KnnSparsePlan,
    ps: nl.NkiTensor,
    cid_bias: nl.NkiTensor,
    dirty: nl.NkiTensor,
    junk_t: nl.NkiTensor,
):
    """
    The flagged points of a block, compacted into sp.slots slots on every partition. Per partition p, the up to
    _SPARSE_PER_PARTITION largest flagged columns (plus one, max8 rounds over the flag tile) take the slots
    C_p .. C_p + c_p - 1, C_p the exclusive prefix sum of the counts c_p over the partitions (a matmul with a
    triangular matrix). Each partition places its ids at its slots (a GpSimd gather from its ids by slot - C_p), and
    a ones matmul sums the partitions, which leaves the list of slot ids on every partition. Then the slot rows: each
    partition of column group g gathers, from its group's columns of the block layout, the column of every slot point
    in the group, and a zero column for the others (urows; the rescoring contraction sums the groups); empty slots
    gather the far point on the first group's partitions (_sparse_slot_rows, from the group's gather column of every
    slot, gidx_i). cand_set[:, 0:L] = the slot point indices. dirty becomes positive when a partition holds more
    than _SPARSE_PER_PARTITION flagged points or the block more than sp.slots.
    """
    idp1, slot, upper, ones_b, ones_f, negoff, _ = consts
    v, zz, cnt, cc, pre, ov, dl, gi, msel = single[0:9]
    L = sp.slots
    Rt = sp.rows_tau
    per = _SPARSE_PER_PARTITION
    P = Rt
    if sp.n_rt > 1:
        P = _P_MAX
    nisa.scalar_tensor_tensor(dst=v, data=flags, op0=nl.greater, operand0=0.0, op1=nl.multiply, operand1=idp1)
    nisa.tensor_scalar_reduce(dst=junk_t, data=v, op0=nl.minimum, operand0=1.0, reduce_op=nl.add, reduce_res=cnt)
    # the per largest ids + 1 of each partition, descending, zeros after its count (max8 rounds)
    for r in range(per // 8):
        nisa.max8(dst=zz[0:_P_MAX, r * 8 : (r + 1) * 8], src=v)
        if r + 1 < per // 8:
            nisa.nc_match_replace8(dst=v, data=v, vals=zz[0:_P_MAX, r * 8 : (r + 1) * 8], imm=0.0)
    nisa.tensor_scalar(dst=cc[0:_P_MAX, 0:1], data=cnt, op0=nl.minimum, operand0=float(per))
    nisa.tensor_copy(dst=cc[0:_P_MAX, 1:2], src=cnt, engine=nisa.engine.vector)
    nisa.nc_matmul(dst=ps[0:_P_MAX, 0:1], stationary=upper, moving=cc[0:_P_MAX, 0:1], accumulate=False)
    nisa.nc_matmul(dst=ps[0:_P_MAX, 1:3], stationary=ones_b, moving=cc[0:_P_MAX, 0:2], accumulate=False)
    nisa.tensor_copy(dst=pre, src=ps[0:_P_MAX, 0:3], engine=nisa.engine.vector)
    # overflow: (all flagged - all taken) + (taken > slots)
    nisa.tensor_tensor(dst=ov, data1=pre[0:_P_MAX, 2:3], data2=pre[0:_P_MAX, 1:2], op=nl.subtract)
    nisa.scalar_tensor_tensor(
        dst=ov, data=pre[0:_P_MAX, 1:2], op0=nl.greater, operand0=float(L), op1=nl.add, operand1=ov
    )
    nisa.tensor_tensor(dst=dirty, data1=dirty, data2=ov, op=nl.maximum)
    # msel[p, s] = zz[p, s - C_p] for 0 <= s - C_p <= per (zeros past the partition's count), else zz[p, per] = 0
    nisa.tensor_scalar(dst=dl, data=slot, op0=nl.subtract, operand0=pre[0:_P_MAX, 0:1])
    nisa.scalar_tensor_tensor(dst=dl, data=dl, op0=nl.multiply, operand0=-1.0e9, op1=nl.maximum, operand1=dl)
    nisa.tensor_scalar(dst=gi, data=dl, op0=nl.minimum, operand0=float(per))
    nisa.nc_n_gather(dst=msel, data=zz[0:_P_MAX, 0 : per + 1], indices=gi)
    # every partition sums the partitions: the slot ids + 1 (0: empty slot), exact in the fp32 matmul
    nisa.nc_matmul(dst=ps[0:_P_MAX, 0:L], stationary=ones_f, moving=msel, accumulate=False)
    # the group's gather column c = id - g * width (see _sparse_slot_rows)
    nisa.tensor_scalar(dst=gidx_i[0:P, 0:L], data=ps[0:P, 0:L], op0=nl.add, operand0=negoff[0:P, 0:1])
    if cand_set is not None:
        _sparse_slot_cand((cand_set, ps, cid_bias), sp)


def _sparse_slot_cand(cand: tuple, sp: _KnnSparsePlan):
    """cand = (cand_set, ps, cid_bias): the slot point indices cand_set[:, 0:L] from the slot ids + 1 in ps."""
    cand_set, ps, cid_bias = cand
    L = sp.slots
    nisa.tensor_scalar(
        dst=cand_set[0:_P_MAX, 0:L], data=ps[0:_P_MAX, 0:L], op0=nl.add, operand0=cid_bias, engine=nisa.engine.scalar
    )


def _sparse_slot_rows(
    urows: nl.NkiTensor,
    gidx_i: nl.NkiTensor,
    single: tuple,
    mov4: nl.NkiTensor,
    sp: _KnnSparsePlan,
    cand: tuple | None = None,
):
    """The rows of the slot points (see _sparse_slot_ids): gather columns past the partition's column group go to the
    zero column width, columns before it to width + 1 (on the first group only an empty slot, id = -1: the far
    point; on the others width + 1 is zero too). gidx_i: the int32 columns c (negative as uint32 exceed width).
    cand (groups of several tiles): _sparse_slot_cand before the gather (measured, 10^4 x 10^6 points, k = 1: 56.6
    ms in this program order, 59.0 ms with it before the gather columns)."""
    gidx_u = single[10]
    L = sp.slots
    W = sp.width
    P = sp.rows_tau
    if sp.n_rt > 1:
        P = _P_MAX
    nisa.tensor_scalar(dst=gidx_u[0:P, 0:L], data=gidx_i.view(nl.uint32)[0:P, 0:L], op0=nl.minimum, operand0=float(W))
    nisa.scalar_tensor_tensor(
        dst=gidx_u[0:P, 0:L], data=gidx_i[0:P, 0:L], op0=nl.less, operand0=0.0, op1=nl.add, operand1=gidx_u[0:P, 0:L]
    )
    if cand is not None:
        _sparse_slot_cand(cand, sp)
    nisa.nc_n_gather(dst=urows[0:P, 0:L], data=mov4[0:P, 0 : W + 2], indices=gidx_u[0:P, 0:L])


def _sparse_scores(
    stat_rep: nl.NkiTensor,
    col0: int,
    urows: nl.NkiTensor,
    cand_set: nl.NkiTensor,
    j: int,
    ps: nl.NkiTensor,
    cs: nl.NkiTensor,
    run_v: nl.NkiTensor,
    run_i: nl.NkiTensor,
    plan: _KnnPlan,
    sp: _KnnSparsePlan,
):
    """First part of the merge of tile j of a group in a threshold-union block: the scores of the slot points (the
    rescoring stationaries against the slot rows, the column groups summed by the contraction) into cs, then the
    tile's running scores, and its running indices into cand_set after the slot indices."""
    L = sp.slots
    k8 = plan.k8
    nisa.nc_matmul(
        dst=ps[0:_P_MAX, 0:L],
        stationary=stat_rep[0:_P_MAX, col0 : col0 + _P_MAX],
        moving=urows[0:_P_MAX, 0:L],
        accumulate=False,
    )
    nisa.tensor_copy(dst=cs[0:_P_MAX, 0:L], src=ps[0:_P_MAX, 0:L], engine=nisa.engine.scalar)
    if k8 <= 16:
        # the short copies on GpSimd, ahead of its gathers in this step (the scalar engine evacuates the flag pass)
        nisa.tensor_copy(dst=cs[0:_P_MAX, L : L + k8], src=run_v, engine=nisa.engine.gpsimd)
        nisa.tensor_copy(dst=cand_set[0:_P_MAX, L + j * k8 : L + (j + 1) * k8], src=run_i, engine=nisa.engine.gpsimd)


def _sparse_select(
    cand_set: nl.NkiTensor,
    j: int,
    gn: int,
    tile_bufs: tuple,
    run_v: nl.NkiTensor,
    run_i: nl.NkiTensor,
    dirty: nl.NkiTensor,
    k: int,
    plan: _KnnPlan,
    sp: _KnnSparsePlan,
):
    """Second part of the merge of tile j of a group of gn tiles: the slot scores and the running scores compete in
    the max8 / nc_match_replace8 rounds; positions past the slots move to the tile's running indices in cand_set
    (the gather reads only the gn tiles' indices, which this block wrote). Large k: see _sparse_select_top."""
    cs, pos, adj = tile_bufs[0], tile_bufs[1], tile_bufs[2]
    L = sp.slots
    k8 = plan.k8
    if k8 > 16:
        _sparse_select_top(cand_set, tile_bufs, run_v, run_i, dirty, k, plan, sp)
        return
    ext = L + k8
    for r in range(k8 // 8):
        nisa.max8(dst=run_v[0:_P_MAX, r * 8 : (r + 1) * 8], src=cs[0:_P_MAX, 0:ext])
        nisa.nc_match_replace8(
            dst=cs[0:_P_MAX, 0:ext],
            data=cs[0:_P_MAX, 0:ext],
            vals=run_v[0:_P_MAX, r * 8 : (r + 1) * 8],
            imm=_NEG,
            dst_idx=pos[0:_P_MAX, r * 8 : (r + 1) * 8],
        )
    if j > 0:
        nisa.tensor_scalar(
            dst=adj, data=pos, op0=nl.greater_equal, operand0=float(L), op1=nl.multiply, operand1=float(j * k8)
        )
        nisa.tensor_tensor(dst=pos, data1=pos, data2=adj, op=nl.add, engine=nisa.engine.vector)
    nisa.nc_n_gather(dst=run_i, data=cand_set[0:_P_MAX, 0 : L + gn * k8], indices=pos)


def _sparse_select_top(
    cand_set: nl.NkiTensor,
    tile_bufs: tuple,
    run_v: nl.NkiTensor,
    run_i: nl.NkiTensor,
    dirty: nl.NkiTensor,
    k: int,
    plan: _KnnPlan,
    sp: _KnnSparsePlan,
):
    """
    Large-k merge of one tile: the _SPARSE_TOP best slot scores of each query (two max8 rounds over the slots), then
    the k8 / 8 rounds over those and the running k8 only. Exact unless a query's 16th best slot point beats its new
    k-th score (another slot point could then belong to its top k): that marks dirty.
    """
    cs, pos, ext2, ids2, tpos, v16 = tile_bufs[0], tile_bufs[1], tile_bufs[3], tile_bufs[4], tile_bufs[5], tile_bufs[6]
    L = sp.slots
    k8 = plan.k8
    top = _SPARSE_TOP
    for r in range(top // 8):
        nisa.max8(dst=ext2[0:_P_MAX, r * 8 : (r + 1) * 8], src=cs[0:_P_MAX, 0:L])
        nisa.nc_match_replace8(
            dst=cs[0:_P_MAX, 0:L],
            data=cs[0:_P_MAX, 0:L],
            vals=ext2[0:_P_MAX, r * 8 : (r + 1) * 8],
            imm=_NEG,
            dst_idx=tpos[0:_P_MAX, r * 8 : (r + 1) * 8],
        )
    nisa.tensor_copy(dst=v16, src=ext2[0:_P_MAX, top - 1 : top], engine=nisa.engine.vector)
    nisa.nc_n_gather(dst=ids2[0:_P_MAX, 0:top], data=cand_set[0:_P_MAX, 0:L], indices=tpos)
    nisa.tensor_copy(dst=ext2[0:_P_MAX, top : top + k8], src=run_v, engine=nisa.engine.gpsimd)
    nisa.tensor_copy(dst=ids2[0:_P_MAX, top : top + k8], src=run_i, engine=nisa.engine.gpsimd)
    ext = top + k8
    for r in range(k8 // 8):
        nisa.max8(dst=run_v[0:_P_MAX, r * 8 : (r + 1) * 8], src=ext2[0:_P_MAX, 0:ext])
        nisa.nc_match_replace8(
            dst=ext2[0:_P_MAX, 0:ext],
            data=ext2[0:_P_MAX, 0:ext],
            vals=run_v[0:_P_MAX, r * 8 : (r + 1) * 8],
            imm=_NEG,
            dst_idx=pos[0:_P_MAX, r * 8 : (r + 1) * 8],
        )
    nisa.nc_n_gather(dst=run_i, data=ids2[0:_P_MAX, 0:ext], indices=pos)
    nisa.scalar_tensor_tensor(
        dst=dirty, data=v16, op0=nl.greater, operand0=run_v[0:_P_MAX, k - 1 : k], op1=nl.maximum, operand1=dirty
    )


def _sparse_tau(
    run_v: nl.NkiTensor,
    q_norm: nl.NkiTensor,
    qpad: nl.NkiTensor,
    qpm4: nl.NkiTensor,
    stat: list[nl.NkiTensor],
    plan: _KnnPlan,
    sp: _KnnSparsePlan,
    k: int,
    t_lo: int,
    t_hi: int,
    tmp: list[nl.NkiTensor],
):
    """
    Threshold rows of the segment's query tiles [t_lo, t_hi) (at most sp.group) from their running k-th scores tau:
    the sp.tau_rows bf16 parts of m - tau, m = sp.margin * (2 |q|^2 - tau) (a bound on the rounding of the parts and
    of the flag sums; 2 |q|^2 - tau = |q|^2 + d_k^2 >= 0), into every copy of the replicated query rows qpm4, then
    the tiles' rows transposed again into the flag pass's moving rows stat. qpad (-1e30 on the padding query slots)
    keeps the padding queries from flagging points (a padding query at the point mean ties with every point of a
    sphere).
    """
    k8 = plan.k8
    R = plan.rows
    n = t_hi - t_lo
    n_tiles = run_v.shape[1] // k8
    x, r1, r2, parts = tmp
    taus = run_v.reshape_dim(1, (n_tiles, k8)).slice(dim=1, start=t_lo, end=t_hi, step=1)
    taus = taus.slice(dim=2, start=k - 1, end=k, step=1)
    x3 = x[0:_P_MAX, 0:n].expand_dim(2)
    r13 = r1[0:_P_MAX, 0:n].expand_dim(2)
    r23 = r2[0:_P_MAX, 0:n].expand_dim(2)
    # on the vector engine with the rest (on the scalar engine it waits behind the flag pass's reductions)
    nisa.tensor_scalar(dst=r13, data=taus, op0=nl.multiply, operand0=-(1.0 + sp.margin), engine=nisa.engine.vector)
    nisa.scalar_tensor_tensor(
        dst=x[0:_P_MAX, 0:n],
        data=q_norm[0:_P_MAX, t_lo:t_hi],
        op0=nl.multiply,
        operand0=2.0 * sp.margin,
        op1=nl.add,
        operand1=r1[0:_P_MAX, 0:n],
    )
    nisa.tensor_tensor(dst=x[0:_P_MAX, 0:n], data1=x[0:_P_MAX, 0:n], data2=qpad[0:_P_MAX, t_lo:t_hi], op=nl.add)
    p3 = parts[0:_P_MAX, 0 : sp.group * sp.tau_rows].reshape_dim(1, (sp.group, sp.tau_rows))
    p3 = p3.slice(dim=1, start=0, end=n, step=1)
    c0 = p3.slice(dim=2, start=0, end=1, step=1)
    nisa.tensor_copy(dst=c0, src=x3, engine=nisa.engine.vector)
    if sp.tau_rows > 1:
        c1 = p3.slice(dim=2, start=1, end=2, step=1)
        c2 = p3.slice(dim=2, start=2, end=3, step=1)
        nisa.tensor_tensor(dst=r13, data1=x3, data2=c0, op=nl.subtract)
        nisa.tensor_copy(dst=c1, src=r13, engine=nisa.engine.vector)
        nisa.tensor_tensor(dst=r23, data1=r13, data2=c1, op=nl.subtract)
        nisa.tensor_copy(dst=c2, src=r23, engine=nisa.engine.vector)
    # one copy onto every PE row tile (one copy per row tile took 0.5 us each; on GpSimd it waits behind the gathers)
    q4 = qpm4.reshape_dim(1, (n_tiles, sp.n_rt, sp.tile_rows)).slice(dim=1, start=t_lo, end=t_hi, step=1)
    nisa.tensor_copy(
        dst=q4.slice(dim=3, start=R, end=R + sp.tau_rows, step=1),
        src=p3.expand_dim(2).broadcast(2, sp.n_rt),
        engine=nisa.engine.vector,
    )
    ps = nl.ndarray((_P_MAX, _TRANSPOSES_PER_PSUM * _P_MAX), dtype=nl.bfloat16, buffer=nl.psum)
    for i in range(n):
        t = t_lo + i
        nisa.nc_transpose(
            dst=ps[0:_P_MAX, i * _P_MAX : (i + 1) * _P_MAX],
            data=qpm4[0:_P_MAX, t * _P_MAX : (t + 1) * _P_MAX],
            engine=nisa.engine.tensor,
        )
    nisa.tensor_copy(
        dst=stat[0][0:_P_MAX, t_lo * _P_MAX : t_hi * _P_MAX],
        src=ps[0:_P_MAX, 0 : n * _P_MAX],
        engine=nisa.engine.scalar,
    )


def _sparse_group_scores(
    stat_rep: nl.NkiTensor,
    urows: nl.NkiTensor,
    cand_set: nl.NkiTensor,
    g: int,
    n_tiles: int,
    ps: nl.NkiTensor,
    tiles: list[tuple],
    run_v: nl.NkiTensor,
    run_i: nl.NkiTensor,
    plan: _KnnPlan,
    sp: _KnnSparsePlan,
):
    """_sparse_scores of every tile of query group g."""
    k8 = plan.k8
    for j in range(min(sp.group, n_tiles - g * sp.group)):
        t = g * sp.group + j
        _sparse_scores(
            stat_rep,
            t * _P_MAX,
            urows,
            cand_set,
            j,
            ps,
            tiles[j][0],
            run_v[0:_P_MAX, t * k8 : (t + 1) * k8],
            run_i[0:_P_MAX, t * k8 : (t + 1) * k8],
            plan,
            sp,
        )


def _sparse_group_select(
    cand_set: nl.NkiTensor,
    g: int,
    n_tiles: int,
    tiles: list[tuple],
    run_v: nl.NkiTensor,
    run_i: nl.NkiTensor,
    dirty: nl.NkiTensor,
    k: int,
    plan: _KnnPlan,
    sp: _KnnSparsePlan,
):
    """_sparse_select of every tile of query group g."""
    k8 = plan.k8
    gn = min(sp.group, n_tiles - g * sp.group)
    for j in range(gn):
        t = g * sp.group + j
        _sparse_select(
            cand_set,
            j,
            gn,
            tiles[j],
            run_v[0:_P_MAX, t * k8 : (t + 1) * k8],
            run_i[0:_P_MAX, t * k8 : (t + 1) * k8],
            dirty,
            k,
            plan,
            sp,
        )


def _sparse_block(splan: _KnnStreamPlan, seg: tuple, bufs: tuple, sseg: tuple):
    """
    One full block as a threshold-union block (once few points of a block beat any query's k-th score).
    Per group of sp.group query tiles: a flag pass marks the block's points that score above the running k-th score
    (less a margin) of at least one query of the group (A, _sparse_flags), the flagged points are compacted into
    sp.slots slots and their rows gathered once for the group (B, _sparse_slots), each tile merges the scores of the
    slot points into its running results (C, _sparse_scores then _sparse_select), and the group's threshold rows
    follow the new k-th scores (T, _sparse_tau, read by the next block's flag pass). The groups are software
    pipelined: step s issues T(s - 3), the scores of C(s - 2), A(s), B(s - 1) and the selections of C(s - 2), so
    every engine finds independent work while the chain of one group runs. A block with more flagged points than
    the slots hold marks dirty (the segment then streams again in full).
    Program order per step: B(s - 1) first (its inputs are ready, and its short dependent chain across the engines
    then overlaps the rest of the step), the scores of C(s - 2), T(s - 3), A(s), then the selections of C(s - 2).
    One-tile groups (shorter steps) pipeline one step deeper, B split at the slot rows gather (B2, the long GpSimd
    gather): A(s), the scores of C(s - 3), B2(s - 2), B1(s - 1), T(s - 4), the selections of C(s - 3)
    (_SPARSE_ORDER1); each in-order engine queue then rarely waits for an input another engine produces in the same
    step (measured: 1209 -> 863 us per block of 40 tiles, k = 50).
    """
    points, batch, N, D, center, stat, rows_hbm = seg
    run_v, run_i, blk_i, blk_f = bufs[8], bufs[9], bufs[10], bufs[11]
    consts, sbufs, stat_rep, qpm4, q_norm, dirty, k, tau_tmp, junk, junk_t, cid_bias, qpad = sseg
    double, single, tiles = sbufs
    plan = splan.tile
    sp = splan.sparse
    k8 = plan.k8
    n_tiles = run_v.shape[1] // k8
    n_groups = div_ceil(n_tiles, sp.group)
    mov4 = _sparse_mov(points, batch, N, D, plan, sp, center, blk_i, consts[6])
    # PSUM tiles of a device loop live inside its body
    flag_ps = []
    for _ in range(_FLAG_PSUM_BUFS):
        flag_ps.append(nl.ndarray((_P_MAX, _PSUM_COLS), dtype=nl.float32, buffer=nl.psum))
    slot_ps = nl.ndarray((_P_MAX, _PSUM_COLS), dtype=nl.float32, buffer=nl.psum)
    score_ps = nl.ndarray((_P_MAX, _PSUM_COLS), dtype=nl.float32, buffer=nl.psum)
    nisa.tensor_scalar(dst=cid_bias, data=blk_f, op0=nl.add, operand0=-1.0)
    flags_l, urows_l, cand_l = double
    gidx_l = single[9]
    n_cs = len(cand_l)
    n_gi = len(gidx_l)
    deep = sp.group == 1
    lag_t = 3
    if deep:
        lag_t = 4
    for s in range(n_groups + lag_t):
        if deep:
            # A(s), B1(s - 1), B2(s - 2), C(s - 3), T(s - 4) in the order of _SPARSE_ORDER1
            for stage in _SPARSE_ORDER1:
                if stage == "A" and s < n_groups:
                    _sparse_flags(mov4, stat, plan, sp, s * _P_MAX, _P_MAX, flag_ps, flags_l[s % 2], junk)
                g = s - 1
                if stage == "B1" and g >= 0 and g < n_groups:
                    _sparse_slot_ids(
                        flags_l[g % 2],
                        cand_l[g % n_cs],
                        gidx_l[g % n_gi],
                        single,
                        consts,
                        plan,
                        sp,
                        slot_ps,
                        cid_bias,
                        dirty,
                        junk_t,
                    )
                g = s - 2
                if stage == "B2" and g >= 0 and g < n_groups:
                    _sparse_slot_rows(urows_l[g % 2], gidx_l[g % n_gi], single, mov4, sp)
                g = s - 3
                if stage == "Cs" and g >= 0 and g < n_groups:
                    _sparse_group_scores(
                        stat_rep, urows_l[g % 2], cand_l[g % n_cs], g, n_tiles, score_ps, tiles, run_v, run_i, plan, sp
                    )
                if stage == "Csel" and g >= 0 and g < n_groups:
                    _sparse_group_select(cand_l[g % n_cs], g, n_tiles, tiles, run_v, run_i, dirty, k, plan, sp)
                g = s - 4
                if stage == "T" and g >= 0 and g < n_groups:
                    _sparse_tau(run_v, q_norm, qpad, qpm4, stat, plan, sp, k, g, g + 1, tau_tmp)
        else:
            # B(s - 1), the scores of C(s - 2), T(s - 3), A(s), the selections of C(s - 2)
            g = s - 1
            if g >= 0 and g < n_groups:
                _sparse_slots(
                    flags_l[g % 2],
                    urows_l[g % 2],
                    cand_l[g % n_cs],
                    gidx_l[g % n_gi],
                    single,
                    consts,
                    mov4,
                    plan,
                    sp,
                    slot_ps,
                    cid_bias,
                    dirty,
                    junk_t,
                )
            g = s - 2
            if g >= 0 and g < n_groups:
                _sparse_group_scores(
                    stat_rep, urows_l[g % 2], cand_l[g % n_cs], g, n_tiles, score_ps, tiles, run_v, run_i, plan, sp
                )
            g = s - 3
            if g >= 0 and g < n_groups:
                _sparse_tau(
                    run_v,
                    q_norm,
                    qpad,
                    qpm4,
                    stat,
                    plan,
                    sp,
                    k,
                    g * sp.group,
                    min(n_tiles, (g + 1) * sp.group),
                    tau_tmp,
                )
            g = s
            if g < n_groups:
                gt0 = g * sp.group
                gn = min(sp.group, n_tiles - gt0)
                _sparse_flags(mov4, stat, plan, sp, gt0 * _P_MAX, gn * _P_MAX, flag_ps, flags_l[g % 2], junk)
            g = s - 2
            if g >= 0 and g < n_groups:
                _sparse_group_select(cand_l[g % n_cs], g, n_tiles, tiles, run_v, run_i, dirty, k, plan, sp)
    nisa.tensor_scalar(dst=blk_i, data=blk_i, op0=nl.add, operand0=plan.n_pad)
    nisa.tensor_scalar(dst=blk_f, data=blk_f, op0=nl.add, operand0=float(plan.n_pad))


def _validate_knn_inputs(queries: nl.NkiTensor, points: nl.NkiTensor, k: int):
    """Validate shapes, dtypes and k of knn_points."""
    kernel_assert(nisa.get_nc_version() == nisa.nc_version.gen3, "knn_points supports trn2 (NeuronCore-v3) only")
    kernel_assert(len(queries.shape) == 3, f"queries must be [B, M, D], got {queries.shape}")
    kernel_assert(len(points.shape) == 3, f"points must be [B, N, D], got {points.shape}")
    B, M, D = queries.shape
    kernel_assert(
        points.shape[0] == B and points.shape[2] == D,
        f"points must be [B, N, D] with the B and D of queries, got points {points.shape}, queries {queries.shape}",
    )
    N = points.shape[1]
    kernel_assert(
        1 <= N and N <= _MAX_STREAM_POINTS, f"knn_points supports 1-{_MAX_STREAM_POINTS} points per batch, got {N}"
    )
    kernel_assert(1 <= M and M <= _MAX_QUERIES, f"knn_points supports 1-{_MAX_QUERIES} queries per batch, got {M}")
    kernel_assert(1 <= k and k <= _MAX_K and k <= N, f"k must be in [1, min(N, {_MAX_K})], got k = {k}, N = {N}")
    kernel_assert(
        queries.dtype == nl.float32 or queries.dtype == nl.bfloat16 or queries.dtype == nl.float16,
        f"queries dtype must be float32, bfloat16 or float16, got {queries.dtype}",
    )
    kernel_assert(
        points.dtype == queries.dtype, f"points dtype {points.dtype} must match queries dtype {queries.dtype}"
    )


def _cand_offsets(plan: _KnnPlan):
    """jrow[q, i * b + j] = j (fp32): the column offsets inside a bin, for the candidate columns bin * b + j."""
    j_i = nl.ndarray((_P_MAX, plan.n_cand), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(
        dst=j_i.reshape_dim(1, (plan.n_sel, plan.bin_size)),
        pattern=[[0, plan.n_sel], [1, plan.bin_size]],
        offset=0,
        channel_multiplier=0,
    )
    jrow = nl.ndarray((_P_MAX, plan.n_cand), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=jrow, src=j_i, engine=nisa.engine.vector)
    return jrow


def _split_bf16(src: nl.NkiTensor, width: int):
    """Three bf16 tiles whose sum is the fp32 tile src[0:128, 0:width] to within 2^-24 relative."""
    parts = []
    rest = src
    for i in range(3):
        part = nl.ndarray((_P_MAX, width), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=part, src=rest[0:_P_MAX, 0:width], engine=nisa.engine.vector)
        parts.append(part)
        if i < 2:
            nxt = nl.ndarray((_P_MAX, width), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=nxt, data1=rest[0:_P_MAX, 0:width], data2=part, op=nl.subtract)
            rest = nxt
    return parts


def _sum_squares(x: nl.NkiTensor, n_items: int, D: int):
    """norm[p, t] = sum over d of x[p, t * D + d]^2 (fp32)."""
    sq = nl.ndarray((_P_MAX, n_items * D), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=sq, data1=x[0:_P_MAX, 0 : n_items * D], data2=x[0:_P_MAX, 0 : n_items * D], op=nl.multiply)
    norm = nl.ndarray((_P_MAX, n_items), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=norm, op=nl.add, data=sq.reshape_dim(1, (n_items, D)), axis=2)
    return norm


def _halving_sum(part: nl.NkiTensor, T: int, D: int):
    """part[p, 0:D] = sum over t of part[p, t * D : (t + 1) * D] (fp32, in place): halving adds over the T blocks."""
    n = T
    while n > 1:
        h = n // 2
        nisa.tensor_tensor(
            dst=part[0:_P_MAX, 0 : h * D],
            data1=part[0:_P_MAX, 0 : h * D],
            data2=part[0:_P_MAX, (n - h) * D : n * D],
            op=nl.add,
        )
        n = n - h


def _partition_mean(part: nl.NkiTensor, D: int, N: int, ones: nl.NkiTensor):
    """center[q, d] = sum over the partitions p of part[p, d], divided by N, on every partition (ones matmul)."""
    center = nl.ndarray((_P_MAX, D), dtype=nl.float32, buffer=nl.sbuf)
    for c0 in range(0, D, _PSUM_COLS):
        cw = min(_PSUM_COLS, D - c0)
        ps = nl.ndarray((_P_MAX, _PSUM_COLS), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=ps[0:_P_MAX, 0:cw], stationary=ones, moving=part[0:_P_MAX, c0 : c0 + cw])
        nisa.tensor_scalar(
            dst=center[0:_P_MAX, c0 : c0 + cw], data=ps[0:_P_MAX, 0:cw], op0=nl.multiply, operand0=1.0 / N
        )
    return center


def _batch_center(x: nl.NkiTensor, T: int, D: int, N: int, ones: nl.NkiTensor):
    """center[q, d] = mean over the N points of coordinate d (fp32), on every partition: a halving sum over the
    point blocks, then a ones matmul over the partitions."""
    part = nl.ndarray((_P_MAX, T * D), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=part, src=x[0:_P_MAX, 0 : T * D], engine=nisa.engine.vector)
    _halving_sum(part, T, D)
    return _partition_mean(part, D, N, ones)


def _center_rows(x: nl.NkiTensor, n_items: int, D: int, center: nl.NkiTensor):
    """x[p, t * D + d] - center[p, d] (fp32): exact for coordinates near the center (Sterbenz), so the
    |q|^2 + |p|^2 - 2 q.p expansion keeps its accuracy far from the origin."""
    xc = nl.ndarray((_P_MAX, n_items * D), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(
        dst=xc.reshape_dim(1, (n_items, D)),
        data1=x[0:_P_MAX, 0 : n_items * D].reshape_dim(1, (n_items, D)),
        data2=center.expand_dim(1).broadcast(1, n_items),
        op=nl.subtract,
    )
    return xc


def _load_points(x: nl.NkiTensor, points: nl.NkiTensor, first: int, count: int, D: int):
    """x[p, t * D + d] = points (flattened over batch and point) [first + t * 128 + p, d] for the count points;
    the rest of x is left as it is."""
    full, rem = divmod(count, _P_MAX)
    if full > 0:
        nisa.dma_copy(
            dst=x[0:_P_MAX, 0 : full * D].reshape_dim(1, (full, D)),
            src=points.ap(pattern=[[D, _P_MAX], [_P_MAX * D, full], [1, D]], offset=first * D),
        )
    if rem > 0:
        nisa.dma_copy(
            dst=x[0:rem, full * D : (full + 1) * D],
            src=points.ap(pattern=[[D, rem], [1, D]], offset=(first + full * _P_MAX) * D),
        )


def _coord_rows(
    x: nl.NkiTensor, norm: nl.NkiTensor, T: int, D: int, plan: _KnnPlan, R: int | None = None, ones: int = _TAU_ROWS
):
    """
    rows[p, t * R + r] = contraction row r of the point in block t, partition p, from its centered coordinates x and
    its |p|^2 norm: (split) the bf16 parts x1, x2, x1, x3, x2, x1 of each coordinate d on rows 6d .. 6d + 5 (paired
    with the query parts y1, y1, y2, y1, y2, y3) and the three bf16 parts of the norm on rows 6D .. 6D + 2, or (fp32)
    the coordinates, then the norm. R (default plan.rows): rows per point; with R > plan.rows (threshold-union
    blocks) the `ones` threshold rows after the score rows are 1.0 and any rows after them 0. Returns the rows and
    their dtype.
    """
    if R is None:
        R = plan.rows
    dt = nl.bfloat16 if plan.split else nl.float32
    rows = nl.ndarray((_P_MAX, T * R), dtype=dt, buffer=nl.sbuf)
    rows3 = rows.reshape_dim(1, (T, R))
    if R > plan.rows:
        r1 = plan.rows + ones
        nisa.memset(dst=rows3.slice(dim=2, start=plan.rows, end=r1, step=1), value=1.0)
        if R > r1:
            nisa.memset(dst=rows3.slice(dim=2, start=r1, end=R, step=1), value=0.0)
    if plan.split:
        x1, x2, x3 = _split_bf16(x, T * D)
        n1, n2, n3 = _split_bf16(norm, T)
        coord_parts = [x1, x2, x1, x3, x2, x1]
        for j in range(6):
            nisa.tensor_copy(
                dst=rows3.slice(dim=2, start=j, end=j + 6 * (D - 1) + 1, step=6),
                src=coord_parts[j].reshape_dim(1, (T, D)),
                engine=nisa.engine.vector,
            )
        norm_parts = [n1, n2, n3]
        for i in range(3):
            nisa.tensor_copy(
                dst=rows3.slice(dim=2, start=6 * D + i, end=6 * D + i + 1, step=1),
                src=norm_parts[i].expand_dim(2),
                engine=nisa.engine.vector,
            )
    else:
        nisa.tensor_copy(
            dst=rows3.slice(dim=2, start=0, end=D, step=1), src=x.reshape_dim(1, (T, D)), engine=nisa.engine.vector
        )
        nisa.tensor_copy(
            dst=rows3.slice(dim=2, start=D, end=D + 1, step=1), src=norm.expand_dim(2), engine=nisa.engine.vector
        )
    return rows, dt


def _masked_norm(norm: nl.NkiTensor, T: int, lo: int, hi: int):
    """norm + 1e38 for the block positions t * 128 + p outside [lo, hi) (padding, or points seen already), so their
    scores sit near -1e38, below every real score."""
    index_i = nl.ndarray((_P_MAX, T), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=index_i, pattern=[[_P_MAX, T]], offset=0, channel_multiplier=1)
    index_f = nl.ndarray((_P_MAX, T), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=index_f, src=index_i, engine=nisa.engine.vector)
    pad = nl.ndarray((_P_MAX, T), dtype=nl.float32, buffer=nl.sbuf)
    if lo > 0:
        nisa.tensor_scalar(dst=pad, data=index_f, op0=nl.less, operand0=float(lo))
    else:
        nisa.tensor_scalar(dst=pad, data=index_f, op0=nl.greater_equal, operand0=float(hi))
    padded = nl.ndarray((_P_MAX, T), dtype=nl.float32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=padded, data=pad, op0=nl.multiply, operand0=_PAD_NORM, op1=nl.add, operand1=norm)
    return padded


def _point_rows(points: nl.NkiTensor, batch: int, N: int, D: int, plan: _KnnPlan, ones: nl.NkiTensor):
    """
    The moving operands: mov[rb][r, n] = row rb * 128 + r of point n, in coordinates relative to the batch's point
    mean (and |p|^2 = 1e38 for the padding points n >= N); also returns that mean. Points load point-major
    (tile[p, t * D + d] = points[batch, t * 128 + p, d]), so the transposes of the 128-point blocks put the columns
    in point order.
    """
    T = plan.t_points
    x_raw = nl.ndarray((_P_MAX, T * D), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=x_raw, value=0.0)
    _load_points(x_raw, points, batch * N, N, D)
    center = _batch_center(x_raw, T, D, N, ones)
    x = _center_rows(x_raw, T, D, center)
    norm = _sum_squares(x, T, D)
    if N % _P_MAX > 0:
        norm = _masked_norm(norm, T, 0, N)
    rows, dt = _coord_rows(x, norm, T, D, plan)
    return _transpose_rows(rows, plan.rows, dt, plan, 0, T), center


def _block_rows(
    points: nl.NkiTensor,
    batch: int,
    N: int,
    D: int,
    plan: _KnnPlan,
    center: nl.NkiTensor,
    start_sb: nl.NkiTensor | None,
    start: int,
    skip: int,
):
    """
    The moving operands of one streamed block of plan.n_pad points, relative to center: points [s, s + n_pad) of the
    batch, with s the device counter start_sb (full blocks) or the static start (the tail block, whose first skip
    points the full blocks already covered: they are masked like padding).
    """
    T = plan.t_points
    x_raw = nl.ndarray((_P_MAX, T * D), dtype=nl.float32, buffer=nl.sbuf)
    pattern = [[D, _P_MAX], [_P_MAX * D, T], [1, D]]
    if start_sb is None:
        src = points.ap(pattern=pattern, offset=(batch * N + start) * D)
    else:
        # the device counter indexes the point axis of a [B * N, D] view (rows of D elements)
        src = _point_table(points).ap(pattern=pattern, offset=batch * N * D, scalar_offset=start_sb, indirect_dim=0)
    nisa.dma_copy(dst=x_raw.reshape_dim(1, (T, D)), src=src)
    x = _center_rows(x_raw, T, D, center)
    norm = _sum_squares(x, T, D)
    if skip > 0:
        norm = _masked_norm(norm, T, skip, plan.n_pad)
    rows, dt = _coord_rows(x, norm, T, D, plan)
    return _transpose_rows(rows, plan.rows, dt, plan, 0, T)


def _precompute_rows(
    points: nl.NkiTensor, batch: int, N: int, D: int, splan: _KnnStreamPlan, center: nl.NkiTensor, blk_i: nl.NkiTensor
):
    """
    The moving operands of every streamed block of the batch, built once into an HBM scratch
    [n_row_blocks * 128, blocks * n_pad] (block j in columns [j * n_pad, (j + 1) * n_pad), the tail block last, its
    skipped points masked): segments then load them instead of rebuilding them.
    """
    plan = splan.tile
    nb = plan.n_pad
    n_blocks = splan.n_full
    if splan.tail_start >= 0:
        n_blocks = n_blocks + 1
    dt = nl.bfloat16 if plan.split else nl.float32
    rows_hbm = nl.ndarray((plan.n_row_blocks * _P_MAX, n_blocks * nb), dtype=dt, buffer=nl.private_hbm)
    nisa.memset(dst=blk_i, value=0)

    def build(_):
        mov = _block_rows(points, batch, N, D, plan, center, blk_i, 0, 0)
        _store_rows(rows_hbm, mov, plan, blk_i, 0)
        nisa.tensor_scalar(dst=blk_i, data=blk_i, op0=nl.add, operand0=nb)

    nl.fori_loop(0, splan.n_full, build)
    if splan.tail_start >= 0:
        mov = _block_rows(points, batch, N, D, plan, center, None, splan.tail_start, splan.tail_skip)
        _store_rows(rows_hbm, mov, plan, None, splan.n_full * nb)
    return rows_hbm


def _rows_ap(rows_hbm: nl.NkiTensor, plan: _KnnPlan, rb: int, col_sb: nl.NkiTensor | None, col0: int):
    """Row block rb of one block's columns in the scratch: columns [s, s + n_pad), s = the device counter col_sb
    (indirect on the column axis) or the static col0."""
    cols = rows_hbm.shape[1]
    rr = min(_P_MAX, plan.rows - rb * _P_MAX)
    pattern = [[cols, rr], [1, plan.n_pad]]
    if col_sb is None:
        return rows_hbm.ap(pattern=pattern, offset=rb * _P_MAX * cols + col0)
    return rows_hbm.ap(pattern=pattern, offset=rb * _P_MAX * cols, scalar_offset=col_sb, indirect_dim=1)


def _store_rows(
    rows_hbm: nl.NkiTensor, mov: list[nl.NkiTensor], plan: _KnnPlan, col_sb: nl.NkiTensor | None, col0: int
):
    """Store one block's moving operands into the scratch (see _rows_ap)."""
    for rb in range(plan.n_row_blocks):
        rr = min(_P_MAX, plan.rows - rb * _P_MAX)
        nisa.dma_copy(dst=_rows_ap(rows_hbm, plan, rb, col_sb, col0), src=mov[rb][0:rr, 0 : plan.n_pad])


def _load_rows(rows_hbm: nl.NkiTensor, plan: _KnnPlan, col_sb: nl.NkiTensor | None, col0: int):
    """Load one block's moving operands from the scratch (see _rows_ap)."""
    dt = nl.bfloat16 if plan.split else nl.float32
    mov = []
    for rb in range(plan.n_row_blocks):
        rr = min(_P_MAX, plan.rows - rb * _P_MAX)
        m = nl.ndarray((_P_MAX, plan.n_pad), dtype=dt, buffer=nl.sbuf)
        nisa.dma_copy(dst=m[0:rr, 0 : plan.n_pad], src=_rows_ap(rows_hbm, plan, rb, col_sb, col0))
        mov.append(m)
    return mov


def _point_table(points: nl.NkiTensor):
    """points [B, N, D] viewed as [B * N, D], so that a device counter can index the point axis (indirect dim 0)."""
    return points.reshape((points.shape[0] * points.shape[1], points.shape[2]))


def _stream_center(
    points: nl.NkiTensor, batch: int, N: int, D: int, splan: _KnnStreamPlan, ones: nl.NkiTensor, blk_i: nl.NkiTensor
):
    """The batch's point mean on every partition (see _batch_center), summed block by block: a device loop over the
    full blocks, then the remaining points."""
    plan = splan.tile
    T = plan.t_points
    nb = plan.n_pad
    acc = nl.ndarray((_P_MAX, D), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=acc, value=0.0)
    nisa.memset(dst=blk_i, value=0)

    def block_sum(_):
        x = nl.ndarray((_P_MAX, T * D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=x.reshape_dim(1, (T, D)),
            src=_point_table(points).ap(
                pattern=[[D, _P_MAX], [_P_MAX * D, T], [1, D]],
                offset=batch * N * D,
                scalar_offset=blk_i,
                indirect_dim=0,
            ),
        )
        _halving_sum(x, T, D)
        nisa.tensor_tensor(dst=acc, data1=acc, data2=x[0:_P_MAX, 0:D], op=nl.add)
        nisa.tensor_scalar(dst=blk_i, data=blk_i, op0=nl.add, operand0=nb)

    nl.fori_loop(0, splan.n_full, block_sum)
    rest = N - splan.n_full * nb
    if rest > 0:
        t_rest = div_ceil(rest, _P_MAX)
        x = nl.ndarray((_P_MAX, t_rest * D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=x, value=0.0)
        _load_points(x, points, batch * N + splan.n_full * nb, rest, D)
        _halving_sum(x, t_rest, D)
        nisa.tensor_tensor(dst=acc, data1=acc, data2=x[0:_P_MAX, 0:D], op=nl.add)
    return _partition_mean(acc, D, N, ones)


def _query_rows(
    queries: nl.NkiTensor,
    batch: int,
    M: int,
    D: int,
    plan: _KnnPlan,
    t0: int,
    t1: int,
    center: nl.NkiTensor,
    R: int | None = None,
    transpose: bool = True,
):
    """
    The stationary operands of query tiles [t0, t1) and their norms, in coordinates relative to center (the batch's
    point mean). Queries are laid out blockwise (partition p holds the contiguous queries p * T + t, T = t_queries),
    so query tile t is the strided set {p * T + t}, and each partition loads its queries of tiles [t0, t1) in one run.
    stat[rb][r, (t - t0) * 128 + p] = row rb * 128 + r of query p * T + t: twice its coordinate parts (y1, y1, y2,
    y1, y2, y3 per coordinate), then -1 for each norm part; q_norm[p, t - t0] = |query p * T + t - center|^2.
    R (threshold-union blocks): rows per query; the threshold rows plan.rows .. R - 1 start at 0 (see _sparse_tau).
    Also returns the point-major rows [128, n * R] that the transposes read; transpose = False skips the transposes
    (stat is then None).
    """
    T = plan.t_queries
    n = t1 - t0
    if R is None:
        R = plan.rows
    y_raw = nl.ndarray((_P_MAX, n * D), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=y_raw, value=0.0)
    full, rem = divmod(M, T)
    if full > 0:
        nisa.dma_copy(
            dst=y_raw[0:full, 0 : n * D],
            src=queries.ap(pattern=[[T * D, full], [1, n * D]], offset=(batch * M + t0) * D),
        )
    if rem > t0:
        n_r = min(t1, rem) - t0
        nisa.dma_copy(
            dst=y_raw[full : full + 1, 0 : n_r * D],
            src=queries.ap(pattern=[[T * D, 1], [1, n_r * D]], offset=(batch * M + full * T + t0) * D),
        )
    y = _center_rows(y_raw, n, D, center)
    q_norm = _sum_squares(y, n, D)
    y2 = nl.ndarray((_P_MAX, n * D), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=y2, data=y, op0=nl.multiply, operand0=2.0)
    dt = nl.bfloat16 if plan.split else nl.float32
    rows = nl.ndarray((_P_MAX, n * R), dtype=dt, buffer=nl.sbuf)
    rows3 = rows.reshape_dim(1, (n, R))
    if plan.split:
        y1, y2p, y3 = _split_bf16(y2, n * D)
        coord_parts = [y1, y1, y2p, y1, y2p, y3]
        for j in range(6):
            nisa.tensor_copy(
                dst=rows3.slice(dim=2, start=j, end=j + 6 * (D - 1) + 1, step=6),
                src=coord_parts[j].reshape_dim(1, (n, D)),
                engine=nisa.engine.vector,
            )
        nisa.memset(dst=rows3.slice(dim=2, start=6 * D, end=6 * D + 3, step=1), value=-1.0)
    else:
        nisa.tensor_copy(
            dst=rows3.slice(dim=2, start=0, end=D, step=1), src=y2.reshape_dim(1, (n, D)), engine=nisa.engine.vector
        )
        nisa.memset(dst=rows3.slice(dim=2, start=D, end=D + 1, step=1), value=-1.0)
    if R > plan.rows:
        nisa.memset(dst=rows3.slice(dim=2, start=plan.rows, end=R, step=1), value=0.0)
    if not transpose:
        return None, q_norm, rows
    return _transpose_rows(rows, R, dt, plan, 0, n), q_norm, rows


def _transpose_rows(rows: nl.NkiTensor, R: int, dt: nki.dtype, plan: _KnnPlan, t0: int, t1: int):
    """out[rb][r, (t - t0) * 128 + p] = rows[p, t * R + rb * 128 + r] for t in [t0, t1): TensorE transposes."""
    outs = []
    n = t1 - t0
    for rb in range(plan.n_row_blocks):
        r0 = rb * _P_MAX
        rr = min(_P_MAX, R - r0)
        out = nl.ndarray((_P_MAX, n * _P_MAX), dtype=dt, buffer=nl.sbuf)
        for g in range(div_ceil(n, _TRANSPOSES_PER_PSUM)):
            ga = g * _TRANSPOSES_PER_PSUM
            gn = min(_TRANSPOSES_PER_PSUM, n - ga)
            ps = nl.ndarray((_P_MAX, _TRANSPOSES_PER_PSUM * _P_MAX), dtype=dt, buffer=nl.psum)
            for i in range(gn):
                t = t0 + ga + i
                nisa.nc_transpose(
                    dst=ps[0:rr, i * _P_MAX : (i + 1) * _P_MAX],
                    data=rows[0:_P_MAX, t * R + r0 : t * R + r0 + rr],
                    engine=nisa.engine.tensor,
                )
            nisa.tensor_copy(
                dst=out[0:rr, ga * _P_MAX : (ga + gn) * _P_MAX],
                src=ps[0:rr, 0 : gn * _P_MAX],
                engine=nisa.engine.scalar,
            )
        outs.append(out)
    return outs


def _tile_candidates(
    stat: list[nl.NkiTensor],
    col0: int,
    mov: list[nl.NkiTensor],
    plan: _KnnPlan,
    jrow: nl.NkiTensor,
    ps_bufs: list[nl.NkiTensor],
    chunk0: int,
    sc: nl.NkiTensor,
    bmax: nl.NkiTensor,
    bsel: nl.NkiTensor,
    v8: nl.NkiTensor,
    cand: nl.NkiTensor,
    cs: nl.NkiTensor,
    vnext: nl.NkiTensor | None = None,
):
    """
    First stage of one 128-query tile: the scores (sc), their bin maxima, the n_sel bins with the largest maxima,
    the columns of their points (cand[:, 0:n_cand], int32) and the scores of those points (cs[:, 0:n_cand]). The
    score chunks rotate through ps_bufs from position chunk0. vnext (optional, [128, 1]): the largest maximum of the
    bins not selected.
    """
    n_pad = plan.n_pad
    b = plan.bin_size
    n_bins = plan.n_bins
    for c in range(plan.chunks):
        c0 = c * _PSUM_COLS
        cw = min(_PSUM_COLS, n_pad - c0)
        ps = ps_bufs[(chunk0 + c) % _SCORE_PSUM_BUFS]
        for rb in range(plan.n_row_blocks):
            rr = min(_P_MAX, plan.rows - rb * _P_MAX)
            nisa.nc_matmul(
                dst=ps[0:_P_MAX, 0:cw],
                stationary=stat[rb][0:rr, col0 : col0 + _P_MAX],
                moving=mov[rb][0:rr, c0 : c0 + cw],
                accumulate=(rb > 0),
            )
        nisa.tensor_reduce(
            dst=bmax[0:_P_MAX, c0 // b : (c0 + cw) // b],
            op=nl.maximum,
            data=ps[0:_P_MAX, 0:cw].reshape_dim(1, (cw // b, b)),
            axis=2,
        )
        nisa.tensor_copy(dst=sc[0:_P_MAX, c0 : c0 + cw], src=ps[0:_P_MAX, 0:cw], engine=nisa.engine.scalar)
    # the bins with the largest maxima, descending (8 per round: k8 of them, the first k holding the top k scores,
    # or the _FAST_ROUNDS * 8 of a fast streamed block)
    for r in range(div_ceil(plan.n_sel, 8)):
        nisa.max8(dst=v8, src=bmax[0:_P_MAX, 0:n_bins])
        nisa.nc_match_replace8(
            dst=bmax[0:_P_MAX, 0:n_bins],
            data=bmax[0:_P_MAX, 0:n_bins],
            vals=v8,
            imm=_NEG,
            dst_idx=bsel[0:_P_MAX, r * 8 : (r + 1) * 8],
        )
    if vnext is not None:
        nisa.tensor_reduce(dst=vnext, op=nl.maximum, data=bmax[0:_P_MAX, 0:n_bins], axis=1)
    # candidate columns bin * b + j of the n_sel best bins (the vector engine reads the uint32 bins as fp32), and
    # their scores, at most _GATHER_INDICES per gather
    n_sel = plan.n_sel
    nisa.scalar_tensor_tensor(
        dst=cand[0:_P_MAX, 0 : plan.n_cand].reshape_dim(1, (n_sel, b)),
        data=bsel[0:_P_MAX, 0:n_sel].expand_dim(2).broadcast(2, b),
        op0=nl.multiply,
        operand0=float(b),
        op1=nl.add,
        operand1=jrow[0:_P_MAX, 0 : plan.n_cand].reshape_dim(1, (n_sel, b)),
    )
    cand_u = cand.view(nl.uint32)
    for g0 in range(0, plan.n_cand, _GATHER_INDICES):
        g1 = min(plan.n_cand, g0 + _GATHER_INDICES)
        nisa.nc_n_gather(dst=cs[0:_P_MAX, g0:g1], data=sc[0:_P_MAX, 0:n_pad], indices=cand_u[0:_P_MAX, g0:g1])


def _tile_select(
    cand: nl.NkiTensor,
    cs: nl.NkiTensor,
    top: nl.NkiTensor,
    pos: nl.NkiTensor,
    q_norm_col: nl.NkiTensor,
    d2_dst: nl.NkiTensor,
    id_dst: nl.NkiTensor,
    plan: _KnnPlan,
    k: int,
):
    """Second stage of one tile: the k largest candidate scores, descending, their point indices and distances."""
    for r in range(plan.k8 // 8):
        nisa.max8(dst=top[0:_P_MAX, r * 8 : (r + 1) * 8], src=cs)
        nisa.nc_match_replace8(
            dst=cs,
            data=cs,
            vals=top[0:_P_MAX, r * 8 : (r + 1) * 8],
            imm=_NEG,
            dst_idx=pos[0:_P_MAX, r * 8 : (r + 1) * 8],
        )
    nisa.nc_n_gather(dst=id_dst, data=cand, indices=pos[0:_P_MAX, 0:k])
    # squared distances |q|^2 - score, clamped at 0 (on the vector engine, in order after its rounds: on the scalar
    # engine this waits for them and can stall the next tile's PSUM evacuation)
    nisa.tensor_scalar(
        dst=d2_dst,
        data=top[0:_P_MAX, 0:k],
        op0=nl.subtract,
        operand0=q_norm_col,
        reverse0=True,
        op1=nl.maximum,
        operand1=0.0,
        engine=nisa.engine.vector,
    )


def _store_segment(out: nl.NkiTensor, seg: nl.NkiTensor, batch: int, M: int, T: int, t0: int, t1: int, k: int):
    """out[batch, p * T + t, :] = seg[p, (t - t0) * k : (t - t0 + 1) * k] for t in [t0, t1), p * T + t < M."""
    n = t1 - t0
    full, rem = divmod(M, T)
    if full > 0:
        nisa.dma_copy(
            dst=out.ap(pattern=[[T * k, full], [1, n * k]], offset=(batch * M + t0) * k), src=seg[0:full, 0 : n * k]
        )
    if rem > t0:
        n_r = min(t1, rem) - t0
        nisa.dma_copy(
            dst=out.ap(pattern=[[T * k, 1], [1, n_r * k]], offset=(batch * M + full * T + t0) * k),
            src=seg[full : full + 1, 0 : n_r * k],
        )
