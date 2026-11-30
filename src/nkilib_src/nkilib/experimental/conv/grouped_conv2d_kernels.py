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

"""
Implementation of grouped_conv2d (grouped_conv2d.py): grouped and depthwise 2D convolutions on the tensor engine
with block-diagonal banded stationaries, with whole planes and diagonal stationaries for small depthwise planes, and
with diagonal stationaries for one-row depthwise filters. depthwise_conv1d_implicit_gemm routes its calls to the
one-row path on trn2 (_grouped_1d_wins, _depthwise_conv1d_grouped_compute).
"""

from dataclasses import dataclass
from typing import Callable, Optional

import nki.isa as nisa
import nki.language as nl

from ...core.utils.allocator import sizeinbytes
from ...core.utils.common_types import ActFnType
from ...core.utils.kernel_assert import kernel_assert
from ...core.utils.kernel_helpers import (
    div_ceil,
    get_lnc_shard,
    get_nl_act_fn_from_type,
    get_verified_program_sharding_info,
)

# Filter layouts the grouped path reads: grouped_conv2d's [K_h, K_w, C_in / groups, C_out] filters, or the
# [C, 1, 1, S] one-row depthwise filters of depthwise_conv1d_implicit_gemm (only the one-row diagonal path reads those).
_FILTERS_HWIO = 0
_FILTERS_C11S = 1
# depthwise_conv1d_implicit_gemm routing (_grouped_1d_wins), from trn2 measurements of both kernels.
_GROUPED_1D_MAX_TAPS = 512  # the longest filter measured
_GROUPED_1D_MIN_CHANNELS = 128  # below, both kernels run at the launch floor
_GROUPED_1D_MIN_OUTPUTS = 16
# Depthwise whole-plane mapping (_grouped_depthwise_planes). A pass holds a plane's staging, padded and result tiles
# and taps x 128 diagonal stationaries on every partition.
_GROUPED_PLANES_MAX_PIXELS = 8192  # pixels per plane (H * W)
_GROUPED_PLANES_MAX_TAPS = 81  # filter taps (K_h * K_w)
_GROUPED_PLANES_CHUNKS_IN_FLIGHT = 4  # output-row chunks (one PSUM bank each) that share each tap's stationary load
# Whole planes against banded (_grouped_planes_cheaper). Both mappings give the same result, so this choice only
# affects speed. It is made while tracing, from the shapes alone, by estimating each mapping's time:
#   1. Each mapping is a loop whose iterations overlap on the engines (whole planes: one pass per 128 planes; banded:
#      one work item per pack, image group and row block, and one stationary build per pack).
#   2. The NeuronCores split the iterations into contiguous shares (get_lnc_shard); the mapping takes as long as its
#      busiest core.
#   3. A core takes its busiest engine's time over its share, plus the other stages of one iteration: the loop's
#      pipeline fill and drain.
#   4. An engine's time is the count of the instructions it runs times their costs below, measured on trn2 hardware
#      (profiles of both mappings, neuronx-cc 2.28).
# test_grouped_conv2d_plan.py checks the choice against both mappings' measured times (_GROUPED_PLANES_MEASURED).
_GROUPED_TENSOR_COLS_PER_US = 2400.0  # TensorE: moving columns per microsecond of a bf16 matmul (one per cycle)
_GROUPED_TENSOR_SLOWDOWN = 2.0  # TensorE ran banded matmuls and small whole-plane passes at half rate
_GROUPED_PLANES_FULL_RATE = 96  # fewest planes per pass that ran at full rate (72 ran at half rate)
_GROUPED_TENSOR_FP32_SLOWDOWN = 4.0  # an fp32 matmul against a bf16 or fp16 one
_GROUPED_INSTRUCTION_US = 0.4  # fixed cost of one GpSimd or VectorE instruction
_GROUPED_GPSIMD_ELEMENTS_PER_US = 300.0  # GpSimd: elements per partition per microsecond (band gathers, staging copies)
_GROUPED_VECTOR_ELEMENTS_PER_US = 960.0  # VectorE: elements per partition per microsecond (diagonal builds)
_GROUPED_GATHER_SOURCE_COLS = 512  # a band gather takes one instruction per this many source columns
_GROUPED_GPSIMD_DMA_US = 0.65  # one DMA of a band build's filter or bias load, which neuronx-cc issues from GpSimd
_GROUPED_ROW_DMA_US = 0.002  # one image row of a banded block, loaded or stored
_GROUPED_DMA_BYTES_PER_US = 300_000.0  # whole-plane loads and stores, per NeuronCore


@dataclass
class _GroupedBandPlan(nl.NKIObject):
    """
    Packing of one grouped convolution onto the tensor engine (see grouped_conv2d).

    A pass is one matmul per filter column over one block of rows_out output rows of groups_per_pass groups. Its contraction
    rows hold in_parts = groups_per_pass * C_in_per_group * span (input channel, input row) pairs and its stationary columns
    out_parts = groups_per_pass * C_out_per_group * rows_out (output channel, output row) pairs; n_img images sit side by side on the
    free axis.
    """

    groups_per_pass: int  # groups side by side on the partitions of one pass
    rows_out: int  # output rows of one block, per output channel
    span: int  # input rows of one block, per input channel
    in_parts: int  # groups_per_pass * C_in_per_group * span contraction rows
    out_parts: int  # groups_per_pass * C_out_per_group * rows_out stationary columns
    n_packs: int  # passes over the groups, ceil(groups / groups_per_pass)
    n_blocks: int  # row blocks over the output height
    n_img: int  # images side by side on the free axis of one pass
    n_img_groups: int  # passes over the batch, ceil(B / n_img)
    seg_in: int  # input columns per image segment (padded width, a multiple of stride_w)
    seg_out: int  # output columns per image segment, seg_in // stride_w
    tile_cols: int  # input tile columns: the segments plus the reach of the last filter column


def _plan_grouped_band(
    B: int,
    C_in_per_group: int,
    C_out_per_group: int,
    groups: int,
    H_out: int,
    W: int,
    K_h: int,
    stride_h: int,
    stride_w: int,
    pad_w: int,
    dilation_h: int,
    reach_w: int,
) -> _GroupedBandPlan:
    """
    Choose groups per pass and output rows per block with the fewest passes, then images per pass.

    A block of R output rows reads span(R) = (R - 1) * stride_h + dilation_h * (K_h - 1) + 1 input rows of every
    input channel, so the contraction rows hold groups_per_pass * C_in_per_group * span(R) <= 128 and the stationary columns
    groups_per_pass * C_out_per_group * R <= 128. Passes = ceil(groups / groups_per_pass) * ceil(H_out / R); ties keep fewer groups per pass
    (fewer setup DMAs per pass). Rows are then balanced over the blocks. Images go side by side on the free axis
    until one PSUM bank (512 output columns) is full, balanced over the image groups. pad_w is the total horizontal
    padding and reach_w = dilation_w * (K_w - 1) the columns the last filter column reaches past a segment.
    """
    pmax = nl.tile_size.pmax
    psum_cols = nl.tile_size.psum_fmax
    best_pack = 0
    best_rows = 0
    best_passes = 0
    for groups_per_pass in range(1, groups + 1):
        if groups_per_pass * C_in_per_group <= pmax and groups_per_pass * C_out_per_group <= pmax:
            rows = min(H_out, pmax // (groups_per_pass * C_out_per_group))
            while (
                rows >= 1
                and groups_per_pass * C_in_per_group * ((rows - 1) * stride_h + dilation_h * (K_h - 1) + 1) > pmax
            ):
                rows = rows - 1
            if rows >= 1:
                passes = div_ceil(groups, groups_per_pass) * div_ceil(H_out, rows)
                if best_passes == 0 or passes < best_passes:
                    best_pack = groups_per_pass
                    best_rows = rows
                    best_passes = passes
    kernel_assert(
        best_pack > 0,
        f"grouped_conv2d: no block of output rows fits {pmax} partitions (C_in / groups = {C_in_per_group}, "
        f"C_out / groups = {C_out_per_group}, K_h = {K_h}, dilation_h = {dilation_h})",
    )
    n_blocks = div_ceil(H_out, best_rows)
    rows_out = div_ceil(H_out, n_blocks)
    span = (rows_out - 1) * stride_h + dilation_h * (K_h - 1) + 1
    seg_in = div_ceil(W + pad_w, stride_w) * stride_w
    seg_out = seg_in // stride_w
    n_img = 1
    if seg_out <= psum_cols:
        n_img = max(1, min(B, psum_cols // seg_out))
    n_img_groups = div_ceil(B, n_img)
    n_img = div_ceil(B, n_img_groups)
    return _GroupedBandPlan(
        groups_per_pass=best_pack,
        rows_out=rows_out,
        span=span,
        in_parts=best_pack * C_in_per_group * span,
        out_parts=best_pack * C_out_per_group * rows_out,
        n_packs=div_ceil(groups, best_pack),
        n_blocks=n_blocks,
        n_img=n_img,
        n_img_groups=n_img_groups,
        seg_in=seg_in,
        seg_out=seg_out,
        tile_cols=n_img * seg_in + reach_w,
    )


def _depthwise_conv1d_grouped_compute(
    img_ref: nl.NkiTensor,
    filter_ref: nl.NkiTensor,
    padding: tuple,
    stride: tuple,
) -> nl.NkiTensor:
    """
    A depthwise_conv1d_implicit_gemm call on the one-row diagonal path of the grouped path: [N, C, 1, W] input,
    [C, 1, 1, S] filters (read in that layout), stride (1, stride_w), padding ((0, 0), (left, right)); returns
    [N, C, 1, Q]. depthwise_conv1d_implicit_gemm routes here when _grouped_1d_wins holds.
    """
    N, C, _, W = img_ref.shape
    S = filter_ref.shape[3]
    W_pad_l, W_pad_r = padding[1]
    Q = (W + W_pad_l + W_pad_r - S) // stride[1] + 1
    y_out = nl.ndarray((N, C, 1, Q), dtype=img_ref.dtype, buffer=nl.shared_hbm)
    _conv2d_grouped_banded_into(
        y_out=y_out,
        x_in=img_ref,
        filters=filter_ref,
        bias=None,
        stride=(1, stride[1]),
        padding=(0, 0, W_pad_l, W_pad_r),
        dilation=(1, 1),
        groups=C,
        activation_fn=None,
        filter_layout=_FILTERS_C11S,
    )
    return y_out


def _grouped_1d_wins(img_ref: nl.NkiTensor, filter_ref: nl.NkiTensor, padding: tuple, stride: tuple) -> bool:
    """
    True when a depthwise_conv1d_implicit_gemm call ([N, C, 1, W] input, [C, 1, 1, S] filters, stride (1, s), zero
    padding ((0, 0), (left, right)), no dilation) runs faster on the one-row diagonal path of the grouped path
    (_depthwise_conv1d_grouped_compute). That kernel multiplies one channel at a time: per channel and per 128 taps one
    matmul over its output columns, from S overlapping input windows it loads per channel. The diagonal path covers
    128 channels per matmul (one matmul per tap) and loads each channel's row once, so on trn2 it is the faster of the
    two from 128 channels; under 128 channels both kernels run at the launch floor (the measured points are in
    test_grouped_conv2d_plan.py). Taken from 128 channels and 16 outputs, up to 512 taps (the longest filter
    measured), when everything a pass holds in SBUF fits at once (_grouped_one_row_sbuf_bytes: the padded rows, the
    results and the S x 128 diagonal stationaries); every other call stays on the original kernel.
    """
    N, C, _, W = img_ref.shape
    S = filter_ref.shape[3]
    W_pad_l, W_pad_r = padding[1]
    Q = (W + W_pad_l + W_pad_r - S) // stride[1] + 1
    wins = (
        padding[0][0] == 0
        and padding[0][1] == 0
        and img_ref.dtype == filter_ref.dtype
        and (img_ref.dtype == nl.bfloat16 or img_ref.dtype == nl.float16 or img_ref.dtype == nl.float32)
        and C >= _GROUPED_1D_MIN_CHANNELS
        and S <= _GROUPED_1D_MAX_TAPS
        and Q >= _GROUPED_1D_MIN_OUTPUTS
    )
    if wins:
        plan = _plan_grouped_band(N, 1, 1, C, 1, W, 1, 1, stride[1], W_pad_l + W_pad_r, 1, S - 1)
        wins = (
            _grouped_one_row_sbuf_bytes(plan, S, sizeinbytes(img_ref.dtype)) <= nl.tile_size.total_available_sbuf_size
        )
    return wins


def _grouped_one_row_sbuf_bytes(plan: _GroupedBandPlan, S: int, dsize: int) -> int:
    """
    SBUF bytes per partition the one-row diagonal path holds in a pass of an S-tap filter: the input tile (the pass's
    padded rows and the filter's reach), the result tile, the diagonal stationaries (S x 128), the filter columns, and
    the identity with its int32 and fp32 build temporaries.
    """
    pmax = nl.tile_size.pmax
    temporaries = (sizeinbytes(nl.int32) + sizeinbytes(nl.float32)) * pmax
    return (plan.tile_cols + plan.n_img * plan.seg_out + (pmax + 1) * S + pmax) * dsize + temporaries


def _conv2d_grouped_banded_into(
    y_out: nl.NkiTensor,
    x_in: nl.NkiTensor,
    filters: nl.NkiTensor,
    bias: Optional[nl.NkiTensor],
    stride: tuple[int, int],
    padding: tuple[int, int, int, int],
    dilation: tuple[int, int],
    groups: int,
    activation_fn: Optional[ActFnType],
    filter_layout: int,
) -> None:
    """
    Compute the grouped convolution into y_out [B, C_out, H_out, W_out] from x_in [B, C_in, H, W]. filter_layout is
    _FILTERS_HWIO for [K_h, K_w, C_in / groups, C_out] filters, or _FILTERS_C11S for the [C, 1, 1, S] one-row
    depthwise filters of depthwise_conv1d_implicit_gemm (only the one-row diagonal path reads that layout). padding is
    (top, bottom, left, right).
    """
    pmax = nl.tile_size.pmax
    psum_cols = nl.tile_size.psum_fmax
    B, C_in, H, W = x_in.shape
    if filter_layout == _FILTERS_C11S:
        K_h, K_w, C_in_per_group, C_out = (1, filters.shape[3], 1, filters.shape[0])
    else:
        K_h, K_w, C_in_per_group, C_out = filters.shape
    stride_h, stride_w = stride
    pad_t, _, pad_l, pad_r = padding
    dilation_h, dilation_w = dilation
    C_out_per_group = C_out // groups
    _, _, H_out, W_out = y_out.shape
    plan = _plan_grouped_band(
        B,
        C_in_per_group,
        C_out_per_group,
        groups,
        H_out,
        W,
        K_h,
        stride_h,
        stride_w,
        pad_l + pad_r,
        dilation_h,
        dilation_w * (K_w - 1),
    )
    _, n_programs, _ = get_verified_program_sharding_info("grouped_conv2d", (0, 1))
    act = nl.copy
    if activation_fn != None:
        act = get_nl_act_fn_from_type(activation_fn)
    if filter_layout == _FILTERS_HWIO and _grouped_planes_cheaper(
        plan,
        B,
        C_in,
        H,
        W,
        H_out,
        W_out,
        K_h,
        K_w,
        C_in_per_group,
        C_out_per_group,
        stride,
        padding,
        x_in.dtype,
        bias != None,
        n_programs,
    ):
        _grouped_depthwise_planes(x_in, filters, bias, y_out, padding, dilation, act)
        return
    # This program's contiguous share of the (pack, image group, row block) work items (all of them without SPMD).
    work_count, work_start = get_lnc_shard(plan.n_packs * plan.n_img_groups * plan.n_blocks)
    work_end = work_start + work_count

    # zero-padded filter columns: V[i, (o, k_w, pre + dilation_h * k_h)] = filters[k_h, k_w, i, o], pre = stride_h *
    # (rows_out - 1), so that stationary entry (row j, slot s) = V[i, (o, k_w, pre + j - stride_h * s)]
    pre = stride_h * (plan.rows_out - 1)
    padded_col_len = pre + plan.span
    # one row per channel and a one-row filter (1-D depthwise convolutions): the stationaries are diagonal
    diag = plan.span == 1 and plan.rows_out == 1 and K_h == 1 and C_in_per_group == 1 and C_out_per_group == 1
    kernel_assert(
        diag or filter_layout == _FILTERS_HWIO,
        f"[C, 1, 1, S] filters need the one-row diagonal path, got span={plan.span}, rows_out={plan.rows_out}, "
        f"K_h={K_h}, C_in / groups = {C_in_per_group}, C_out / groups = {C_out_per_group}",
    )
    band_idx, expand, ident = (None, None, None)
    if work_start < work_end:
        if diag:
            ident = _grouped_identity(filters.dtype)
        else:
            band_idx, expand = _grouped_band_constants(
                plan, C_in_per_group, C_out_per_group, K_w, padded_col_len, pre, stride_h, filters.dtype
            )

    # the last image of a pass needs only its W_out valid columns (with a long filter most of a segment is junk)
    n_cols = (plan.n_img - 1) * plan.seg_out + W_out
    stat = None
    bias_col = None
    current_pack = -1
    for work_idx in range(work_start, work_end):
        pack = work_idx // (plan.n_img_groups * plan.n_blocks)
        img_group = (work_idx // plan.n_blocks) % plan.n_img_groups
        block = work_idx % plan.n_blocks
        group_start = pack * plan.groups_per_pass
        n_groups = min(plan.groups_per_pass, groups - group_start)
        if pack != current_pack:
            if diag:
                stat = _build_grouped_diag_stationaries(filters, ident, group_start, n_groups, K_w, filter_layout)
            else:
                stat = _build_grouped_band_stationaries(
                    filters,
                    band_idx,
                    expand,
                    plan,
                    group_start,
                    n_groups,
                    C_in_per_group,
                    C_out_per_group,
                    K_h,
                    K_w,
                    padded_col_len,
                    pre,
                    dilation_h,
                )
            bias_col = _load_grouped_bias_column(bias, plan, group_start * C_out_per_group, n_groups * C_out_per_group)
            current_pack = pack
        image_start = img_group * plan.n_img
        n_img = min(plan.n_img, B - image_start)
        row_start = block * plan.rows_out
        rows_valid = min(plan.rows_out, H_out - row_start)
        tile = _load_grouped_input_block(
            x_in,
            plan,
            image_start,
            n_img,
            group_start * C_in_per_group,
            n_groups * C_in_per_group,
            row_start * stride_h - pad_t,
            pad_l,
        )
        result = nl.ndarray((pmax, plan.n_img * plan.seg_out), dtype=x_in.dtype, buffer=nl.sbuf)
        parts_in = n_groups * C_in_per_group * plan.span
        parts_out = n_groups * C_out_per_group * plan.rows_out
        for chunk in range(div_ceil(n_cols, psum_cols)):
            col_start = chunk * psum_cols
            col_count = min(psum_cols, n_cols - col_start)
            psum = nl.ndarray((pmax, psum_cols), dtype=nl.float32, buffer=nl.psum)
            for kw in range(K_w):
                start = stride_w * col_start + dilation_w * kw
                if stride_w == 1:
                    moving = tile[0:parts_in, start : start + col_count]
                else:
                    moving = tile[0:parts_in, start : start + stride_w * (col_count - 1) + 1 : stride_w]
                nisa.nc_matmul(
                    dst=psum[0:parts_out, 0:col_count],
                    stationary=stat[0:parts_in, kw, 0:parts_out],
                    moving=moving,
                    accumulate=(kw > 0),
                )
            nisa.activation(
                dst=result[0:parts_out, col_start : col_start + col_count],
                op=act,
                data=psum[0:parts_out, 0:col_count],
                bias=bias_col[0:parts_out, 0:1],
                scale=1.0,
            )
        _store_grouped_output_block(
            y_out,
            result,
            plan,
            image_start,
            n_img,
            group_start * C_out_per_group,
            n_groups * C_out_per_group,
            row_start,
            rows_valid,
            W_out,
        )


def _grouped_planes_cheaper(
    plan: _GroupedBandPlan,
    B: int,
    C: int,
    H: int,
    W: int,
    H_out: int,
    W_out: int,
    K_h: int,
    K_w: int,
    C_in_per_group: int,
    C_out_per_group: int,
    stride: tuple[int, int],
    padding: tuple[int, int, int, int],
    dtype: nl.DType,
    has_bias: bool,
    n_programs: int,
) -> bool:
    """
    True when a depthwise layer runs faster as whole planes with diagonal stationaries (_grouped_depthwise_planes)
    than banded, by the time estimate described above the _GROUPED_* costs. The engines' work per iteration:
      banded work item: K_w matmuls over its output columns, at half rate (TensorE), and one row DMA per input and
        output row of each channel and image (DMA queues); once per pack, the stationary build (GpSimd): the DMAs of
        its filter and bias loads, and its gathers.
      whole-plane pass: the plane loads and stores (DMA queues), the staging copy (GpSimd), the diagonal build
        (VectorE) and K_h * K_w matmuls over its output rows (TensorE).
    n_programs NeuronCores share the work (1 without SPMD). Planes need stride 1, a padded row of at most 512 columns
    and at most 8192 pixels per plane.
    """
    pmax = nl.tile_size.pmax
    psum_cols = nl.tile_size.psum_fmax
    _, _, pad_l, pad_r = padding
    Wp = W + pad_l + pad_r
    if not (C_in_per_group == 1 and C_out_per_group == 1 and stride[0] == 1 and stride[1] == 1 and H > 1):
        return False
    if Wp > psum_cols or H * W > _GROUPED_PLANES_MAX_PIXELS or K_h * K_w > _GROUPED_PLANES_MAX_TAPS:
        return False
    dtype_slowdown = 1.0
    if dtype == nl.float32:
        dtype_slowdown = _GROUPED_TENSOR_FP32_SLOWDOWN
    # banded: one work item's stages, and one pack's stationary build
    groups = plan.groups_per_pass
    n_cols = (plan.n_img - 1) * plan.seg_out + W_out
    b_tensor = K_w * n_cols * _GROUPED_TENSOR_SLOWDOWN * dtype_slowdown / _GROUPED_TENSOR_COLS_PER_US
    b_load = plan.n_img * groups * plan.span * _GROUPED_ROW_DMA_US
    b_store = plan.n_img * groups * plan.rows_out * _GROUPED_ROW_DMA_US
    # neuronx-cc splits each group's filter load into one DMA per filter row or column, whichever there are fewer of,
    # and the pack's bias load into one DMA per channel or output row, whichever there are fewer of
    build_dmas = groups * min(K_h, K_w)
    if has_bias:
        build_dmas = build_dmas + min(groups, plan.rows_out)
    gather_source_cols = K_w * (plan.rows_out - 1 + plan.span) + 1
    b_build = build_dmas * _GROUPED_GPSIMD_DMA_US + div_ceil(gather_source_cols, _GROUPED_GATHER_SOURCE_COLS) * (
        _GROUPED_INSTRUCTION_US + K_w * groups * plan.rows_out / _GROUPED_GPSIMD_ELEMENTS_PER_US
    )
    # the build and the input rows come before the matmuls, and the output rows after them
    b_fill = max(b_build, b_load) + b_tensor + b_store - max(max(b_build, b_load + b_store), b_tensor)
    items_per_pack = plan.n_img_groups * plan.n_blocks
    n_items = plan.n_packs * items_per_pack
    banded = 0.0
    item_start = 0
    for program in range(n_programs):
        items = n_items // n_programs
        if program < n_items % n_programs:
            items = items + 1
        if items > 0:
            packs = (item_start + items - 1) // items_per_pack - item_start // items_per_pack + 1
            busiest = max(packs * b_build, max(items * (b_load + b_store), items * b_tensor))
            banded = max(banded, busiest + b_fill)
        item_start = item_start + items
    # whole planes: passes of pmax planes, the last one with the rest
    n_planes = B * C
    n_passes = div_ceil(n_planes, pmax)
    taps = K_h * K_w
    full_busiest, full_fill = _grouped_planes_pass_us(pmax, H, W, H_out, W_out, Wp, taps, dtype, dtype_slowdown)
    last_busiest, last_fill = _grouped_planes_pass_us(
        n_planes - (n_passes - 1) * pmax, H, W, H_out, W_out, Wp, taps, dtype, dtype_slowdown
    )
    planes = 0.0
    pass_start = 0
    for program in range(n_programs):
        passes = n_passes // n_programs
        if program < n_passes % n_programs:
            passes = passes + 1
        if passes > 0:
            busiest = passes * full_busiest
            fill = full_fill
            if pass_start + passes == n_passes:
                busiest = busiest - full_busiest + last_busiest
                if passes == 1:
                    fill = last_fill
            planes = max(planes, busiest + fill)
        pass_start = pass_start + passes
    return planes < banded


def _grouped_planes_pass_us(
    planes: int, H: int, W: int, H_out: int, W_out: int, Wp: int, taps: int, dtype: nl.DType, dtype_slowdown: float
) -> tuple[float, float]:
    """
    One whole-plane pass over `planes` planes (_grouped_depthwise_planes): its busiest engine's time and the time of
    its other stages, in microseconds.
    """
    dsize = sizeinbytes(dtype)
    dma_in = planes * H * W * dsize / _GROUPED_DMA_BYTES_PER_US
    dma_out = planes * H_out * W_out * dsize / _GROUPED_DMA_BYTES_PER_US
    copy = _GROUPED_INSTRUCTION_US + H * W / _GROUPED_GPSIMD_ELEMENTS_PER_US
    diag = _GROUPED_INSTRUCTION_US + taps * planes / _GROUPED_VECTOR_ELEMENTS_PER_US
    tensor = taps * H_out * Wp * dtype_slowdown / _GROUPED_TENSOR_COLS_PER_US
    if planes < _GROUPED_PLANES_FULL_RATE:
        tensor = tensor * _GROUPED_TENSOR_SLOWDOWN
    busiest = max(max(dma_in + dma_out, copy), max(diag, tensor))
    # the load and the staging copy, beside the diagonal build, come before the matmuls, and the store after them
    chain = max(dma_in + copy, diag) + tensor + dma_out
    return busiest, chain - busiest


def _grouped_depthwise_planes(
    x_in: nl.NkiTensor,
    filters: nl.NkiTensor,
    bias: Optional[nl.NkiTensor],
    y_out: nl.NkiTensor,
    padding: tuple[int, int, int, int],
    dilation: tuple[int, int],
    act: Callable,
) -> None:
    """
    Stride-1 depthwise convolution with one whole (image, channel) plane per partition: 128 consecutive planes of
    x_in (one contiguous DMA) per pass, staged by GpSimd into a zero-padded row-major layout of pitch Wp, and for
    every filter tap one matmul by the diagonal stationary diag(filters[k_h, k_w, 0, channel]) over a shifted
    window of the padded rows (the shift is k_h * dilation_h * Wp + k_w * dilation_w). The padding columns of
    each row give junk outputs, dropped by the PSUM evacuation (bias and activation fused), and the result is one
    contiguous DMA. No per-pass setup but the diagonal (one VectorE multiply) and a few small filter DMAs.
    LNC=2: the passes are split into two contiguous ranges.
    """
    pmax = nl.tile_size.pmax
    psum_cols = nl.tile_size.psum_fmax
    B, C, H, W = x_in.shape
    K_h, K_w, _, _ = filters.shape
    _, _, H_out, W_out = y_out.shape
    pad_t, pad_b, pad_l, pad_r = padding
    dilation_h, dilation_w = dilation
    Wp = W + pad_l + pad_r
    Hp = H + pad_t + pad_b
    taps = K_h * K_w
    n_planes = B * C
    # This program's contiguous share of the passes (all of them without SPMD).
    pass_count, p_start = get_lnc_shard(div_ceil(n_planes, pmax))
    p_end = p_start + pass_count
    rows_per_chunk = max(1, min(H_out, psum_cols // Wp))
    n_chunks = div_ceil(H_out, rows_per_chunk)
    rows_per_chunk = div_ceil(H_out, n_chunks)
    tile_cols = (Hp + 1) * Wp + dilation_w * (K_w - 1)
    ident = None
    if p_start < p_end:
        ident = _grouped_identity(filters.dtype)
    for pass_idx in range(p_start, p_end):
        plane_start = pass_idx * pmax
        planes_in_pass = min(pmax, n_planes - plane_start)
        # the planes' filter taps and biases: runs of consecutive channels (a pass may wrap to the next image)
        fcol = nl.ndarray((pmax, taps), dtype=filters.dtype, buffer=nl.sbuf)
        bcol = nl.ndarray((pmax, 1), dtype=nl.float32, buffer=nl.sbuf)
        if bias == None:
            nisa.memset(dst=bcol[0:planes_in_pass, 0:1], value=0.0)
        p = 0
        while p < planes_in_pass:
            c = (plane_start + p) % C
            n_seg = min(planes_in_pass - p, C - c)
            nisa.dma_copy(dst=fcol[p : p + n_seg, 0:taps], src=filters.ap(pattern=[[1, n_seg], [C, taps]], offset=c))
            if bias != None:
                nisa.dma_copy(dst=bcol[p : p + n_seg, 0:1], src=bias.ap(pattern=[[1, n_seg], [1, 1]], offset=c))
            p = p + n_seg
        stat = nl.ndarray((pmax, taps, pmax), dtype=filters.dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(
            dst=stat[0:planes_in_pass, 0:taps, 0:planes_in_pass],
            data1=ident.ap(pattern=[[pmax, planes_in_pass], [0, taps], [1, planes_in_pass]], offset=0),
            data2=fcol.ap(pattern=[[taps, planes_in_pass], [1, taps], [0, planes_in_pass]], offset=0),
            op=nl.multiply,
        )
        stage = nl.ndarray((pmax, H * W), dtype=x_in.dtype, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=stage[0:planes_in_pass, 0 : H * W],
            src=x_in.ap(pattern=[[H * W, planes_in_pass], [1, H * W]], offset=plane_start * H * W),
            dge_mode=nisa.dge_mode.none,
        )
        tile = nl.ndarray((pmax, tile_cols), dtype=x_in.dtype, buffer=nl.sbuf)
        rows = tile[0:planes_in_pass, pad_t * Wp : (pad_t + H) * Wp].reshape_dim(1, (H, Wp))
        if pad_t > 0:
            nisa.memset(dst=tile[0:planes_in_pass, 0 : pad_t * Wp], value=0.0)
        nisa.memset(dst=tile[0:planes_in_pass, (pad_t + H) * Wp : tile_cols], value=0.0)
        if pad_l > 0:
            nisa.memset(dst=rows.slice(dim=2, start=0, end=pad_l, step=1), value=0.0)
        if pad_r > 0:
            nisa.memset(dst=rows.slice(dim=2, start=pad_l + W, end=Wp, step=1), value=0.0)
        nisa.tensor_copy(
            dst=rows.slice(dim=2, start=pad_l, end=pad_l + W, step=1),
            src=stage[0:planes_in_pass, 0 : H * W].reshape_dim(1, (H, W)),
            engine=nisa.engine.gpsimd,
        )
        result = nl.ndarray((pmax, H_out * W_out), dtype=x_in.dtype, buffer=nl.sbuf)
        for chunk_start in range(0, n_chunks, _GROUPED_PLANES_CHUNKS_IN_FLIGHT):
            n_in_flight = min(_GROUPED_PLANES_CHUNKS_IN_FLIGHT, n_chunks - chunk_start)
            psums = []
            for ch in range(n_in_flight):
                psums.append(nl.ndarray((pmax, psum_cols), dtype=nl.float32, buffer=nl.psum))
            for tap_idx in range(taps):
                kh = tap_idx // K_w
                kw = tap_idx % K_w
                for ch in range(n_in_flight):
                    row_start = (chunk_start + ch) * rows_per_chunk
                    row_count = min(rows_per_chunk, H_out - row_start)
                    start = (row_start + kh * dilation_h) * Wp + kw * dilation_w
                    nisa.nc_matmul(
                        dst=psums[ch][0:planes_in_pass, 0 : row_count * Wp],
                        stationary=stat[0:planes_in_pass, tap_idx, 0:planes_in_pass],
                        moving=tile[0:planes_in_pass, start : start + row_count * Wp],
                        accumulate=(tap_idx > 0),
                    )
            for ch in range(n_in_flight):
                row_start = (chunk_start + ch) * rows_per_chunk
                row_count = min(rows_per_chunk, H_out - row_start)
                nisa.activation(
                    dst=result[0:planes_in_pass, row_start * W_out : (row_start + row_count) * W_out].reshape_dim(
                        1, (row_count, W_out)
                    ),
                    op=act,
                    data=psums[ch][0:planes_in_pass, 0 : row_count * Wp]
                    .reshape_dim(1, (row_count, Wp))
                    .slice(dim=2, start=0, end=W_out, step=1),
                    bias=bcol[0:planes_in_pass, 0:1],
                    scale=1.0,
                )
        nisa.dma_copy(
            dst=y_out.ap(
                pattern=[[H_out * W_out, planes_in_pass], [1, H_out * W_out]], offset=plane_start * H_out * W_out
            ),
            src=result[0:planes_in_pass, 0 : H_out * W_out],
            dge_mode=nisa.dge_mode.none,
        )


def _grouped_identity(dtype: nl.DType) -> nl.NkiTensor:
    """[128, 128] identity in dtype (for the diagonal stationaries of depthwise filters)."""
    pmax = nl.tile_size.pmax
    off_i = nl.ndarray((pmax, pmax), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=off_i, pattern=[[1, pmax]], offset=0, channel_multiplier=-1)
    off = nl.ndarray((pmax, pmax), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=off, src=off_i, engine=nisa.engine.vector)
    ident = nl.ndarray((pmax, pmax), dtype=dtype, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=ident, data=off, op0=nl.equal, operand0=0.0)
    return ident


def _build_grouped_diag_stationaries(
    filters: nl.NkiTensor,
    ident: nl.NkiTensor,
    channel_start: int,
    n_channels: int,
    K_w: int,
    filter_layout: int,
) -> nl.NkiTensor:
    """
    stat[c, k_w, c'] = (c == c') * (filter tap k_w of channel channel_start + c) for the n_channels channels from
    channel_start: one small DMA of the filter columns ([1, K_w, 1, C] filters: tap stride C; [C, 1, 1, S] filters: one
    contiguous row per channel) and one VectorE multiply of the identity (broadcast over k_w) by them (broadcast over
    c').
    """
    pmax = nl.tile_size.pmax
    fcol = nl.ndarray((pmax, K_w), dtype=filters.dtype, buffer=nl.sbuf)
    if filter_layout == _FILTERS_C11S:
        src = filters.ap(pattern=[[K_w, n_channels], [1, K_w]], offset=channel_start * K_w)
    else:
        src = filters.ap(pattern=[[1, n_channels], [filters.shape[3], K_w]], offset=channel_start)
    nisa.dma_copy(dst=fcol[0:n_channels, 0:K_w], src=src)
    stat = nl.ndarray((pmax, K_w, pmax), dtype=filters.dtype, buffer=nl.sbuf)
    nisa.tensor_tensor(
        dst=stat[0:n_channels, 0:K_w, 0:n_channels],
        data1=ident.ap(pattern=[[pmax, n_channels], [0, K_w], [1, n_channels]], offset=0),
        data2=fcol.ap(pattern=[[K_w, n_channels], [1, K_w], [0, n_channels]], offset=0),
        op=nl.multiply,
    )
    return stat


def _grouped_band_constants(
    plan: _GroupedBandPlan,
    C_in_per_group: int,
    C_out_per_group: int,
    K_w: int,
    padded_col_len: int,
    pre: int,
    stride_h: int,
    dtype: nl.DType,
) -> tuple[nl.NkiTensor, nl.NkiTensor]:
    """
    The pass-independent tiles of the stationary build, made once.

    band_idx[(c, j), k_w, (o, s)] (uint32) is the element of contraction row (c, j)'s expanded filter row that
    stationary entry (k_w, o, s) takes:
    (o % C_out_per_group) * K_w * padded_col_len + k_w * padded_col_len + pre + j - stride_h * s when the input channel c and
    the output channel o belong to the same group of the pass, else the row's trailing zero.
    expand[c, (c', j)] = (c == c') (dtype) gives every contraction row of channel c that channel's filter row.
    """
    pmax = nl.tile_size.pmax
    span = plan.span
    rows = plan.rows_out
    n_ci = plan.groups_per_pass * C_in_per_group
    n_co = plan.groups_per_pass * C_out_per_group
    zero_at = C_out_per_group * K_w * padded_col_len
    width = K_w * n_co * rows
    # per partition p = c * span + j: the channel c (number of block starts at or below p, minus one) and its group
    part_i = nl.ndarray((pmax, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=part_i, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    part = nl.ndarray((pmax, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=part, src=part_i, engine=nisa.engine.vector)
    starts_i = nl.ndarray((pmax, n_ci), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=starts_i, pattern=[[span, n_ci]], offset=0, channel_multiplier=0)
    starts = nl.ndarray((pmax, n_ci), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=starts, src=starts_i, engine=nisa.engine.vector)
    seen = nl.ndarray((pmax, n_ci), dtype=nl.float32, buffer=nl.sbuf)
    chan = nl.ndarray((pmax, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar_reduce(
        dst=seen, data=starts, op0=nl.less_equal, operand0=part, reduce_op=nl.add, reduce_res=chan
    )
    # chan = count - 1; group = floor(chan / C_in_per_group) the same way over the group starts
    nisa.tensor_scalar(dst=chan, data=chan, op0=nl.subtract, operand0=1.0)
    group_starts_i = nl.ndarray((pmax, plan.groups_per_pass), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=group_starts_i, pattern=[[C_in_per_group, plan.groups_per_pass]], offset=0, channel_multiplier=0)
    group_starts = nl.ndarray((pmax, plan.groups_per_pass), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=group_starts, src=group_starts_i, engine=nisa.engine.vector)
    groups_seen = nl.ndarray((pmax, plan.groups_per_pass), dtype=nl.float32, buffer=nl.sbuf)
    group = nl.ndarray((pmax, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar_reduce(
        dst=groups_seen, data=group_starts, op0=nl.less_equal, operand0=chan, reduce_op=nl.add, reduce_res=group
    )
    nisa.tensor_scalar(dst=group, data=group, op0=nl.subtract, operand0=1.0)
    # row offset of the channel's block: -span * chan, so that p - span * chan = j
    shift = nl.ndarray((pmax, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=shift, data=chan, op0=nl.multiply, operand0=float(-span))
    # value[p, (k_w, g, o, s)] = o * K_w * padded_col_len + k_w * padded_col_len + pre - stride_h * s + p,
    # then + shift = ... + j
    val_i = nl.ndarray((pmax, width), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(
        dst=val_i.reshape_dim(1, (K_w, plan.groups_per_pass, C_out_per_group, rows)),
        pattern=[
            [padded_col_len, K_w],
            [0, plan.groups_per_pass],
            [K_w * padded_col_len, C_out_per_group],
            [-stride_h, rows],
        ],
        offset=pre,
        channel_multiplier=1,
    )
    val = nl.ndarray((pmax, width), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=val, src=val_i, engine=nisa.engine.vector)
    nisa.tensor_scalar(dst=val, data=val, op0=nl.add, operand0=shift)
    # same group mask, then idx = zero_at + mask * (value - zero_at)
    col_group_i = nl.ndarray((pmax, width), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(
        dst=col_group_i.reshape_dim(1, (K_w, plan.groups_per_pass, C_out_per_group, rows)),
        pattern=[[0, K_w], [1, plan.groups_per_pass], [0, C_out_per_group], [0, rows]],
        offset=0,
        channel_multiplier=0,
    )
    col_group = nl.ndarray((pmax, width), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=col_group, src=col_group_i, engine=nisa.engine.vector)
    mask = nl.ndarray((pmax, width), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=mask, data=col_group, op0=nl.equal, operand0=group)
    idx_f = nl.ndarray((pmax, width), dtype=nl.float32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(
        dst=idx_f, data=val, op0=nl.subtract, operand0=float(zero_at), op1=nl.multiply, operand1=mask
    )
    nisa.tensor_scalar(dst=idx_f, data=idx_f, op0=nl.add, operand0=float(zero_at))
    band_idx = nl.ndarray((pmax, width), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=band_idx, src=idx_f, engine=nisa.engine.vector)
    # expand[c, q] = (0 <= q - span * c < span)
    off_i = nl.ndarray((pmax, pmax), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=off_i, pattern=[[1, pmax]], offset=0, channel_multiplier=-span)
    off = nl.ndarray((pmax, pmax), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=off, src=off_i, engine=nisa.engine.vector)
    lo = nl.ndarray((pmax, pmax), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=lo, data=off, op0=nl.greater_equal, operand0=0.0)
    hi = nl.ndarray((pmax, pmax), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=hi, data=off, op0=nl.less, operand0=float(span))
    expand = nl.ndarray((pmax, pmax), dtype=dtype, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=expand, data1=lo, data2=hi, op=nl.multiply)
    return band_idx, expand


def _build_grouped_band_stationaries(
    filters: nl.NkiTensor,
    band_idx: nl.NkiTensor,
    expand: nl.NkiTensor,
    plan: _GroupedBandPlan,
    group_start: int,
    n_groups: int,
    C_in_per_group: int,
    C_out_per_group: int,
    K_h: int,
    K_w: int,
    padded_col_len: int,
    pre: int,
    dilation_h: int,
) -> nl.NkiTensor:
    """
    stat[(c, j), k_w, (o, s)] for the n_groups groups from group_start: within a group, the Toeplitz block of input
    channel c and output channel o, T[j, s] = filters[k_h, k_w, c, o] where j - stride_h * s = dilation_h * k_h; zero
    between groups. V (one row per input channel: its zero-padded filter columns for every output channel of its group,
    and a trailing zero) gets one small DMA per group; expand^T @ V copies each row to its channel's span contraction
    rows; nc_n_gather with band_idx places the values on the band.
    """
    pmax = nl.tile_size.pmax
    psum_cols = nl.tile_size.psum_fmax
    span = plan.span
    rows = plan.rows_out
    n_ci = n_groups * C_in_per_group
    parts_in = n_ci * span
    _, _, _, C_out = filters.shape
    row_len = C_out_per_group * K_w * padded_col_len + 1
    v = nl.ndarray((pmax, row_len), dtype=filters.dtype, buffer=nl.sbuf)
    nisa.memset(dst=v[0:n_ci, 0:row_len], value=0.0)
    for gp in range(n_groups):
        nisa.dma_copy(
            dst=v[gp * C_in_per_group : (gp + 1) * C_in_per_group, 0 : row_len - 1]
            .reshape_dim(1, (C_out_per_group, K_w, padded_col_len))
            .slice(dim=3, start=pre, end=pre + dilation_h * (K_h - 1) + 1, step=dilation_h),
            src=filters.ap(
                pattern=[
                    [C_out, C_in_per_group],
                    [1, C_out_per_group],
                    [C_in_per_group * C_out, K_w],
                    [K_w * C_in_per_group * C_out, K_h],
                ],
                offset=(group_start + gp) * C_out_per_group,
            ),
        )
    rows_sb = nl.ndarray((pmax, row_len), dtype=filters.dtype, buffer=nl.sbuf)
    for ch in range(div_ceil(row_len, psum_cols)):
        col_start = ch * psum_cols
        col_count = min(psum_cols, row_len - col_start)
        rows_ps = nl.ndarray((pmax, psum_cols), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(
            dst=rows_ps[0:parts_in, 0:col_count],
            stationary=expand[0:n_ci, 0:parts_in],
            moving=v[0:n_ci, col_start : col_start + col_count],
        )
        nisa.tensor_copy(
            dst=rows_sb[0:parts_in, col_start : col_start + col_count],
            src=rows_ps[0:parts_in, 0:col_count],
            engine=nisa.engine.scalar,
        )
    width = K_w * plan.groups_per_pass * C_out_per_group * rows
    stat = nl.ndarray((pmax, K_w, plan.groups_per_pass * C_out_per_group * rows), dtype=filters.dtype, buffer=nl.sbuf)
    nisa.nc_n_gather(
        dst=stat[0:parts_in, 0:K_w, 0 : plan.groups_per_pass * C_out_per_group * rows],
        data=rows_sb[0:parts_in, 0:row_len],
        indices=band_idx[0:parts_in, 0:width],
    )
    if filters.dtype == nl.float32:
        # Works around NCC-10375: with 4-byte data the matmuls of a pack read stationary columns before the gather
        # has written them (whole channels wrong, deterministically, on 31 x 31 filters with several images per
        # pass; test_grouped_conv2d.py has that layer in fp32). A VectorE copy reads every gathered element, so the
        # matmuls, which read the copy, wait for all of the gather.
        settled = nl.ndarray(
            (pmax, K_w, plan.groups_per_pass * C_out_per_group * rows), dtype=filters.dtype, buffer=nl.sbuf
        )
        nisa.tensor_copy(
            dst=settled[0:parts_in, 0:K_w, 0 : plan.groups_per_pass * C_out_per_group * rows],
            src=stat[0:parts_in, 0:K_w, 0 : plan.groups_per_pass * C_out_per_group * rows],
            engine=nisa.engine.vector,
        )
        return settled
    return stat


def _load_grouped_bias_column(
    bias: Optional[nl.NkiTensor], plan: _GroupedBandPlan, out_start: int, n_out: int
) -> nl.NkiTensor:
    """fp32 [128, 1] column with partition (o, s) <- bias[out_start + o] (zeros without a bias)."""
    pmax = nl.tile_size.pmax
    rows = plan.rows_out
    parts = n_out * rows
    column = nl.ndarray((pmax, 1), dtype=nl.float32, buffer=nl.sbuf)
    if bias == None:
        nisa.memset(dst=column[0:pmax, 0:1], value=0.0)
    else:
        row = nl.ndarray((1, parts), dtype=bias.dtype, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=row[0:1, 0:parts].reshape_dim(1, (n_out, rows)),
            src=bias.ap(pattern=[[n_out, 1], [1, n_out], [0, rows]], offset=out_start),
        )
        row_f32 = nl.ndarray((1, parts), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=row_f32[0:1, 0:parts], src=row[0:1, 0:parts])
        one = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=one[0:1, 0:1], value=1.0)
        column_psum = nl.ndarray((pmax, 1), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=column_psum[0:parts, 0:1], stationary=row_f32[0:1, 0:parts], moving=one[0:1, 0:1])
        nisa.tensor_copy(dst=column[0:parts, 0:1], src=column_psum[0:parts, 0:1])
    return column


def _load_grouped_input_block(
    x_in: nl.NkiTensor,
    plan: _GroupedBandPlan,
    image_start: int,
    n_img: int,
    channel_start: int,
    n_channels: int,
    in_row_start: int,
    pad_l: int,
) -> nl.NkiTensor:
    """
    tile[(c, j), img * seg_in + pad_l + col] = x_in[image_start + img, channel_start + c, in_row_start + j, col] for the
    n_channels channels from channel_start, zero outside the image. One DMA for all images and channels when every row
    of the block lies inside the image and the block spans the image height (the channels' rows are then one contiguous
    run, which the DMA needs on the partition axis), else one DMA per channel (all images) over the valid rows.
    """
    pmax = nl.tile_size.pmax
    _, C_in, H, W = x_in.shape
    span = plan.span
    tile_cols = plan.tile_cols
    tile = nl.ndarray((pmax, tile_cols), dtype=x_in.dtype, buffer=nl.sbuf)
    parts = n_channels * span
    j_lo = max(0, -in_row_start)
    j_hi = min(span, H - in_row_start)
    seg = plan.seg_in
    if j_lo == 0 and j_hi == span:
        # every row is loaded: only the padding columns of each image segment and the tail need zeros
        segs = tile[0:parts, 0 : n_img * seg].reshape_dim(1, (n_img, seg))
        if pad_l > 0:
            nisa.memset(dst=segs.slice(dim=2, start=0, end=pad_l, step=1), value=0.0)
        if pad_l + W < seg:
            nisa.memset(dst=segs.slice(dim=2, start=pad_l + W, end=seg, step=1), value=0.0)
        if n_img * seg < tile_cols:
            nisa.memset(dst=tile[0:parts, n_img * seg : tile_cols], value=0.0)
    else:
        nisa.memset(dst=tile[0:parts, 0:tile_cols], value=0.0)
    if j_lo < j_hi:
        if j_lo == 0 and j_hi == span and span == H:
            nisa.dma_copy(
                dst=tile[0:parts, 0 : n_img * plan.seg_in]
                .reshape_dim(1, (n_img, plan.seg_in))
                .slice(dim=2, start=pad_l, end=pad_l + W, step=1),
                src=x_in.ap(
                    pattern=[[H * W, n_channels], [W, span], [C_in * H * W, n_img], [1, W]],
                    offset=((image_start * C_in + channel_start) * H + in_row_start) * W,
                ),
                dge_mode=nisa.dge_mode.none,
            )
        else:
            for c in range(n_channels):
                nisa.dma_copy(
                    dst=tile[c * span + j_lo : c * span + j_hi, 0 : n_img * plan.seg_in]
                    .reshape_dim(1, (n_img, plan.seg_in))
                    .slice(dim=2, start=pad_l, end=pad_l + W, step=1),
                    src=x_in.ap(
                        pattern=[[W, j_hi - j_lo], [C_in * H * W, n_img], [1, W]],
                        offset=((image_start * C_in + channel_start + c) * H + in_row_start + j_lo) * W,
                    ),
                    dge_mode=nisa.dge_mode.none,
                )
    return tile


def _store_grouped_output_block(
    y_out: nl.NkiTensor,
    result: nl.NkiTensor,
    plan: _GroupedBandPlan,
    image_start: int,
    n_img: int,
    out_start: int,
    n_out: int,
    row_start: int,
    rows_valid: int,
    W_out: int,
) -> None:
    """
    y_out[image_start + img, out_start + o, row_start + r, :] = result[o * rows_out + r, img * seg_out : + W_out]: one
    DMA when the block spans the output height (the channels' rows are one contiguous run), else one per channel.
    """
    _, C_out, H_out, _ = y_out.shape
    rows = plan.rows_out
    seg = plan.seg_out
    if rows_valid == rows and rows == H_out:
        nisa.dma_copy(
            dst=y_out.ap(
                pattern=[[H_out * W_out, n_out], [W_out, rows], [C_out * H_out * W_out, n_img], [1, W_out]],
                offset=((image_start * C_out + out_start) * H_out + row_start) * W_out,
            ),
            src=result[0 : n_out * rows, 0 : n_img * seg]
            .reshape_dim(1, (n_img, seg))
            .slice(dim=2, start=0, end=W_out, step=1),
            dge_mode=nisa.dge_mode.none,
        )
    else:
        for o in range(n_out):
            nisa.dma_copy(
                dst=y_out.ap(
                    pattern=[[W_out, rows_valid], [C_out * H_out * W_out, n_img], [1, W_out]],
                    offset=((image_start * C_out + out_start + o) * H_out + row_start) * W_out,
                ),
                src=result[o * rows : o * rows + rows_valid, 0 : n_img * seg]
                .reshape_dim(1, (n_img, seg))
                .slice(dim=2, start=0, end=W_out, step=1),
                dge_mode=nisa.dge_mode.none,
            )
