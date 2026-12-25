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

"""3D Convolution Transpose kernel for NeuronCore."""

from dataclasses import dataclass
from typing import Any, Optional

import nki
import nki.isa as nisa
import nki.language as nl

from ...core.utils.allocator import SbufManager, sizeinbytes
from ...core.utils.common_types import ActFnType
from ...core.utils.kernel_assert import kernel_assert
from ...core.utils.kernel_helpers import (
    div_ceil,
    get_lnc_shard,
    get_nl_act_fn_from_type,
    get_verified_program_sharding_info,
)
from ...core.utils.logging import get_logger
from .conv3d_kernels import (
    _BANDED_DMA_NS,
    _BANDED_MARGIN_X5,
    _BANDED_MIN_TAPS,
    _BANDED_TAP_PIXEL_NS_X20,
    _alloc_band_result,
    _append_band_dma,
    _balanced_rows,
    _band_epilogue,
    _band_fixed_bytes,
    _BandTileConfig,
    _evict_band_psum,
    _fit_window_cols,
    _load_band_input_tiles,
    _load_band_stationaries,
    _load_partition_vector,
    _pick_chunk_cols,
    _store_band_rows,
)

_PARTITION_STRIDE_32 = 32
_PARTITION_STRIDE_64 = 64
_MAX_K_REP_AT_32 = 4
_MAX_K_REP_AT_64 = 2
_PSUM_BANK_SIZE = nl.tile_size.psum_fmax * 4
_NUM_PSUM_BANKS = 8
_BIAS_DTYPE_SIZE = sizeinbytes(nl.float32)
_HEAP_ALIGN = nl.tile_size.sbuf_min_align
_DMA_TRANSPOSE_ALIGN = 32
_FILTER_SHAPE_KDHW_CI_CO = "KDHW_CI_CO"
_FILTER_SHAPE_KDHW_CO_CI = "KDHW_CO_CI"
_SUPPORTED_FILTER_SHAPES = (_FILTER_SHAPE_KDHW_CI_CO, _FILTER_SHAPE_KDHW_CO_CI)
_SBUF_RESERVE = 1024
# Row-banded path routing (_banded_transpose_wins). The DMA cost, the minimum taps and the margin (conv3d_kernels._BANDED_*)
# are shared with conv3d. This path runs all K_h x K_w taps of the dilated input, each costing a per-pixel time: about
# 0.55 ns measured on trn2 with up to 64 input channels and 0.23 ns above, taken as 0.45 and 0.20 ns. Measured on stride
# 2, filters 2 x 2 to 4 x 4, batches up to 2 and images up to 736 x 960 (bf16).
_TRANSPOSE_BANDED_STRIDE = 2
_TRANSPOSE_BANDED_MAX_FILTER = 4
_TRANSPOSE_BANDED_MAX_BATCH = 16
_TRANSPOSE_BANDED_MAX_SIZE = 2048
_TRANSPOSE_BANDED_TAP_PIXEL_NS_X20_WIDE = 4  # more than 64 input channels
_TRANSPOSE_BANDED_NARROW_CHANNELS = 64
_TRANSPOSE_BANDED_MIN_WORK_NS = 150_000  # below this both paths sit at the launch floor (each LNC=2 core gets half)
_TRANSPOSE_BAND_SBUF_RESERVE = 1024  # per-partition SBUF bytes the transposed band plan leaves to the compiler


@nki.jit
def _conv3d_core(
    x_in: nl.NkiTensor,
    filters: nl.NkiTensor,
    bias: Optional[nl.NkiTensor] = None,
    stride: tuple[int, int, int] = (1, 1, 1),
    padding: tuple[int, int, int, int, int, int] = (0, 0, 0, 0, 0, 0),
    dilation: tuple[int, int, int] = (1, 1, 1),
    input_dilation: tuple[int, int, int] = (1, 1, 1),
    activation_fn: Optional[ActFnType] = None,
    lnc_shard: bool = False,
    filter_shape: str = _FILTER_SHAPE_KDHW_CI_CO,
    flip_filter_taps_in_kernel: bool = False,
    sbm: Optional[SbufManager] = None,
    use_auto_allocation: bool = False,
) -> nl.NkiTensor:
    """
    3D Convolution using tensor engine with K-replication strategy and W-contiguous tiling.

    Implements a 3D convolution operation (x_in * filters + bias) optimized for NeuronCore
    using a K-replication strategy for filter loading and W-contiguous tiling for output
    computation. Supports configurable stride, padding, dilation, input dilation, optional
    bias, optional activation function, LNC sharding, and alternate filter storage layouts.

    Intended Usage Range:
        B: 1-128
        C_in: 3-1280, C_out: 3-2048
        D: 1-1024, H: 1-1024, W: 1-1024
        K_d: 1-64, K_h: 1-64, K_w: 1-64
        Stride: 1-64 per dimension
        Dilation: 1-64 per dimension
        Input dilation: 1-64 per dimension

    Dimensions:
        B: Batch size
        C_in: Number of input channels
        C_out: Number of output channels
        D: Input depth
        H: Input height
        W: Input width
        K_d: Filter depth
        K_h: Filter height
        K_w: Filter width
        D_out: Output depth
            = ((D - 1) * input_dilation_d + pad_d_left + pad_d_right - dilation_d * (K_d - 1)) // stride_d + 1
        H_out: Output height
            = ((H - 1) * input_dilation_h + pad_h_top + pad_h_bottom - dilation_h * (K_h - 1)) // stride_h + 1
        W_out: Output width
            = ((W - 1) * input_dilation_w + pad_w_left + pad_w_right - dilation_w * (K_w - 1)) // stride_w + 1

    Args:
        x_in (nl.NkiTensor): [B, C_in, D, H, W], Input tensor on HBM.
        filters (nl.NkiTensor): Filter weights on HBM. Shape depends on filter_shape:
            - "KDHW_CI_CO" (default): [K_d, K_h, K_w, C_in, C_out]
            - "KDHW_CO_CI":           [K_d, K_h, K_w, C_out, C_in]
        bias (Optional[nl.NkiTensor]): [C_out], Optional bias tensor on HBM.
        stride (tuple[int, int, int]): (stride_d, stride_h, stride_w), Convolution strides.
        padding (tuple[int, int, int, int, int, int]): (pad_d_left, pad_d_right, pad_h_top,
            pad_h_bottom, pad_w_left, pad_w_right), Padding for each spatial dimension.
        dilation (tuple[int, int, int]): (dilation_d, dilation_h, dilation_w), Filter dilation factors.
        input_dilation (tuple[int, int, int]): (input_dilation_d, input_dilation_h, input_dilation_w),
            Input dilation factors. Inserts (input_dilation - 1) zeros between input elements.
            Default (1, 1, 1) gives standard convolution behavior.
        activation_fn (Optional[ActFnType]): Optional activation function to apply after conv.
        lnc_shard (bool): Does nothing. Will be deprecated in next release.
        filter_shape (str): Storage layout of the filters tensor.
        sbm (Optional[SbufManager]): Optional caller-provided SBUF manager. When None, the kernel creates its
            own SbufManager.
        use_auto_allocation (bool): Must equal sbm.is_auto_alloc() when sbm is provided.
            When sbm is None this flag is unused.

    Returns:
        y_out (nl.NkiTensor): [B, C_out, D_out, H_out, W_out], Output tensor on HBM.

    Pseudocode:
        cfg = build_config(x_in, filters, bias, stride, padding, dilation, input_dilation, filter_shape)
        tile_cfg = build_tile_config(cfg)
        mem_cfg = build_memory_config(cfg, tile_cfg)
        allocate SBUF buffers (filters, bias, results, input windows, stacked inputs)

        for c_out_group in range(0, C_out, c_out_interleave * P_MAX):
            load filters + bias for c_out_group into SBUF

            for batch in range(B):
                for dh_group in range(dh_start, dh_end, num_dh_stacked):
                    for w_tile in range(0, W_out, W_tile):
                        allocate PSUM banks for output tiles

                        for c_in_tile in range(0, C_in, P_MAX):
                            DMA load input window [C_in_tile, D_win, H_win, W_win] from HBM to SBUF
                            for k_outer_tile in range(K_outer_tile_count):
                                scatter input window to stacked layout via tensor_copy
                                nc_matmul: stationary=filters, moving=stacked_input, dst=PSUM

                        apply bias + activation, copy PSUM to result SBUF
                        DMA store result SBUF to HBM

        free SBUF buffers

    Tiling Strategy:
        Loop nest: C_out groups -> Batch -> D-H groups -> W tiles -> (C_in tiles in _conv3d_output_tile)

        SBUF Memory Layout:
        - Filters: [c_out_interleave] x [c_in_tile_count] x [K_outer_tile_count] buffers,
          each (stacked_filter_dim_max, c_out_tile_size_max). Loaded once per C_out group.
        - Bias: [c_out_interleave] buffers, (c_out_tile_size_max, 1), float32.
          Loaded once per C_out group alongside filters.
        - Result SBUF: [w_out_interleave] x [c_out_interleave] buffers,
          each (c_out_tile_size_max, num_dh_stacked * W_tile).
          Rotated across W tiles for pipelining DMA stores with compute.
        - Input windows: [input_window_interleave] buffers,
          each (c_in_tile_size_max, d_window_max, h_window_max, w_window_max).
          Multi-buffered to overlap HBM loads with SBUF scatter.
        - Stacked inputs: [stacked_input_interleave] x [K_outer_tile_count] buffers,
          each (stacked_filter_dim_max, num_dh_stacked * W_tile).
          Multi-buffered to overlap scatter with matmul.

        Engine pipelining: tensor_copy and memset alternate between vector/scalar and
        gpsimd/vector engines respectively to enable concurrent execution.

        Tile Size Selection:
        - W_tile: min(W_out, F_MAX), reduced if memory does not fit
        - num_dh_stacked: packs multiple (d_out, h_out) on free dim when W_out < F_MAX
        - c_out/c_in tile: min(P_MAX, channel_count)
        - K_REP: replicates filter positions within partition stride for small C_in tiles
        - All sizes iteratively reduced in _build_tile_config until SBUF budget is met
    """
    cfg = _build_conv3d_config(
        x_in,
        filters,
        bias,
        stride,
        padding,
        dilation,
        input_dilation,
        activation_fn,
        filter_shape,
        flip_filter_taps_in_kernel,
    )
    dtype_size = sizeinbytes(x_in.dtype)

    if sbm != None:
        kernel_assert(
            sbm.is_auto_alloc() == use_auto_allocation,
            f"[conv3d] If an SbufManager is provided, sbm.is_auto_alloc() ({sbm.is_auto_alloc()}) "
            f"must equal use_auto_allocation ({use_auto_allocation}).",
        )
        if use_auto_allocation:
            total_sbuf_budget = nl.tile_size.total_available_sbuf_size
        else:
            total_sbuf_budget = sbm.get_free_space()
    else:
        total_sbuf_budget = nl.tile_size.total_available_sbuf_size

    tile_cfg = _build_tile_config(cfg, dtype_size, total_sbuf_budget)
    mem_cfg = _build_memory_config(cfg, tile_cfg, dtype_size, total_sbuf_budget)
    _validate_conv3d_inputs(x_in, filters, bias, cfg)

    y_out = nl.ndarray(
        shape=(cfg.B, cfg.C_out, cfg.D_out, cfg.H_out, cfg.W_out),
        dtype=x_in.dtype,
        buffer=nl.shared_hbm,
    )

    caller_provided_sbm = sbm != None
    if not caller_provided_sbm:
        sbm = SbufManager(0, mem_cfg.total_memory_required, logger=get_logger("conv3d_transpose"))

    pre_bias_bufs, pre_filter_bufs = _allocate_filter_bias_buffers(sbm, cfg, tile_cfg, mem_cfg, x_in.dtype)

    max_effective_free = tile_cfg.num_dh_stacked * tile_cfg.W_tile
    result_sbuf_slots = []
    for w_slot_idx in range(mem_cfg.w_out_interleave):
        slot = []
        for c_out_slot_idx in range(mem_cfg.c_out_interleave):
            slot.append(
                sbm.alloc_heap(
                    shape=(tile_cfg.c_out_tile_size_max, max_effective_free),
                    dtype=x_in.dtype,
                    name=f"result_{w_slot_idx}_cout{c_out_slot_idx}",
                )
            )
        result_sbuf_slots.append(slot)

    input_window_slots = []
    for input_window_slot_idx in range(mem_cfg.input_window_interleave):
        input_window_slots.append(
            sbm.alloc_heap(
                shape=(
                    tile_cfg.c_in_tile_size_max,
                    tile_cfg.d_window_max,
                    tile_cfg.h_chunk_h_window_max,
                    tile_cfg.w_window_max,
                ),
                dtype=x_in.dtype,
                name=f"input_window_{input_window_slot_idx}",
            )
        )

    stacked_input_slots = []
    for stacked_input_slot_idx in range(mem_cfg.stacked_input_interleave):
        stacked_input_bufs = []
        for k_outer_idx in range(tile_cfg.K_outer_tile_count):
            stacked_input_bufs.append(
                sbm.alloc_heap(
                    shape=(tile_cfg.stacked_filter_dim_max, max_effective_free),
                    dtype=x_in.dtype,
                    name=f"stacked_input_{stacked_input_slot_idx}_k{k_outer_idx}",
                )
            )
        stacked_input_slots.append(stacked_input_bufs)

    for c_out_group_start in range(tile_cfg.C_out_start, tile_cfg.C_out_end, mem_cfg.c_out_interleave * tile_cfg.P_MAX):
        c_out_group_end = min(c_out_group_start + mem_cfg.c_out_interleave * tile_cfg.P_MAX, tile_cfg.C_out_end)
        actual_group_size = div_ceil(c_out_group_end - c_out_group_start, tile_cfg.P_MAX)

        c_out_tile_sizes, bias_cache, filters_cache = _load_bias_and_filters_for_c_out_group(
            filters,
            bias,
            cfg,
            tile_cfg,
            c_out_group_start,
            c_out_group_end,
            pre_bias_bufs,
            pre_filter_bufs,
        )

        w_out_tile_counter = 0
        c_in_slot_counter = 0

        for batch_idx in range(cfg.B):
            x_in_batch = x_in.select(dim=0, index=batch_idx)

            chunk_preloaded_windows = None
            dh_group_idx = tile_cfg.dh_start
            while dh_group_idx < tile_cfg.dh_end:
                dh_positions = []
                first_d_out = None
                for dh_stacked_idx in range(tile_cfg.num_dh_stacked):
                    flat_idx = dh_group_idx + dh_stacked_idx
                    if flat_idx >= tile_cfg.dh_end:
                        break
                    d_out_idx, h_out_idx = divmod(flat_idx, cfg.H_out)
                    if first_d_out == None:
                        first_d_out = d_out_idx
                    elif d_out_idx != first_d_out:
                        break  # don't cross D boundary — avoids window spanning full H
                    dh_positions.append((d_out_idx, h_out_idx))
                num_dh_positions = len(dh_positions)

                # Determine if this dh position participates in H-chunking.
                d_out_current = dh_positions[0][0]
                h_out_current = dh_positions[0][1]
                h_chunk_enabled = tile_cfg.h_chunk_size > 1 and tile_cfg.num_dh_stacked == 1
                is_chunk_start = h_chunk_enabled and (h_out_current % tile_cfg.h_chunk_size == 0)

                # Build the chunk's dh_positions
                if is_chunk_start:
                    chunk_dh_positions = []
                    for h_chunk_idx in range(tile_cfg.h_chunk_size):
                        chunk_h_out = h_out_current + h_chunk_idx
                        if chunk_h_out >= cfg.H_out:
                            break
                        # Check we don't cross d_out boundary
                        chunk_flat = d_out_current * cfg.H_out + chunk_h_out
                        if chunk_flat >= tile_cfg.dh_end:
                            break
                        chunk_dh_positions.append((d_out_current, chunk_h_out))
                    actual_chunk_size = len(chunk_dh_positions)

                for w_start in range(0, cfg.W_out, tile_cfg.W_tile):
                    w_end = min(w_start + tile_cfg.W_tile, cfg.W_out)
                    w_tile_size = w_end - w_start
                    effective_free_dim = num_dh_positions * w_tile_size

                    # If this is the first h_out in an H-chunk, load the chunk's
                    # union input window for all c_in tiles.
                    if is_chunk_start:
                        chunk_preloaded_windows = []
                        c_in_tile_idx_load = 0
                        for c_in_start_load in range(0, cfg.C_in, tile_cfg.P_MAX):
                            c_in_end_load = min(c_in_start_load + tile_cfg.P_MAX, cfg.C_in)
                            global_idx_load = c_in_slot_counter + c_in_tile_idx_load
                            input_window_buf_load = input_window_slots[global_idx_load % len(input_window_slots)]
                            x_in_cin_load = x_in_batch.slice(dim=0, start=c_in_start_load, end=c_in_end_load, step=1)
                            loaded = _load_input_window_to_sbuf_3d(
                                x_in_cin=x_in_cin_load,
                                input_window_buf=input_window_buf_load,
                                cfg=cfg,
                                dh_positions=chunk_dh_positions,
                                w_start=w_start,
                                w_end=w_end,
                            )
                            chunk_preloaded_windows.append(loaded)
                            c_in_tile_idx_load += 1

                    slot_idx = w_out_tile_counter % mem_cfg.w_out_interleave
                    result_sbufs = result_sbuf_slots[slot_idx][:actual_group_size]
                    psum_bank_idx = (slot_idx * actual_group_size) % _NUM_PSUM_BANKS

                    # Pass preloaded windows if we're in an H-chunk
                    preloaded = chunk_preloaded_windows if h_chunk_enabled else None

                    _conv3d_output_tile(
                        x_in_batch=x_in_batch,
                        filters_cache=filters_cache,
                        bias_cache=bias_cache,
                        result_sbufs=result_sbufs,
                        input_window_slots=input_window_slots,
                        stacked_input_slots=stacked_input_slots,
                        cfg=cfg,
                        tile_cfg=tile_cfg,
                        c_out_tile_sizes=c_out_tile_sizes,
                        dh_positions=dh_positions,
                        w_start=w_start,
                        w_end=w_end,
                        psum_bank_idx=psum_bank_idx,
                        c_in_slot_offset=c_in_slot_counter,
                        preloaded_windows=preloaded,
                    )
                    c_in_slot_counter += tile_cfg.c_in_tile_count

                    # Store results from SBUF to HBM
                    for c_out_tile_idx in range(actual_group_size):
                        c_out_tile_start = c_out_group_start + c_out_tile_idx * tile_cfg.P_MAX
                        c_out_tile_end = c_out_tile_start + c_out_tile_sizes[c_out_tile_idx]

                        result_view = (
                            result_sbufs[c_out_tile_idx]
                            .slice(dim=0, start=0, end=c_out_tile_sizes[c_out_tile_idx], step=1)
                            .slice(dim=1, start=0, end=effective_free_dim, step=1)
                            .reshape_dim(1, (num_dh_positions, w_tile_size))
                        )
                        total_dh = cfg.D_out * cfg.H_out
                        y_out_view = (
                            y_out.select(dim=0, index=batch_idx)
                            .slice(dim=0, start=c_out_tile_start, end=c_out_tile_end, step=1)
                            .flatten_dims(1, 3)
                            .reshape_dim(1, (total_dh, cfg.W_out))
                            .slice(dim=1, start=dh_group_idx, end=dh_group_idx + num_dh_positions, step=1)
                            .slice(dim=2, start=w_start, end=w_end, step=1)
                        )
                        nisa.dma_copy(
                            dst=y_out_view,
                            src=result_view,
                        )

                    w_out_tile_counter += 1
                dh_group_idx += num_dh_positions

    # Free all heap allocations
    for _ in range(mem_cfg.stacked_input_interleave):
        for _ in range(tile_cfg.K_outer_tile_count):
            sbm.pop_heap()
    for _ in range(mem_cfg.input_window_interleave):
        sbm.pop_heap()
    for _ in range(mem_cfg.w_out_interleave):
        for _ in range(mem_cfg.c_out_interleave):
            sbm.pop_heap()
    for _ in range(tile_cfg.c_in_tile_count * tile_cfg.K_outer_tile_count):
        sbm.pop_heap()
    for _ in range(mem_cfg.c_out_interleave):
        if cfg.has_bias:
            sbm.pop_heap()

    return y_out


def _heap_align_waste(bytes_per_partition: int, align: int = _HEAP_ALIGN) -> int:
    """Compute worst-case alignment waste for a single SBM heap allocation."""
    return (align - (bytes_per_partition % align)) % align


def _decompose_k_position(k_position: int, K_h: int, K_w: int) -> tuple[int, int, int]:
    """Decompose a flat filter position index into (k_d, k_h, k_w) indices."""
    k_d_idx, k_hw_remainder = divmod(k_position, K_h * K_w)
    k_h_idx, k_w_idx = divmod(k_hw_remainder, K_w)
    return k_d_idx, k_h_idx, k_w_idx


def _input_pos_from_output(out_pos: int, stride: int, k_idx: int, dilation: int, pad: int, input_dilation: int) -> int:
    """Compute the input index for a given output position and filter position."""
    dilated_pos = out_pos * stride + k_idx * dilation - pad
    if dilated_pos < 0 or dilated_pos % input_dilation != 0:
        return -1
    return dilated_pos // input_dilation


def _compute_used_k_positions(cfg: "Conv3dConfig") -> list[int]:
    """
    Compute which flat filter positions are actually used.

    For each filter position (k_d, k_h, k_w), checks whether there exists any
    output position where the corresponding input position falls within valid
    (non-padded) bounds. With input dilation, positions that fall on inserted
    zeros are treated as invalid.

    Args:
        cfg: Conv3dConfig with all convolution parameters.

    Returns:
        List of flat filter position indices (into K_d*K_h*K_w) that are actually used.
    """
    K_d, K_h, K_w = cfg.K_d, cfg.K_h, cfg.K_w

    used_k_d = [False] * K_d
    for k_d in range(K_d):
        for d_out in range(cfg.D_out):
            d_in = _input_pos_from_output(
                d_out, cfg.stride_d, k_d, cfg.dilation_d, cfg.pad_d_left, cfg.input_dilation_d
            )
            if 0 <= d_in < cfg.D:
                used_k_d[k_d] = True
                break

    used_k_h = [False] * K_h
    for k_h in range(K_h):
        for h_out in range(cfg.H_out):
            h_in = _input_pos_from_output(h_out, cfg.stride_h, k_h, cfg.dilation_h, cfg.pad_h_top, cfg.input_dilation_h)
            if 0 <= h_in < cfg.H:
                used_k_h[k_h] = True
                break

    used_k_w = [False] * K_w
    for k_w in range(K_w):
        for w_out in range(cfg.W_out):
            w_in = _input_pos_from_output(
                w_out, cfg.stride_w, k_w, cfg.dilation_w, cfg.pad_w_left, cfg.input_dilation_w
            )
            if 0 <= w_in < cfg.W:
                used_k_w[k_w] = True
                break

    used_positions = []
    for k_d in range(K_d):
        for k_h in range(K_h):
            for k_w in range(K_w):
                if used_k_d[k_d] and used_k_h[k_h] and used_k_w[k_w]:
                    flat_idx = k_d * K_h * K_w + k_h * K_w + k_w
                    used_positions.append(flat_idx)

    return used_positions


@dataclass
class Conv3dConfig(nl.NKIObject):
    """Configuration for 3D convolution kernel parameters and input/output dimensions."""

    stride_d: int
    stride_h: int
    stride_w: int
    pad_d_left: int
    pad_d_right: int
    pad_h_top: int
    pad_h_bottom: int
    pad_w_left: int
    pad_w_right: int
    dilation_d: int
    dilation_h: int
    dilation_w: int
    input_dilation_d: int
    input_dilation_h: int
    input_dilation_w: int
    has_bias: bool
    has_activation: bool
    activation_fn: Optional[ActFnType]
    filter_shape: str
    flip_filter_taps_in_kernel: bool
    B: int
    C_in: int
    C_out: int
    D: int
    H: int
    W: int
    K_d: int
    K_h: int
    K_w: int
    D_out: int
    H_out: int
    W_out: int


@dataclass
class Conv3dTileConfig(nl.NKIObject):
    """Tiling configuration including partition sizes, tile counts, and sharding ranges."""

    P_MAX: int
    F_MAX: int
    PSUM_BANK_SIZE: int
    NUM_PSUM_BANKS: int
    W_tile: int
    c_out_tile_size_max: int
    c_in_tile_size_max: int
    c_in_tile_count: int
    c_out_tile_count: int
    K_outer_tile_count: int
    K_REP_max: int
    partition_stride_max: int
    stacked_filter_dim_max: int
    window_size_w_max: int
    C_out_start: int
    C_out_end: int
    C_out_local: int
    num_dh_stacked: int
    d_window_max: int
    h_window_max: int
    w_window_max: int
    shard_on_dh: bool
    dh_start: int
    dh_end: int
    used_k_positions: list[int]
    K_total_used: int
    h_chunk_size: int
    h_chunk_h_window_max: int
    # TODO: Determine optimal engine offload values using a cost model.
    tensor_copy_activation_engine_offload: int
    memset_gpsimd_engine_offload: int


@dataclass
class Conv3dMemoryConfig(nl.NKIObject):
    """Memory layout configuration for SBUF buffer allocation and interleaving."""

    dtype_size: int
    TOTAL_SBUF: int
    bias_size_per_tile: int
    filters_per_c_out_tile: int
    per_c_out_tile_outer: int
    per_c_out_tile_inner: int
    input_window_memory: int
    stacked_input_memory: int
    window_size_w_max: int
    c_out_interleave: int
    input_window_interleave: int
    stacked_input_interleave: int
    w_out_interleave: int
    num_w_out_tiles: int
    total_memory_required: int


def _extract_filter_dims(filters: nl.NkiTensor, filter_shape: str) -> tuple[int, int, int, int, int]:
    """
    Extract (K_d, K_h, K_w, C_in, C_out) from filters based on the declared filter_shape.

    Supported layouts:
        "KDHW_CI_CO": (K_d, K_h, K_w, C_in, C_out)
        "KDHW_CO_CI": (K_d, K_h, K_w, C_out, C_in)
    """
    if filter_shape == _FILTER_SHAPE_KDHW_CI_CO:
        K_d, K_h, K_w, C_in, C_out = filters.shape
    elif filter_shape == _FILTER_SHAPE_KDHW_CO_CI:
        K_d, K_h, K_w, C_out, C_in = filters.shape
    else:
        kernel_assert(
            False,
            f"Unsupported filter_shape '{filter_shape}'. Supported: {_SUPPORTED_FILTER_SHAPES}",
        )
    return K_d, K_h, K_w, C_in, C_out


def _build_conv3d_config(
    x_in: nl.NkiTensor,
    filters: nl.NkiTensor,
    bias: Optional[nl.NkiTensor],
    stride: tuple[int, int, int],
    padding: tuple[int, int, int, int, int, int],
    dilation: tuple[int, int, int],
    input_dilation: tuple[int, int, int],
    activation_fn: Optional[ActFnType],
    filter_shape: str,
    flip_filter_taps_in_kernel: bool = False,
) -> Conv3dConfig:
    """
    Build Conv3dConfig from input tensors and convolution parameters.

    Extracts dimensions from input/filter shapes and computes output spatial
    dimensions based on stride, padding, dilation, and input dilation settings.
    """
    stride_d, stride_h, stride_w = stride
    pad_d_left, pad_d_right, pad_h_top, pad_h_bottom, pad_w_left, pad_w_right = padding
    dilation_d, dilation_h, dilation_w = dilation
    input_dilation_d, input_dilation_h, input_dilation_w = input_dilation
    B, C_in, D, H, W = x_in.shape
    K_d, K_h, K_w, C_in_filt, C_out = _extract_filter_dims(filters, filter_shape)
    D_out = ((D - 1) * input_dilation_d + pad_d_left + pad_d_right - dilation_d * (K_d - 1)) // stride_d + 1
    H_out = ((H - 1) * input_dilation_h + pad_h_top + pad_h_bottom - dilation_h * (K_h - 1)) // stride_h + 1
    W_out = ((W - 1) * input_dilation_w + pad_w_left + pad_w_right - dilation_w * (K_w - 1)) // stride_w + 1
    return Conv3dConfig(
        stride_d=stride_d,
        stride_h=stride_h,
        stride_w=stride_w,
        pad_d_left=pad_d_left,
        pad_d_right=pad_d_right,
        pad_h_top=pad_h_top,
        pad_h_bottom=pad_h_bottom,
        pad_w_left=pad_w_left,
        pad_w_right=pad_w_right,
        dilation_d=dilation_d,
        dilation_h=dilation_h,
        dilation_w=dilation_w,
        input_dilation_d=input_dilation_d,
        input_dilation_h=input_dilation_h,
        input_dilation_w=input_dilation_w,
        has_bias=bias != None,
        has_activation=activation_fn != None,
        activation_fn=activation_fn,
        filter_shape=filter_shape,
        flip_filter_taps_in_kernel=flip_filter_taps_in_kernel,
        B=B,
        C_in=C_in,
        C_out=C_out,
        D=D,
        H=H,
        W=W,
        K_d=K_d,
        K_h=K_h,
        K_w=K_w,
        D_out=D_out,
        H_out=H_out,
        W_out=W_out,
    )


def _get_k_replication_params(c_in_tile_size: int, K_total: int) -> tuple[int, int]:
    """Determine K-replication count and partition stride based on input channel tile size."""
    if c_in_tile_size <= _PARTITION_STRIDE_32:
        return min(K_total, _MAX_K_REP_AT_32), _PARTITION_STRIDE_32
    elif c_in_tile_size <= _PARTITION_STRIDE_64:
        return min(K_total, _MAX_K_REP_AT_64), _PARTITION_STRIDE_64
    else:
        return 1, c_in_tile_size


def _calculate_union_window_size(cfg: Conv3dConfig, num_dh_stacked: int, w_tile: int) -> tuple[int, int, int]:
    """Calculate the union input window size for a group of stacked D-H output positions."""
    single_d_window = (cfg.K_d - 1) * cfg.dilation_d + 1
    single_h_window = (cfg.K_h - 1) * cfg.dilation_h + 1
    w_window = (w_tile - 1) * cfg.stride_w + (cfg.K_w - 1) * cfg.dilation_w + 1
    if num_dh_stacked == 1:
        return single_d_window, single_h_window, w_window
    max_d_out_in_group = (num_dh_stacked - 1 + cfg.H_out - 1) // cfg.H_out
    d_window_max = min(single_d_window + max_d_out_in_group * cfg.stride_d, cfg.D)
    max_h_out_in_group = min(num_dh_stacked - 1, cfg.H_out - 1)
    h_window_max = min(single_h_window + max_h_out_in_group * cfg.stride_h, cfg.H)
    return d_window_max, h_window_max, w_window


def _build_tile_config(
    cfg: Conv3dConfig,
    dtype_size: int,
    total_sbuf_budget: Optional[int] = None,
) -> Conv3dTileConfig:
    """Build tiling configuration with LNC sharding and iterative memory fitting."""
    P_MAX = nl.tile_size.pmax
    F_MAX = nl.tile_size.psum_fmax
    TOTAL_SBUF = total_sbuf_budget if total_sbuf_budget != None else nl.tile_size.total_available_sbuf_size
    _, n_prgs, prg_id = get_verified_program_sharding_info("conv3d_transpose", (0, 1))

    full_c_out_tile_count = div_ceil(cfg.C_out, P_MAX)
    total_dh_positions = cfg.D_out * cfg.H_out

    dh_work_per_nc = div_ceil(total_dh_positions, 2)
    cout_tiles_per_nc = div_ceil(full_c_out_tile_count, 2)
    dh_waste = 2 * dh_work_per_nc - total_dh_positions
    cout_waste = 2 * cout_tiles_per_nc - full_c_out_tile_count
    shard_on_dh = (total_dh_positions >= 2) and (dh_waste <= cout_waste)

    if n_prgs > 1 and shard_on_dh:
        C_out_start, C_out_end, C_out_local = 0, cfg.C_out, cfg.C_out
        dh_per_nc = div_ceil(total_dh_positions, n_prgs)
        dh_start = dh_per_nc * prg_id
        dh_end = min(dh_start + dh_per_nc, total_dh_positions)
    elif n_prgs > 1:
        C_out_per_nc = div_ceil(cfg.C_out, n_prgs)
        C_out_start = C_out_per_nc * prg_id
        C_out_end = min(C_out_start + C_out_per_nc, cfg.C_out)
        C_out_local = C_out_end - C_out_start
        dh_start, dh_end = 0, total_dh_positions
    else:
        C_out_start, C_out_end, C_out_local = 0, cfg.C_out, cfg.C_out
        dh_start, dh_end = 0, total_dh_positions
        shard_on_dh = False

    c_out_tile_size_max = min(P_MAX, C_out_local)
    c_in_tile_size_max = min(P_MAX, cfg.C_in)
    used_k_positions = _compute_used_k_positions(cfg)
    K_total_used = len(used_k_positions)
    K_REP_max, partition_stride_max = _get_k_replication_params(c_in_tile_size_max, K_total_used)
    K_outer_tile_count = div_ceil(K_total_used, K_REP_max)
    stacked_filter_dim_max = partition_stride_max * K_REP_max
    c_in_tile_count = div_ceil(cfg.C_in, P_MAX)
    c_out_tile_count = div_ceil(C_out_local, P_MAX)

    W_tile = min(cfg.W_out, F_MAX)
    num_dh_stacked = min(F_MAX // cfg.W_out, total_dh_positions) if cfg.W_out < F_MAX and total_dh_positions > 1 else 1

    while True:
        effective_free_dim = num_dh_stacked * W_tile
        d_window_max, h_window_max, w_window_max = _calculate_union_window_size(cfg, num_dh_stacked, W_tile)
        bias_mem = _BIAS_DTYPE_SIZE if cfg.has_bias else 0
        filter_mem = c_in_tile_count * K_outer_tile_count * c_out_tile_size_max * dtype_size
        min_mem = (
            bias_mem
            + filter_mem
            + effective_free_dim * dtype_size
            + d_window_max * h_window_max * w_window_max * dtype_size
            + K_outer_tile_count * effective_free_dim * dtype_size
        )
        if min_mem <= TOTAL_SBUF:
            break
        if num_dh_stacked > 1:
            num_dh_stacked = max(1, num_dh_stacked // 2)
        elif W_tile > 1:
            W_tile = max(1, W_tile // 2)
        else:
            break

    window_size_w_max = (W_tile - 1) * cfg.stride_w + (cfg.K_w - 1) * cfg.dilation_w + 1
    d_window_max, h_window_max, w_window_max = _calculate_union_window_size(cfg, num_dh_stacked, W_tile)

    # Compute H-chunk size for input data reuse across consecutive h_out positions.
    single_h_window = (cfg.K_h - 1) * cfg.dilation_h + 1
    num_w_tiles = div_ceil(cfg.W_out, W_tile)
    if num_dh_stacked == 1 and cfg.K_h > 1 and cfg.H_out > 1 and num_w_tiles == 1:
        h_chunk_size = cfg.K_h

        h_chunk_h_window = single_h_window + (h_chunk_size - 1) * cfg.stride_h
        h_chunk_h_window = min(h_chunk_h_window, cfg.H)

        effective_free_dim_check = num_dh_stacked * W_tile
        while h_chunk_size > 1:
            h_chunk_h_window = min(single_h_window + (h_chunk_size - 1) * cfg.stride_h, cfg.H)
            chunk_input_window_mem = d_window_max * h_chunk_h_window * w_window_max * dtype_size
            bias_mem_check = _BIAS_DTYPE_SIZE if cfg.has_bias else 0
            filter_mem_check = c_in_tile_count * K_outer_tile_count * c_out_tile_size_max * dtype_size

            min_mem_check = (
                bias_mem_check
                + filter_mem_check
                + effective_free_dim_check * dtype_size
                + chunk_input_window_mem
                + K_outer_tile_count * effective_free_dim_check * dtype_size
            )
            if min_mem_check <= TOTAL_SBUF:
                break
            h_chunk_size -= 1
        h_chunk_h_window_max = min(single_h_window + (h_chunk_size - 1) * cfg.stride_h, cfg.H)
    else:
        h_chunk_size = 1
        h_chunk_h_window_max = h_window_max

    tile_cfg = Conv3dTileConfig(
        P_MAX=P_MAX,
        F_MAX=F_MAX,
        PSUM_BANK_SIZE=_PSUM_BANK_SIZE,
        NUM_PSUM_BANKS=_NUM_PSUM_BANKS,
        W_tile=W_tile,
        c_out_tile_size_max=c_out_tile_size_max,
        c_in_tile_size_max=c_in_tile_size_max,
        c_in_tile_count=c_in_tile_count,
        c_out_tile_count=c_out_tile_count,
        K_outer_tile_count=K_outer_tile_count,
        K_REP_max=K_REP_max,
        partition_stride_max=partition_stride_max,
        stacked_filter_dim_max=stacked_filter_dim_max,
        window_size_w_max=window_size_w_max,
        C_out_start=C_out_start,
        C_out_end=C_out_end,
        C_out_local=C_out_local,
        num_dh_stacked=num_dh_stacked,
        d_window_max=d_window_max,
        h_window_max=h_window_max,
        w_window_max=w_window_max,
        shard_on_dh=shard_on_dh,
        dh_start=dh_start,
        dh_end=dh_end,
        used_k_positions=used_k_positions,
        K_total_used=K_total_used,
        h_chunk_size=h_chunk_size,
        h_chunk_h_window_max=h_chunk_h_window_max,
        tensor_copy_activation_engine_offload=4,
        memset_gpsimd_engine_offload=2,
    )

    K_total_full = cfg.K_d * cfg.K_h * cfg.K_w
    logger = get_logger("conv3d_transpose")
    logger.debug(
        f"TileConfig: W_tile={tile_cfg.W_tile}, num_dh_stacked={tile_cfg.num_dh_stacked}, "
        f"c_out_tile_size_max={tile_cfg.c_out_tile_size_max}, c_in_tile_size_max={tile_cfg.c_in_tile_size_max}, "
        f"c_in_tile_count={tile_cfg.c_in_tile_count}, c_out_tile_count={tile_cfg.c_out_tile_count}, "
        f"K_outer_tile_count={tile_cfg.K_outer_tile_count}, K_REP_max={tile_cfg.K_REP_max}, "
        f"K_total_used={tile_cfg.K_total_used}/{K_total_full}, "
        f"h_chunk_size={tile_cfg.h_chunk_size}, h_chunk_h_window_max={tile_cfg.h_chunk_h_window_max}, "
        f"shard_on_dh={tile_cfg.shard_on_dh}, dh_range=[{tile_cfg.dh_start},{tile_cfg.dh_end}), "
        f"C_out_range=[{tile_cfg.C_out_start},{tile_cfg.C_out_end})"
    )

    return tile_cfg


def _build_memory_config(
    cfg: Conv3dConfig,
    tile_cfg: Conv3dTileConfig,
    dtype_size: int,
    total_sbuf_budget: Optional[int] = None,
) -> Conv3dMemoryConfig:
    """Build memory configuration for SBUF buffer allocation and interleaving."""
    has_input_dilation = cfg.input_dilation_d > 1 or cfg.input_dilation_h > 1 or cfg.input_dilation_w > 1
    base_budget = total_sbuf_budget if total_sbuf_budget != None else nl.tile_size.total_available_sbuf_size
    TOTAL_SBUF = base_budget - _SBUF_RESERVE
    num_w_out_tiles = div_ceil(cfg.W_out, tile_cfg.W_tile)
    bias_size_per_tile = _BIAS_DTYPE_SIZE if cfg.has_bias else 0
    filters_per_c_out_tile = (
        tile_cfg.c_in_tile_count * tile_cfg.K_outer_tile_count * tile_cfg.c_out_tile_size_max * dtype_size
    )
    per_c_out_tile_outer = bias_size_per_tile + filters_per_c_out_tile
    effective_free_dim = tile_cfg.num_dh_stacked * tile_cfg.W_tile
    per_c_out_tile_inner = effective_free_dim * dtype_size
    input_window_memory = tile_cfg.d_window_max * tile_cfg.h_chunk_h_window_max * tile_cfg.w_window_max * dtype_size
    stacked_input_memory = tile_cfg.K_outer_tile_count * effective_free_dim * dtype_size
    bias_align_waste = _heap_align_waste(_BIAS_DTYPE_SIZE) if cfg.has_bias else 0
    result_align_waste = _heap_align_waste(effective_free_dim * dtype_size)
    input_window_align_waste = _heap_align_waste(input_window_memory)
    stacked_input_align_waste = _heap_align_waste(effective_free_dim * dtype_size)
    input_window_cost = input_window_memory + input_window_align_waste
    stacked_input_cost = stacked_input_memory + tile_cfg.K_outer_tile_count * stacked_input_align_waste
    filter_heap_align = _DMA_TRANSPOSE_ALIGN if cfg.filter_shape == _FILTER_SHAPE_KDHW_CO_CI else _HEAP_ALIGN

    c_out_interleave = 1
    w_out_interleave = _NUM_PSUM_BANKS
    input_window_interleave = 2
    stacked_input_interleave = 2

    found_fit = False
    for min_buf_count in (2, 1):
        if found_fit:
            break
        for try_c_out in range(tile_cfg.c_out_tile_count, 0, -1):
            if found_fit:
                break
            c_out_wide_try = try_c_out * tile_cfg.c_out_tile_size_max
            filter_align_waste_try = _heap_align_waste(c_out_wide_try * dtype_size, align=filter_heap_align)
            fixed_filter_align = tile_cfg.c_in_tile_count * tile_cfg.K_outer_tile_count * filter_align_waste_try
            outer_cost = try_c_out * per_c_out_tile_outer + try_c_out * bias_align_waste + fixed_filter_align
            for try_w_out in range(_NUM_PSUM_BANKS, 0, -1):
                inner_cost = try_w_out * try_c_out * (per_c_out_tile_inner + result_align_waste)
                min_total = (
                    outer_cost + inner_cost + min_buf_count * input_window_cost + min_buf_count * stacked_input_cost
                )
                if min_total <= TOTAL_SBUF:
                    c_out_interleave, w_out_interleave = try_c_out, try_w_out
                    input_window_interleave = min_buf_count
                    stacked_input_interleave = min_buf_count
                    found_fit = True
                    break

    kernel_assert(
        found_fit,
        f"Failed to find an SBUF-fitting memory configuration for conv3d_transpose. "
        f"TOTAL_SBUF={TOTAL_SBUF}, per_c_out_tile_outer={per_c_out_tile_outer}, "
        f"per_c_out_tile_inner={per_c_out_tile_inner}, "
        f"input_window_cost={input_window_cost}, stacked_input_cost={stacked_input_cost}, "
        f"c_out_tile_count={tile_cfg.c_out_tile_count}",
    )

    c_out_wide = c_out_interleave * tile_cfg.c_out_tile_size_max
    filter_align_waste = _heap_align_waste(c_out_wide * dtype_size, align=filter_heap_align)
    fixed_filter_align = tile_cfg.c_in_tile_count * tile_cfg.K_outer_tile_count * filter_align_waste
    baseline = (
        c_out_interleave * per_c_out_tile_outer
        + c_out_interleave * bias_align_waste
        + fixed_filter_align
        + w_out_interleave * c_out_interleave * (per_c_out_tile_inner + result_align_waste)
        + input_window_interleave * input_window_cost
        + stacked_input_interleave * stacked_input_cost
    )
    remaining = TOTAL_SBUF - baseline

    both_cost = input_window_cost + stacked_input_cost
    while remaining >= both_cost and both_cost > 0:
        input_window_interleave += 1
        stacked_input_interleave += 1
        remaining -= both_cost
    if remaining >= stacked_input_cost and stacked_input_cost > 0:
        stacked_input_interleave += 1
        remaining -= stacked_input_cost
    elif remaining >= input_window_cost and input_window_cost > 0:
        input_window_interleave += 1
        remaining -= input_window_cost

    # Account for SBM heap alignment overhead
    num_bias_allocs = c_out_interleave if cfg.has_bias else 0
    num_filter_allocs = tile_cfg.c_in_tile_count * tile_cfg.K_outer_tile_count
    num_result_allocs = w_out_interleave * c_out_interleave
    num_input_window_allocs = input_window_interleave
    num_stacked_input_allocs = stacked_input_interleave * tile_cfg.K_outer_tile_count

    alignment_overhead = (
        num_filter_allocs * filter_align_waste
        + num_bias_allocs * bias_align_waste
        + num_result_allocs * result_align_waste
        + num_input_window_allocs * input_window_align_waste
        + num_stacked_input_allocs * stacked_input_align_waste
    )

    total_memory_required = (
        w_out_interleave * c_out_interleave * per_c_out_tile_inner
        + input_window_interleave * input_window_memory
        + stacked_input_interleave * stacked_input_memory
        + c_out_interleave * per_c_out_tile_outer
        + alignment_overhead
    )

    mem_cfg = Conv3dMemoryConfig(
        dtype_size=dtype_size,
        TOTAL_SBUF=TOTAL_SBUF,
        bias_size_per_tile=bias_size_per_tile,
        filters_per_c_out_tile=filters_per_c_out_tile,
        per_c_out_tile_outer=per_c_out_tile_outer,
        per_c_out_tile_inner=per_c_out_tile_inner,
        input_window_memory=input_window_memory,
        stacked_input_memory=stacked_input_memory,
        window_size_w_max=tile_cfg.window_size_w_max,
        c_out_interleave=c_out_interleave,
        input_window_interleave=input_window_interleave,
        stacked_input_interleave=stacked_input_interleave,
        w_out_interleave=w_out_interleave,
        num_w_out_tiles=num_w_out_tiles,
        total_memory_required=total_memory_required,
    )

    logger = get_logger("conv3d_transpose")
    logger.info(
        f"MemoryConfig: c_out_interleave={mem_cfg.c_out_interleave}, "
        f"w_out_interleave={mem_cfg.w_out_interleave}, "
        f"input_window_interleave={mem_cfg.input_window_interleave}, "
        f"stacked_input_interleave={mem_cfg.stacked_input_interleave}, "
        f"alignment_overhead={alignment_overhead}, "
        f"total_memory_required={mem_cfg.total_memory_required}, TOTAL_SBUF={mem_cfg.TOTAL_SBUF}"
    )

    return mem_cfg


def _get_tensor_copy_engine(idx: int, modulo: int = 4) -> Any:
    """Alternate between vector and scalar engines for tensor copy pipelining.

    TODO: Determine optimal modulo using workload characteristics and cost model.
    """
    return nisa.scalar_engine if idx % modulo == 0 else nisa.vector_engine


def _get_memset_engine(idx: int, modulo: int = 2) -> Any:
    """Alternate between gpsimd and vector engines for memset pipelining.

    TODO: Determine optimal modulo using workload characteristics and cost model.
    """
    return nisa.gpsimd_engine if idx % modulo == 0 else nisa.vector_engine


def _validate_conv3d_inputs(
    x_in: nl.NkiTensor,
    filters: nl.NkiTensor,
    bias: Optional[nl.NkiTensor],
    cfg: Conv3dConfig,
) -> None:
    """Validate all input parameters for the 3D convolution kernel."""
    kernel_assert(
        cfg.filter_shape in _SUPPORTED_FILTER_SHAPES,
        f"Unsupported filter_shape '{cfg.filter_shape}'. Supported: {_SUPPORTED_FILTER_SHAPES}",
    )
    kernel_assert(cfg.dilation_d >= 1, f"Dilation D must be >= 1, got {cfg.dilation_d}")
    kernel_assert(cfg.dilation_h >= 1, f"Dilation H must be >= 1, got {cfg.dilation_h}")
    kernel_assert(cfg.dilation_w >= 1, f"Dilation W must be >= 1, got {cfg.dilation_w}")
    kernel_assert(cfg.stride_d >= 1, f"Stride D must be >= 1, got {cfg.stride_d}")
    kernel_assert(cfg.stride_h >= 1, f"Stride H must be >= 1, got {cfg.stride_h}")
    kernel_assert(cfg.stride_w >= 1, f"Stride W must be >= 1, got {cfg.stride_w}")
    kernel_assert(cfg.input_dilation_d >= 1, f"Input dilation D must be >= 1, got {cfg.input_dilation_d}")
    kernel_assert(cfg.input_dilation_h >= 1, f"Input dilation H must be >= 1, got {cfg.input_dilation_h}")
    kernel_assert(cfg.input_dilation_w >= 1, f"Input dilation W must be >= 1, got {cfg.input_dilation_w}")
    kernel_assert(
        cfg.pad_d_left >= 0 and cfg.pad_d_right >= 0,
        f"Padding D non-negative: ({cfg.pad_d_left}, {cfg.pad_d_right})",
    )
    kernel_assert(
        cfg.pad_h_top >= 0 and cfg.pad_h_bottom >= 0,
        f"Padding H non-negative: ({cfg.pad_h_top}, {cfg.pad_h_bottom})",
    )
    kernel_assert(
        cfg.pad_w_left >= 0 and cfg.pad_w_right >= 0,
        f"Padding W non-negative: ({cfg.pad_w_left}, {cfg.pad_w_right})",
    )
    kernel_assert(cfg.D_out >= 1, f"Output depth D_out must be >= 1, got {cfg.D_out}")
    kernel_assert(cfg.H_out >= 1, f"Output height H_out must be >= 1, got {cfg.H_out}")
    kernel_assert(cfg.W_out >= 1, f"Output width W_out must be >= 1, got {cfg.W_out}")
    if cfg.filter_shape == _FILTER_SHAPE_KDHW_CI_CO:
        filt_cin = filters.shape[3]
    else:  # KDHW_CO_CI
        filt_cin = filters.shape[4]
    kernel_assert(x_in.shape[1] == filt_cin, f"C_in mismatch: x_in={x_in.shape[1]} vs filters={filt_cin}")
    kernel_assert(x_in.dtype == filters.dtype, f"dtype mismatch: {x_in.dtype} vs {filters.dtype}")
    if bias != None:
        kernel_assert(x_in.dtype == bias.dtype, f"bias dtype mismatch: {x_in.dtype} vs {bias.dtype}")


# Memory Hierarchy 3: SBUF operations


def _compute_valid_w_range_for_k(
    cfg: Conv3dConfig,
    k_w_idx: int,
    w_start: int,
    w_end: int,
) -> tuple[int, int]:
    """
    Compute the valid w_out offset range [start, end) for a given filter W position.

    With input dilation, a w_out position is valid only if the dilated position
    (w_out * stride + k_w * dilation - pad) is divisible by input_dilation_w and
    the resulting actual input index is within [0, W).
    """
    w_tile_size = w_end - w_start
    if cfg.input_dilation_w == 1:
        base_w_in_first = w_start * cfg.stride_w + k_w_idx * cfg.dilation_w - cfg.pad_w_left
        if base_w_in_first < 0:
            k_w_valid_start = div_ceil(-base_w_in_first, cfg.stride_w)
        else:
            k_w_valid_start = 0
        base_w_in_last = (w_end - 1) * cfg.stride_w + k_w_idx * cfg.dilation_w - cfg.pad_w_left
        if base_w_in_last >= cfg.W:
            k_w_valid_end = w_tile_size - div_ceil(base_w_in_last - cfg.W + 1, cfg.stride_w)
        else:
            k_w_valid_end = w_tile_size
        return k_w_valid_start, k_w_valid_end

    # With input dilation: scan for first and last valid w_out offset
    k_w_valid_start = w_tile_size
    k_w_valid_end = 0
    for w_offset in range(w_tile_size):
        w_in = _input_pos_from_output(
            w_start + w_offset, cfg.stride_w, k_w_idx, cfg.dilation_w, cfg.pad_w_left, cfg.input_dilation_w
        )
        if 0 <= w_in < cfg.W:
            if w_offset < k_w_valid_start:
                k_w_valid_start = w_offset
            k_w_valid_end = w_offset + 1
    return k_w_valid_start, k_w_valid_end


def _compute_valid_free_range(
    cfg: Conv3dConfig,
    dh_positions: list[tuple[int, int]],
    w_start: int,
    w_end: int,
    used_k_positions: list[int],
    k_start: int,
    k_end: int,
) -> tuple[int, int]:
    """
    Compute the contiguous valid free-dim range for a K-outer tile.

    For each K position in [k_start, k_end), determines which (dh_idx, w_out)
    positions in the free dimension have at least one input position within valid
    bounds.
    """
    K_h, K_w = cfg.K_h, cfg.K_w
    w_tile_size = w_end - w_start
    num_dh_stacked = len(dh_positions)
    full_free_dim = num_dh_stacked * w_tile_size

    # Start with empty range and take union
    global_valid_start = full_free_dim
    global_valid_end = 0

    for k_idx in range(k_start, k_end):
        flat_k_pos = used_k_positions[k_idx]
        k_d_idx, k_h_idx, k_w_idx = _decompose_k_position(flat_k_pos, K_h, K_w)

        k_w_valid_start, k_w_valid_end = _compute_valid_w_range_for_k(cfg, k_w_idx, w_start, w_end)

        if k_w_valid_start >= k_w_valid_end:
            # This K position has no valid W positions
            continue

        # Find first and last valid dh positions for this K position
        first_valid_dh = -1
        last_valid_dh = -1
        for dh_idx in range(num_dh_stacked):
            d_out, h_out = dh_positions[dh_idx]
            d_in = _input_pos_from_output(
                d_out, cfg.stride_d, k_d_idx, cfg.dilation_d, cfg.pad_d_left, cfg.input_dilation_d
            )
            h_in = _input_pos_from_output(
                h_out, cfg.stride_h, k_h_idx, cfg.dilation_h, cfg.pad_h_top, cfg.input_dilation_h
            )
            if 0 <= d_in < cfg.D and 0 <= h_in < cfg.H:
                if first_valid_dh == -1:
                    first_valid_dh = dh_idx
                last_valid_dh = dh_idx

        if first_valid_dh == -1:
            # No valid dh positions for this K position
            continue

        # Valid free-dim range: [first_valid_dh * w_tile_size + k_w_valid_start,
        #                        last_valid_dh * w_tile_size + k_w_valid_end)
        k_valid_start = first_valid_dh * w_tile_size + k_w_valid_start
        k_valid_end = last_valid_dh * w_tile_size + k_w_valid_end

        # Union with global range
        global_valid_start = min(global_valid_start, k_valid_start)
        global_valid_end = max(global_valid_end, k_valid_end)

    if global_valid_start >= global_valid_end:
        return 0, 0

    return global_valid_start, global_valid_end


def _compute_unwritten_free_ranges(
    cfg: Conv3dConfig,
    tile_cfg: Conv3dTileConfig,
    dh_positions: list[tuple[int, int]],
    w_start: int,
    w_end: int,
) -> list[tuple[int, int]]:
    """
    Compute free-dim ranges that no nc_matmul will ever write for this output tile.
    """
    K_total_used = tile_cfg.K_total_used
    K_REP = tile_cfg.K_REP_max
    K_outer_tile_count = tile_cfg.K_outer_tile_count
    w_tile_size = w_end - w_start
    effective_free_dim = len(dh_positions) * w_tile_size

    # Build a written mask over the free dimension by unioning each K-outer tile's
    # valid range. Positions left False are never written by any matmul.
    written = [False] * effective_free_dim
    for k_outer_idx in range(K_outer_tile_count):
        k_start = k_outer_idx * K_REP
        k_end = min(k_start + K_REP, K_total_used)
        valid_start, valid_end = _compute_valid_free_range(
            cfg,
            dh_positions,
            w_start,
            w_end,
            tile_cfg.used_k_positions,
            k_start,
            k_end,
        )
        # Stacked K rows repeat the same W window: the columns between two windows stay unwritten.
        k_ranges = []
        for k_idx in range(k_start, k_end):
            k_ranges.append(
                _compute_valid_free_range(
                    cfg, dh_positions, w_start, w_end, tile_cfg.used_k_positions, k_idx, k_idx + 1
                )
            )
        w_lo, w_hi = valid_start % w_tile_size, (valid_end - 1) % w_tile_size + 1
        same_w = True
        for k_lo, k_hi in k_ranges:
            if k_lo >= k_hi or k_lo % w_tile_size != w_lo or (k_hi - 1) % w_tile_size + 1 != w_hi:
                same_w = False
        for pos in range(valid_start, valid_end):
            if not same_w or w_lo <= pos % w_tile_size < w_hi:
                written[pos] = True

    # Coalesce contiguous unwritten positions into ranges
    unwritten_ranges: list[tuple[int, int]] = []
    pos = 0
    while pos < effective_free_dim:
        if written[pos]:
            pos += 1
            continue
        gap_start = pos
        while pos < effective_free_dim and not written[pos]:
            pos += 1
        unwritten_ranges.append((gap_start, pos))
    return unwritten_ranges


def _scatter_input_to_stacked(
    input_window: Optional[nl.NkiTensor],
    stacked_input_bufs: list[nl.NkiTensor],
    cfg: Conv3dConfig,
    c_in_tile_size: int,
    dh_positions: list[tuple[int, int]],
    w_start: int,
    w_end: int,
    valid_d_start: int,
    valid_d_end: int,
    valid_h_start: int,
    valid_h_end: int,
    valid_w_start: int,
    valid_w_end: int,
    used_k_positions: list[int],
    tensor_copy_engine_idx: int,
    memset_engine_idx: int = 0,
    tensor_copy_engine_modulo: int = 4,
    memset_engine_modulo: int = 2,
) -> tuple[
    list[Optional[nl.NkiTensor]],
    list[int],
    list[int],
    list[int],
    list[int],
    list[int],
    list[int],
    list[bool],
    list[tuple[bool, int, int, int, int, int, int]],
]:
    """
    Scatter input window data into K-replicated stacked buffers for matmul.

    For each K-outer tile, maps the relevant input positions from the loaded
    input window into a stacked buffer layout where multiple filter positions
    are packed along the partition dimension. Handles padding by zero-initializing
    buffers or adjusting the free-dimension and stride of input tiles. Returns None
    for fully-padded K-outer tiles to skip unnecessary matmul operations.
    """
    K_h, K_w = cfg.K_h, cfg.K_w
    K_total_used = len(used_k_positions)
    w_tile_size = w_end - w_start
    num_dh_stacked = len(dh_positions)
    effective_free_dim = num_dh_stacked * w_tile_size
    K_REP, partition_stride = _get_k_replication_params(c_in_tile_size, K_total_used) if c_in_tile_size > 0 else (1, 1)
    K_outer_tile_count = div_ceil(K_total_used, K_REP)
    input_stacked_list: list[Optional[nl.NkiTensor]] = []
    valid_offsets: list[int] = []
    valid_sizes: list[int] = []
    valid_dh_starts: list[int] = []
    valid_dh_counts: list[int] = []
    valid_w_starts: list[int] = []
    valid_w_counts: list[int] = []
    use_strided_flags: list[bool] = []
    packed_info_list: list[tuple[bool, int, int, int, int, int, int]] = []

    has_input_dilation = cfg.input_dilation_d > 1 or cfg.input_dilation_h > 1 or cfg.input_dilation_w > 1
    use_packed_path = has_input_dilation and K_REP == 1 and input_window != None

    if has_input_dilation and not use_packed_path and input_window != None:
        for k_outer_pre_idx in range(K_outer_tile_count):
            k_start_pre = k_outer_pre_idx * K_REP
            k_end_pre = min(k_start_pre + K_REP, K_total_used)
            k_actual_pre = k_end_pre - k_start_pre
            stacked_filter_dim_pre = partition_stride * k_actual_pre
            raw_buf_pre = stacked_input_bufs[k_outer_pre_idx]
            vfs_pre, vfe_pre = _compute_valid_free_range(
                cfg, dh_positions, w_start, w_end, used_k_positions, k_start_pre, k_end_pre
            )
            if vfs_pre < vfe_pre:
                nisa.memset(
                    dst=raw_buf_pre[:stacked_filter_dim_pre, vfs_pre:vfe_pre],
                    value=0.0,
                    engine=_get_memset_engine(memset_engine_idx + k_outer_pre_idx, memset_engine_modulo),
                )

    for k_outer_idx in range(K_outer_tile_count):
        k_start = k_outer_idx * K_REP
        k_end = min(k_start + K_REP, K_total_used)
        k_actual = k_end - k_start
        stacked_filter_dim = partition_stride * k_actual
        raw_buf = stacked_input_bufs[k_outer_idx]

        # Compute the valid free-dim range for this K-outer tile
        valid_free_start, valid_free_end = _compute_valid_free_range(
            cfg,
            dh_positions,
            w_start,
            w_end,
            used_k_positions,
            k_start,
            k_end,
        )

        if valid_free_start >= valid_free_end:
            input_stacked_list.append(None)
            valid_offsets.append(0)
            valid_sizes.append(0)
            valid_dh_starts.append(0)
            valid_dh_counts.append(0)
            valid_w_starts.append(0)
            valid_w_counts.append(0)
            use_strided_flags.append(False)
            packed_info_list.append((False, 0, 1, 0, 0, 1, 0))
            continue

        valid_free_size = valid_free_end - valid_free_start
        first_valid_dh_idx_pre = valid_free_start // w_tile_size
        last_valid_dh_idx_pre = (valid_free_end - 1) // w_tile_size
        k_w_valid_start_pre = valid_free_start - first_valid_dh_idx_pre * w_tile_size
        k_w_valid_end_pre = valid_free_end - last_valid_dh_idx_pre * w_tile_size
        valid_dh_count_pre = last_valid_dh_idx_pre - first_valid_dh_idx_pre + 1
        has_w_padding = k_w_valid_start_pre > 0 or k_w_valid_end_pre < w_tile_size

        # Check if all K positions have the same W valid range
        all_k_same_w_range_pre = True
        if k_actual > 1 and valid_dh_count_pre > 1 and has_w_padding:
            for k_check_pre in range(k_actual):
                flat_k_pre = used_k_positions[k_start + k_check_pre]
                _, _, k_w_pre = _decompose_k_position(flat_k_pre, K_h, K_w)
                base_w_pre = w_start * cfg.stride_w + k_w_pre * cfg.dilation_w - cfg.pad_w_left
                this_w_start_pre = div_ceil(-base_w_pre, cfg.stride_w) if base_w_pre < 0 else 0
                last_w_pre = (w_end - 1) * cfg.stride_w + k_w_pre * cfg.dilation_w - cfg.pad_w_left
                this_w_end_pre = (
                    w_tile_size - div_ceil(last_w_pre - cfg.W + 1, cfg.stride_w) if last_w_pre >= cfg.W else w_tile_size
                )
                if this_w_start_pre != k_w_valid_start_pre or this_w_end_pre != k_w_valid_end_pre:
                    all_k_same_w_range_pre = False
                    break

        will_use_strided = all_k_same_w_range_pre and valid_dh_count_pre > 1 and has_w_padding

        # Check if any positions within the valid free-dim range need zero memset.
        needs_zero_init = partition_stride > c_in_tile_size or has_input_dilation
        if not needs_zero_init:
            first_valid_dh_idx = valid_free_start // w_tile_size
            last_valid_dh_idx = (valid_free_end - 1) // w_tile_size
            for dh_idx in range(first_valid_dh_idx, last_valid_dh_idx + 1):
                d_out, h_out = dh_positions[dh_idx]
                # Determine what portion of this dh's W range falls within the valid range
                dh_free_start = dh_idx * w_tile_size
                dh_free_end = (dh_idx + 1) * w_tile_size
                # Clip to the valid range
                check_w_start = max(dh_free_start, valid_free_start) - dh_free_start
                check_w_end = min(dh_free_end, valid_free_end) - dh_free_start
                for k_rep_idx in range(k_actual):
                    flat_k_pos = used_k_positions[k_start + k_rep_idx]
                    k_d_idx, k_h_idx, k_w_idx = _decompose_k_position(flat_k_pos, K_h, K_w)
                    d_in = _input_pos_from_output(
                        d_out, cfg.stride_d, k_d_idx, cfg.dilation_d, cfg.pad_d_left, cfg.input_dilation_d
                    )
                    h_in = _input_pos_from_output(
                        h_out, cfg.stride_h, k_h_idx, cfg.dilation_h, cfg.pad_h_top, cfg.input_dilation_h
                    )
                    if d_in < 0 or d_in >= cfg.D or h_in < 0 or h_in >= cfg.H:
                        needs_zero_init = True
                        break
                    # Check if W range within the valid portion has any padding
                    if not will_use_strided:
                        k_w_valid_start_check, k_w_valid_end_check = _compute_valid_w_range_for_k(
                            cfg, k_w_idx, w_start, w_end
                        )
                        if k_w_valid_start_check > check_w_start or k_w_valid_end_check < check_w_end:
                            needs_zero_init = True
                            break
                if needs_zero_init:
                    break

        """
        Decide whether this specific K-outer can use the packed layout.

        Requirements:
          - input dilation is active along at least one dim.
          - K_REP == 1
          - The single k_w has num_valid_w > 0 real w_out positions in this w_tile.
        """
        use_packed_this = False
        packed_phase_w_start = 0
        packed_phase_w_step = 1
        packed_num_valid_w = 0
        packed_phase_dh_start = 0
        packed_phase_dh_step = 1
        packed_num_valid_dh = 0
        if use_packed_path and k_actual == 1:
            flat_k_pos_single = used_k_positions[k_start]
            k_d_s, k_h_s, k_w_s = _decompose_k_position(flat_k_pos_single, K_h, K_w)
            kw_vs, kw_ve = _compute_valid_w_range_for_k(cfg, k_w_s, w_start, w_end)
            if kw_vs < kw_ve:
                packed_num_valid_w = 0
                for w_off_c in range(kw_vs, kw_ve):
                    w_in_c = _input_pos_from_output(
                        w_start + w_off_c,
                        cfg.stride_w,
                        k_w_s,
                        cfg.dilation_w,
                        cfg.pad_w_left,
                        cfg.input_dilation_w,
                    )
                    if valid_w_start <= w_in_c < valid_w_end:
                        packed_num_valid_w += 1
                valid_dh_idx_list = []
                for dh_idx_c in range(num_dh_stacked):
                    d_out_c, h_out_c = dh_positions[dh_idx_c]
                    d_in_c = _input_pos_from_output(
                        d_out_c, cfg.stride_d, k_d_s, cfg.dilation_d, cfg.pad_d_left, cfg.input_dilation_d
                    )
                    h_in_c = _input_pos_from_output(
                        h_out_c, cfg.stride_h, k_h_s, cfg.dilation_h, cfg.pad_h_top, cfg.input_dilation_h
                    )
                    if (
                        0 <= d_in_c < cfg.D
                        and 0 <= h_in_c < cfg.H
                        and valid_d_start <= d_in_c < valid_d_end
                        and valid_h_start <= h_in_c < valid_h_end
                    ):
                        valid_dh_idx_list.append(dh_idx_c)
                packed_num_valid_dh = len(valid_dh_idx_list)

                # Require valid dh indices to form an arithmetic progression so a single
                # strided PSUM slice can address them. This is always true when
                # num_dh_stacked == 1 and holds with stride == 1 given that dh_positions is a consecutive range.
                if packed_num_valid_dh > 0 and packed_num_valid_w > 0:
                    if packed_num_valid_dh == 1:
                        packed_phase_dh_start = valid_dh_idx_list[0]
                        packed_phase_dh_step = 1
                        use_packed_this = True
                    else:
                        step_dh = valid_dh_idx_list[1] - valid_dh_idx_list[0]
                        is_ap = step_dh >= 1
                        if is_ap:
                            for ap_check_idx in range(packed_num_valid_dh - 1):
                                if valid_dh_idx_list[ap_check_idx + 1] - valid_dh_idx_list[ap_check_idx] != step_dh:
                                    is_ap = False
                                    break
                        if is_ap:
                            packed_phase_dh_start = valid_dh_idx_list[0]
                            packed_phase_dh_step = step_dh
                            use_packed_this = True
                packed_phase_w_start = kw_vs
                packed_phase_w_step = cfg.input_dilation_w if cfg.input_dilation_w > 1 else 1

        if not use_packed_this and needs_zero_init and not has_input_dilation:
            nisa.memset(
                dst=raw_buf[:stacked_filter_dim, valid_free_start:valid_free_end],
                value=0.0,
                engine=_get_memset_engine(memset_engine_idx + k_outer_idx, memset_engine_modulo),
            )

        if input_window != None:
            for k_rep_idx in range(k_actual):
                partition_offset = k_rep_idx * partition_stride
                flat_k_pos = used_k_positions[k_start + k_rep_idx]
                k_d_idx, k_h_idx, k_w_idx = _decompose_k_position(flat_k_pos, K_h, K_w)

                if cfg.input_dilation_w == 1 and cfg.input_dilation_h == 1 and cfg.input_dilation_d == 1:
                    base_w_in = w_start * cfg.stride_w + k_w_idx * cfg.dilation_w - cfg.pad_w_left
                    first_valid_out = max(
                        0,
                        min(
                            div_ceil(valid_w_start - base_w_in, cfg.stride_w) if base_w_in < valid_w_start else 0,
                            w_tile_size,
                        ),
                    )
                    last_valid_out = max(
                        0,
                        min(
                            div_ceil(valid_w_end - base_w_in, cfg.stride_w)
                            if base_w_in + (w_tile_size - 1) * cfg.stride_w >= valid_w_end
                            else w_tile_size,
                            w_tile_size,
                        ),
                    )
                    if first_valid_out >= last_valid_out:
                        continue

                    src_w_start = base_w_in + first_valid_out * cfg.stride_w - valid_w_start
                    num_w_elements = last_valid_out - first_valid_out
                    src_w_end = src_w_start + (num_w_elements - 1) * cfg.stride_w + 1

                    dh_idx = 0
                    while dh_idx < num_dh_stacked:
                        d_out, h_out = dh_positions[dh_idx]
                        d_in = d_out * cfg.stride_d + k_d_idx * cfg.dilation_d - cfg.pad_d_left
                        h_in = h_out * cfg.stride_h + k_h_idx * cfg.dilation_h - cfg.pad_h_top
                        if d_in < valid_d_start or d_in >= valid_d_end or h_in < valid_h_start or h_in >= valid_h_end:
                            dh_idx += 1
                            continue

                        d_local_start = d_in - valid_d_start
                        h_local_start = h_in - valid_h_start
                        group_start_dh = dh_idx

                        num_h = 1
                        next_dh = dh_idx + 1
                        while next_dh < num_dh_stacked:
                            d_out_next, h_out_next = dh_positions[next_dh]
                            d_in_next = d_out_next * cfg.stride_d + k_d_idx * cfg.dilation_d - cfg.pad_d_left
                            h_in_next = h_out_next * cfg.stride_h + k_h_idx * cfg.dilation_h - cfg.pad_h_top
                            if d_in_next != d_in:
                                break
                            if h_in_next < valid_h_start or h_in_next >= valid_h_end:
                                break
                            expected_h_in = h_in + num_h * cfg.stride_h
                            if h_in_next != expected_h_in:
                                break
                            num_h += 1
                            next_dh += 1

                        num_d = 1
                        while next_dh + num_h - 1 < num_dh_stacked:
                            d_out_check, h_out_check = dh_positions[next_dh]
                            d_in_check = d_out_check * cfg.stride_d + k_d_idx * cfg.dilation_d - cfg.pad_d_left
                            h_in_check = h_out_check * cfg.stride_h + k_h_idx * cfg.dilation_h - cfg.pad_h_top
                            expected_d_in = d_in + num_d * cfg.stride_d
                            if d_in_check != expected_d_in:
                                break
                            if d_in_check < valid_d_start or d_in_check >= valid_d_end:
                                break
                            if h_in_check != h_in:
                                break
                            valid_d_group = True
                            for h_check_idx in range(1, num_h):
                                d_out_c, h_out_c = dh_positions[next_dh + h_check_idx]
                                d_in_c = d_out_c * cfg.stride_d + k_d_idx * cfg.dilation_d - cfg.pad_d_left
                                h_in_c = h_out_c * cfg.stride_h + k_h_idx * cfg.dilation_h - cfg.pad_h_top
                                if d_in_c != expected_d_in:
                                    valid_d_group = False
                                    break
                                expected_h_c = h_in + h_check_idx * cfg.stride_h
                                if h_in_c != expected_h_c:
                                    valid_d_group = False
                                    break
                                if h_in_c < valid_h_start or h_in_c >= valid_h_end:
                                    valid_d_group = False
                                    break
                            if not valid_d_group:
                                break
                            num_d += 1
                            next_dh += num_h

                        total_dh_in_group = num_d * num_h

                        if total_dh_in_group == 1:
                            dst_start = group_start_dh * w_tile_size + first_valid_out
                            dst_end = dst_start + num_w_elements
                            nisa.tensor_copy(
                                dst=raw_buf[partition_offset : partition_offset + c_in_tile_size, dst_start:dst_end],
                                src=input_window.slice(dim=0, start=0, end=c_in_tile_size, step=1)
                                .select(dim=1, index=d_local_start)
                                .select(dim=1, index=h_local_start)
                                .slice(dim=1, start=src_w_start, end=src_w_end, step=cfg.stride_w),
                                engine=_get_tensor_copy_engine(
                                    tensor_copy_engine_idx
                                    + group_start_dh * K_total_used
                                    + k_outer_idx * K_REP
                                    + k_rep_idx,
                                    tensor_copy_engine_modulo,
                                ),
                            )
                        elif num_d == 1:
                            h_local_end = h_local_start + (num_h - 1) * cfg.stride_h + 1
                            src_view = (
                                input_window.slice(dim=0, start=0, end=c_in_tile_size, step=1)
                                .select(dim=1, index=d_local_start)
                                .slice(dim=1, start=h_local_start, end=h_local_end, step=cfg.stride_h)
                                .slice(dim=2, start=src_w_start, end=src_w_end, step=cfg.stride_w)
                            )
                            dst_view = (
                                raw_buf.slice(
                                    dim=0, start=partition_offset, end=partition_offset + c_in_tile_size, step=1
                                )
                                .slice(dim=1, start=0, end=effective_free_dim, step=1)
                                .reshape_dim(1, (num_dh_stacked, w_tile_size))
                                .slice(dim=1, start=group_start_dh, end=group_start_dh + num_h, step=1)
                                .slice(dim=2, start=first_valid_out, end=last_valid_out, step=1)
                            )
                            nisa.tensor_copy(
                                dst=dst_view,
                                src=src_view,
                                engine=_get_tensor_copy_engine(
                                    tensor_copy_engine_idx
                                    + group_start_dh * K_total_used
                                    + k_outer_idx * K_REP
                                    + k_rep_idx,
                                    tensor_copy_engine_modulo,
                                ),
                            )
                        else:
                            d_local_end = d_local_start + (num_d - 1) * cfg.stride_d + 1
                            h_local_end = h_local_start + (num_h - 1) * cfg.stride_h + 1
                            src_view = (
                                input_window.slice(dim=0, start=0, end=c_in_tile_size, step=1)
                                .slice(dim=1, start=d_local_start, end=d_local_end, step=cfg.stride_d)
                                .slice(dim=2, start=h_local_start, end=h_local_end, step=cfg.stride_h)
                                .slice(dim=3, start=src_w_start, end=src_w_end, step=cfg.stride_w)
                            )
                            dst_view = (
                                raw_buf.slice(
                                    dim=0, start=partition_offset, end=partition_offset + c_in_tile_size, step=1
                                )
                                .slice(dim=1, start=0, end=effective_free_dim, step=1)
                                .reshape_dim(1, (num_dh_stacked, w_tile_size))
                                .slice(dim=1, start=group_start_dh, end=group_start_dh + total_dh_in_group, step=1)
                                .reshape_dim(1, (num_d, num_h))
                                .slice(dim=3, start=first_valid_out, end=last_valid_out, step=1)
                            )
                            nisa.tensor_copy(
                                dst=dst_view,
                                src=src_view,
                                engine=_get_tensor_copy_engine(
                                    tensor_copy_engine_idx
                                    + group_start_dh * K_total_used
                                    + k_outer_idx * K_REP
                                    + k_rep_idx,
                                    tensor_copy_engine_modulo,
                                ),
                            )

                        dh_idx = next_dh
                else:
                    # Input dilation path.
                    kw_valid_start, kw_valid_end = _compute_valid_w_range_for_k(cfg, k_w_idx, w_start, w_end)
                    if kw_valid_start >= kw_valid_end:
                        continue

                    # Find the first valid w_out offset and its input position
                    w_in_first = _input_pos_from_output(
                        w_start + kw_valid_start,
                        cfg.stride_w,
                        k_w_idx,
                        cfg.dilation_w,
                        cfg.pad_w_left,
                        cfg.input_dilation_w,
                    )
                    if w_in_first < valid_w_start or w_in_first >= valid_w_end:
                        continue
                    w_local_first = w_in_first - valid_w_start

                    # Count valid W positions
                    num_valid_w = 0
                    for w_off in range(kw_valid_start, kw_valid_end):
                        w_in = _input_pos_from_output(
                            w_start + w_off, cfg.stride_w, k_w_idx, cfg.dilation_w, cfg.pad_w_left, cfg.input_dilation_w
                        )
                        if valid_w_start <= w_in < valid_w_end:
                            num_valid_w += 1

                    if num_valid_w == 0:
                        continue

                    w_local_end = w_local_first + num_valid_w

                    if use_packed_this:
                        # Packed layout
                        valid_dh_row = 0
                        for dh_idx in range(num_dh_stacked):
                            d_out, h_out = dh_positions[dh_idx]
                            d_in = _input_pos_from_output(
                                d_out, cfg.stride_d, k_d_idx, cfg.dilation_d, cfg.pad_d_left, cfg.input_dilation_d
                            )
                            h_in = _input_pos_from_output(
                                h_out, cfg.stride_h, k_h_idx, cfg.dilation_h, cfg.pad_h_top, cfg.input_dilation_h
                            )
                            if (
                                d_in < valid_d_start
                                or d_in >= valid_d_end
                                or h_in < valid_h_start
                                or h_in >= valid_h_end
                            ):
                                continue
                            d_local = d_in - valid_d_start
                            h_local = h_in - valid_h_start
                            dst_start = valid_dh_row * num_valid_w
                            dst_end = dst_start + num_valid_w
                            dst_view = raw_buf.slice(
                                dim=0,
                                start=partition_offset,
                                end=partition_offset + c_in_tile_size,
                                step=1,
                            ).slice(dim=1, start=dst_start, end=dst_end, step=1)
                            src_view = (
                                input_window.slice(dim=0, start=0, end=c_in_tile_size, step=1)
                                .select(dim=1, index=d_local)
                                .select(dim=1, index=h_local)
                                .slice(dim=1, start=w_local_first, end=w_local_end, step=1)
                            )
                            nisa.tensor_copy(
                                dst=dst_view,
                                src=src_view,
                                engine=_get_tensor_copy_engine(
                                    tensor_copy_engine_idx
                                    + valid_dh_row * K_total_used
                                    + k_outer_idx * K_REP
                                    + k_rep_idx,
                                    tensor_copy_engine_modulo,
                                ),
                            )
                            valid_dh_row += 1
                    else:
                        # Non-packed layout
                        for dh_idx in range(num_dh_stacked):
                            d_out, h_out = dh_positions[dh_idx]
                            d_in = _input_pos_from_output(
                                d_out, cfg.stride_d, k_d_idx, cfg.dilation_d, cfg.pad_d_left, cfg.input_dilation_d
                            )
                            h_in = _input_pos_from_output(
                                h_out, cfg.stride_h, k_h_idx, cfg.dilation_h, cfg.pad_h_top, cfg.input_dilation_h
                            )
                            if (
                                d_in < valid_d_start
                                or d_in >= valid_d_end
                                or h_in < valid_h_start
                                or h_in >= valid_h_end
                            ):
                                continue
                            d_local = d_in - valid_d_start
                            h_local = h_in - valid_h_start
                            dst_base = dh_idx * w_tile_size + kw_valid_start
                            dst_end = dst_base + (num_valid_w - 1) * cfg.input_dilation_w + 1
                            dst_view = raw_buf.slice(
                                dim=0, start=partition_offset, end=partition_offset + c_in_tile_size, step=1
                            ).slice(dim=1, start=dst_base, end=dst_end, step=cfg.input_dilation_w)
                            src_view = (
                                input_window.slice(dim=0, start=0, end=c_in_tile_size, step=1)
                                .select(dim=1, index=d_local)
                                .select(dim=1, index=h_local)
                                .slice(dim=1, start=w_local_first, end=w_local_end, step=1)
                            )
                            nisa.tensor_copy(
                                dst=dst_view,
                                src=src_view,
                                engine=_get_tensor_copy_engine(
                                    tensor_copy_engine_idx + dh_idx * K_total_used + k_outer_idx * K_REP + k_rep_idx,
                                    tensor_copy_engine_modulo,
                                ),
                            )

        # Compute per-K dh and W valid ranges for strided matmul
        # These are the same values used in _compute_valid_free_range
        first_valid_dh_idx, k_w_valid_start_val = divmod(valid_free_start, w_tile_size)
        last_valid_dh_idx = (valid_free_end - 1) // w_tile_size
        k_w_valid_end_val = valid_free_end - last_valid_dh_idx * w_tile_size
        valid_dh_count = last_valid_dh_idx - first_valid_dh_idx + 1
        valid_w_count = k_w_valid_end_val - k_w_valid_start_val

        # Determine if strided matmul can be used: requires all K positions in the
        # tile to have the same W valid range. Note for K_REP=1 this is trivially true.
        all_k_same_w_range = True
        if k_actual > 1 and valid_dh_count > 1 and (k_w_valid_start_val > 0 or k_w_valid_end_val < w_tile_size):
            ref_w_start_check = k_w_valid_start_val
            ref_w_end_check = k_w_valid_end_val
            for k_check_idx in range(k_actual):
                flat_k_check = used_k_positions[k_start + k_check_idx]
                _, _, k_w_check = _decompose_k_position(flat_k_check, K_h, K_w)
                base_w_check = w_start * cfg.stride_w + k_w_check * cfg.dilation_w - cfg.pad_w_left
                if base_w_check < 0:
                    this_w_start = div_ceil(-base_w_check, cfg.stride_w)
                else:
                    this_w_start = 0
                last_w_check = (w_end - 1) * cfg.stride_w + k_w_check * cfg.dilation_w - cfg.pad_w_left
                if last_w_check >= cfg.W:
                    this_w_end = w_tile_size - div_ceil(last_w_check - cfg.W + 1, cfg.stride_w)
                else:
                    this_w_end = w_tile_size
                if this_w_start != ref_w_start_check or this_w_end != ref_w_end_check:
                    all_k_same_w_range = False
                    break

        use_strided = (
            all_k_same_w_range and valid_dh_count > 1 and (k_w_valid_start_val > 0 or k_w_valid_end_val < w_tile_size)
        )

        # Construct the moving tensor for matmul.
        if use_packed_this:
            # Packed layout
            packed_total = packed_num_valid_dh * packed_num_valid_w
            input_stacked_list.append(raw_buf[:stacked_filter_dim, :packed_total])
        elif use_strided:
            # Strided case
            input_strided = (
                raw_buf.slice(dim=0, start=0, end=stacked_filter_dim, step=1)
                .slice(dim=1, start=0, end=effective_free_dim, step=1)
                .reshape_dim(1, (num_dh_stacked, w_tile_size))
                .slice(dim=1, start=first_valid_dh_idx, end=first_valid_dh_idx + valid_dh_count, step=1)
                .slice(dim=2, start=k_w_valid_start_val, end=k_w_valid_end_val, step=1)
            )
            input_stacked_list.append(input_strided)
        else:
            # Contiguous case
            input_stacked_list.append(raw_buf[:stacked_filter_dim, valid_free_start:valid_free_end])

        valid_offsets.append(valid_free_start)
        valid_sizes.append(valid_free_size)
        valid_dh_starts.append(first_valid_dh_idx)
        valid_dh_counts.append(valid_dh_count)
        valid_w_starts.append(k_w_valid_start_val)
        valid_w_counts.append(valid_w_count)
        use_strided_flags.append(use_strided)
        packed_info_list.append(
            (
                use_packed_this,
                packed_phase_dh_start,
                packed_phase_dh_step,
                packed_num_valid_dh,
                packed_phase_w_start,
                packed_phase_w_step,
                packed_num_valid_w,
            )
        )
    return (
        input_stacked_list,
        valid_offsets,
        valid_sizes,
        valid_dh_starts,
        valid_dh_counts,
        valid_w_starts,
        valid_w_counts,
        use_strided_flags,
        packed_info_list,
    )


def _conv3d_matmul(
    input_stacked_list: list[Optional[nl.NkiTensor]],
    filters_stacked_list: list[list[nl.NkiTensor]],
    psum_tiles: list[nl.NkiTensor],
    valid_offsets: list[int],
    valid_sizes: list[int],
    effective_free_dim: int,
    num_dh_stacked: int,
    w_tile_size: int,
    valid_dh_starts: list[int],
    valid_dh_counts: list[int],
    valid_w_starts: list[int],
    valid_w_counts: list[int],
    use_strided_flags: list[bool],
    packed_info_list: list[tuple[bool, int, int, int, int, int, int]],
) -> None:
    """
    Accumulate matmul results across K-outer tiles into PSUM for all C_out tiles.

    Four dispatch paths:
      1. Packed (input-dilation, K_REP=1): moving tensor is a dense
         (c_in, n_valid_dh * n_valid_w) block holding only real input elements for
         this K-outer's phase.
      2. Full free dim: used when the entire effective_free_dim is valid.
      3. Contiguous sub-range: k_offset..k_offset+k_size contiguous slice of PSUM.
      4. Strided (num_dh * W) view: excludes W-padding per-dh row.
    """
    for k_outer_idx in range(len(input_stacked_list)):
        input_stacked = input_stacked_list[k_outer_idx]
        if input_stacked == None:
            continue
        (
            packed_used,
            p_dh_start,
            p_dh_step,
            p_n_dh,
            p_w_start,
            p_w_step,
            p_n_w,
        ) = packed_info_list[k_outer_idx]
        k_offset = valid_offsets[k_outer_idx]
        k_size = valid_sizes[k_outer_idx]
        dh_start = valid_dh_starts[k_outer_idx]
        dh_count = valid_dh_counts[k_outer_idx]
        w_start_k = valid_w_starts[k_outer_idx]
        w_count = valid_w_counts[k_outer_idx]
        for c_out_idx in range(len(psum_tiles)):
            if packed_used:
                # Packed path
                psum_sub = (
                    psum_tiles[c_out_idx]
                    .slice(dim=1, start=0, end=effective_free_dim, step=1)
                    .reshape_dim(1, (num_dh_stacked, w_tile_size))
                    .slice(
                        dim=1,
                        start=p_dh_start,
                        end=p_dh_start + (p_n_dh - 1) * p_dh_step + 1,
                        step=p_dh_step,
                    )
                    .slice(
                        dim=2,
                        start=p_w_start,
                        end=p_w_start + (p_n_w - 1) * p_w_step + 1,
                        step=p_w_step,
                    )
                )
                nisa.nc_matmul(
                    dst=psum_sub,
                    stationary=filters_stacked_list[c_out_idx][k_outer_idx],
                    moving=input_stacked,
                )
            elif k_offset == 0 and k_size == effective_free_dim:
                # Full free dim
                nisa.nc_matmul(
                    dst=psum_tiles[c_out_idx],
                    stationary=filters_stacked_list[c_out_idx][k_outer_idx],
                    moving=input_stacked,
                )
            elif not use_strided_flags[k_outer_idx]:
                # Contiguous path (single dh, full W, or K_REP>1 with different W ranges)
                psum_sub = psum_tiles[c_out_idx].slice(dim=1, start=k_offset, end=k_offset + k_size, step=1)
                nisa.nc_matmul(
                    dst=psum_sub,
                    stationary=filters_stacked_list[c_out_idx][k_outer_idx],
                    moving=input_stacked,
                )
            else:
                # Multiple dh positions with W-padding and K_REP=1
                psum_sub = (
                    psum_tiles[c_out_idx]
                    .slice(dim=1, start=0, end=effective_free_dim, step=1)
                    .reshape_dim(1, (num_dh_stacked, w_tile_size))
                    .slice(dim=1, start=dh_start, end=dh_start + dh_count, step=1)
                    .slice(dim=2, start=w_start_k, end=w_start_k + w_count, step=1)
                )
                nisa.nc_matmul(
                    dst=psum_sub,
                    stationary=filters_stacked_list[c_out_idx][k_outer_idx],
                    moving=input_stacked,
                )


def _conv3d_cin_tile(
    input_window: Optional[nl.NkiTensor],
    filters_for_cin: list[list[nl.NkiTensor]],
    psum_tiles: list[nl.NkiTensor],
    stacked_input_bufs: list[nl.NkiTensor],
    cfg: Conv3dConfig,
    c_in_tile_size: int,
    dh_positions: list[tuple[int, int]],
    w_start: int,
    w_end: int,
    valid_d_start: int,
    valid_d_end: int,
    valid_h_start: int,
    valid_h_end: int,
    valid_w_start: int,
    valid_w_end: int,
    used_k_positions: list[int],
    tensor_copy_engine_idx: int,
    effective_free_dim: int,
    tensor_copy_engine_modulo: int = 4,
    memset_engine_modulo: int = 2,
) -> None:
    """
    Process one C_in tile: scatter input into stacked layout and accumulate matmul into PSUM.

    Combines the scatter and matmul steps for a single input channel tile. First
    scatters the input window into K-replicated stacked buffers, then performs
    matmul accumulation across all C_out tiles.
    """
    w_tile_size = w_end - w_start
    num_dh_stacked = len(dh_positions)
    (
        input_stacked_list,
        valid_offsets,
        valid_sizes,
        v_dh_starts,
        v_dh_counts,
        v_w_starts,
        v_w_counts,
        v_strided_flags,
        v_packed_info,
    ) = _scatter_input_to_stacked(
        input_window=input_window,
        stacked_input_bufs=stacked_input_bufs,
        cfg=cfg,
        c_in_tile_size=c_in_tile_size,
        dh_positions=dh_positions,
        w_start=w_start,
        w_end=w_end,
        valid_d_start=valid_d_start,
        valid_d_end=valid_d_end,
        valid_h_start=valid_h_start,
        valid_h_end=valid_h_end,
        valid_w_start=valid_w_start,
        valid_w_end=valid_w_end,
        used_k_positions=used_k_positions,
        tensor_copy_engine_idx=tensor_copy_engine_idx,
        tensor_copy_engine_modulo=tensor_copy_engine_modulo,
        memset_engine_modulo=memset_engine_modulo,
    )
    _conv3d_matmul(
        input_stacked_list=input_stacked_list,
        filters_stacked_list=filters_for_cin,
        psum_tiles=psum_tiles,
        valid_offsets=valid_offsets,
        valid_sizes=valid_sizes,
        effective_free_dim=effective_free_dim,
        num_dh_stacked=num_dh_stacked,
        w_tile_size=w_tile_size,
        valid_dh_starts=v_dh_starts,
        valid_dh_counts=v_dh_counts,
        valid_w_starts=v_w_starts,
        valid_w_counts=v_w_counts,
        use_strided_flags=v_strided_flags,
        packed_info_list=v_packed_info,
    )


# Memory Hierarchy 2: HBM <-> SBUF interleaved with SBUF operations


def _apply_bias_activation_and_copy(
    psum_tiles: list[nl.NkiTensor],
    result_sbufs: list[nl.NkiTensor],
    bias_sbufs: list[Optional[nl.NkiTensor]],
    c_out_tile_sizes: list[int],
    has_bias: bool,
    has_activation: bool,
    activation_fn: Optional[ActFnType],
    effective_free_dim: int,
    unwritten_free_ranges: Optional[list[tuple[int, int]]] = None,
    memset_engine_modulo: int = 2,
) -> None:
    """
    Apply optional bias addition and activation, then copy PSUM results to SBUF.

    For each C_out tile, reads the accumulated PSUM result and applies bias
    addition and/or activation function as configured. If neither is needed,
    performs a direct tensor copy from PSUM to SBUF.
    """
    has_unwritten = unwritten_free_ranges != None and len(unwritten_free_ranges) > 0

    for c_out_tile_idx in range(len(result_sbufs)):
        psum_tile = psum_tiles[c_out_tile_idx]
        result_full = result_sbufs[c_out_tile_idx]
        bias_sbuf = bias_sbufs[c_out_tile_idx]
        c_out_tile_size = c_out_tile_sizes[c_out_tile_idx]
        result = result_full[:c_out_tile_size, :effective_free_dim]

        if has_bias and has_activation:
            nisa.tensor_scalar(dst=result, data=psum_tile, op0=nl.add, operand0=bias_sbuf)
            nisa.activation(dst=result, data=result, op=get_nl_act_fn_from_type(activation_fn))
        elif has_bias:
            nisa.tensor_scalar(dst=result, data=psum_tile, op0=nl.add, operand0=bias_sbuf)
        elif has_activation:
            nisa.activation(dst=result, data=psum_tile, op=get_nl_act_fn_from_type(activation_fn))
        else:
            nisa.tensor_copy(dst=result, src=psum_tile)

        if not has_unwritten:
            continue

        # Handle never-written to PSUM locations f(0 + bias)
        for gap_idx in range(len(unwritten_free_ranges)):
            gap_start, gap_end = unwritten_free_ranges[gap_idx]
            gap_result = result_full[:c_out_tile_size, gap_start:gap_end]
            nisa.memset(
                dst=gap_result,
                value=0.0,
                engine=_get_memset_engine(c_out_tile_idx + gap_idx, memset_engine_modulo),
            )
            if has_bias and has_activation:
                nisa.tensor_scalar(dst=gap_result, data=gap_result, op0=nl.add, operand0=bias_sbuf)
                nisa.activation(dst=gap_result, data=gap_result, op=get_nl_act_fn_from_type(activation_fn))
            elif has_bias:
                nisa.tensor_scalar(dst=gap_result, data=gap_result, op0=nl.add, operand0=bias_sbuf)
            elif has_activation:
                nisa.activation(dst=gap_result, data=gap_result, op=get_nl_act_fn_from_type(activation_fn))


def _load_input_window_to_sbuf_3d(
    x_in_cin: nl.NkiTensor,
    input_window_buf: nl.NkiTensor,
    cfg: Conv3dConfig,
    dh_positions: list[tuple[int, int]],
    w_start: int,
    w_end: int,
) -> tuple[Optional[nl.NkiTensor], int, int, int, int, int, int]:
    """
    Load the union input window from HBM into an SBUF buffer via DMA.

    Computes the bounding box of all receptive fields for the given D-H output
    positions and W tile range, clips to valid input bounds, and issues a single
    DMA copy. Returns None if the entire window falls in padding.
    """
    c_in_tile_size = x_in_cin.shape[0]

    union_d_start, union_d_end = cfg.D, 0
    union_h_start, union_h_end = cfg.H, 0
    for dh_idx in range(len(dh_positions)):
        d_out, h_out = dh_positions[dh_idx]
        for k_d in range(cfg.K_d):
            d_in = _input_pos_from_output(
                d_out, cfg.stride_d, k_d, cfg.dilation_d, cfg.pad_d_left, cfg.input_dilation_d
            )
            if 0 <= d_in < cfg.D:
                union_d_start = min(union_d_start, d_in)
                union_d_end = max(union_d_end, d_in + 1)
        for k_h in range(cfg.K_h):
            h_in = _input_pos_from_output(h_out, cfg.stride_h, k_h, cfg.dilation_h, cfg.pad_h_top, cfg.input_dilation_h)
            if 0 <= h_in < cfg.H:
                union_h_start = min(union_h_start, h_in)
                union_h_end = max(union_h_end, h_in + 1)

    union_w_start, union_w_end = cfg.W, 0
    for w_out in range(w_start, w_end):
        for k_w in range(cfg.K_w):
            w_in = _input_pos_from_output(
                w_out, cfg.stride_w, k_w, cfg.dilation_w, cfg.pad_w_left, cfg.input_dilation_w
            )
            if 0 <= w_in < cfg.W:
                union_w_start = min(union_w_start, w_in)
                union_w_end = max(union_w_end, w_in + 1)

    valid_d_start, valid_d_end = union_d_start, union_d_end
    valid_h_start, valid_h_end = union_h_start, union_h_end
    valid_w_start, valid_w_end = union_w_start, union_w_end

    if valid_d_start >= valid_d_end or valid_h_start >= valid_h_end or valid_w_start >= valid_w_end:
        return None, valid_d_start, valid_d_end, valid_h_start, valid_h_end, valid_w_start, valid_w_end

    d_window_size = valid_d_end - valid_d_start
    h_window_size = valid_h_end - valid_h_start
    w_window_size = valid_w_end - valid_w_start

    nisa.dma_copy(
        dst=input_window_buf[:c_in_tile_size, :d_window_size, :h_window_size, :w_window_size],
        src=x_in_cin.slice(dim=1, start=valid_d_start, end=valid_d_end, step=1)
        .slice(dim=2, start=valid_h_start, end=valid_h_end, step=1)
        .slice(dim=3, start=valid_w_start, end=valid_w_end, step=1),
    )
    return input_window_buf, valid_d_start, valid_d_end, valid_h_start, valid_h_end, valid_w_start, valid_w_end


def _conv3d_output_tile(
    x_in_batch: nl.NkiTensor,
    filters_cache: list[list[list[nl.NkiTensor]]],
    bias_cache: list[Optional[nl.NkiTensor]],
    result_sbufs: list[nl.NkiTensor],
    input_window_slots: list[nl.NkiTensor],
    stacked_input_slots: list[list[nl.NkiTensor]],
    cfg: Conv3dConfig,
    tile_cfg: Conv3dTileConfig,
    c_out_tile_sizes: list[int],
    dh_positions: list[tuple[int, int]],
    w_start: int,
    w_end: int,
    psum_bank_idx: int,
    c_in_slot_offset: int = 0,
    preloaded_windows: Optional[list[tuple]] = None,
) -> None:
    """
    Compute one output tile by iterating over C_in tiles with multi-buffered I/O.

    When the number of c_out tiles exceeds NUM_PSUM_BANKS, processes them in
    sub-groups that fit within the available PSUM banks. For each sub-group:
    iterates over all C_in tiles (load input, scatter, matmul), then flushes
    PSUM results to SBUF before reusing the banks for the next sub-group.
    """
    num_c_out_tiles = len(result_sbufs)
    w_tile_size = w_end - w_start
    num_dh_stacked = len(dh_positions)
    effective_free_dim = num_dh_stacked * w_tile_size
    has_input_dilation = cfg.input_dilation_d > 1 or cfg.input_dilation_h > 1 or cfg.input_dilation_w > 1

    # Free-dim positions whose entire receptive field is padding receive no matmul.
    unwritten_free_ranges = _compute_unwritten_free_ranges(cfg, tile_cfg, dh_positions, w_start, w_end)

    # Process c_out tiles in sub-groups that fit within PSUM banks
    for sub_group_start in range(0, num_c_out_tiles, _NUM_PSUM_BANKS):
        sub_group_end = min(sub_group_start + _NUM_PSUM_BANKS, num_c_out_tiles)
        sub_group_size = sub_group_end - sub_group_start

        # Allocate PSUM banks for this sub-group
        psum_tiles = []
        for sg_idx in range(sub_group_size):
            c_out_tile_idx = sub_group_start + sg_idx
            psum_tiles.append(
                nl.ndarray(
                    shape=(c_out_tile_sizes[c_out_tile_idx], effective_free_dim),
                    dtype=nl.float32,
                    buffer=nl.psum,
                    address=(0, (psum_bank_idx + sg_idx) % _NUM_PSUM_BANKS * _PSUM_BANK_SIZE),
                )
            )

        if has_input_dilation:
            for sg_idx in range(sub_group_size):
                nisa.memset(dst=psum_tiles[sg_idx], value=0.0)

        # Iterate over all C_in tiles for this sub-group
        c_in_tile_idx = 0
        for c_in_start in range(0, cfg.C_in, tile_cfg.P_MAX):
            c_in_end = min(c_in_start + tile_cfg.P_MAX, cfg.C_in)
            c_in_tile_size = c_in_end - c_in_start

            # Multi-buffer slot selection
            global_idx = c_in_slot_offset + c_in_tile_idx
            input_window_buf = input_window_slots[global_idx % len(input_window_slots)]
            stacked_input_bufs = stacked_input_slots[global_idx % len(stacked_input_slots)]

            if preloaded_windows != None:
                input_window, valid_d_start, valid_d_end, valid_h_start, valid_h_end, valid_w_start, valid_w_end = (
                    preloaded_windows[c_in_tile_idx]
                )
            else:
                x_in_cin = x_in_batch.slice(dim=0, start=c_in_start, end=c_in_end, step=1)
                input_window, valid_d_start, valid_d_end, valid_h_start, valid_h_end, valid_w_start, valid_w_end = (
                    _load_input_window_to_sbuf_3d(
                        x_in_cin=x_in_cin,
                        input_window_buf=input_window_buf,
                        cfg=cfg,
                        dh_positions=dh_positions,
                        w_start=w_start,
                        w_end=w_end,
                    )
                )

            # Get filters for this sub-group
            filters_for_cin = []
            for sg_idx in range(sub_group_size):
                c_out_tile_idx = sub_group_start + sg_idx
                filters_for_cin.append(filters_cache[c_out_tile_idx][c_in_tile_idx])

            _conv3d_cin_tile(
                input_window=input_window,
                filters_for_cin=filters_for_cin,
                psum_tiles=psum_tiles,
                stacked_input_bufs=stacked_input_bufs,
                cfg=cfg,
                c_in_tile_size=c_in_tile_size,
                dh_positions=dh_positions,
                w_start=w_start,
                w_end=w_end,
                valid_d_start=valid_d_start,
                valid_d_end=valid_d_end,
                valid_h_start=valid_h_start,
                valid_h_end=valid_h_end,
                valid_w_start=valid_w_start,
                valid_w_end=valid_w_end,
                used_k_positions=tile_cfg.used_k_positions,
                tensor_copy_engine_idx=c_in_tile_idx * tile_cfg.K_total_used,
                effective_free_dim=effective_free_dim,
                tensor_copy_engine_modulo=tile_cfg.tensor_copy_activation_engine_offload,
                memset_engine_modulo=tile_cfg.memset_gpsimd_engine_offload,
            )
            c_in_tile_idx += 1

        # Flush this sub-group's PSUM results to SBUF
        sub_result_sbufs = result_sbufs[sub_group_start:sub_group_end]
        sub_bias_sbufs = bias_cache[sub_group_start:sub_group_end]
        sub_c_out_tile_sizes = c_out_tile_sizes[sub_group_start:sub_group_end]
        _apply_bias_activation_and_copy(
            psum_tiles=psum_tiles,
            result_sbufs=sub_result_sbufs,
            bias_sbufs=sub_bias_sbufs,
            c_out_tile_sizes=sub_c_out_tile_sizes,
            has_bias=cfg.has_bias,
            has_activation=cfg.has_activation,
            activation_fn=cfg.activation_fn,
            effective_free_dim=effective_free_dim,
            unwritten_free_ranges=unwritten_free_ranges,
            memset_engine_modulo=tile_cfg.memset_gpsimd_engine_offload,
        )


# Memory Hierarchy 1: HBM <-> SBUF


def _allocate_filter_bias_buffers(
    sbm: SbufManager,
    cfg: Conv3dConfig,
    tile_cfg: Conv3dTileConfig,
    mem_cfg: Conv3dMemoryConfig,
    dtype,
) -> tuple[list[Optional[nl.NkiTensor]], list[list[nl.NkiTensor]]]:
    """
    Allocate SBUF heap buffers for bias and filter storage.

    Creates interleaved bias buffers (one per C_out tile in the interleave group)
    and filter buffers indexed by [c_in_tile][k_outer_tile].
    """
    c_out_wide = mem_cfg.c_out_interleave * tile_cfg.c_out_tile_size_max

    bias_bufs: list[Optional[nl.NkiTensor]] = []
    for tile_idx in range(mem_cfg.c_out_interleave):
        if cfg.has_bias:
            bias_bufs.append(
                sbm.alloc_heap(
                    shape=(tile_cfg.c_out_tile_size_max, 1),
                    dtype=nl.float32,
                    name=f"bias_{tile_idx}",
                )
            )
        else:
            bias_bufs.append(None)

    filter_align = _DMA_TRANSPOSE_ALIGN if cfg.filter_shape == _FILTER_SHAPE_KDHW_CO_CI else None
    filter_bufs: list[list[nl.NkiTensor]] = []
    for cin_idx in range(tile_cfg.c_in_tile_count):
        cin_filters: list[nl.NkiTensor] = []
        for k_idx in range(tile_cfg.K_outer_tile_count):
            cin_filters.append(
                sbm.alloc_heap(
                    shape=(tile_cfg.stacked_filter_dim_max, c_out_wide),
                    dtype=dtype,
                    name=f"filter_cin{cin_idx}_k{k_idx}",
                    align=filter_align,
                )
            )
        cin_filters_list = cin_filters
        filter_bufs.append(cin_filters_list)

    return bias_bufs, filter_bufs


def _load_bias_into_buf(
    bias: nl.NkiTensor,
    bias_buf: nl.NkiTensor,
    c_out_start: int,
    c_out_end: int,
) -> nl.NkiTensor:
    """Load a slice of the bias tensor from HBM into an SBUF buffer via DMA."""
    c_out_size = c_out_end - c_out_start
    nisa.dma_copy(
        dst=bias_buf[:c_out_size, 0],
        src=bias.slice(dim=0, start=c_out_start, end=c_out_end, step=1),
    )
    return bias_buf.slice(dim=0, start=0, end=c_out_size, step=1)


def _load_filters_into_bufs(
    filters: nl.NkiTensor,
    filter_bufs: list[nl.NkiTensor],
    cfg: Conv3dConfig,
    c_in_start: int,
    c_in_end: int,
    c_out_group_start: int,
    c_out_group_end: int,
    used_k_positions: list[int],
    memset_engine_idx: int = 0,
    memset_engine_modulo: int = 2,
) -> None:
    """
    Load filter weights from HBM into K-replicated stacked SBUF buffers.

    For each K-outer tile, packs multiple filter positions along the partition
    dimension with the appropriate partition stride. Zero-initializes buffers
    when the partition stride exceeds the C_in tile size to handle padding.
    """
    K_d, K_h, K_w = cfg.K_d, cfg.K_h, cfg.K_w
    K_total_used = len(used_k_positions)
    c_in_size = c_in_end - c_in_start
    c_out_wide = c_out_group_end - c_out_group_start
    K_REP, partition_stride = _get_k_replication_params(c_in_size, K_total_used)
    K_outer_tile_count = div_ceil(K_total_used, K_REP)

    use_dma_transpose = cfg.filter_shape == _FILTER_SHAPE_KDHW_CO_CI
    dge_mode = nisa.dge_mode.hwdge if cfg.filter_shape == _FILTER_SHAPE_KDHW_CI_CO else None

    for k_outer_idx in range(K_outer_tile_count):
        k_start = k_outer_idx * K_REP
        k_end = min(k_start + K_REP, K_total_used)
        k_actual = k_end - k_start
        stacked_filter_dim = partition_stride * k_actual
        raw_buf = filter_bufs[k_outer_idx]

        if partition_stride > c_in_size:
            nisa.memset(
                dst=raw_buf[:stacked_filter_dim, :c_out_wide],
                value=0.0,
                engine=_get_memset_engine(memset_engine_idx + k_outer_idx, memset_engine_modulo),
            )

        for k_rep_idx in range(k_actual):
            partition_offset = k_rep_idx * partition_stride
            flat_k_pos = used_k_positions[k_start + k_rep_idx]
            k_d_idx, k_h_idx, k_w_idx = _decompose_k_position(flat_k_pos, K_h, K_w)
            if cfg.flip_filter_taps_in_kernel:
                k_d_idx = K_d - 1 - k_d_idx
                k_h_idx = K_h - 1 - k_h_idx
                k_w_idx = K_w - 1 - k_w_idx
            if use_dma_transpose:
                # KDHW_CO_CI
                src_view = (
                    filters.select(dim=0, index=k_d_idx)
                    .select(dim=0, index=k_h_idx)
                    .select(dim=0, index=k_w_idx)
                    .slice(dim=0, start=c_out_group_start, end=c_out_group_start + c_out_wide, step=1)
                    .slice(dim=1, start=c_in_start, end=c_in_end, step=1)
                )
                nisa.dma_transpose(
                    dst=raw_buf[partition_offset : partition_offset + c_in_size, :c_out_wide],
                    src=src_view,
                )
            else:
                if cfg.filter_shape == _FILTER_SHAPE_KDHW_CI_CO:
                    src_view = (
                        filters.select(dim=0, index=k_d_idx)
                        .select(dim=0, index=k_h_idx)
                        .select(dim=0, index=k_w_idx)
                        .slice(dim=0, start=c_in_start, end=c_in_end, step=1)
                        .slice(dim=1, start=c_out_group_start, end=c_out_group_start + c_out_wide, step=1)
                    )
                else:
                    src_view = (
                        filters.select(dim=0, index=k_d_idx)
                        .select(dim=0, index=k_h_idx)
                        .select(dim=0, index=k_w_idx)
                        .slice(dim=0, start=c_out_group_start, end=c_out_group_start + c_out_wide, step=1)
                        .slice(dim=1, start=c_in_start, end=c_in_end, step=1)
                        .permute((1, 0))
                    )
                if dge_mode != None:
                    nisa.dma_copy(
                        dst=raw_buf[partition_offset : partition_offset + c_in_size, :c_out_wide],
                        src=src_view,
                        dge_mode=dge_mode,
                    )
                else:
                    nisa.dma_copy(
                        dst=raw_buf[partition_offset : partition_offset + c_in_size, :c_out_wide],
                        src=src_view,
                    )


def _load_bias_and_filters_for_c_out_group(
    filters: nl.NkiTensor,
    bias: Optional[nl.NkiTensor],
    cfg: Conv3dConfig,
    tile_cfg: Conv3dTileConfig,
    c_out_group_start: int,
    c_out_group_end: int,
    pre_bias_bufs: list[Optional[nl.NkiTensor]],
    pre_filter_bufs: list[list[nl.NkiTensor]],
) -> tuple[list[int], list[Optional[nl.NkiTensor]], list[list[list[nl.NkiTensor]]]]:
    """
    Load bias and filter weights for an entire C_out interleave group.

    Loads bias per c_out tile, then loads all filter weights for the entire
    c_out group. Returns sliced views for each c_out tile.
    """
    actual_group_size = div_ceil(c_out_group_end - c_out_group_start, tile_cfg.P_MAX)
    c_out_tile_sizes = []
    bias_cache: list[Optional[nl.NkiTensor]] = []

    for c_out_tile_idx in range(actual_group_size):
        c_out_tile_start = c_out_group_start + c_out_tile_idx * tile_cfg.P_MAX
        c_out_tile_end = min(c_out_tile_start + tile_cfg.P_MAX, tile_cfg.C_out_end)
        c_out_tile_size = c_out_tile_end - c_out_tile_start
        c_out_tile_sizes.append(c_out_tile_size)

        if cfg.has_bias:
            bias_cache.append(
                _load_bias_into_buf(
                    bias,
                    pre_bias_bufs[c_out_tile_idx],
                    c_out_tile_start,
                    c_out_tile_end,
                )
            )
        else:
            bias_cache.append(None)

    K_total_used = len(tile_cfg.used_k_positions)
    K_REP, partition_stride = _get_k_replication_params(tile_cfg.c_in_tile_size_max, K_total_used)
    K_outer_tile_count = div_ceil(K_total_used, K_REP)

    for c_in_tile_idx in range(tile_cfg.c_in_tile_count):
        c_in_start = c_in_tile_idx * tile_cfg.P_MAX
        c_in_end = min(c_in_start + tile_cfg.P_MAX, cfg.C_in)
        _load_filters_into_bufs(
            filters,
            pre_filter_bufs[c_in_tile_idx],
            cfg,
            c_in_start,
            c_in_end,
            c_out_group_start,
            c_out_group_end,
            used_k_positions=tile_cfg.used_k_positions,
            memset_engine_modulo=tile_cfg.memset_gpsimd_engine_offload,
        )

    filters_cache: list[list[list[nl.NkiTensor]]] = []
    for c_out_tile_idx in range(actual_group_size):
        c_out_offset = c_out_tile_idx * tile_cfg.P_MAX
        c_out_tile_size = c_out_tile_sizes[c_out_tile_idx]
        tile_filters: list[list[nl.NkiTensor]] = []
        for c_in_tile_idx in range(tile_cfg.c_in_tile_count):
            c_in_size = min(tile_cfg.P_MAX, cfg.C_in - c_in_tile_idx * tile_cfg.P_MAX)
            K_REP_cin, partition_stride_cin = _get_k_replication_params(c_in_size, K_total_used)
            K_outer_tile_count_cin = div_ceil(K_total_used, K_REP_cin)
            cin_k_views: list[nl.NkiTensor] = []
            for k_outer_idx in range(K_outer_tile_count_cin):
                k_start = k_outer_idx * K_REP_cin
                k_end = min(k_start + K_REP_cin, K_total_used)
                k_actual = k_end - k_start
                stacked_filter_dim = partition_stride_cin * k_actual
                wide_buf = pre_filter_bufs[c_in_tile_idx][k_outer_idx]
                cin_k_views.append(wide_buf[:stacked_filter_dim, c_out_offset : c_out_offset + c_out_tile_size])
            tile_filters.append(cin_k_views)
        filters_cache.append(tile_filters)

    return c_out_tile_sizes, bias_cache, filters_cache


@nki.jit
def conv3d_transpose(
    x_in: nl.NkiTensor,
    filters: nl.NkiTensor,
    bias: Optional[nl.NkiTensor] = None,
    stride: tuple[int, int, int] = (1, 1, 1),
    padding: tuple[int, int, int, int, int, int] = (0, 0, 0, 0, 0, 0),
    dilation: tuple[int, int, int] = (1, 1, 1),
    output_padding: tuple[int, int, int] = (0, 0, 0),
    activation_fn: Optional[ActFnType] = None,
    lnc_shard: bool = False,
    filter_shape: str = _FILTER_SHAPE_KDHW_CI_CO,
    flip_filter_taps_in_kernel: bool = False,
    sbm: Optional[SbufManager] = None,
    use_auto_allocation: bool = False,
) -> nl.NkiTensor:
    """
    3D Transposed Convolution kernel.

    Implements ConvTranspose3d operation by delegating to an embedded 3D convolution
    core with remapped parameters. The transposed convolution is achieved by mapping
    forward stride to input_dilation, remapping padding to dilation * (K - 1) - padding,
    and fixing kernel stride at 1.

    On trn2, a 2D call (D = 1, K_d = 1) of a thin layer with stride 2 runs on the row-banded path of
    _conv3d_transpose_banded (no zero insertion, no per-tap input copies) when _banded_transpose_wins expects that
    to be faster. The result is equal up to rounding: fp32 PSUM accumulation in a different summation order, and one
    rounding of the bias-and-activation eviction where this path rounds twice (bias added into a tile of the output
    dtype, then the activation), so with both the banded result is the closer one to the exact value. A
    caller-provided sbm keeps the original path.

    Dimensions:
        B: Batch size
        C_in: Number of input channels
        C_out: Number of output channels
        D: Input depth dimension
        H: Input height dimension
        W: Input width dimension
        K_d: Filter kernel depth
        K_h: Filter kernel height
        K_w: Filter kernel width
        D_out: Output depth = (D - 1) * stride_d + dilation_d * (K_d - 1) - 2 * pad_d + 1
        H_out: Output height = (H - 1) * stride_h + dilation_h * (K_h - 1) - 2 * pad_h + 1
        W_out: Output width = (W - 1) * stride_w + dilation_w * (K_w - 1) - 2 * pad_w + 1

    Args:
        x_in (nl.NkiTensor): [B, C_in, D, H, W], Input tensor on HBM.
        filters (nl.NkiTensor): Filter weights on HBM. Their spatial orientation depends on
            flip_filter_taps_in_kernel (see below). Shape depends on filter_shape:
            - "KDHW_CI_CO" (default): [K_d, K_h, K_w, C_in, C_out]
            - "KDHW_CO_CI":           [K_d, K_h, K_w, C_out, C_in]
        bias (Optional[nl.NkiTensor]): [C_out], Optional bias tensor on HBM.
        stride (tuple[int, int, int]): (stride_d, stride_h, stride_w), Convolution strides.
        padding (tuple[int, int, int, int, int, int]): Asymmetric 6-value padding
            (pad_d_lo, pad_d_hi, pad_h_lo, pad_h_hi, pad_w_lo, pad_w_hi). For symmetric
            padding, set the two sides of each dimension equal (e.g. (p, p, p, p, p, p)).
        dilation (tuple[int, int, int]): (dilation_d, dilation_h, dilation_w), Filter dilation factors.
        output_padding (tuple[int, int, int]): (out_pad_d, out_pad_h, out_pad_w), Additional size added to one
            side of each output spatial dimension. Must be non-negative.
        activation_fn (Optional[ActFnType]): Optional activation function to apply after convolution.
        lnc_shard (bool): Does nothing. Will be deprecated next release.
        filter_shape (str): Storage layout of the filters tensor. Default is "KDHW_CI_CO".
        flip_filter_taps_in_kernel (bool): Selects who reverses the filter taps. When True, the kernel
            reverses taps along each spatial axis internally, so filters is supplied in forward
            orientation. When False default, the kernel uses taps as stored, so filters must already be
            spatially flipped by the caller.
        sbm (Optional[SbufManager]): Optional caller-provided SBUF manager. When None, the kernel creates its
            own SbufManager.
        use_auto_allocation (bool): Must equal sbm.is_auto_alloc() when sbm is provided.
            When sbm is None this flag is unused.

    Returns:
        y_out (nl.NkiTensor): [B, C_out, D_out, H_out, W_out], Output tensor on HBM.

    Pseudocode:
        # Validate filter shape
        kernel_assert(filter_shape in supported_shapes)

        # Extract dimensions
        stride_d, stride_h, stride_w = stride
        pad_d, pad_h, pad_w = padding
        dilation_d, dilation_h, dilation_w = dilation
        K_d, K_h, K_w = extract_filter_dims(filters)

        # Remap padding for transposed convolution
        conv_pad_d = dilation_d * (K_d - 1) - pad_d
        conv_pad_h = dilation_h * (K_h - 1) - pad_h
        conv_pad_w = dilation_w * (K_w - 1) - pad_w

        # Validate remapped padding is non-negative
        kernel_assert(conv_pad_d >= 0 and conv_pad_h >= 0 and conv_pad_w >= 0)

        # Create SBUF manager if not provided
        if sbm == None:
            sbm = SbufManager(...)

        # Delegate to the embedded conv3d core with remapped parameters
        return _conv3d_core(
            x_in, filters, bias,
            stride=(1, 1, 1),  # Fixed stride
            padding=(conv_pad_d, conv_pad_d, conv_pad_h, conv_pad_h, conv_pad_w, conv_pad_w),
            dilation=(dilation_d, dilation_h, dilation_w),
            input_dilation=(stride_d, stride_h, stride_w),  # Forward stride becomes input dilation
            activation_fn=activation_fn,
            lnc_shard=lnc_shard,
            filter_shape=filter_shape,
            sbm=sbm,
            use_auto_allocation=use_auto_allocation
        )
    """
    if lnc_shard:
        get_logger("conv3d_transpose").warn(
            "lnc_shard does nothing and will be deprecated in the next release. "
            "Please stop passing lnc_shard to conv3d_transpose."
        )

    kernel_assert(
        filter_shape in _SUPPORTED_FILTER_SHAPES,
        f"Unsupported filter_shape '{filter_shape}'. Supported: {_SUPPORTED_FILTER_SHAPES}",
    )
    stride_d, stride_h, stride_w = stride
    dilation_d, dilation_h, dilation_w = dilation
    out_pad_d, out_pad_h, out_pad_w = output_padding
    K_d, K_h, K_w, _, _ = _extract_filter_dims(filters, filter_shape)

    kernel_assert(
        len(padding) == 6,
        f"conv3d_transpose: padding must be a 6-tuple "
        f"(pad_d_lo, pad_d_hi, pad_h_lo, pad_h_hi, pad_w_lo, pad_w_hi); "
        f"use equal values per dimension for symmetric padding. Got {padding}",
    )
    pad_d_lo, pad_d_hi, pad_h_lo, pad_h_hi, pad_w_lo, pad_w_hi = padding

    conv_pad_d_lo = dilation_d * (K_d - 1) - pad_d_lo
    conv_pad_d_hi = dilation_d * (K_d - 1) - pad_d_hi
    conv_pad_h_lo = dilation_h * (K_h - 1) - pad_h_lo
    conv_pad_h_hi = dilation_h * (K_h - 1) - pad_h_hi
    conv_pad_w_lo = dilation_w * (K_w - 1) - pad_w_lo
    conv_pad_w_hi = dilation_w * (K_w - 1) - pad_w_hi
    crop_d_lo = max(0, -conv_pad_d_lo)
    crop_d_hi = max(0, -conv_pad_d_hi)
    crop_h_lo = max(0, -conv_pad_h_lo)
    crop_h_hi = max(0, -conv_pad_h_hi)
    crop_w_lo = max(0, -conv_pad_w_lo)
    crop_w_hi = max(0, -conv_pad_w_hi)
    conv_pad_d_lo = max(0, conv_pad_d_lo)
    conv_pad_d_hi = max(0, conv_pad_d_hi)
    conv_pad_h_lo = max(0, conv_pad_h_lo)
    conv_pad_h_hi = max(0, conv_pad_h_hi)
    conv_pad_w_lo = max(0, conv_pad_w_lo)
    conv_pad_w_hi = max(0, conv_pad_w_hi)

    kernel_assert(
        out_pad_d >= 0 and out_pad_h >= 0 and out_pad_w >= 0,
        f"conv3d_transpose: output_padding must be non-negative, got {output_padding}",
    )

    if nisa.get_nc_version() == nisa.nc_version.gen3 and _banded_transpose_wins(
        x_in.shape,
        filters.shape,
        x_in.dtype,
        stride,
        padding,
        dilation,
        output_padding,
        activation_fn,
        filter_shape,
        sbm != None,
    ):
        return _conv3d_transpose_banded(
            x_in, filters, bias, stride, padding, dilation, output_padding, activation_fn, flip_filter_taps_in_kernel
        )

    if sbm == None:
        sbm = SbufManager(
            0,
            nl.tile_size.total_available_sbuf_size,
            logger=get_logger("conv3d_transpose"),
            use_auto_alloc=use_auto_allocation,
        )

    core_out = _conv3d_core(
        x_in,
        filters,
        bias=bias,
        stride=(1, 1, 1),
        padding=(
            conv_pad_d_lo,
            conv_pad_d_hi + out_pad_d,
            conv_pad_h_lo,
            conv_pad_h_hi + out_pad_h,
            conv_pad_w_lo,
            conv_pad_w_hi + out_pad_w,
        ),
        dilation=(dilation_d, dilation_h, dilation_w),
        input_dilation=(stride_d, stride_h, stride_w),
        activation_fn=activation_fn,
        filter_shape=filter_shape,
        flip_filter_taps_in_kernel=flip_filter_taps_in_kernel,
        sbm=sbm,
        use_auto_allocation=use_auto_allocation,
    )

    # No oversized sides => return as-is. Otherwise crop the spatial output
    # (layout [B, C_out, D_out, H_out, W_out]) to the true transpose extent
    if crop_d_lo or crop_d_hi or crop_h_lo or crop_h_hi or crop_w_lo or crop_w_hi:
        B_out, C_out_out, core_d, core_h, core_w = core_out.shape
        cropped_view = (
            core_out.slice(dim=2, start=crop_d_lo, end=core_d - crop_d_hi, step=1)
            .slice(dim=3, start=crop_h_lo, end=core_h - crop_h_hi, step=1)
            .slice(dim=4, start=crop_w_lo, end=core_w - crop_w_hi, step=1)
        )
        y_out = nl.ndarray(
            shape=(
                B_out,
                C_out_out,
                core_d - crop_d_lo - crop_d_hi,
                core_h - crop_h_lo - crop_h_hi,
                core_w - crop_w_lo - crop_w_hi,
            ),
            dtype=core_out.dtype,
            buffer=nl.shared_hbm,
        )
        nisa.dma_copy(dst=y_out, src=cropped_view)
        return y_out

    return core_out


def _banded_transpose_wins(
    x_shape: tuple[int, ...],
    filters_shape: tuple[int, ...],
    dtype,
    stride: tuple[int, int, int],
    padding: tuple[int, int, int, int, int, int],
    dilation: tuple[int, int, int],
    output_padding: tuple[int, int, int],
    activation_fn: Optional[ActFnType],
    filter_shape: str,
    has_caller_sbm: bool,
) -> bool:
    """
    True when this call is routed to _conv3d_transpose_banded: a 2D call (D = 1, K_d = 1, no depth padding) that path
    supports (filters in KDHW_CI_CO layout, no caller SbufManager, the activations this kernel supports, 16-bit
    operands, unit dilation, stride 2, filters of 2 x 2 to 4 x 4, C_out * stride_h <= 128, every output column phase hit
    by a filter column) where the cost model expects it to be at least 1.2x faster. On one core a routed layer was at
    least 2.3x faster on every one of the measured trn2 layers, and at least 1.3x on two cores (the weakest of 16
    measured), and none was slower. conv3d_transpose additionally requires trn2, the only target the banded path was
    measured on.
    """
    B, C_in, D, H, W = x_shape
    K_d, K_h, K_w, _, C_out = filters_shape
    stride_d, stride_h, stride_w = stride
    pad_d_lo, pad_d_hi, pad_h_lo, pad_h_hi, pad_w_lo, pad_w_hi = padding
    dilation_d, dilation_h, dilation_w = dilation
    out_pad_d, out_pad_h, out_pad_w = output_padding
    H_out = (H - 1) * stride_h - pad_h_lo - pad_h_hi + dilation_h * (K_h - 1) + out_pad_h + 1
    W_out = (W - 1) * stride_w - pad_w_lo - pad_w_hi + dilation_w * (K_w - 1) + out_pad_w + 1
    structural = (
        not has_caller_sbm
        and filter_shape == _FILTER_SHAPE_KDHW_CI_CO
        and (dtype == nl.bfloat16 or dtype == nl.float16)
        and activation_fn != ActFnType.SquaredReLU
        and D == 1
        and K_d == 1
        and stride_d == 1
        and dilation_d == 1
        and pad_d_lo == 0
        and pad_d_hi == 0
        and out_pad_d == 0
        and dilation_h == 1
        and dilation_w == 1
        and stride_h == _TRANSPOSE_BANDED_STRIDE
        and stride_w == _TRANSPOSE_BANDED_STRIDE
        and K_h >= 2
        and K_w >= 2
        and K_h <= _TRANSPOSE_BANDED_MAX_FILTER
        and K_w <= _TRANSPOSE_BANDED_MAX_FILTER
        and pad_h_lo >= 0
        and pad_h_hi >= 0
        and pad_w_lo >= 0
        and pad_w_hi >= 0
        and out_pad_h >= 0
        and out_pad_w >= 0
        and H_out >= 1
        and W_out >= 1
        and B <= _TRANSPOSE_BANDED_MAX_BATCH
        and H <= _TRANSPOSE_BANDED_MAX_SIZE
        and W <= _TRANSPOSE_BANDED_MAX_SIZE
        and C_in <= nl.tile_size.pmax
        and C_out * stride_h <= nl.tile_size.pmax
    )
    if not structural:
        return False
    # The banded kernel asserts that every output column phase receives a filter column. With stride 2, filters of at
    # least 2 and unit dilation each phase always does, so this never fires today; it keeps the gate right if those
    # limits are relaxed.
    taps = _transpose_phase_taps(K_w, stride_w, pad_w_lo, dilation_w)
    for phase in range(min(stride_w, W_out)):
        if len(taps[phase]) == 0:
            return False
    # Cost model: ns per output row. A banded block holds rows output rows (whole row phases) and reads span input rows.
    rows = nl.tile_size.pmax // C_out // stride_h * stride_h
    shift_lo, shift_hi = _transpose_shift_range(K_h, stride_h, pad_h_lo, dilation_h)
    span = rows // stride_h + shift_hi - shift_lo
    banded_row_ns = _BANDED_DMA_NS * (span + rows) // rows
    tap_pixel_ns_x20 = _BANDED_TAP_PIXEL_NS_X20
    if C_in > _TRANSPOSE_BANDED_NARROW_CHANNELS:
        tap_pixel_ns_x20 = _TRANSPOSE_BANDED_TAP_PIXEL_NS_X20_WIDE
    conv_row_ns = tap_pixel_ns_x20 * max(K_h * K_w, _BANDED_MIN_TAPS) * W_out // 20
    return (
        5 * conv_row_ns >= _BANDED_MARGIN_X5 * banded_row_ns
        and B * H_out * conv_row_ns >= _TRANSPOSE_BANDED_MIN_WORK_NS
    )


# ---------------------------------------------------------------------------------------------------------------
# Row-banded path for thin 2D layers (conv3d_transpose routes here on trn2 via _banded_transpose_wins; the band
# helpers live in conv3d_kernels.py).
# ---------------------------------------------------------------------------------------------------------------


@dataclass
class _BandedTransposeConfig(nl.NKIObject):
    """Shapes and options of one banded 2D transposed convolution."""

    B: int
    C_in: int
    C_out: int
    H: int
    W: int
    K_h: int
    K_w: int
    H_out: int
    W_out: int
    stride_h: int
    stride_w: int
    pad_h_top: int
    pad_h_bottom: int
    pad_w_left: int
    pad_w_right: int
    dilation_h: int
    dilation_w: int
    out_pad_h: int
    out_pad_w: int
    flip_filter_taps_in_kernel: bool
    has_bias: bool
    activation_fn: Optional[ActFnType]
    # Input rows / columns an output row / column phase reads lie at group + shift, shift in [lo, hi].
    row_shift_lo: int
    row_shift_hi: int
    col_shift_lo: int
    col_shift_hi: int


def _conv3d_transpose_banded(
    x_in: nl.NkiTensor,
    filters: nl.NkiTensor,
    bias: Optional[nl.NkiTensor],
    stride: tuple[int, int, int],
    padding: tuple[int, int, int, int, int, int],
    dilation: tuple[int, int, int],
    output_padding: tuple[int, int, int],
    activation_fn: Optional[ActFnType],
    flip_filter_taps_in_kernel: bool,
) -> nl.NkiTensor:
    """
    Row-banded conv3d_transpose for thin 2D layers: the D = 1, K_d = 1 case, y = act(conv_transpose2d(x_in, filters)
    + bias), computed without dilating the input.

    conv3d_transpose calls this on trn2 when it expects it to be faster (conv3d_transpose._banded_transpose_wins); it
    takes conv3d_transpose's inputs (filters in KDHW_CI_CO layout) and returns its [B, C_out, 1, H_out, W_out] output. Output row stride_h * q + a (phase a) reads input rows q + e through the filter rows k_h
    with stride_h * e = a + pad_h_top - dilation_h * k_h, so a block of rows_per_block output rows
    (a multiple of stride_h) reads rows_per_block / stride_h + (e_hi - e_lo) input rows. As in
    _conv3d_banded_compute, rows_per_tile = 128 // C_in input rows with their channels fill the contraction
    rows and the block's (output row, output channel) pairs fill the columns, so every output row
    phase is computed by the same banded stationaries; each output column phase b accumulates its
    own PSUM tile over the filter columns k_w with stride_w * e = b + pad_w_left - dilation_w * k_w,
    moving contiguous input columns, and is written to every stride_w-th output column. Supports
    stride, asymmetric padding, output_padding, an optional bias, a fused ActFnType activation and
    LNC sharding over (batch, row block) work items.

    Args:
        x_in (nl.NkiTensor): [B, C_in, 1, H, W], conv3d_transpose's input on HBM.
        filters (nl.NkiTensor): [1, K_h, K_w, C_in, C_out], conv3d_transpose's filters (KDHW_CI_CO) on HBM.
        bias (Optional[nl.NkiTensor]): conv3d_transpose's bias; its first C_out elements are read.
        stride, padding, dilation, output_padding, activation_fn, flip_filter_taps_in_kernel: conv3d_transpose's
            arguments (the depth entries are unused). padding removes rows / columns from each side of the full
            transposed convolution output.

    Returns:
        y_out (nl.NkiTensor): [B, C_out, 1, H_out, W_out], Output tensor on HBM in x_in's dtype.

    Notes:
        - x_in, filters and bias share one 16-bit dtype (conv3d_transpose routes only bfloat16 / float16 here).
          The matmuls run in that dtype and accumulate in fp32 PSUM; the result is rounded once.
        - Requires C_out * stride_h <= 128 (a block holds whole row phases) and at least one filter
          column per output column phase.
        - No zeros are inserted: every matmul multiplies real input columns, unlike lowering the
          transposed convolution to a convolution over the dilated input.
        - Against conv3d_transpose (nki-library main, bf16, one NeuronCore, stride 2) it was faster at
          every output width tried (120 to 1920 pixels): for 64 to 16 channels with a 4x4 filter
          1.6x at 120 pixels, 2.4x at 240, 3.7x at 480, 7.5x at 960 and 15x at 1920; for 32 to 16
          channels with a 2x2 filter 1.4x at 240 pixels and 4.4x at 960. Unlike the forward
          convolution, no narrow-row regime favored conv3d_transpose in these shapes.

    Pseudocode:
        plan = build_band_plan(cfg)                    # rows per block (multiple of stride_h), windows
        stationaries = zeros(128, tiles_per_block * K_w, rows_per_block * C_out)
        for each contraction row (t, j) of a block:
            DMA the filter rows it meets into stationaries[(j, :), t * K_w : (t + 1) * K_w, band]
        bias_col = replicate(bias, rows_per_block)

        for (b, block) in this program's work items:
            for window in column-group windows:
                load the input tiles: tile t, partition (j, c_in) <- x_in[b, c_in, row(t, j), cols]
                for chunk in window, for column phase p in range(stride_w):
                    for t, k_w in phase p's filter columns:
                        psum += stationaries[t, k_w].T @ tile_t[:, group + shift(k_w)]
                    result[:, stride_w * group + p] = act(psum + bias_col)
                store each output row: y_out[b, :, row, window] <- result[(r, :), :]

    Tiling Strategy:
        Loop nest: (batch, row block) work items -> column-group windows -> matmul chunks -> column
        phases -> contraction tiles -> the phase's filter columns.

        SBUF layout: as _conv3d_banded_compute; the stationary slot of filter column k_w is its index in
        filters, and window / chunk widths count column groups (stride_w output columns each).
    """
    B, C_in, _, H, W = x_in.shape
    K_h, K_w, C_out = filters.shape[1], filters.shape[2], filters.shape[4]
    # The checks _conv3d_core makes in _validate_conv3d_inputs, which this path bypasses.
    kernel_assert(filters.shape[3] == C_in, f"C_in mismatch: x_in={C_in} vs filters={filters.shape[3]}")
    kernel_assert(x_in.dtype == filters.dtype, f"dtype mismatch: {x_in.dtype} vs {filters.dtype}")
    if bias != None:
        kernel_assert(x_in.dtype == bias.dtype, f"bias dtype mismatch: {x_in.dtype} vs {bias.dtype}")
    x_nchw = x_in.reshape((B, C_in, H, W))
    filters_hwio = filters.reshape((K_h, K_w, C_in, C_out))
    # conv3d_transpose reads the first C_out elements of the bias without checking its shape: [C_out], [C_out, 1] or longer.
    bias_vec = None
    if bias != None:
        bias_vec = bias.slice(dim=0, start=0, end=C_out, step=1).reshape((C_out,))
    cfg = _build_conv2d_transpose_banded_config(
        x_nchw,
        filters_hwio,
        bias_vec,
        (stride[1], stride[2]),
        (padding[2], padding[3], padding[4], padding[5]),
        (dilation[1], dilation[2]),
        (output_padding[1], output_padding[2]),
        activation_fn,
        flip_filter_taps_in_kernel,
    )
    col_taps = _transpose_phase_taps(cfg.K_w, cfg.stride_w, cfg.pad_w_left, cfg.dilation_w)
    for phase in range(min(cfg.stride_w, cfg.W_out)):
        kernel_assert(
            len(col_taps[phase]) > 0,
            f"conv3d_transpose (banded): output column phase {phase} reads no filter column (K_w={cfg.K_w}, "
            f"stride_w={cfg.stride_w}, pad_w_left={cfg.pad_w_left}, dilation_w={cfg.dilation_w})",
        )
    y_out = nl.ndarray(shape=(B, C_out, 1, cfg.H_out, cfg.W_out), dtype=x_in.dtype, buffer=nl.shared_hbm)
    _conv2d_transpose_banded_into(
        y_out.reshape((B, C_out, cfg.H_out, cfg.W_out)), x_nchw, filters_hwio, bias_vec, cfg, col_taps
    )
    return y_out


def _conv2d_transpose_banded_into(
    y_out: nl.NkiTensor,
    x_in: nl.NkiTensor,
    filters: nl.NkiTensor,
    bias: Optional[nl.NkiTensor],
    cfg: "_BandedTransposeConfig",
    col_taps: list,
) -> None:
    """Compute the transposed convolution into y_out [B, C_out, H_out, W_out]."""
    tile_cfg = _build_transpose_band_tile_config(cfg, sizeinbytes(x_in.dtype))

    # This program's contiguous share of the (batch, row block) work items (all of them without SPMD).
    get_verified_program_sharding_info("conv3d_transpose", (0, 1))
    work_count, work_start = get_lnc_shard(cfg.B * tile_cfg.block_count)
    work_end = work_start + work_count

    if work_start < work_end:
        stationaries = _load_band_stationaries(
            filters, _transpose_stationary_dmas(cfg, tile_cfg), tile_cfg, cfg.C_in, cfg.C_out, cfg.K_w
        )
        bias_col = _load_partition_vector(bias, cfg.C_out, tile_cfg)
        groups_per_block = tile_cfg.rows_per_block // cfg.stride_h
        col_groups = div_ceil(cfg.W_out, cfg.stride_w)

        for work_idx in range(work_start, work_end):
            batch_idx = work_idx // tile_cfg.block_count
            block_idx = work_idx % tile_cfg.block_count
            row0 = tile_cfg.rows_per_block * block_idx
            rows_valid = min(tile_cfg.rows_per_block, cfg.H_out - row0)
            for window_idx in range(tile_cfg.window_count):
                group0 = window_idx * tile_cfg.window_cols
                groups = min(tile_cfg.window_cols, col_groups - group0)
                col0 = cfg.stride_w * group0
                cols = min(cfg.W_out, cfg.stride_w * (group0 + groups)) - col0
                tiles = _load_band_input_tiles(
                    x_in,
                    batch_idx,
                    groups_per_block * block_idx + cfg.row_shift_lo,
                    group0 + cfg.col_shift_lo,
                    groups + cfg.col_shift_hi - cfg.col_shift_lo,
                    tile_cfg,
                )
                result = _alloc_band_result(cols, x_in.dtype, tile_cfg)
                for chunk_start in range(0, groups, tile_cfg.chunk_cols):
                    for phase in range(cfg.stride_w):
                        phase_groups = min(groups, div_ceil(cfg.W_out - phase, cfg.stride_w) - group0)
                        count = min(tile_cfg.chunk_cols, phase_groups - chunk_start)
                        if count > 0:
                            psum = nl.ndarray(
                                (nl.tile_size.pmax, tile_cfg.chunk_cols), dtype=nl.float32, buffer=nl.psum
                            )
                            _transpose_band_matmuls(
                                psum, stationaries, tiles, col_taps[phase], chunk_start, count, cfg, tile_cfg
                            )
                            _evict_band_psum(
                                result,
                                psum,
                                bias_col,
                                cfg.stride_w * chunk_start + phase,
                                count,
                                cfg.stride_w,
                                tile_cfg,
                                cfg.activation_fn,
                            )
                _store_band_rows(y_out, result, batch_idx, row0, rows_valid, col0, cols, tile_cfg)


def _transpose_phase_taps(K: int, stride: int, pad_lo: int, dilation: int) -> list:
    """
    taps[p] = [(k, shift), ...]: output position stride * g + p reads input g + shift through tap k,
    where stride * shift = p + pad_lo - dilation * k.
    """
    taps = []
    for phase in range(stride):
        phase_taps = []
        for k_idx in range(K):
            num = phase + pad_lo - dilation * k_idx
            if num % stride == 0:
                phase_taps.append((k_idx, num // stride))
        taps.append(phase_taps)
    return taps


def _transpose_shift_range(K: int, stride: int, pad_lo: int, dilation: int) -> tuple[int, int]:
    """(lowest, highest) input shift any tap of any phase reads."""
    taps = _transpose_phase_taps(K, stride, pad_lo, dilation)
    shift_lo = 0
    shift_hi = 0
    first = True
    for phase in range(stride):
        for tap_idx in range(len(taps[phase])):
            shift = taps[phase][tap_idx][1]
            if first:
                shift_lo = shift
                shift_hi = shift
                first = False
            shift_lo = min(shift_lo, shift)
            shift_hi = max(shift_hi, shift)
    return shift_lo, shift_hi


def _build_conv2d_transpose_banded_config(
    x_in: nl.NkiTensor,
    filters: nl.NkiTensor,
    bias: Optional[nl.NkiTensor],
    stride: tuple[int, int],
    padding: tuple[int, int, int, int],
    dilation: tuple[int, int],
    output_padding: tuple[int, int],
    activation_fn: Optional[ActFnType],
    flip_filter_taps_in_kernel: bool,
) -> _BandedTransposeConfig:
    """
    Build _BandedTransposeConfig from the input tensors and transposed convolution parameters.

    Extracts dimensions from the input and filter shapes, computes the output spatial dimensions and
    the range of input shifts the output phases read.
    """
    kernel_assert(len(x_in.shape) == 4, f"x_in must be [B, C_in, H, W], got shape {x_in.shape}")
    kernel_assert(len(filters.shape) == 4, f"filters must be [K_h, K_w, C_in, C_out], got shape {filters.shape}")
    kernel_assert(len(stride) == 2, f"stride must be (stride_h, stride_w), got {stride}")
    kernel_assert(
        len(padding) == 4,
        f"padding must be (pad_h_top, pad_h_bottom, pad_w_left, pad_w_right), got {padding}",
    )
    kernel_assert(len(dilation) == 2, f"dilation must be (dilation_h, dilation_w), got {dilation}")
    kernel_assert(len(output_padding) == 2, f"output_padding must be (out_pad_h, out_pad_w), got {output_padding}")
    B, C_in, H, W = x_in.shape
    K_h, K_w, _, C_out = filters.shape
    stride_h, stride_w = stride
    pad_h_top, pad_h_bottom, pad_w_left, pad_w_right = padding
    dilation_h, dilation_w = dilation
    out_pad_h, out_pad_w = output_padding
    kernel_assert(stride_h >= 1 and stride_w >= 1, f"Stride must be >= 1, got {stride}")
    kernel_assert(dilation_h >= 1 and dilation_w >= 1, f"Dilation must be >= 1, got {dilation}")
    kernel_assert(C_in <= nl.tile_size.pmax, f"C_in={C_in} must be at most {nl.tile_size.pmax}")
    kernel_assert(
        C_out * stride_h <= nl.tile_size.pmax,
        f"C_out * stride_h = {C_out * stride_h} must be at most {nl.tile_size.pmax} (a block holds whole row phases)",
    )
    H_out = (H - 1) * stride_h - pad_h_top - pad_h_bottom + dilation_h * (K_h - 1) + out_pad_h + 1
    W_out = (W - 1) * stride_w - pad_w_left - pad_w_right + dilation_w * (K_w - 1) + out_pad_w + 1
    row_shift_lo, row_shift_hi = _transpose_shift_range(K_h, stride_h, pad_h_top, dilation_h)
    col_shift_lo, col_shift_hi = _transpose_shift_range(K_w, stride_w, pad_w_left, dilation_w)
    return _BandedTransposeConfig(
        B=B,
        C_in=C_in,
        C_out=C_out,
        H=H,
        W=W,
        K_h=K_h,
        K_w=K_w,
        H_out=H_out,
        W_out=W_out,
        stride_h=stride_h,
        stride_w=stride_w,
        pad_h_top=pad_h_top,
        pad_h_bottom=pad_h_bottom,
        pad_w_left=pad_w_left,
        pad_w_right=pad_w_right,
        dilation_h=dilation_h,
        dilation_w=dilation_w,
        out_pad_h=out_pad_h,
        out_pad_w=out_pad_w,
        flip_filter_taps_in_kernel=flip_filter_taps_in_kernel,
        has_bias=bias != None,
        activation_fn=activation_fn,
        row_shift_lo=row_shift_lo,
        row_shift_hi=row_shift_hi,
        col_shift_lo=col_shift_lo,
        col_shift_hi=col_shift_hi,
    )


def _build_transpose_band_tile_config(cfg: _BandedTransposeConfig, compute_bytes: int) -> _BandTileConfig:
    """
    Plan the band tiling of a transposed convolution.

    A block holds a multiple of stride_h output rows, i.e. whole row phases, so every block starts on
    phase 0 and shares one set of stationaries. Its rows_per_block / stride_h row groups read
    rows_per_block / stride_h + (row_shift_hi - row_shift_lo) input rows. Windows and chunks count
    column groups.
    """
    pmax = nl.tile_size.pmax
    rows_per_tile = pmax // cfg.C_in
    rows_max = (pmax // cfg.C_out) // cfg.stride_h * cfg.stride_h
    rows_per_block = _balanced_rows(cfg.H_out, rows_max, cfg.stride_h)
    epilogue = _band_epilogue(cfg.activation_fn)
    col_groups = div_ceil(cfg.W_out, cfg.stride_w)
    chunk_cols = _pick_chunk_cols(col_groups)
    budget = nl.tile_size.sbuf_fmax_bytes - _TRANSPOSE_BAND_SBUF_RESERVE
    window_cols = 0
    span = 0
    tiles_per_block = 0
    while window_cols == 0 and rows_per_block >= cfg.stride_h:
        span = rows_per_block // cfg.stride_h + cfg.row_shift_hi - cfg.row_shift_lo
        tiles_per_block = div_ceil(span, rows_per_tile)
        fixed = _band_fixed_bytes(tiles_per_block * cfg.K_w, rows_per_block * cfg.C_out, compute_bytes)
        window_cols = _fit_window_cols(
            col_groups,
            chunk_cols,
            budget - fixed,
            tiles_per_block * compute_bytes + cfg.stride_w * compute_bytes,
            tiles_per_block * compute_bytes * (cfg.col_shift_hi - cfg.col_shift_lo),
        )
        if window_cols == 0:
            rows_per_block = rows_per_block - cfg.stride_h
    kernel_assert(
        window_cols > 0,
        f"conv3d_transpose (banded): the banded stationaries of K_h={cfg.K_h}, K_w={cfg.K_w}, C_in={cfg.C_in}, "
        f"C_out={cfg.C_out} do not fit the SBUF budget even with one row phase group per block.",
    )
    return _BandTileConfig(
        rows_per_tile=rows_per_tile,
        rows_per_block=rows_per_block,
        block_count=div_ceil(cfg.H_out, rows_per_block),
        block_span=span,
        tiles_per_block=tiles_per_block,
        out_partitions=rows_per_block * cfg.C_out,
        stationary_count=tiles_per_block * cfg.K_w,
        taps_folded=1,
        rows_reversed=not cfg.flip_filter_taps_in_kernel,
        chunk_cols=min(chunk_cols, window_cols),
        window_cols=window_cols,
        window_count=div_ceil(col_groups, window_cols),
        epilogue=epilogue,
    )


def _transpose_stationary_dmas(cfg: _BandedTransposeConfig, tile_cfg: _BandTileConfig) -> list:
    """
    Filter-row DMAs that build the transposed conv's banded stationaries.

    Contraction row j of tile t holds block input row s = t * rows_per_tile + j, i.e. input row
    q0 + row_shift_lo + s for the block's first row group q0. Output row r = stride_h * g + a of the
    block reads it through filter row k_h with stride_h * (s + row_shift_lo - g) = a + pad_h_top -
    dilation_h * k_h, so k_h grows with r. Filters stored flipped (flip_filter_taps_in_kernel False)
    hold tap k_h at K_h - 1 - k_h; their rows go to reversed slots so every DMA stride stays positive.
    """
    dmas = []
    for tile_idx in range(tile_cfg.tiles_per_block):
        for row_idx in range(tile_cfg.rows_per_tile):
            in_row = tile_idx * tile_cfg.rows_per_tile + row_idx
            if in_row < tile_cfg.block_span:
                slots = []
                k_rows = []
                for slot in range(tile_cfg.rows_per_block):
                    out_row = slot
                    if tile_cfg.rows_reversed:
                        out_row = tile_cfg.rows_per_block - 1 - slot
                    shift = in_row + cfg.row_shift_lo - out_row // cfg.stride_h
                    num = out_row % cfg.stride_h + cfg.pad_h_top - cfg.stride_h * shift
                    if num >= 0 and num % cfg.dilation_h == 0 and num // cfg.dilation_h < cfg.K_h:
                        k_row = num // cfg.dilation_h
                        if not cfg.flip_filter_taps_in_kernel:
                            k_row = cfg.K_h - 1 - k_row
                        slots.append(slot)
                        k_rows.append(k_row)
                _append_band_dma(dmas, tile_idx, row_idx, slots, k_rows)
    return dmas


def _transpose_band_matmuls(
    psum: nl.NkiTensor,
    stationaries: nl.NkiTensor,
    tiles: list,
    phase_taps: list,
    chunk_start: int,
    count: int,
    cfg: _BandedTransposeConfig,
    tile_cfg: _BandTileConfig,
) -> None:
    """Accumulate one column phase over one chunk of column groups: the block's tiles x the phase's taps."""
    parts = tile_cfg.out_partitions
    for list_idx in range(len(tiles)):
        tile = tiles[list_idx][0]
        tile_rows = tiles[list_idx][1]
        tile_idx = tiles[list_idx][2]
        for tap_idx in range(len(phase_taps)):
            k_w_idx = phase_taps[tap_idx][0]
            col_start = chunk_start + phase_taps[tap_idx][1] - cfg.col_shift_lo
            k_w_slot = k_w_idx
            if not cfg.flip_filter_taps_in_kernel:
                k_w_slot = cfg.K_w - 1 - k_w_idx
            nisa.nc_matmul(
                dst=psum[0:parts, 0:count],
                stationary=stationaries[0:tile_rows, tile_idx * cfg.K_w + k_w_slot, 0:parts],
                moving=tile[0:tile_rows, col_start : col_start + count],
                accumulate=(list_idx > 0 or tap_idx > 0),
            )
