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

"""Generic MXFP8 matmul API that factors out the block-processing logic from the monolithic
matmul_mxfp8 kernel. Callers control the outer M/N/K loops and can keep results in SBUF
for fused element-wise operations, or write directly to HBM."""

from typing import Optional, Tuple

import nki.isa as nisa
import nki.language as nl

from ...core.utils.kernel_assert import kernel_assert
from ...core.utils.kernel_helpers import div_ceil
from ..mxfp_utils.mxfp8_utils import _load_block, _quantize_mxfp8_block, _quantize_mxfp8_utils
from ..mxfp_utils.mxfp8_utils._common_utils import get_active_sbm
from ..mxfp_utils.mxfp8_utils._dense_scales import DATA_ROWS_PER_SCALE, store_dense_scales
from ..mxfp_utils.mxfp8_utils.common_dataclasses import BlockDescriptor, TensorDescriptor, _RatioSchedule
from . import matmul_mxfp8_blocks
from .matmul_mxfp8_config import MatmulMxfp8KernelConfig


def spill_block(
    quantized_data_hbm: nl.NkiTensor,
    quantized_scales_hbm: nl.NkiTensor,
    quantized_data_sbuf: nl.NkiTensor,
    quantized_scales_sbuf: nl.NkiTensor,
    block_idx_k: int,
    block_idx_f: int,
    BLOCK_K_PHYSICAL: int,
    BLOCK_F: int,
    enable_scale_packing: bool = False,
) -> None:
    """
    Spill a quantized block from SBUF to HBM scratch buffer.

    The SBUF data is always in x4 format (output of quantize_mxfp8_block) and is written
    directly. Scales are written in the dense HBM layout (see dense_scales.py), the same layout
    as pre-quantized inputs, so the reload goes through the ordinary quantized load path.

    Dimensions:
        TILE_K: Tile size in K dimension.
        NUM_TILES_K: Number of K tiles in the block.
        F_x4: F dimension in x4 packed elements.

    Args:
        quantized_data_hbm (nl.NkiTensor): Quantized data in HBM (x4 format).
        quantized_scales_hbm (nl.NkiTensor): Dense quantized scales in HBM.
        quantized_data_sbuf (nl.NkiTensor): Quantized data in SBUF (x4 format),
            shape (TILE_K, NUM_TILES_K, F_x4).
        quantized_scales_sbuf (nl.NkiTensor): Scales in SBUF, shape (TILE_K, NUM_TILES_K, F_x4),
            or (TILE_K, NUM_SCALING_GROUPS, F_x4) when packed.
        block_idx_k (int): K block index (determines row position in spill buffer).
        block_idx_f (int): M or N block index (determines column position).
        BLOCK_K_PHYSICAL (int): Physical block size in K dimension.
        BLOCK_F (int): Block size in F dimension (M_LOGICAL for lhs, N_LOGICAL for rhs).
        enable_scale_packing (bool): Whether the SBUF scales are packed up to 4 tiles per scaling
            group (default: False).

    Returns:
        None

    Notes:
        - TODO: Spill/reload should depend on tensor sizes; skip if entire tensor fits in SBUF
        - TODO: Skip spilling blocks that will not be reloaded (e.g., last block still in use)
        - TODO: Coalesce data and scales to improve spill/reload efficiency
        - TODO: Investigate whether spilling a single block underutilizes DMA bandwidth
        - TODO: Load tile shape calculations assume pre-swizzled BF16 inputs;
            update when this assumption changes
        - TODO: Avoid HBM bank conflicts when both cores load the same tensor
        - TODO: Update spill/reload logic once quantized data is written as
            [TILE_K, NUM_TILES_K, F] to reduce number of loads

    Pseudocode:
        for tile_k in range(NUM_TILES_K):
            DMA copy data tile from SBUF to HBM at (k_start + tile_k*TILE_K, f_start)
            DMA copy the tile's used scale partitions to its dense HBM scale rows
    """

    TILE_K = quantized_data_sbuf.shape[0]
    NUM_TILES_K = quantized_data_sbuf.shape[1]
    F_x4 = quantized_data_sbuf.shape[2]  # F in x4 elements

    # Calculate HBM destination region
    k_start = block_idx_k * BLOCK_K_PHYSICAL
    f_start = block_idx_f * BLOCK_F

    # BIR AP parameters for reading from 3D SBUF tensor
    step_p = NUM_TILES_K * F_x4

    # Iterate over K tiles within the block
    for tile_k in range(NUM_TILES_K):
        k_hbm = k_start + tile_k * TILE_K

        # x4 spill: direct copy, same dtype
        nisa.dma_copy(
            dst=quantized_data_hbm[nl.ds(k_hbm, TILE_K), nl.ds(f_start, F_x4)],
            src=quantized_data_sbuf.ap(pattern=[[step_p, TILE_K], [1, F_x4]], offset=tile_k * F_x4),
        )

        if enable_scale_packing:
            scaling_group_idx, _, scale_partition_offset = _quantize_mxfp8_utils.get_scale_packing_info(tile_k)
            scale_free_offset = scaling_group_idx * F_x4
        else:
            scale_partition_offset = 0
            scale_free_offset = tile_k * F_x4
        store_dense_scales(
            quantized_scales_hbm,
            hbm_row=k_hbm // DATA_ROWS_PER_SCALE,
            hbm_f=f_start,
            num_f=F_x4,
            num_data_rows=TILE_K,
            scales_sbuf=quantized_scales_sbuf,
            sbuf_partition=scale_partition_offset,
            sbuf_free_offset=scale_free_offset,
        )


def _compute_spill_reload_tile_shapes(
    lhs_td: TensorDescriptor,
    rhs_td: TensorDescriptor,
    lhs_matmul_tile_shape_physical: tuple,
    rhs_matmul_tile_shape_physical: tuple,
    lhs_load_tile_shape: tuple,
    rhs_load_tile_shape: tuple,
) -> Tuple[tuple, tuple]:
    """Compute load tile shapes for spill-reloaded (quantized x4) data.

    A logical-layout operand spills in the swizzled form it is loaded into, so it reloads with
    its own load tile shape.
    """
    lhsq_load_tile_shape = (
        lhs_load_tile_shape
        if lhs_td.is_prequant_logical_layout
        else lhs_matmul_tile_shape_physical
        if not lhs_td.is_swizzled
        else (lhs_load_tile_shape[0], lhs_load_tile_shape[1] // _quantize_mxfp8_utils.INTERLEAVE_FACTOR)
    )
    rhsq_load_tile_shape = (
        rhs_load_tile_shape
        if rhs_td.is_prequant_logical_layout
        else rhs_matmul_tile_shape_physical
        if not rhs_td.is_swizzled
        else (rhs_load_tile_shape[0], rhs_load_tile_shape[1] // _quantize_mxfp8_utils.INTERLEAVE_FACTOR)
    )
    return lhsq_load_tile_shape, rhsq_load_tile_shape


def _store_output_block_to_hbm(
    output_sbuf: nl.NkiTensor,
    output_tensor_hbm: nl.NkiTensor,
    block_idx_m: int,
    block_idx_n: int,
    bd: BlockDescriptor,
    LHS_MATMUL_TILE_M: int,
    M_LOGICAL: int,
    N_LOGICAL: int,
) -> None:
    """DMA copy one (m, n) block from the 3D SBUF accumulator to HBM.

    Note: If SBUF dtype is FP32 and output_dtype is BF16, the DMA engine
    will automatically cast FP32 to BF16 during the copy.
    """
    for tile_idx_m in range(bd.TILES_IN_BLOCK_M):
        output_idx_m = block_idx_m * bd.BLOCK_M_LOGICAL + tile_idx_m * LHS_MATMUL_TILE_M
        out_idx_n = block_idx_n * bd.BLOCK_N_LOGICAL

        size_m = min(LHS_MATMUL_TILE_M, M_LOGICAL - output_idx_m)
        size_n = min(bd.BLOCK_N_LOGICAL, N_LOGICAL - out_idx_n)

        if size_m > 0 and size_n > 0:
            sbuf_step_p = bd.TILES_IN_BLOCK_M * bd.BLOCK_N_LOGICAL
            sbuf_offset = tile_idx_m * bd.BLOCK_N_LOGICAL
            nisa.dma_copy(
                dst=output_tensor_hbm[nl.ds(output_idx_m, size_m), nl.ds(out_idx_n, size_n)],
                src=output_sbuf.ap(pattern=[[sbuf_step_p, size_m], [1, size_n]], offset=sbuf_offset),
            )


def extract_from_sbuf_td(sbuf_td: TensorDescriptor) -> tuple:
    """Extract (loaded, data_loaded, scales_loaded) from a pre-loaded sbuf_td."""
    if sbuf_td.is_quantized:
        return None, sbuf_td.data, sbuf_td.scales
    return sbuf_td.data, None, None


def _quantize_operand(
    loaded: nl.NkiTensor,
    quantize_tile_shape: tuple,
    float8_dtype: str,
    use_scale_packing: bool,
    TILES_IN_BLOCK_K: int,
    sbuf_td: TensorDescriptor,
    sbuf_has_data: bool,
) -> tuple:
    """Quantize a loaded operand.

    Returns:
        (data_loaded, scales_loaded) after quantization.
    """
    sbm = get_active_sbm()

    if use_scale_packing:
        scales_loaded = sbm.alloc_stack(
            shape=(
                quantize_tile_shape[0],
                (TILES_IN_BLOCK_K + _quantize_mxfp8_utils.MAX_TILES_PER_SCALE_PACKING_GROUP - 1)
                // _quantize_mxfp8_utils.MAX_TILES_PER_SCALE_PACKING_GROUP,
                loaded.shape[2] // _quantize_mxfp8_utils.INTERLEAVE_FACTOR,
            ),
            dtype=nl.float8_e8m0fnu,
            buffer=nl.sbuf,
        )
        data_loaded, _ = _quantize_mxfp8_block.quantize_mxfp8_block(
            loaded,
            quantize_tile_shape,
            True,
            float8_dtype,
            scales_loaded,
            slot_partition_offset=0,
            enable_scale_packing=use_scale_packing,
        )
    else:
        data_loaded, scales_loaded = _quantize_mxfp8_block.quantize_mxfp8_block(
            loaded,
            quantize_tile_shape,
            True,
            float8_dtype,
        )

    if sbuf_td != None and not sbuf_has_data:
        sbuf_td.data = data_loaded
        sbuf_td.scales = scales_loaded
        sbuf_td.is_quantized = True

    return data_loaded, scales_loaded


def _make_feature_schedules(config: MatmulMxfp8KernelConfig):
    """Create independent loader schedules and an accumulator schedule for one matmul."""
    if config is None:
        return None, None, None
    psum = _RatioSchedule(config.psum_copy_in_ratio) if config.psum_copy_in_ratio is not None else None
    ratio = config.strided_copy_swizzle_1x32_ratio
    lhs = _RatioSchedule(ratio) if ratio is not None else None
    rhs = _RatioSchedule(ratio) if ratio is not None else None
    return psum, lhs, rhs


def generic_matmul_mxfp8_api(
    lhs_hbm_td: TensorDescriptor,
    rhs_hbm_td: TensorDescriptor,
    # --- Config (preferred) --- #
    config: MatmulMxfp8KernelConfig = None,
    # --- Legacy flat params (used if config is None) --- #
    bd: BlockDescriptor = None,
    # --- Output --- #
    output_td: TensorDescriptor = None,
    output_dtype=nl.float32,
    # --- Tile Loading Config --- #
    TILES_IN_LOAD_M: int = None,
    TILES_IN_LOAD_N: int = None,
    TILES_IN_LOAD_K: int = None,
    # --- Block Location --- #
    block_idx_m: Optional[Tuple[int, int]] = None,
    block_idx_n: Optional[Tuple[int, int]] = None,
    block_idx_k: Optional[Tuple[int, int]] = None,
    # --- Tile shapes --- #
    lhs_matmul_tile_shape_physical: tuple = None,
    rhs_matmul_tile_shape_physical: tuple = None,
    lhs_load_tile_shape: tuple = None,
    rhs_load_tile_shape: tuple = None,
    lhs_quantize_tile_shape: tuple = None,
    rhs_quantize_tile_shape: tuple = None,
    # --- Flags --- #
    tile_loop_order: str = 'mnk',
    float8_dtype: str = "float8_e4m3fn",
    use_scale_packing: bool = False,
    psum_drain_engine_ratio: Optional[Tuple[int, int]] = None,
    # --- Spill Reload --- #
    spill_reload: bool = False,
    lhsq_td: Optional[TensorDescriptor] = None,
    rhsq_td: Optional[TensorDescriptor] = None,
    # --- Pre-loaded SBUF tensors (skip loading if provided) --- #
    lhs_sbuf_td: Optional[TensorDescriptor] = None,
    rhs_sbuf_td: Optional[TensorDescriptor] = None,
    # --- LNC2 offset --- #
    rhs_n_offset: int = 0,
    lhs_m_offset: int = 0,
    # --- Runtime (data-dependent) LHS M offset --- #
    lhs_m_scalar_offset: Optional[nl.NkiTensor] = None,
    # --- K-dimension slice offset --- #
    rhs_k_offset: int = 0,
    lhs_k_offset: int = 0,
    # --- Accumulation control --- #
    initialize_accumulator: bool = True,
    psum_copy_in_schedule: Optional[_RatioSchedule] = None,
    lhs_strided_copy_swizzle_1x32_schedule: Optional[_RatioSchedule] = None,
    rhs_strided_copy_swizzle_1x32_schedule: Optional[_RatioSchedule] = None,
) -> None:
    """
    Generic MXFP8 matmul API that processes a configurable range of M/N/K blocks.

    This function encapsulates the load → quantize → spill → matmul pipeline and
    gives the caller control over:
      - Which block ranges to process (block_idx_m/n/k)
      - Where to store the result (SBUF via output_td for fusion, or HBM)
      - Whether to skip loading via pre-loaded SBUF tensors (lhs_sbuf_td / rhs_sbuf_td)

    Config ratios create independent schedules for LHS and RHS. A loader schedule
    advances once per eligible logical 1x32 K-by-F tile, including split K tails.
    Callers processing one matmul across several API calls should create schedules
    once and pass the same instances to preserve the ratio across those calls.

    Dimensions:
        M: Number of rows in LHS matrix (output rows)
        K: Contraction dimension
        N: Number of columns in RHS matrix (output columns)

    Args:
        lhs_hbm_td: LHS tensor descriptor in HBM (BF16 or prequantized MXFP8).
        rhs_hbm_td: RHS tensor descriptor in HBM (BF16 or prequantized MXFP8).
        bd: BlockDescriptor defining tile/block geometry.
        output_td: Destination tensor descriptor. If output_td.data is in nl.sbuf,
            the result stays in SBUF for the caller to use. If in HBM, the API
            DMA-copies the result out after K accumulation.
        output_dtype: Data type for the SBUF accumulator (default: nl.float32).
        TILES_IN_LOAD_M: Tiles loaded per DMA in M. None = TILES_IN_BLOCK_M.
        TILES_IN_LOAD_N: Tiles loaded per DMA in N. None = TILES_IN_BLOCK_N.
        block_idx_m: (start, end) range of M blocks. None = all.
        block_idx_n: (start, end) range of N blocks. None = all.
        block_idx_k: (start, end) range of K blocks. None = all.
        lhs_matmul_tile_shape_physical: (TILE_K, TILE_M) physical tile for LHS matmul.
        rhs_matmul_tile_shape_physical: (TILE_K, TILE_N) physical tile for RHS matmul.
        lhs_load_tile_shape: Load tile shape for LHS.
        rhs_load_tile_shape: Load tile shape for RHS.
        lhs_quantize_tile_shape: Quantize tile shape for LHS.
        rhs_quantize_tile_shape: Quantize tile shape for RHS.
        tile_loop_order: Tile loop order within matmul_mxfp8_blocks ('mnk', 'nmk', 'mkn').
        float8_dtype: FP8 dtype for quantization.
        use_scale_packing: Enable scale packing.
        psum_drain_engine_ratio: (num_scalar, num_vector) split of the PE swizzle PSUM
            copy-outs across the Scalar and Vector engines, applied to both operands.
            Only affects operands loaded with PE swizzle. None (default) keeps whatever
            each TensorDescriptor already specifies — set it per-operand on the
            TensorDescriptor when LHS and RHS need different ratios.
        spill_reload: Spill quantized blocks to HBM for reuse.
        lhsq_td: Pre-allocated quantized spill/reload buffer for LHS. Its
            presence enables LHS spill/reload independently of RHS. For a logical-layout
            pre-quantized LHS it holds the swizzled form: the first N block loads the logical
            layout (transposing it on chip) and spills the swizzled result, and every later N
            block reloads that with plain DMAs, so the conversion runs once per block.
        rhsq_td: Pre-allocated quantized spill/reload buffer for RHS. Its
            presence enables RHS spill/reload independently of LHS.
        lhs_sbuf_td: If provided, skip LHS loading — use this pre-loaded SBUF data
            (already swizzled and quantized).
        rhs_sbuf_td: If provided, skip RHS loading — use this pre-loaded SBUF data
            (already swizzled and quantized).
        rhs_n_offset: Additional N offset for RHS (used for LNC2 N-sharding).
        lhs_m_offset: Additional M offset for LHS (used for LNC2 M-sharding).
        lhs_m_scalar_offset: RUNTIME additional M offset for the LHS, as a (1, 1) SBUF
            int32 tensor holding a row count (added on top of the compile-time
            lhs_m_offset). Lets a caller select an M-window that is only known at
            runtime -- e.g. a hardware dynamic loop picking block i of a [N*B, H]
            activation -- without staging the rows into a scratch buffer first. Set the
            LHS TD's effective_f_dim to the window length so partial M tiles clamp to the
            window. Supported for unswizzled F-by-K operands on the DGT, DGT_FAST and
            1x32 PE load paths; the wrapX PE loader and the pre-swizzled/quantized
            K-by-F path assert against it.
        rhs_k_offset: Additive K-start offset (logical-K units, K-axis analog of rhs_n_offset)
            picking a K-window of a wider RHS operand; window length is the TD's effective_k_dim.
        lhs_k_offset: Symmetric K-window offset for the LHS. Default 0.
        initialize_accumulator: If True (default), the first K-block zeroes the SBUF
            accumulator before writing. If False, all K-blocks accumulate (+=) into
            the existing SBUF contents. Set to False when multiple API calls must
            sum their results into the same SBUF output (e.g. d_gate @ W_gate + d_up @ W_up).

    Returns:
        None. Results are written to output_td.data (SBUF or HBM depending on buffer type).

    Pseudocode:
        for idx_m in range(m_start, m_end):
            for idx_n in range(n_start, n_end):
                allocate output_sbuf
                for idx_k in range(k_start, k_end):
                    load lhs and rhs from HBM (or use pre-loaded SBUF)
                    quantize lhs/rhs if BF16
                    optionally spill quantized blocks to HBM
                    matmul_mxfp8_blocks(output_sbuf, lhs, rhs, accumulate=(idx_k > k_start))
                if output is HBM: DMA copy output_sbuf to HBM
    """

    sbm = get_active_sbm()

    # Resolve params: prefer config if provided, fall back to flat params
    if config is not None:
        bd = bd or config.bd
        output_dtype = output_dtype if output_dtype != nl.float32 else (config.output_dtype or nl.float32)
        TILES_IN_LOAD_M = TILES_IN_LOAD_M or config.TILES_IN_LOAD_M
        TILES_IN_LOAD_N = TILES_IN_LOAD_N or config.TILES_IN_LOAD_N
        TILES_IN_LOAD_K = TILES_IN_LOAD_K or config.TILES_IN_LOAD_K
        lhs_matmul_tile_shape_physical = lhs_matmul_tile_shape_physical or config.lhs_matmul_tile_shape_physical
        rhs_matmul_tile_shape_physical = rhs_matmul_tile_shape_physical or config.rhs_matmul_tile_shape_physical
        lhs_load_tile_shape = lhs_load_tile_shape or config.lhs_load_tile_shape
        rhs_load_tile_shape = rhs_load_tile_shape or config.rhs_load_tile_shape
        lhs_quantize_tile_shape = lhs_quantize_tile_shape or config.lhs_quantize_tile_shape
        rhs_quantize_tile_shape = rhs_quantize_tile_shape or config.rhs_quantize_tile_shape
        tile_loop_order = tile_loop_order or config.tile_loop_order
        float8_dtype = float8_dtype or config.float8_dtype
        use_scale_packing = use_scale_packing or config.enable_scale_packing
        spill_reload = spill_reload or config.spill_reload

    if config is not None:
        if psum_copy_in_schedule is None and config.psum_copy_in_ratio is not None:
            psum_copy_in_schedule = _RatioSchedule(config.psum_copy_in_ratio)
        if config.strided_copy_swizzle_1x32_ratio is not None:
            if lhs_strided_copy_swizzle_1x32_schedule is None:
                lhs_strided_copy_swizzle_1x32_schedule = _RatioSchedule(config.strided_copy_swizzle_1x32_ratio)
            if rhs_strided_copy_swizzle_1x32_schedule is None:
                rhs_strided_copy_swizzle_1x32_schedule = _RatioSchedule(config.strided_copy_swizzle_1x32_ratio)

    # Spill storage is an explicit alternate representation. Presence of a
    # spill TD enables that operand independently, which also supports
    # materializing one operand for reuse without spilling the other.
    spill_lhs = lhsq_td != None
    spill_rhs = rhsq_td != None

    kernel_assert(lhs_matmul_tile_shape_physical != None, "lhs_matmul_tile_shape_physical is required")

    if psum_drain_engine_ratio is not None:
        num_scalar, num_vector = psum_drain_engine_ratio
        kernel_assert(
            num_scalar >= 0 and num_vector >= 0 and (num_scalar + num_vector) > 0,
            f"psum_drain_engine_ratio must be non-negative and not both zero, got {psum_drain_engine_ratio}",
        )
        lhs_hbm_td.psum_drain_engine_ratio = psum_drain_engine_ratio
        rhs_hbm_td.psum_drain_engine_ratio = psum_drain_engine_ratio

    MATMUL_TILE_K, LHS_MATMUL_TILE_M = lhs_matmul_tile_shape_physical

    # Derive dimensions from tensor descriptors
    K_PHYSICAL_LHS, _ = lhs_hbm_td.physical_shape
    if not lhs_hbm_td.is_swizzled:
        K_PHYSICAL_LHS //= _quantize_mxfp8_utils.INTERLEAVE_FACTOR

    _, M_LOGICAL = lhs_hbm_td.sharded_logical_shape
    _, N_LOGICAL = rhs_hbm_td.sharded_logical_shape
    K_LOGICAL = lhs_hbm_td.logical_shape[0]
    if lhs_hbm_td.effective_k_dim is not None:
        # An LHS K-slice contracts only its window, so the window sets the matmul K.
        K_LOGICAL = lhs_hbm_td.effective_k_dim
        K_PHYSICAL_LHS = K_LOGICAL // _quantize_mxfp8_utils.INTERLEAVE_FACTOR
    NUM_TILES_IN_K = div_ceil(K_PHYSICAL_LHS, MATMUL_TILE_K)

    # A K-slice reads a contraction window (length effective_k_dim, start rhs/lhs_k_offset)
    # of a wider operand; guard it matches the matmul K and stays in bounds.
    kernel_assert(rhs_k_offset >= 0 and lhs_k_offset >= 0, "k_offset must be non-negative")
    if rhs_hbm_td.effective_k_dim is not None:
        kernel_assert(
            rhs_hbm_td.effective_k_dim == K_LOGICAL,
            f"rhs effective_k_dim ({rhs_hbm_td.effective_k_dim}) must equal contraction K ({K_LOGICAL})",
        )
        kernel_assert(
            rhs_k_offset + rhs_hbm_td.effective_k_dim <= rhs_hbm_td.logical_shape[0],
            f"rhs K-slice [{rhs_k_offset}, {rhs_k_offset + rhs_hbm_td.effective_k_dim}) exceeds "
            f"RHS K ({rhs_hbm_td.logical_shape[0]})",
        )
    if lhs_hbm_td.effective_k_dim is not None:
        # K_LOGICAL is the LHS window. An RHS without its own window may be wider (the
        # backward's cached gate/up halves are padded to whole K blocks), but must cover it.
        kernel_assert(
            rhs_hbm_td.effective_k_dim is not None or rhs_k_offset + K_LOGICAL <= rhs_hbm_td.logical_shape[0],
            f"lhs effective_k_dim ({K_LOGICAL}) at rhs_k_offset {rhs_k_offset} exceeds RHS K "
            f"({rhs_hbm_td.logical_shape[0]})",
        )
        kernel_assert(
            lhs_k_offset + lhs_hbm_td.effective_k_dim <= lhs_hbm_td.logical_shape[0],
            f"lhs K-slice [{lhs_k_offset}, {lhs_k_offset + lhs_hbm_td.effective_k_dim}) exceeds "
            f"LHS K ({lhs_hbm_td.logical_shape[0]})",
        )

    # Default load tile counts
    if TILES_IN_LOAD_M == None:
        TILES_IN_LOAD_M = bd.TILES_IN_BLOCK_M
    if TILES_IN_LOAD_N == None:
        TILES_IN_LOAD_N = bd.TILES_IN_BLOCK_N

    # Compute block counts
    BLOCKS_IN_M = div_ceil(M_LOGICAL, bd.BLOCK_M_LOGICAL)
    BLOCKS_IN_N = div_ceil(N_LOGICAL, bd.BLOCK_N_LOGICAL)
    BLOCKS_IN_K = div_ceil(K_LOGICAL, bd.BLOCK_K_LOGICAL)

    # Resolve block ranges
    m_start, m_end = block_idx_m if block_idx_m != None else (0, BLOCKS_IN_M)
    n_start, n_end = block_idx_n if block_idx_n != None else (0, BLOCKS_IN_N)
    k_start, k_end = block_idx_k if block_idx_k != None else (0, BLOCKS_IN_K)

    lhsq_load_tile_shape, rhsq_load_tile_shape = _compute_spill_reload_tile_shapes(
        lhs_hbm_td,
        rhs_hbm_td,
        lhs_matmul_tile_shape_physical,
        rhs_matmul_tile_shape_physical,
        lhs_load_tile_shape,
        rhs_load_tile_shape,
    )

    # Determine if output is HBM (need to store) or SBUF (caller manages)
    output_is_hbm = output_td.data.buffer != nl.sbuf

    # Use FP32 accumulator in SBUF when multiple K blocks and BF16 output
    # to preserve precision during cross-K-block accumulation.
    # The cast to BF16 happens during the final DMA store to HBM.
    # TODO: If we allow for PSUM Accumulation across multiple K blocks, then update this logic
    num_k_blocks = k_end - k_start
    sbuf_dtype = nl.float32 if (output_dtype == nl.bfloat16 and num_k_blocks > 1) else output_dtype

    for idx_m in range(m_start, m_end):
        for idx_n in range(n_start, n_end):
            # Allocate SBUF accumulator
            if output_is_hbm:
                output_sbuf = sbm.alloc_stack(
                    shape=(LHS_MATMUL_TILE_M, bd.TILES_IN_BLOCK_M, bd.BLOCK_N_LOGICAL),
                    dtype=sbuf_dtype,
                    buffer=nl.sbuf,
                )
            else:
                # Caller provided SBUF output — use it directly
                output_sbuf = output_td.data

            m_block_size = min(bd.BLOCK_M_LOGICAL, M_LOGICAL - idx_m * bd.BLOCK_M_LOGICAL)
            n_block_size = min(bd.BLOCK_N_LOGICAL, N_LOGICAL - idx_n * bd.BLOCK_N_LOGICAL)

            for idx_k in range(k_start, k_end):
                # --- Determine effective TDs (original vs spill-reload) ---
                # Swizzled MXFP8 always loads from HBM; a logical-layout operand reloads its spilled
                # swizzled copy like a BF16 one.
                lhs_load_from_hbm = (
                    (lhs_hbm_td.is_quantized and not lhs_hbm_td.is_prequant_logical_layout)
                    or not spill_lhs
                    or idx_n == 0
                )
                rhs_load_from_hbm = (
                    (rhs_hbm_td.is_quantized and not rhs_hbm_td.is_prequant_logical_layout)
                    or not spill_rhs
                    or idx_m == 0
                )

                eff_lhs_td = lhs_hbm_td if lhs_load_from_hbm else lhsq_td
                eff_rhs_td = rhs_hbm_td if rhs_load_from_hbm else rhsq_td

                # Runtime M offset rides on the LHS TD, so the loaders pick up the
                # window without any extra plumbing. Only on the HBM read: once the
                # operand has been spilled, the spill buffer already holds the
                # offset rows, so re-applying it would double-count.
                if lhs_m_scalar_offset is not None and lhs_load_from_hbm:
                    eff_lhs_td.f_scalar_offset = lhs_m_scalar_offset

                spill_reload_bd = bd.get_spill_reload_bd(
                    lhs_hbm_td.is_swizzled,
                    rhs_hbm_td.is_swizzled,
                    lhs_load_from_hbm,
                    rhs_load_from_hbm,
                )

                # --- Load (skip if sbuf_td provided and non-empty) ---
                lhs_sbuf_has_data = lhs_sbuf_td != None and lhs_sbuf_td.data != None
                rhs_sbuf_has_data = rhs_sbuf_td != None and rhs_sbuf_td.data != None
                load_lhs_td = None if lhs_sbuf_has_data else eff_lhs_td
                load_rhs_td = None if rhs_sbuf_has_data else eff_rhs_td

                (
                    lhs_loaded,
                    rhs_loaded,
                    lhs_data_loaded,
                    lhs_scales_loaded,
                    rhs_data_loaded,
                    rhs_scales_loaded,
                ) = (None, None, None, None, None, None)

                # if at least one operand needs to be loaded, load
                if load_lhs_td != None or load_rhs_td != None:
                    (
                        lhs_loaded,
                        rhs_loaded,
                        lhs_data_loaded,
                        lhs_scales_loaded,
                        rhs_data_loaded,
                        rhs_scales_loaded,
                    ) = _load_block.load_lhs_and_rhs(
                        lhs_td=load_lhs_td,
                        rhs_td=load_rhs_td,
                        TILES_IN_LOAD_M=TILES_IN_LOAD_M,
                        TILES_IN_LOAD_N=TILES_IN_LOAD_N,
                        TILES_IN_LOAD_K=TILES_IN_LOAD_K,
                        lhs_load_tile_shape=lhs_load_tile_shape if lhs_load_from_hbm else lhsq_load_tile_shape,
                        rhs_load_tile_shape=rhs_load_tile_shape if rhs_load_from_hbm else rhsq_load_tile_shape,
                        block_idx=(idx_m, idx_k, idx_n),
                        bd=spill_reload_bd,
                        rhs_n_offset=rhs_n_offset if rhs_load_from_hbm else 0,
                        lhs_m_offset=lhs_m_offset if lhs_load_from_hbm else 0,
                        rhs_k_offset=rhs_k_offset if rhs_load_from_hbm else 0,
                        lhs_k_offset=lhs_k_offset if lhs_load_from_hbm else 0,
                        use_scale_packing=use_scale_packing,
                        lhs_strided_copy_swizzle_1x32_schedule=lhs_strided_copy_swizzle_1x32_schedule,
                        rhs_strided_copy_swizzle_1x32_schedule=rhs_strided_copy_swizzle_1x32_schedule,
                    )

                if lhs_sbuf_has_data:
                    lhs_loaded, lhs_data_loaded, lhs_scales_loaded = extract_from_sbuf_td(lhs_sbuf_td)
                if rhs_sbuf_has_data:
                    rhs_loaded, rhs_data_loaded, rhs_scales_loaded = extract_from_sbuf_td(rhs_sbuf_td)

                # --- Quantize LHS if needed ---
                if lhs_loaded != None:
                    lhs_data_loaded, lhs_scales_loaded = _quantize_operand(
                        loaded=lhs_loaded,
                        quantize_tile_shape=lhs_quantize_tile_shape,
                        float8_dtype=float8_dtype,
                        use_scale_packing=use_scale_packing,
                        TILES_IN_BLOCK_K=bd.TILES_IN_BLOCK_K,
                        sbuf_td=lhs_sbuf_td,
                        sbuf_has_data=lhs_sbuf_has_data,
                    )

                # --- Quantize RHS if needed ---
                if rhs_loaded != None:
                    rhs_data_loaded, rhs_scales_loaded = _quantize_operand(
                        loaded=rhs_loaded,
                        quantize_tile_shape=rhs_quantize_tile_shape,
                        float8_dtype=float8_dtype,
                        use_scale_packing=use_scale_packing,
                        TILES_IN_BLOCK_K=bd.TILES_IN_BLOCK_K,
                        sbuf_td=rhs_sbuf_td,
                        sbuf_has_data=rhs_sbuf_has_data,
                    )

                # --- Spill blocks converted from the original operand for the later reloads ---
                # BF16 spills once quantized (lhs_loaded != None); a logical-layout operand after its
                # first HBM load. Swizzled MXFP8 never spills.
                if spill_lhs and (
                    lhs_loaded != None
                    or (lhs_load_from_hbm and not lhs_sbuf_has_data and lhs_hbm_td.is_prequant_logical_layout)
                ):
                    spill_block(
                        lhsq_td.data,
                        lhsq_td.scales,
                        lhs_data_loaded,
                        lhs_scales_loaded,
                        idx_k,
                        idx_m,
                        bd.BLOCK_K_LOGICAL // _quantize_mxfp8_utils.INTERLEAVE_FACTOR,
                        bd.BLOCK_M_LOGICAL,
                        use_scale_packing,
                    )
                if spill_rhs and (
                    rhs_loaded != None
                    or (rhs_load_from_hbm and not rhs_sbuf_has_data and rhs_hbm_td.is_prequant_logical_layout)
                ):
                    spill_block(
                        rhsq_td.data,
                        rhsq_td.scales,
                        rhs_data_loaded,
                        rhs_scales_loaded,
                        idx_k,
                        idx_n,
                        bd.BLOCK_K_LOGICAL // _quantize_mxfp8_utils.INTERLEAVE_FACTOR,
                        bd.BLOCK_N_LOGICAL,
                        use_scale_packing,
                    )

                # --- Tiled matmul ---
                accumulate_output = (not initialize_accumulator) or idx_k > k_start
                kernel_assert(
                    not accumulate_output or output_sbuf.dtype == nl.float32,
                    f"Accumulating across K blocks requires an FP32 output accumulator, got {output_sbuf.dtype}",
                )

                global_k_tile_start = idx_k * bd.TILES_IN_BLOCK_K
                # Load/quantize buffers keep the configured block shape even for
                # the final short K block. Consume only the tiles backed by the
                # logical contraction dimension; padded slots are scratch and are
                # not guaranteed to contain a valid MXFP8 zero representation.
                num_k_tiles_in_block = min(
                    bd.TILES_IN_BLOCK_K,
                    NUM_TILES_IN_K - global_k_tile_start,
                )

                matmul_mxfp8_blocks.matmul_mxfp8_blocks(
                    output_tensor=output_sbuf,
                    lhs_td=TensorDescriptor(data=lhs_data_loaded, scales=lhs_scales_loaded),
                    LHS_tile_shape=lhs_matmul_tile_shape_physical,
                    rhs_td=TensorDescriptor(data=rhs_data_loaded, scales=rhs_scales_loaded),
                    RHS_tile_shape=rhs_matmul_tile_shape_physical,
                    loop_order=tile_loop_order,
                    accumulate_output=accumulate_output,
                    m_log_end=m_block_size,
                    n_log_end=n_block_size,
                    enable_scale_packing=use_scale_packing,
                    # TODO: Drop the output_is_hbm condition once the compiler bug is fixed
                    psum_dtype=output_sbuf.dtype if output_is_hbm and num_k_tiles_in_block == 1 else nl.float32,
                    num_k_tiles=num_k_tiles_in_block,
                    psum_copy_in_schedule=psum_copy_in_schedule,
                )

            # --- Store to HBM if output is HBM ---
            if output_is_hbm:
                _store_output_block_to_hbm(
                    output_sbuf=output_sbuf,
                    output_tensor_hbm=output_td.data,
                    block_idx_m=idx_m,
                    block_idx_n=idx_n,
                    bd=bd,
                    LHS_MATMUL_TILE_M=LHS_MATMUL_TILE_M,
                    M_LOGICAL=M_LOGICAL,
                    N_LOGICAL=N_LOGICAL,
                )
