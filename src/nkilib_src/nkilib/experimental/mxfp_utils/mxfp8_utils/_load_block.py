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

"""Helper functions for loading LHS and RHS tensor blocks from HBM to SBUF for MXFP8 matrix multiplication."""

from typing import Optional, Tuple

import nki.isa as nisa
import nki.language as nl

from ....core.utils.kernel_assert import kernel_assert
from ....core.utils.kernel_helpers import div_ceil
from ...mlp_mxfp8._common_utils import TILE_M as TILE_128
from . import _quantize_mxfp8_utils
from ._common_utils import get_active_sbm, in_dynamic_block_loop
from ._load_apis import alloc_fast_dgt_dst, load_tile
from .common_dataclasses import BlockDescriptor, QuantScheme, TensorDescriptor, _RatioSchedule, _TileLocation


def _coalesce_k_eligible(
    td: TensorDescriptor,
    needs_k_masking: bool,
    load_tile_k: int,
    load_tiles_in_k: int,
    k_offset: int = 0,
    k_limit: Optional[int] = None,
) -> bool:
    """Whether an operand can have its per-K-tile loads coalesced into one contiguous DMA.

    True only for the on-the-fly F-by-K 1x32 PE-swizzle load path (mirrors the load_tile
    dispatch: unswizzled bf16 + 1x32) on a clean, L_TILE_K-aligned, multi-tile block. F-by-K
    gives a contiguous K row; no K masking means no remainder decomposition; load_tile_k ==
    L_TILE_K keeps the loader's inner-K slices mapping 1:1 onto the SBUF K-slots. A
    non-tile-aligned K-slice is excluded: its one wide DMA would over-read past the window.
    """
    return (
        td is not None
        and td.is_unswizzled_bf16
        and td.quant_scheme == QuantScheme._1x32
        and td.is_f_by_k
        and not td.fast_dma_transpose
        and not needs_k_masking
        and load_tiles_in_k > 1
        and load_tile_k == _quantize_mxfp8_utils.L_TILE_K
        and not _kslice_unaligned(k_offset, k_limit, td.logical_shape[0], load_tile_k)
    )


def _kslice_unaligned(k_offset: int, k_limit: Optional[int], logical_k: int, load_tile_k: int) -> bool:
    """Whether an active K-slice's start/length isn't load-tile-aligned (so it can't coalesce:
    a wide per-block DMA would over-read past the window). False when no slice is active."""
    if k_limit is None or min(logical_k, k_limit) >= logical_k:
        return False  # not sliced -> leave the coalesce decision unchanged
    slice_end = min(logical_k, k_limit)
    return k_offset % load_tile_k != 0 or (slice_end - k_offset) % load_tile_k != 0


def _load_single_tensor(
    load_td: TensorDescriptor,
    store_td: TensorDescriptor,
    k_global: int,
    f_global: int,
    f_sbuf_start: int,
    tile_idx_k: int,
    LOAD_TILE_K: int,
    LOAD_TILE_F: int,
    BLOCK_F: int,
    f_offset: int = 0,
    override_load_tile_k: int = None,
    k_limit: int = None,
    load_tiles_in_k: int = 1,
    strided_copy_swizzle_1x32_schedule: Optional[_RatioSchedule] = None,
    dma_engine=None,
) -> None:
    """
    Load a single tensor tile from HBM to SBUF using load_tile API.

    Args:
        load_td: HBM source tensor descriptor.
        store_td: SBUF destination tensor descriptor.
        k_global: Global K dimension offset in HBM.
        f_global: Global F dimension offset in HBM.
        f_sbuf_start: Starting F offset within the current tile group in SBUF.
        tile_idx_k: Tile index in K dimension within the current block.
        LOAD_TILE_K: Tile size in K dimension.
        LOAD_TILE_F: Tile size in F dimension.
        BLOCK_F: Block size in F dimension.
        f_offset: Additional offset for F dimension (used in LNC2 to access correct half of tensor).
        override_load_tile_k: If set, the full-tile load reads this many K in one DMA instead of
            LOAD_TILE_K (used to coalesce several contiguous K-tiles of an F-by-K 1x32 operand); the
            PE-swizzle loader still transposes per LOAD_TILE_K slice into its own K-slot. None =
            load a single LOAD_TILE_K tile (default).
        k_limit: If set, caps the readable K at this absolute logical-K position (a K-slice end)
            so the boundary tile stops at the slice, not over-reading. None = full K (default).
        load_tiles_in_k: K tiles in the SBUF block, bounding the last packed scale group (default 1).
        dma_engine: Passed to load_tile for an unswizzled 1x32 tensor (see _rhs_dma_engine).
    """
    sbm = get_active_sbm()

    if load_td == None:
        return

    f_scale = _quantize_mxfp8_utils.INTERLEAVE_FACTOR if load_td.is_swizzled and not load_td.is_quantized else 1
    remaining_f = LOAD_TILE_F
    if load_td.sharded_logical_shape is not None:
        remaining_f = load_td.sharded_logical_shape[1] * f_scale - f_global
    if remaining_f <= 0:
        return

    use_strided_copy_swizzle_1x32 = False
    if load_td.is_unswizzled_bf16:
        # Unswizzled BF16: use DGT or PE swizzle path (dispatched by load_tile)
        # Detect remainder: if remaining K from k_global is less than LOAD_TILE_K
        f_effective = load_td.effective_f_dim if load_td.effective_f_dim is not None else load_td.logical_shape[1]
        if f_global + f_offset >= f_effective:
            return

        if load_td.uses_pe_swizzle and load_td.indirect_dma_vector_offset is not None:
            indirect_start_col = (f_global + f_offset) // TILE_128
            indirect_num_cols = LOAD_TILE_F // TILE_128
            indirect_vector_offset = load_td.indirect_dma_vector_offset[
                :, indirect_start_col : indirect_start_col + indirect_num_cols
            ]
        else:
            indirect_vector_offset = None

        # logical_shape[0] is the logical K dimension regardless of the physical layout
        # (F-by-K [F, K] vs K-by-F [K, F]); TensorDescriptor encapsulates that mapping.
        # k_limit caps the read at a K-slice end so the boundary tile stops at the slice
        # rather than over-reading into the next slice's columns.
        k_end = load_td.logical_shape[0] if k_limit is None else min(load_td.logical_shape[0], k_limit)
        remaining_k = k_end - k_global
        is_remainder = remaining_k < LOAD_TILE_K
        INTERLEAVE_FACTOR = _quantize_mxfp8_utils.INTERLEAVE_FACTOR

        # guard against loading 0-sized tiles
        if remaining_k <= 0:
            return

        # A split K tail is one logical load and uses one loader throughout.
        use_strided_copy_swizzle_1x32 = (
            load_td.quant_scheme == QuantScheme._1x32
            and not load_td.is_f_by_k
            and strided_copy_swizzle_1x32_schedule is not None
            and strided_copy_swizzle_1x32_schedule.select()
        )

        if not is_remainder:
            # Full tile load. override_load_tile_k lets a caller pull the full contiguous K
            # (multiple LOAD_TILE_K) in one DMA; the PE-swizzle loader still transposes per
            # LOAD_TILE_K slice and writes each into its own K-slot from k_offset onward.
            load_loc = _TileLocation(
                tensor=load_td,
                tile_k=override_load_tile_k if override_load_tile_k is not None else LOAD_TILE_K,
                tile_f=LOAD_TILE_F,
                k_offset=k_global,
                f_offset=f_global + f_offset,
                vector_offset=indirect_vector_offset,
            )
            data_store_loc = _TileLocation(
                tensor=store_td,
                tile_k=LOAD_TILE_K,
                tile_f=LOAD_TILE_F,
                k_offset=tile_idx_k,
                f_offset=f_sbuf_start,
            )
            load_tile(
                load_loc,
                data_store_loc=data_store_loc,
                use_strided_copy_swizzle_1x32=use_strided_copy_swizzle_1x32,
                dma_engine=dma_engine,
            )
        elif load_td.fast_dma_transpose:
            # The wrapX layout of a K remainder depends on how it is split into tiles, so it uses
            # decompose_k_remainder like the quantize kernel; otherwise a quantize-kernel operand
            # and a fast-DMA BF16 operand would contract mismatched K. 1x32 does not depend on the
            # split and loads the remainder in one op. SBUF is pre-zeroed so masked K is zero.
            if load_td.quant_scheme == QuantScheme.WRAPX:
                sub_tiles = _quantize_mxfp8_utils.decompose_k_remainder(remaining_k)
            else:
                sub_tiles = [remaining_k]
            k_offset = k_global
            p_offset = 0
            physical_f = LOAD_TILE_F * INTERLEAVE_FACTOR
            for sub_tile_k in sub_tiles:
                load_loc = _TileLocation(
                    tensor=load_td,
                    tile_k=sub_tile_k,
                    tile_f=LOAD_TILE_F,
                    k_offset=k_offset,
                    f_offset=f_global + f_offset,
                )
                sub_tile_p = sub_tile_k // INTERLEAVE_FACTOR
                if p_offset == 0:
                    data_store_loc = _TileLocation(
                        tensor=store_td,
                        tile_k=sub_tile_k,
                        tile_f=LOAD_TILE_F,
                        k_offset=tile_idx_k,
                        f_offset=f_sbuf_start,
                    )
                    load_tile(
                        load_loc,
                        data_store_loc=data_store_loc,
                        use_strided_copy_swizzle_1x32=use_strided_copy_swizzle_1x32,
                        dma_engine=dma_engine,
                    )
                else:
                    # The fast DMA transpose must not write at a partition offset, so load into a
                    # temporary that starts at partition 0 (see alloc_fast_dgt_dst) and copy the
                    # sub-tile's partitions into place.
                    tmp_sbuf = alloc_fast_dgt_dst(
                        physical_k=store_td.data.shape[0], shape_tail=(1, 1, physical_f), dtype=nl.bfloat16
                    )
                    tmp_store_loc = _TileLocation(
                        tensor=TensorDescriptor(data=tmp_sbuf, is_swizzled=True),
                        tile_k=sub_tile_k,
                        tile_f=LOAD_TILE_F,
                        k_offset=0,
                        f_offset=0,
                    )
                    load_tile(
                        load_loc,
                        data_store_loc=tmp_store_loc,
                        use_strided_copy_swizzle_1x32=use_strided_copy_swizzle_1x32,
                        dma_engine=dma_engine,
                    )
                    actual_f = min(LOAD_TILE_F, remaining_f, f_effective - f_global - f_offset)
                    valid_physical_f = actual_f * INTERLEAVE_FACTOR
                    nisa.tensor_copy(
                        dst=store_td.data[
                            nl.ds(p_offset, sub_tile_p),
                            tile_idx_k,
                            :,
                            nl.ds(f_sbuf_start * INTERLEAVE_FACTOR, valid_physical_f),
                        ],
                        src=tmp_sbuf[nl.ds(0, sub_tile_p), 0, :, nl.ds(0, valid_physical_f)],
                    )
                k_offset += sub_tile_k
                p_offset += sub_tile_p
        elif load_td.quant_scheme == QuantScheme._1x32 and remaining_k % 128 != 0:
            # A 32-aligned 1x32 tail needs no 256/128 decomposition. Preserve the
            # legacy decomposition for 128-aligned tiles. SBUF is pre-zeroed.
            load_loc = _TileLocation(
                tensor=load_td,
                tile_k=remaining_k,
                tile_f=LOAD_TILE_F,
                k_offset=k_global,
                f_offset=f_global + f_offset,
            )
            data_store_loc = _TileLocation(
                tensor=store_td,
                tile_k=remaining_k,
                tile_f=LOAD_TILE_F,
                k_offset=tile_idx_k,
                f_offset=f_sbuf_start,
            )
            load_tile(
                load_loc,
                data_store_loc=data_store_loc,
                use_strided_copy_swizzle_1x32=use_strided_copy_swizzle_1x32,
                dma_engine=dma_engine,
            )
        else:
            # Remainder tile: decompose into 256 and/or 128 sub-tiles
            k_offset = k_global
            p_offset = 0

            if remaining_k >= 256:
                load_loc = _TileLocation(
                    tensor=load_td,
                    tile_k=256,
                    tile_f=LOAD_TILE_F,
                    k_offset=k_offset,
                    f_offset=f_global + f_offset,
                    vector_offset=indirect_vector_offset,
                )
                data_store_loc = _TileLocation(
                    tensor=store_td,
                    tile_k=256,
                    tile_f=LOAD_TILE_F,
                    k_offset=tile_idx_k,
                    f_offset=f_sbuf_start,
                )
                load_tile(
                    load_loc,
                    data_store_loc=data_store_loc,
                    use_strided_copy_swizzle_1x32=use_strided_copy_swizzle_1x32,
                    dma_engine=dma_engine,
                )
                k_offset += 256
                remaining_k -= 256
                p_offset = 256 // INTERLEAVE_FACTOR

            if remaining_k >= 128:
                load_loc = _TileLocation(
                    tensor=load_td,
                    tile_k=128,
                    tile_f=LOAD_TILE_F,
                    k_offset=k_offset,
                    f_offset=f_global + f_offset,
                    vector_offset=indirect_vector_offset,
                )
                # TODO: Remove if else, just call load_tile with p_offset, no need for extra tensor copy. Need compiler / ucode bug fix
                if p_offset > 0:
                    # Workaround: p_offset in dma_transpose not writing correctly.
                    # Load into a temp SBUF, then tensor_copy into the correct partition offset.
                    physical_f = LOAD_TILE_F * INTERLEAVE_FACTOR
                    tmp_sbuf = sbm.alloc_stack(shape=(32, 1, 1, physical_f), dtype=nl.bfloat16, buffer=nl.sbuf)
                    tmp_store_td = TensorDescriptor(data=tmp_sbuf, is_swizzled=True)
                    tmp_store_loc = _TileLocation(
                        tensor=tmp_store_td,
                        tile_k=128,
                        tile_f=LOAD_TILE_F,
                        k_offset=0,
                        f_offset=0,
                    )
                    load_tile(
                        load_loc,
                        data_store_loc=tmp_store_loc,
                        use_strided_copy_swizzle_1x32=use_strided_copy_swizzle_1x32,
                        dma_engine=dma_engine,
                    )
                    # Copy only initialized F columns from the remainder staging tile.
                    actual_f = min(LOAD_TILE_F, remaining_f, f_effective - f_global - f_offset)
                    valid_physical_f = actual_f * INTERLEAVE_FACTOR
                    nisa.tensor_copy(
                        dst=store_td.data[
                            nl.ds(p_offset, 32),
                            tile_idx_k,
                            :,
                            nl.ds(f_sbuf_start * INTERLEAVE_FACTOR, valid_physical_f),
                        ],
                        src=tmp_sbuf[:, 0, :, nl.ds(0, valid_physical_f)],
                    )
                else:
                    data_store_loc = _TileLocation(
                        tensor=store_td,
                        tile_k=128,
                        tile_f=LOAD_TILE_F,
                        k_offset=tile_idx_k,
                        f_offset=f_sbuf_start,
                    )
                    load_tile(
                        load_loc,
                        data_store_loc=data_store_loc,
                        use_strided_copy_swizzle_1x32=use_strided_copy_swizzle_1x32,
                        dma_engine=dma_engine,
                    )
        return

    # Swizzled/quantized path
    tile_f = min(LOAD_TILE_F, remaining_f)
    # Map 3D SBUF layout (LOAD_TILE_K, LOAD_TILES_IN_K, BLOCK_F) to 2D f_offset
    f_sbuf_offset = tile_idx_k * BLOCK_F + f_sbuf_start

    # Apply f_offset to HBM f_offset for all paths
    f_hbm = f_global + f_offset
    # k_limit is a logical-K slice end; a swizzled/quantized operand's k_global is physical rows.
    # Data and scales both stop there, so neither reads into the next slice.
    k_end_physical = None if k_limit is None else k_limit // _quantize_mxfp8_utils.INTERLEAVE_FACTOR

    # Build HBM source _TileLocation
    load_loc = _TileLocation(
        tensor=load_td,
        tile_k=LOAD_TILE_K,
        tile_f=tile_f,
        k_offset=k_global,
        f_offset=f_hbm,
    )

    # Build SBUF data store _TileLocation
    data_store_loc = _TileLocation(
        tensor=store_td,
        tile_k=LOAD_TILE_K,
        tile_f=tile_f,
        k_offset=0,
        f_offset=f_sbuf_offset,
    )

    if load_td.is_quantized:
        """
        HBM scales are dense, so a tile's scales sit at the dense rows of its own data rows. In
        SBUF they go to the tile's K-slot, or, with SBUF scale packing, to slot tile_idx_k % 4 of
        packing group tile_idx_k // 4 -- the block-local layout the in-kernel quantize path
        produces, so the matmul indexes both the same way. A packing group is loaded whole by its
        slot-0 tile.
        """
        num_packed_scale_tiles = 1
        scale_f_sbuf_offset = f_sbuf_offset
        load_scales = True
        if store_td.scales_are_packed:
            scale_group_idx, scale_slot, _ = _quantize_mxfp8_utils.get_scale_packing_info(tile_idx_k)
            scale_f_sbuf_offset = scale_group_idx * store_td.scales.shape[-1] + f_sbuf_start
            num_packed_scale_tiles = min(
                _quantize_mxfp8_utils.MAX_TILES_PER_SCALE_PACKING_GROUP, load_tiles_in_k - tile_idx_k
            )
            load_scales = scale_slot == 0
        scale_store_loc = _TileLocation(
            tensor=store_td,
            tile_k=LOAD_TILE_K,
            tile_f=tile_f,
            k_offset=0,
            f_offset=scale_f_sbuf_offset,
        )
        load_tile(
            load_loc,
            data_store_loc=data_store_loc,
            scale_store_loc=scale_store_loc if load_scales else None,
            num_packed_scale_tiles=num_packed_scale_tiles,
            k_end=k_end_physical,
        )
    else:
        # bf16 swizzled: data_store_loc covers the full tensor
        load_tile(load_loc, data_store_loc=data_store_loc, k_end=k_end_physical)


def _allocate_sbuf(
    td: TensorDescriptor,
    LOAD_TILE_K: int,
    LOAD_TILES_IN_K: int,
    F: int,
    use_scale_packing: bool = False,
) -> Tuple[Optional[nl.NkiTensor], Optional[nl.NkiTensor], Optional[nl.NkiTensor]]:
    """
    Allocate SBUF arrays for tensor data.

    Args:
        td (TensorDescriptor): Tensor descriptor with data, scales, and metadata flags
        LOAD_TILE_K (int): Tile size in K dimension (logical for unswizzled, physical for swizzled)
        LOAD_TILES_IN_K (int): Number of tiles in K dimension
        F (int): Free dimension size (logical for unswizzled, physical for swizzled)
        use_scale_packing (bool): Pack quantized scales up to 4 tiles per scaling group, default False

    Returns:
        Tuple[Optional[nl.NkiTensor], Optional[nl.NkiTensor], Optional[nl.NkiTensor]]: (sbuf, data_sbuf, scales_sbuf)
            where non-quantized returns (sbuf, None, None) and quantized returns (None, data_sbuf, scales_sbuf)
    """

    sbm = get_active_sbm()

    INTERLEAVE_FACTOR = _quantize_mxfp8_utils.INTERLEAVE_FACTOR

    if td.is_quantized:
        fp8_dtype_x4 = td.data.dtype if td.is_x4 else _quantize_mxfp8_utils.get_fp8_dtype_x4(str(td.data.dtype))
        data_sbuf = sbm.alloc_stack(shape=(LOAD_TILE_K, LOAD_TILES_IN_K, F), dtype=fp8_dtype_x4, buffer=nl.sbuf)

        # Packed scales share one buffer per group of up to 4 tiles (block-local; the last group of a
        # block may hold fewer, e.g. 9 tiles -> 4, 4, 1), so it needs ceil(tiles / 4) groups.
        if use_scale_packing:
            num_scale_groups = div_ceil(LOAD_TILES_IN_K, _quantize_mxfp8_utils.MAX_TILES_PER_SCALE_PACKING_GROUP)
            scales_sbuf = sbm.alloc_stack(
                shape=(LOAD_TILE_K, num_scale_groups, F), dtype=td.scales.dtype, buffer=nl.sbuf
            )
        else:
            scales_sbuf = sbm.alloc_stack(
                shape=(LOAD_TILE_K, LOAD_TILES_IN_K, F), dtype=td.scales.dtype, buffer=nl.sbuf
            )
        return None, data_sbuf, scales_sbuf
    else:
        if td.is_swizzled:
            sbuf = sbm.alloc_stack(shape=(LOAD_TILE_K, LOAD_TILES_IN_K, F), dtype=td.data.dtype, buffer=nl.sbuf)
        else:
            physical_k = LOAD_TILE_K // INTERLEAVE_FACTOR
            physical_f = F * INTERLEAVE_FACTOR
            if td.fast_dma_transpose and td.quant_scheme == QuantScheme.WRAPX:
                sbuf = alloc_fast_dgt_dst(
                    physical_k=physical_k, shape_tail=(LOAD_TILES_IN_K, 1, physical_f), dtype=td.data.dtype
                )
            else:
                sbuf = sbm.alloc_stack(
                    shape=(physical_k, LOAD_TILES_IN_K, 1, physical_f), dtype=td.data.dtype, buffer=nl.sbuf
                )
        return sbuf, None, None


def _block_masking(
    td: Optional[TensorDescriptor],
    BLOCK_K: int,
    k_start: int,
    k_limit: Optional[int],
    BLOCK_F: int,
    f_start: int,
    f_offset: int,
) -> Tuple[bool, Optional[int]]:
    """Decide how much of one operand's block buffer to zero before loading it.

    Mirrors the loaders' clamps, in the operand's native units (logical for unswizzled BF16,
    physical for swizzled and quantized). effective_f_dim is the K window end for a swizzled
    or quantized operand and the F window end for unswizzled BF16.

    - K padding is contracted by the matmul (every partition of the last K tile), so a block
      that runs past the valid K is zeroed whole.
    - F padding only ever reaches discarded output rows/columns, so a block that runs past the
      valid F reports only its valid F extent; _zero_sbuf zeroes that tail where the buffer must
      be fully written (inside a dynamic block loop, and for quantized operands).

    Args:
        td (Optional[TensorDescriptor]): The operand (None returns no masking).
        BLOCK_K (int): Block size along K.
        k_start (int): First K row of this block, including the operand's own K offset.
        k_limit (Optional[int]): Absolute logical K-slice end, or None for the full K.
        BLOCK_F (int): Block size along F (M or N).
        f_start (int): Block offset along F, excluding the caller's offset.
        f_offset (int): The caller's F offset (e.g. an LNC2 shard start).

    Returns:
        Tuple[bool, Optional[int]]: (needs_masking, free_valid_f); free_valid_f is the valid F
            extent in the block when only the F tail needs zeros, else None.
    """
    if td is None:
        return False, None
    eff = td.effective_f_dim
    k_end = td.physical_shape[0]
    if k_limit is not None:
        k_end = min(k_end, k_limit // _quantize_mxfp8_utils.INTERLEAVE_FACTOR if td.is_swizzled else k_limit)
    if eff is not None and td.is_swizzled:
        k_end = min(k_end, eff)
    if BLOCK_K > 0 and k_end - k_start < BLOCK_K:
        return True, None
    f_end = td.physical_shape[1] if eff is None or td.is_swizzled else min(td.physical_shape[1], eff)
    sharded_f = td.physical_shape[1] if td.sharded_physical_shape is None else td.sharded_physical_shape[1]
    free_valid = min(f_end - f_offset, sharded_f) - f_start
    if BLOCK_F > 0 and free_valid < BLOCK_F:
        return True, max(0, free_valid)
    return False, None


def _zero_sbuf(
    sbuf: Optional[nl.NkiTensor],
    data_sbuf: Optional[nl.NkiTensor],
    scales_sbuf: Optional[nl.NkiTensor],
    is_quantized: bool,
    needs_masking: bool,
    free_valid_f: Optional[int] = None,
) -> None:
    """
    Zero out SBUF buffers when dimensions are not evenly divisible by block sizes.

    Args:
        sbuf (Optional[nl.NkiTensor]): SBUF buffer for non-quantized tensor.
        data_sbuf (Optional[nl.NkiTensor]): SBUF buffer for quantized data.
        scales_sbuf (Optional[nl.NkiTensor]): SBUF buffer for quantized scales.
        is_quantized (bool): Whether the tensor is quantized.
        needs_masking (bool): Whether dimensions require masking.

    Returns:
        None
    """
    if not needs_masking:
        return
    # F padding never reaches a kept output, so a BF16 F tail is zeroed only inside a dynamic
    # block loop, where an unwritten tail is a loop-carried read (NCC_IGCA108). Quantized
    # operands keep their F-tail zeroing.
    if free_valid_f is not None and not is_quantized and not in_dynamic_block_loop():
        return

    def _zero(buf: nl.NkiTensor, f_scale: int) -> None:
        # free_valid_f set -> zero only the free-dim (last-axis) tail [valid:end]; else all.
        # All block buffers keep F (M/N) as the last axis; the unswizzled buffer stores it
        # as physical_f = F * INTERLEAVE_FACTOR, so scale the valid extent for it.
        if free_valid_f is None:
            nisa.memset(buf, value=0)
            return
        start = free_valid_f * f_scale
        if start >= buf.shape[-1]:
            return
        if len(buf.shape) == 4:
            nisa.memset(buf[:, :, :, start:], value=0)
        else:
            nisa.memset(buf[:, :, start:], value=0)

    if is_quantized:
        _zero(data_sbuf, 1)
        _zero(scales_sbuf, 1)
    else:
        _zero(sbuf, _quantize_mxfp8_utils.INTERLEAVE_FACTOR if len(sbuf.shape) == 4 else 1)


def _rhs_dma_engine(rhs_td: Optional[TensorDescriptor]):
    """DMA engine for the RHS tile loads of one block: the Sync engine for an unswizzled 1x32 RHS
    at a runtime row offset (routed expert weights), else None (the compiler's DGE).

    The compiler's DGE for those loads is a software one whose descriptors GpSimd builds, beside
    the indirect token DMAs; the hardware DGE applies the offset itself. A dynamic block loop
    keeps the software DGE, the only one the backend accepts for these patterns there.
    """
    if (
        rhs_td is not None
        and rhs_td.is_unswizzled_bf16
        and rhs_td.quant_scheme == QuantScheme._1x32
        and (rhs_td.f_scalar_offset is not None or rhs_td.k_scalar_offset is not None)
        and not in_dynamic_block_loop()
    ):
        return nisa.engine.sync
    return None


def load_lhs_and_rhs(
    lhs_td: Optional[TensorDescriptor] = None,
    rhs_td: Optional[TensorDescriptor] = None,
    TILES_IN_LOAD_M: Optional[int] = None,
    TILES_IN_LOAD_N: Optional[int] = None,
    TILES_IN_LOAD_K: Optional[int] = None,
    lhs_load_tile_shape: Optional[Tuple[int, int]] = None,
    rhs_load_tile_shape: Optional[Tuple[int, int]] = None,
    block_idx: Tuple[int, int, int] = (0, 0, 0),
    bd: 'BlockDescriptor' = None,
    loop_order: str = "mnk",
    rhs_n_offset: int = 0,
    lhs_m_offset: int = 0,
    rhs_k_offset: int = 0,
    lhs_k_offset: int = 0,
    use_scale_packing: bool = False,
    lhs_strided_copy_swizzle_1x32_schedule: Optional[_RatioSchedule] = None,
    rhs_strided_copy_swizzle_1x32_schedule: Optional[_RatioSchedule] = None,
) -> Tuple[
    Optional[nl.NkiTensor],
    Optional[nl.NkiTensor],
    Optional[nl.NkiTensor],
    Optional[nl.NkiTensor],
    Optional[nl.NkiTensor],
    Optional[nl.NkiTensor],
]:
    """
    Load LHS and RHS data blocks from HBM to SBUF.

    Loads tensor blocks from HBM into SBUF memory for matrix multiplication operations.
    Supports both quantized (data, scales) and non-quantized tensors. Partial blocks are
    zeroed before loading (see _block_masking): K padding always, because the matmul
    contracts it; a BF16 F tail only inside a dynamic block loop, where the buffer must be
    fully written. Padded F features form their own MX groups and are excluded downstream
    (stores clip to the valid M/N).

    Args:
        lhs_td (Optional[TensorDescriptor]): LHS tensor descriptor (or None).
        rhs_td (Optional[TensorDescriptor]): RHS tensor descriptor (or None).
        TILES_IN_LOAD_M (Optional[int]): Number of matmul tiles to load at once in M dimension.
        TILES_IN_LOAD_N (Optional[int]): Number of matmul tiles to load at once in N dimension.
        TILES_IN_LOAD_K (Optional[int]): K-tiles coalesced per DMA on the F-by-K PE-swizzle 1x32
            load path. None = the whole K-block (LOAD_TILES_IN_K); a smaller value splits the
            block's contiguous read into groups. Ignored on all other load paths.
        lhs_load_tile_shape (Optional[Tuple[int, int]]): (TILE_K, TILE_M) for LHS matmul operations.
        rhs_load_tile_shape (Optional[Tuple[int, int]]): (TILE_K, TILE_N) for RHS matmul operations.
        block_idx (Tuple[int, int, int]): Block indices (m, k, n).
        bd (BlockDescriptor): Block descriptor with physical block sizes.
        loop_order (str): Loop nesting order.
        rhs_n_offset (int): Additional offset for RHS N dimension (default: 0)
        lhs_m_offset (int): Additional offset for LHS M dimension (default: 0)
        rhs_k_offset (int): Additive logical-K start offset (composed with block_idx_k) that
            slices a K-window (length effective_k_dim) out of a wider RHS operand; default 0.
        lhs_k_offset (int): Symmetric additive K-start offset for the LHS (default: 0).
        use_scale_packing (bool): Pack a pre-quantized operand's scales into SBUF up to 4 tiles per
            scaling group (block-local), matching the in-kernel quantize path (default: False).

    Returns:
        Tuple of (lhs_sbuf, rhs_sbuf, lhs_data_sbuf, lhs_scales_sbuf,
            rhs_data_sbuf, rhs_scales_sbuf).
    """
    # Validate loop order
    if (
        loop_order != "mnk"
        and loop_order != "mkn"
        and loop_order != "nmk"
        and loop_order != "nkm"
        and loop_order != "kmn"
        and loop_order != "knm"
    ):
        loop_order = "mnk"

    # Early return if both are None
    if lhs_td == None and rhs_td == None:
        return None, None, None, None, None, None

    # Unpack parameters
    block_idx_m, block_idx_k, block_idx_n = block_idx
    BLOCK_M = bd.BLOCK_M_PHYSICAL
    BLOCK_K_LHS = bd.BLOCK_K_PHYSICAL_LHS
    BLOCK_K_RHS = bd.BLOCK_K_PHYSICAL_RHS
    BLOCK_N = bd.BLOCK_N_PHYSICAL
    LHS_MATMUL_TILE_K, LHS_MATMUL_TILE_M = lhs_load_tile_shape
    RHS_MATMUL_TILE_K, RHS_MATMUL_TILE_N = rhs_load_tile_shape

    # Calculate load tile sizes
    LHS_LOAD_TILE_K = LHS_MATMUL_TILE_K
    LHS_LOAD_TILE_M = TILES_IN_LOAD_M * LHS_MATMUL_TILE_M
    RHS_LOAD_TILE_K = RHS_MATMUL_TILE_K
    RHS_LOAD_TILE_N = TILES_IN_LOAD_N * RHS_MATMUL_TILE_N

    # For unswizzled inputs, load tile K is logical but block K is physical
    # Convert to same units for validation
    INTERLEAVE_FACTOR = _quantize_mxfp8_utils.INTERLEAVE_FACTOR
    lhs_load_k_for_check = (
        LHS_LOAD_TILE_K // INTERLEAVE_FACTOR if (lhs_td != None and not lhs_td.is_swizzled) else LHS_LOAD_TILE_K
    )
    rhs_load_k_for_check = (
        RHS_LOAD_TILE_K // INTERLEAVE_FACTOR if (rhs_td != None and not rhs_td.is_swizzled) else RHS_LOAD_TILE_K
    )

    kernel_assert(
        lhs_load_k_for_check <= BLOCK_K_LHS and LHS_LOAD_TILE_M <= BLOCK_M and RHS_LOAD_TILE_N <= BLOCK_N,
        f"Load tile sizes must fit within block sizes: "
        f"lhs_load_k_for_check={lhs_load_k_for_check} <= BLOCK_K_LHS={BLOCK_K_LHS}, LHS_LOAD_TILE_M={LHS_LOAD_TILE_M} <= BLOCK_M={BLOCK_M}, "
        f"RHS_LOAD_TILE_N={RHS_LOAD_TILE_N} <= BLOCK_N={BLOCK_N}",
    )

    # Calculate offsets (use respective K physical for each tensor)
    block_k_offset_lhs = block_idx_k * BLOCK_K_LHS
    block_k_offset_rhs = block_idx_k * BLOCK_K_RHS
    block_m_offset = block_idx_m * BLOCK_M
    block_n_offset = block_idx_n * BLOCK_N

    # Calculate tile counts (use respective K physical for each tensor)
    LOAD_TILES_IN_K_LHS = BLOCK_K_LHS // LHS_LOAD_TILE_K if lhs_td != None else 1
    LOAD_TILES_IN_K_RHS = BLOCK_K_RHS // RHS_LOAD_TILE_K if rhs_td != None else 1
    LOAD_TILES_IN_M = BLOCK_M // LHS_LOAD_TILE_M if lhs_td != None else 1
    LOAD_TILES_IN_N = BLOCK_N // RHS_LOAD_TILE_N if rhs_td != None else 1

    # Set defaults when only one tensor provided
    if lhs_td == None:
        LOAD_TILES_IN_K_LHS = LOAD_TILES_IN_K_RHS
    if rhs_td == None:
        LOAD_TILES_IN_K_RHS = LOAD_TILES_IN_K_LHS

    # Allocate SBUF buffers
    lhs_sbuf, lhs_data_sbuf, lhs_scales_sbuf = (None, None, None)
    rhs_sbuf, rhs_data_sbuf, rhs_scales_sbuf = (None, None, None)

    # Determine loop ranges
    LOAD_TILES_IN_M_RANGE = LOAD_TILES_IN_M if lhs_td != None else 1
    LOAD_TILES_IN_N_RANGE = LOAD_TILES_IN_N if rhs_td != None else 1
    LOAD_TILES_IN_K_RANGE = LOAD_TILES_IN_K_LHS if lhs_td != None else LOAD_TILES_IN_K_RHS

    # effective_k_dim (K analog of effective_f_dim) + the K-start offset give the absolute slice
    # end k_limit that clamps the boundary K-tile; None => contract the full stored K.
    lhs_k_limit = (
        lhs_k_offset + lhs_td.effective_k_dim if (lhs_td != None and lhs_td.effective_k_dim is not None) else None
    )
    rhs_k_limit = (
        rhs_k_offset + rhs_td.effective_k_dim if (rhs_td != None and rhs_td.effective_k_dim is not None) else None
    )
    # Per-operand K start offset in the operand's native K units (physical for swizzled).
    IF = _quantize_mxfp8_utils.INTERLEAVE_FACTOR
    lhs_k_off_native = lhs_k_offset // IF if (lhs_td != None and lhs_td.is_swizzled) else lhs_k_offset
    rhs_k_off_native = rhs_k_offset // IF if (rhs_td != None and rhs_td.is_swizzled) else rhs_k_offset
    lhs_needs_masking, lhs_free_valid = _block_masking(
        lhs_td, BLOCK_K_LHS, block_k_offset_lhs + lhs_k_off_native, lhs_k_limit, BLOCK_M, block_m_offset, lhs_m_offset
    )
    rhs_needs_masking, rhs_free_valid = _block_masking(
        rhs_td, BLOCK_K_RHS, block_k_offset_rhs + rhs_k_off_native, rhs_k_limit, BLOCK_N, block_n_offset, rhs_n_offset
    )
    if lhs_td != None:
        lhs_sbuf, lhs_data_sbuf, lhs_scales_sbuf = _allocate_sbuf(
            lhs_td,
            LHS_LOAD_TILE_K,
            LOAD_TILES_IN_K_LHS,
            BLOCK_M,
            use_scale_packing,
        )
        _zero_sbuf(lhs_sbuf, lhs_data_sbuf, lhs_scales_sbuf, lhs_td.is_quantized, lhs_needs_masking, lhs_free_valid)

        # The 1x32 loaders read no DGT vector offsets, whatever the swizzle_mode.
        if (
            lhs_td.is_unswizzled_bf16
            and not lhs_td.uses_pe_swizzle
            and not lhs_td.fast_dma_transpose
            and lhs_td.quant_scheme != QuantScheme._1x32
        ):
            lhs_td.set_vector_offset_patterns(LHS_LOAD_TILE_K, LHS_LOAD_TILE_M)

        # Build SBUF TD for load destination
        lhs_sbuf_td = None
        if not lhs_td.is_quantized:
            lhs_sbuf_td = TensorDescriptor(data=lhs_sbuf, is_swizzled=True)
        else:
            lhs_sbuf_td = TensorDescriptor(
                data=lhs_data_sbuf,
                scales=lhs_scales_sbuf,
                is_swizzled=True,
                is_x4=lhs_td.is_x4,
                scales_are_packed=use_scale_packing,
            )

    if rhs_td != None:
        rhs_sbuf, rhs_data_sbuf, rhs_scales_sbuf = _allocate_sbuf(
            rhs_td,
            RHS_LOAD_TILE_K,
            LOAD_TILES_IN_K_RHS,
            BLOCK_N,
            use_scale_packing,
        )
        _zero_sbuf(rhs_sbuf, rhs_data_sbuf, rhs_scales_sbuf, rhs_td.is_quantized, rhs_needs_masking, rhs_free_valid)

        # The 1x32 loaders read no DGT vector offsets, whatever the swizzle_mode.
        if (
            rhs_td.is_unswizzled_bf16
            and not rhs_td.uses_pe_swizzle
            and not rhs_td.fast_dma_transpose
            and rhs_td.quant_scheme != QuantScheme._1x32
        ):
            rhs_td.set_vector_offset_patterns(RHS_LOAD_TILE_K, RHS_LOAD_TILE_N)

        # Build SBUF TD for load destination
        rhs_sbuf_td = None
        if not rhs_td.is_quantized:
            rhs_sbuf_td = TensorDescriptor(data=rhs_sbuf, is_swizzled=True)
        else:
            rhs_sbuf_td = TensorDescriptor(
                data=rhs_data_sbuf,
                scales=rhs_scales_sbuf,
                is_swizzled=True,
                is_x4=rhs_td.is_x4,
                scales_are_packed=use_scale_packing,
            )

    """
    Load tiles using simplified loop (mnk order - most common).
    For unswizzled DGT path, k_global must be in logical units (tile_k * LOAD_TILE_K).
    For swizzled path, k_global is in physical units (tile_k * load_k_for_check).
    """
    lhs_k_stride = LHS_LOAD_TILE_K if (lhs_td != None and not lhs_td.is_swizzled) else lhs_load_k_for_check
    rhs_k_stride = RHS_LOAD_TILE_K if (rhs_td != None and not rhs_td.is_swizzled) else rhs_load_k_for_check

    """
    When LHS and RHS have different K tile counts (e.g., one swizzled, one unswizzled),
    we iterate over the max and load each tensor when its K boundary aligns.
    Example: LHS has 8 tiles, RHS has 2 tiles -> load LHS at 0,1,2,3,4,5,6,7 and RHS at 0,4
    """
    if LOAD_TILES_IN_K_LHS == LOAD_TILES_IN_K_RHS:
        max_tiles_in_k = LOAD_TILES_IN_K_LHS
        min_tiles_per_max_tile = 1
        lhs_is_max_tiles = True
    elif LOAD_TILES_IN_K_LHS > LOAD_TILES_IN_K_RHS:
        max_tiles_in_k = LOAD_TILES_IN_K_LHS
        kernel_assert(
            LOAD_TILES_IN_K_LHS % LOAD_TILES_IN_K_RHS == 0,
            f"LOAD_TILES_IN_K_LHS must be divisible by LOAD_TILES_IN_K_RHS, got {LOAD_TILES_IN_K_LHS} and {LOAD_TILES_IN_K_RHS}",
        )
        min_tiles_per_max_tile = LOAD_TILES_IN_K_LHS // LOAD_TILES_IN_K_RHS
        lhs_is_max_tiles = True
    elif LOAD_TILES_IN_K_RHS > LOAD_TILES_IN_K_LHS:
        max_tiles_in_k = LOAD_TILES_IN_K_RHS
        kernel_assert(
            LOAD_TILES_IN_K_RHS % LOAD_TILES_IN_K_LHS == 0,
            f"LOAD_TILES_IN_K_RHS must be divisible by LOAD_TILES_IN_K_LHS, got {LOAD_TILES_IN_K_RHS} and {LOAD_TILES_IN_K_LHS}",
        )
        min_tiles_per_max_tile = LOAD_TILES_IN_K_RHS // LOAD_TILES_IN_K_LHS
        lhs_is_max_tiles = False

    # Coalesced read: for an F-by-K 1x32 PE-swizzle operand, the DMA can read a contiguous span of
    # K-tiles (TILES_IN_LOAD_K, default = the whole block) in one burst instead of one 512-slice per
    # tile, then transpose per slice on-chip. Eligibility is auto-detected per operand (see helper)
    # so it applies to any coalesceable operand -- LHS activation, RHS weight, or both -- while other
    # operands (K-by-F, wrapX, prequant, masked remainder) fall through to the per-tile path.
    # Only a K overhang blocks coalescing; an F tail leaves every K row of the block whole.
    lhs_coalesce_k = _coalesce_k_eligible(
        lhs_td,
        lhs_needs_masking and lhs_free_valid is None,
        LHS_LOAD_TILE_K,
        LOAD_TILES_IN_K_LHS,
        lhs_k_offset,
        lhs_k_limit,
    )
    rhs_coalesce_k = _coalesce_k_eligible(
        rhs_td,
        rhs_needs_masking and rhs_free_valid is None,
        RHS_LOAD_TILE_K,
        LOAD_TILES_IN_K_RHS,
        rhs_k_offset,
        rhs_k_limit,
    )

    # Coalescing group size: how many contiguous K-tiles each DMA pulls. TILES_IN_LOAD_K = None
    # (the default) coalesces the whole K-block; a smaller value splits it into groups, trading
    # DMA burst size for earlier load/compute overlap. Bounded by the block (staging = 1 block).
    if TILES_IN_LOAD_K is not None:
        # Sub-block K coalescing is only defined for the F-by-K PE-swizzle 1x32 load path. Reject
        # (rather than silently ignore) if requested for any operand that would not coalesce.
        kernel_assert(
            TILES_IN_LOAD_K >= 1,
            f"TILES_IN_LOAD_K must be >= 1, got {TILES_IN_LOAD_K}",
        )
        kernel_assert(
            (lhs_td is None or lhs_coalesce_k or LOAD_TILES_IN_K_LHS == 1)
            and (rhs_td is None or rhs_coalesce_k or LOAD_TILES_IN_K_RHS == 1),
            "TILES_IN_LOAD_K is only supported for F-by-K PE-swizzle 1x32 operands "
            "(unswizzled bf16, is_f_by_k, no K remainder, LOAD_TILE_K == L_TILE_K).",
        )
        if lhs_coalesce_k:
            kernel_assert(
                LOAD_TILES_IN_K_LHS % TILES_IN_LOAD_K == 0,
                f"TILES_IN_LOAD_K ({TILES_IN_LOAD_K}) must divide LOAD_TILES_IN_K_LHS ({LOAD_TILES_IN_K_LHS}).",
            )
        if rhs_coalesce_k:
            kernel_assert(
                LOAD_TILES_IN_K_RHS % TILES_IN_LOAD_K == 0,
                f"TILES_IN_LOAD_K ({TILES_IN_LOAD_K}) must divide LOAD_TILES_IN_K_RHS ({LOAD_TILES_IN_K_RHS}).",
            )
    LHS_TILES_IN_LOAD_K = TILES_IN_LOAD_K if TILES_IN_LOAD_K is not None else LOAD_TILES_IN_K_LHS
    RHS_TILES_IN_LOAD_K = TILES_IN_LOAD_K if TILES_IN_LOAD_K is not None else LOAD_TILES_IN_K_RHS

    # K-slice (rhs_k_offset/lhs_k_offset) in each operand's NATIVE K units. The offsets are
    # given in logical-K, but for a swizzled/quantized operand k_global is physical (x4 rows),
    # so the read-start offset is logical/INTERLEAVE_FACTOR; for unswizzled BF16 it stays
    # logical. Pre-quantized data and its dense scales both read from k_global. Both offsets
    # are 0 when no K-slice is active, so ordinary operands are unaffected.

    rhs_dma_engine = _rhs_dma_engine(rhs_td)
    for tile_m in range(LOAD_TILES_IN_M_RANGE):
        for tile_n in range(LOAD_TILES_IN_N_RANGE):
            for tile_k in range(max_tiles_in_k):
                # LHS is invariant in tile_n; load (and swizzle) once on tile_n == 0.
                if lhs_td != None and tile_n == 0:
                    if lhs_is_max_tiles or (tile_k % min_tiles_per_max_tile == 0):
                        lhs_tile_k = tile_k if lhs_is_max_tiles else tile_k // min_tiles_per_max_tile
                        m_global = block_m_offset + tile_m * LHS_LOAD_TILE_M
                        m_sbuf_start = tile_m * LHS_LOAD_TILE_M
                        # Non-coalesced operands load one tile per iteration; coalesced ones fire once
                        # per group of LHS_TILES_IN_LOAD_K contiguous K-tiles (whole block by default),
                        # and the loader transposes each L_TILE_K slice into its own K-slot.
                        if not lhs_coalesce_k or lhs_tile_k % LHS_TILES_IN_LOAD_K == 0:
                            group_tiles = (
                                min(LHS_TILES_IN_LOAD_K, LOAD_TILES_IN_K_LHS - lhs_tile_k) if lhs_coalesce_k else 1
                            )
                            _load_single_tensor(
                                lhs_td,
                                lhs_sbuf_td,
                                block_k_offset_lhs + lhs_tile_k * lhs_k_stride + lhs_k_off_native,
                                m_global,
                                m_sbuf_start,
                                lhs_tile_k,
                                LHS_LOAD_TILE_K,
                                LHS_LOAD_TILE_M,
                                BLOCK_M,
                                lhs_m_offset,
                                override_load_tile_k=LHS_LOAD_TILE_K * group_tiles,
                                k_limit=lhs_k_limit,
                                load_tiles_in_k=LOAD_TILES_IN_K_LHS,
                                strided_copy_swizzle_1x32_schedule=lhs_strided_copy_swizzle_1x32_schedule,
                            )

                # RHS is invariant in tile_m; load (and swizzle) once on tile_m == 0.
                if rhs_td != None and tile_m == 0:
                    if (not lhs_is_max_tiles) or (tile_k % min_tiles_per_max_tile == 0):
                        rhs_tile_k = tile_k if not lhs_is_max_tiles else tile_k // min_tiles_per_max_tile
                        n_global = block_n_offset + tile_n * RHS_LOAD_TILE_N
                        n_sbuf_start = tile_n * RHS_LOAD_TILE_N
                        # Non-coalesced operands load one tile per iteration; coalesced ones fire once
                        # per group of RHS_TILES_IN_LOAD_K contiguous K-tiles (whole block by default),
                        # and the loader transposes each L_TILE_K slice into its own K-slot.
                        if not rhs_coalesce_k or rhs_tile_k % RHS_TILES_IN_LOAD_K == 0:
                            group_tiles = (
                                min(RHS_TILES_IN_LOAD_K, LOAD_TILES_IN_K_RHS - rhs_tile_k) if rhs_coalesce_k else 1
                            )
                            _load_single_tensor(
                                rhs_td,
                                rhs_sbuf_td,
                                block_k_offset_rhs + rhs_tile_k * rhs_k_stride + rhs_k_off_native,
                                n_global,
                                n_sbuf_start,
                                rhs_tile_k,
                                RHS_LOAD_TILE_K,
                                RHS_LOAD_TILE_N,
                                BLOCK_N,
                                rhs_n_offset,
                                override_load_tile_k=RHS_LOAD_TILE_K * group_tiles,
                                k_limit=rhs_k_limit,
                                load_tiles_in_k=LOAD_TILES_IN_K_RHS,
                                strided_copy_swizzle_1x32_schedule=rhs_strided_copy_swizzle_1x32_schedule,
                                dma_engine=rhs_dma_engine,
                            )

    """
    Reshape 4D unswizzled SBUF to 3D and normalize K tile count.
    Unswizzled DGT output: (physical_k, tiles_loaded, 1, physical_f).
    Need to reshape to (MATMUL_TILE_K, NUM_K_TILES, BLOCK_F) to match matmul expectations
    where NUM_K_TILES = BLOCK_K_PHYSICAL / MATMUL_TILE_K.
    """
    if lhs_sbuf != None and len(lhs_sbuf.shape) == 4:
        lhs_sbuf = lhs_sbuf.reshape((lhs_sbuf.shape[0], lhs_sbuf.shape[1], lhs_sbuf.shape[3]))

    if rhs_sbuf != None and len(rhs_sbuf.shape) == 4:
        rhs_sbuf = rhs_sbuf.reshape((rhs_sbuf.shape[0], rhs_sbuf.shape[1], rhs_sbuf.shape[3]))

    return lhs_sbuf, rhs_sbuf, lhs_data_sbuf, lhs_scales_sbuf, rhs_data_sbuf, rhs_scales_sbuf
