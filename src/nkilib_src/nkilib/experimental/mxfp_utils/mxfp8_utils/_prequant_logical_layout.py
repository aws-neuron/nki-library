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

"""Logical HBM layout for 1x32 MXFP8 tensors, and the moves between it and the SBUF layout.

The logical layout keeps the quantized data shaped like the BF16 tensor it came from and blocks
the scales along K in place, the layout of a generic (data, scale) MX tensor:

    F-by-K  [F, K] input  ->  data [F, K]   scales [F, K // 32]    (scale (f, j) covers K [32 j, 32 j + 32))
    K-by-F  [K, F] input  ->  data [K, F]   scales [K // 32, F]    (scale (j, f) covers K [32 j, 32 j + 32))

The K-by-F scales are the dense layout (see _dense_scales.py) unchanged; only the data differs.

SBUF holds the swizzled 1x32 form quantize_mx produces and matmul_mx consumes: data row r of a tile
packs logical K [4 r, 4 r + 4) of each feature as one x4 element, and its scales sit at the first
4 partitions of each 32-partition quadrant. As 32-bit words the swizzled data is the transpose of
F-by-K logical data, so F-by-K moves are fp32 PE transposes; K-by-F logical data differs from the
swizzled form only by the order of the 4 bytes within each x4 element, so K-by-F moves are a DMA
plus one byte-interleaving copy. Scales of F-by-K tensors are transposed on PE as bytes.

All copies run on uint8 views: the bytes are fp8 values (and e8m0 exponents) reinterpreted, and a
float copy could flush the denormals those reinterpretations produce. PE transposes accept no integer
dtype, so a byte transpose widens the bytes to uint16 and transposes them as bfloat16; PE transposes
are bit-accurate on every target that has MX, so the low bytes come back unchanged. (An fp8 transpose
would skip the widening, but needs an fp8 identity matrix, which the compiler builds on GpSimd; the
bfloat16 one is the identity every other kernel already uses.)

The matmul spills a reused logical-layout operand like a BF16 one: the first block's swizzled result goes
to the spill buffer (lhsq_td / rhsq_td) and the other blocks reload it, so these loaders run once
per block, not once per reload.
"""

import nki.isa as nisa
import nki.language as nl
from nki.isa.constants import dge_mode

from ....core.utils.kernel_assert import kernel_assert
from ._common_utils import get_active_sbm
from ._dense_scales import DATA_ROWS_PER_SCALE, SCALE_ROWS_PER_QUADRANT, get_dense_scale_shape
from ._dense_scales import _sbuf_flat_stride as _flat_stride
from ._quantize_mxfp8_utils import INTERLEAVE_FACTOR, MX_PARTITION_SIZE

_P_MAX = nl.tile_size.pmax
_SUB_TILE = nl.tile_size.pmax  # F columns per PE transpose
# Sub-tiles whose fp32 transposes fill one 2 KB PSUM bank (512 fp32 per partition).
_SUB_TILES_PER_PSUM = 4
# Byte transposes run on bytes widened to this 2-byte dtype (see the module docstring); the result is
# read back as its low bytes, every _WIDE_STEP bytes.
_WIDE_TRANSPOSE_DTYPE = nl.bfloat16
_WIDE_STEP = 2
# HBM tensors are reinterpreted with view(), which rescales a view's own offset (one
# expert of a stacked tensor); ap(dtype=...) would count it in the new dtype's elements.


def _logical_data_shape(K: int, F: int, is_k_by_f: bool) -> tuple[int, int]:
    """HBM data shape of a logical [K, F] tensor in the logical layout: the input's own shape."""
    return (K, F) if is_k_by_f else (F, K)


def _logical_scale_shape(K: int, F: int, is_k_by_f: bool) -> tuple[int, int]:
    """HBM scale shape of a logical [K, F] tensor in the logical layout: K // 32 in place of K."""
    kernel_assert(K % MX_PARTITION_SIZE == 0, f"K must be divisible by {MX_PARTITION_SIZE}, got {K=}")
    return get_dense_scale_shape(K, F) if is_k_by_f else (F, K // MX_PARTITION_SIZE)


def _logical_layout_of(data_shape: tuple, scales_shape: tuple) -> tuple[bool, bool]:
    """(is_logical, is_k_by_f) of 2D pre-quantized data and its scales, read from their shapes.

    Swizzled data [K // 4, F * 4] has dense scales [K // 32, F] (8 data rows per scale row);
    logical K-by-F data [K, F] has [K // 32, F] and logical F-by-K data [F, K] has [F, K // 32].
    No shape fits two of these.
    """
    rows, cols = data_shape
    scale_rows, scale_cols = scales_shape
    if scale_rows * MX_PARTITION_SIZE == rows and scale_cols == cols:
        return True, True
    if scale_rows == rows and scale_cols * MX_PARTITION_SIZE == cols:
        return True, False
    return False, False


def _assert_logical_shapes(data_shape: tuple, scales_shape: tuple, is_k_by_f: bool, name: str = "operand") -> None:
    """Assert logical-layout data and scales describe the same logical tensor."""
    if is_k_by_f:
        K, F = data_shape
    else:
        F, K = data_shape
    expected = _logical_scale_shape(K, F, is_k_by_f)
    kernel_assert(
        tuple(scales_shape) == expected,
        f"{name}: logical-layout {'K-by-F' if is_k_by_f else 'F-by-K'} data {tuple(data_shape)} needs scales "
        f"{expected}, got {tuple(scales_shape)}",
    )


# ============================================================================
# SBUF -> HBM (quantize kernel stores)
# ============================================================================


def _store_f_by_k_logical_data(
    data_hbm: nl.NkiTensor,
    data_sbuf: nl.NkiTensor,
    num_rows: int,
    num_f: int,
    k_offset: int,
    f_offset: int,
    dma_engine=None,
) -> None:
    """
    Store a swizzled 1x32 data tile into F-by-K logical [F, K] data.

    Each 128-feature sub-tile is transposed on PE as fp32 (one x4 element per fp32), which turns
    swizzled row r into bytes [4 r, 4 r + 4) of each feature's logical row; the rows then store as
    contiguous runs of 4 * num_rows bytes.

    Args:
        data_hbm (nl.NkiTensor): [F, K] logical data on HBM.
        data_sbuf (nl.NkiTensor): Swizzled x4 tile in SBUF; partition r, free column c holds feature
            c of swizzled row r. Any rank; the free dims flatten to the feature axis.
        num_rows (int): Valid swizzled rows (logical K / 4 of the tile), <= 128.
        num_f (int): Valid features of the tile.
        k_offset (int): Logical K of the tile's first row.
        f_offset (int): First feature of the tile on HBM.
        dma_engine: Engine whose hardware DGE issues the stores. None lets the compiler choose.
    """
    sbm = get_active_sbm()
    K = data_hbm.shape[1]
    row_bytes = num_rows * INTERLEAVE_FACTOR
    sbuf_stride = _flat_stride(data_sbuf)
    dma_kwargs = {} if dma_engine is None else {"dge_mode": dge_mode.hwdge, "engine": dma_engine}

    num_sub_tiles = (num_f + _SUB_TILE - 1) // _SUB_TILE
    for sub_idx in range(num_sub_tiles):
        sub_f = min(_SUB_TILE, num_f - sub_idx * _SUB_TILE)
        psum_tile = nl.ndarray((_SUB_TILE, _P_MAX), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_transpose(
            dst=psum_tile[nl.ds(0, sub_f), nl.ds(0, num_rows)],
            data=data_sbuf.ap(
                pattern=[[sbuf_stride, num_rows], [1, sub_f]],
                offset=sub_idx * _SUB_TILE,
                dtype=nl.float32,
            ),
        )
        rows_sbuf = sbm.alloc_stack((_SUB_TILE, _P_MAX * INTERLEAVE_FACTOR), dtype=nl.uint8, buffer=nl.sbuf)
        nisa.tensor_copy(
            dst=rows_sbuf[nl.ds(0, sub_f), nl.ds(0, row_bytes)],
            src=psum_tile.ap(pattern=[[_P_MAX * INTERLEAVE_FACTOR, sub_f], [1, row_bytes]], dtype=nl.uint8),
        )
        nisa.dma_copy(
            dst=data_hbm.view(nl.uint8).ap(
                pattern=[[K, sub_f], [1, row_bytes]],
                offset=(f_offset + sub_idx * _SUB_TILE) * K + k_offset,
            ),
            src=rows_sbuf[nl.ds(0, sub_f), nl.ds(0, row_bytes)],
            **dma_kwargs,
        )


def _store_k_by_f_logical_data(
    data_hbm: nl.NkiTensor,
    data_sbuf: nl.NkiTensor,
    num_rows: int,
    num_f: int,
    k_offset: int,
    f_offset: int,
    dma_engine=None,
) -> None:
    """
    Store a swizzled 1x32 data tile into K-by-F logical [K, F] data.

    Swizzled row r holds K rows [4 r, 4 r + 4) with their bytes interleaved per feature; one copy
    de-interleaves them so each partition stores 4 contiguous logical rows.

    Args:
        data_hbm (nl.NkiTensor): [K, F] logical data on HBM.
        data_sbuf (nl.NkiTensor): Swizzled x4 tile in SBUF (see _store_f_by_k_logical_data).
        num_rows (int): Valid swizzled rows, <= 128.
        num_f (int): Valid features of the tile.
        k_offset (int): Logical K of the tile's first row.
        f_offset (int): First feature of the tile on HBM.
        dma_engine: Engine whose hardware DGE issues the store. None lets the compiler choose.
    """
    sbm = get_active_sbm()
    F = data_hbm.shape[1]
    sbuf_stride_bytes = _flat_stride(data_sbuf) * INTERLEAVE_FACTOR
    dma_kwargs = {} if dma_engine is None else {"dge_mode": dge_mode.hwdge, "engine": dma_engine}

    rows_sbuf = sbm.alloc_stack((_P_MAX, INTERLEAVE_FACTOR * num_f), dtype=nl.uint8, buffer=nl.sbuf)
    # rows_sbuf[r, c * num_f + f] = byte c of swizzled (r, f), i.e. logical row 4 r + c.
    nisa.tensor_copy(
        dst=rows_sbuf.ap(pattern=[[INTERLEAVE_FACTOR * num_f, num_rows], [num_f, INTERLEAVE_FACTOR], [1, num_f]]),
        src=data_sbuf.ap(
            pattern=[[sbuf_stride_bytes, num_rows], [1, INTERLEAVE_FACTOR], [INTERLEAVE_FACTOR, num_f]],
            offset=0,
            dtype=nl.uint8,
        ),
    )
    nisa.dma_copy(
        dst=data_hbm.view(nl.uint8).ap(
            pattern=[[INTERLEAVE_FACTOR * F, num_rows], [F, INTERLEAVE_FACTOR], [1, num_f]],
            offset=k_offset * F + f_offset,
        ),
        src=rows_sbuf.ap(pattern=[[INTERLEAVE_FACTOR * num_f, num_rows], [num_f, INTERLEAVE_FACTOR], [1, num_f]]),
        **dma_kwargs,
    )


def _store_f_by_k_logical_scales(
    scales_hbm: nl.NkiTensor,
    scale_tiles: list,
    hbm_f: int,
    num_f: int,
    dma_engines=None,
) -> None:
    """
    Store the scales of a run of K tiles that together cover all of K into F-by-K logical scales.

    Each tile's SBUF scales (quadrant layout, see _dense_scales.py) are transposed on PE as bytes,
    the used columns gathered into one [feature, K // 32] row buffer, and every 128-feature
    sub-tile stored with one DMA of whole logical rows.

    Args:
        scales_hbm (nl.NkiTensor): [F, K // 32] logical scales on HBM.
        scale_tiles (list): (scales_sbuf, sbuf_free_offset, num_data_rows) per K tile, in K order.
            scales_sbuf is the SBUF scale buffer (dim 0 the partition), sbuf_free_offset the flat
            free offset of the group's first feature in it, num_data_rows the tile's valid swizzled
            data rows (a multiple of 8).
        hbm_f (int): First feature on HBM.
        num_f (int): Features to store.
        dma_engines: Optional engines whose hardware DGE queues issue the stores in turn.
    """
    sbm = get_active_sbm()
    scale_cols = scales_hbm.shape[1]
    num_sub_tiles = (num_f + _SUB_TILE - 1) // _SUB_TILE
    for sub_idx in range(num_sub_tiles):
        sub_f = min(_SUB_TILE, num_f - sub_idx * _SUB_TILE)
        rows_sbuf = sbm.alloc_stack((_SUB_TILE, scale_cols), dtype=nl.uint8, buffer=nl.sbuf)
        col = 0
        for scales_sbuf, sbuf_free_offset, num_data_rows in scale_tiles:
            num_scale_rows = num_data_rows // DATA_ROWS_PER_SCALE
            num_partitions = ((num_scale_rows + SCALE_ROWS_PER_QUADRANT - 1) // SCALE_ROWS_PER_QUADRANT) * (
                MX_PARTITION_SIZE
            )
            wide_sbuf = sbm.alloc_stack((_P_MAX, _SUB_TILE), dtype=nl.uint16, buffer=nl.sbuf)
            nisa.tensor_copy(
                dst=wide_sbuf[nl.ds(0, num_partitions), nl.ds(0, sub_f)],
                src=scales_sbuf.ap(
                    pattern=[[_flat_stride(scales_sbuf), num_partitions], [1, sub_f]],
                    offset=sbuf_free_offset + sub_idx * _SUB_TILE,
                    dtype=nl.uint8,
                ),
            )
            psum_row = _P_MAX * _WIDE_STEP  # bytes
            psum_tile = nl.ndarray((_SUB_TILE, _P_MAX), dtype=_WIDE_TRANSPOSE_DTYPE, buffer=nl.psum)
            nisa.nc_transpose(
                dst=psum_tile[nl.ds(0, sub_f), nl.ds(0, num_partitions)],
                data=wide_sbuf.ap(pattern=[[_SUB_TILE, num_partitions], [1, sub_f]], dtype=_WIDE_TRANSPOSE_DTYPE),
            )
            # Column 32 q + i of the transpose is scale row 4 q + i of the tile.
            full_quadrants = num_scale_rows // SCALE_ROWS_PER_QUADRANT
            if full_quadrants > 0:
                nisa.tensor_copy(
                    dst=rows_sbuf[nl.ds(0, sub_f), nl.ds(col, full_quadrants * SCALE_ROWS_PER_QUADRANT)],
                    src=psum_tile.ap(
                        pattern=[
                            [psum_row, sub_f],
                            [MX_PARTITION_SIZE * _WIDE_STEP, full_quadrants],
                            [_WIDE_STEP, SCALE_ROWS_PER_QUADRANT],
                        ],
                        dtype=nl.uint8,
                    ),
                )
            tail_rows = num_scale_rows % SCALE_ROWS_PER_QUADRANT
            if tail_rows > 0:
                nisa.tensor_copy(
                    dst=rows_sbuf[nl.ds(0, sub_f), nl.ds(col + full_quadrants * SCALE_ROWS_PER_QUADRANT, tail_rows)],
                    src=psum_tile.ap(
                        pattern=[[psum_row, sub_f], [_WIDE_STEP, tail_rows]],
                        offset=full_quadrants * MX_PARTITION_SIZE * _WIDE_STEP,
                        dtype=nl.uint8,
                    ),
                )
            col += num_scale_rows
        kernel_assert(col == scale_cols, f"scale tiles cover {col} of {scale_cols} scale columns")
        dst = scales_hbm.view(nl.uint8).ap(
            pattern=[[scale_cols, sub_f], [1, scale_cols]],
            offset=(hbm_f + sub_idx * _SUB_TILE) * scale_cols,
        )
        src = rows_sbuf[nl.ds(0, sub_f), nl.ds(0, scale_cols)]
        if dma_engines is None:
            nisa.dma_copy(dst=dst, src=src)
        else:
            nisa.dma_copy(dst=dst, src=src, dge_mode=dge_mode.hwdge, engine=dma_engines[sub_idx % len(dma_engines)])


# ============================================================================
# HBM -> SBUF (matmul loads)
# ============================================================================


def _load_f_by_k_logical_data(
    data_hbm: nl.NkiTensor,
    data_sbuf: nl.NkiTensor,
    sbuf_free_offset: int,
    row_offset: int,
    num_rows: int,
    f_offset: int,
    num_f: int,
) -> None:
    """
    Load F-by-K logical [F, K] data into the swizzled 1x32 SBUF layout.

    The inverse of _store_f_by_k_logical_data: contiguous logical row segments are DMAed with the
    feature on partitions, transposed on PE as fp32, and drained into the x4 tile.

    Args:
        data_hbm (nl.NkiTensor): [F, K] logical data on HBM.
        data_sbuf (nl.NkiTensor): Swizzled x4 SBUF destination, dim 0 the swizzled row.
        sbuf_free_offset (int): Flat free offset (x4 elements) of the tile's first feature.
        row_offset (int): First swizzled row (logical K / 4) to load.
        num_rows (int): Swizzled rows to load, <= 128.
        f_offset (int): First feature on HBM.
        num_f (int): Features to load.
    """
    sbm = get_active_sbm()
    F, K = data_hbm.shape
    words_per_row = K // INTERLEAVE_FACTOR
    dst_stride_bytes = _flat_stride(data_sbuf) * INTERLEAVE_FACTOR

    num_sub_tiles = (num_f + _SUB_TILE - 1) // _SUB_TILE
    for chunk_start in range(0, num_sub_tiles, _SUB_TILES_PER_PSUM):
        chunk_sub_tiles = min(_SUB_TILES_PER_PSUM, num_sub_tiles - chunk_start)
        chunk_f_start = chunk_start * _SUB_TILE
        chunk_f = min(chunk_sub_tiles * _SUB_TILE, num_f - chunk_f_start)
        full_sub_tiles = chunk_f // _SUB_TILE
        tail_f = chunk_f - full_sub_tiles * _SUB_TILE

        # Feature on partitions; sub-tile s at free offset s * num_rows (fp32 = one x4 element).
        rows_sbuf = sbm.alloc_stack((_P_MAX, _SUB_TILES_PER_PSUM * num_rows), dtype=nl.float32, buffer=nl.sbuf)
        if full_sub_tiles > 0:
            nisa.dma_copy(
                dst=rows_sbuf.ap(
                    pattern=[[_SUB_TILES_PER_PSUM * num_rows, _P_MAX], [1, full_sub_tiles * num_rows]],
                ),
                src=data_hbm.view(nl.float32).ap(
                    pattern=[[words_per_row, _SUB_TILE], [words_per_row * _SUB_TILE, full_sub_tiles], [1, num_rows]],
                    offset=(f_offset + chunk_f_start) * words_per_row + row_offset,
                ),
                dge_mode=dge_mode.hwdge,
            )
        if tail_f > 0:
            nisa.dma_copy(
                dst=rows_sbuf.ap(
                    pattern=[[_SUB_TILES_PER_PSUM * num_rows, tail_f], [1, num_rows]],
                    offset=full_sub_tiles * num_rows,
                ),
                src=data_hbm.view(nl.float32).ap(
                    pattern=[[words_per_row, tail_f], [1, num_rows]],
                    offset=(f_offset + chunk_f_start + full_sub_tiles * _SUB_TILE) * words_per_row + row_offset,
                ),
                dge_mode=dge_mode.hwdge,
            )

        psum_tile = nl.ndarray((_P_MAX, _SUB_TILES_PER_PSUM * _SUB_TILE), dtype=nl.float32, buffer=nl.psum)
        for sub_idx in range(chunk_sub_tiles):
            sub_f = min(_SUB_TILE, chunk_f - sub_idx * _SUB_TILE)
            nisa.nc_transpose(
                dst=psum_tile[nl.ds(0, num_rows), nl.ds(sub_idx * _SUB_TILE, sub_f)],
                data=rows_sbuf[nl.ds(0, sub_f), nl.ds(sub_idx * num_rows, num_rows)],
            )
        nisa.tensor_copy(
            dst=data_sbuf.ap(
                pattern=[[dst_stride_bytes, num_rows], [1, chunk_f * INTERLEAVE_FACTOR]],
                offset=(sbuf_free_offset + chunk_f_start) * INTERLEAVE_FACTOR,
                dtype=nl.uint8,
            ),
            src=psum_tile.ap(
                pattern=[
                    [_SUB_TILES_PER_PSUM * _SUB_TILE * INTERLEAVE_FACTOR, num_rows],
                    [1, chunk_f * INTERLEAVE_FACTOR],
                ],
                dtype=nl.uint8,
            ),
        )


def _load_k_by_f_logical_data(
    data_hbm: nl.NkiTensor,
    data_sbuf: nl.NkiTensor,
    sbuf_free_offset: int,
    row_offset: int,
    num_rows: int,
    f_offset: int,
    num_f: int,
) -> None:
    """
    Load K-by-F logical [K, F] data into the swizzled 1x32 SBUF layout.

    The inverse of _store_k_by_f_logical_data: each partition DMAs its 4 contiguous logical rows
    and one copy interleaves their bytes into x4 elements.

    Args:
        data_hbm (nl.NkiTensor): [K, F] logical data on HBM.
        data_sbuf (nl.NkiTensor): Swizzled x4 SBUF destination, dim 0 the swizzled row.
        sbuf_free_offset (int): Flat free offset (x4 elements) of the tile's first feature.
        row_offset (int): First swizzled row (logical K / 4) to load.
        num_rows (int): Swizzled rows to load, <= 128.
        f_offset (int): First feature on HBM.
        num_f (int): Features to load.
    """
    sbm = get_active_sbm()
    F = data_hbm.shape[1]
    dst_stride_bytes = _flat_stride(data_sbuf) * INTERLEAVE_FACTOR

    rows_sbuf = sbm.alloc_stack((_P_MAX, INTERLEAVE_FACTOR * num_f), dtype=nl.uint8, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=rows_sbuf.ap(pattern=[[INTERLEAVE_FACTOR * num_f, num_rows], [num_f, INTERLEAVE_FACTOR], [1, num_f]]),
        src=data_hbm.view(nl.uint8).ap(
            pattern=[[INTERLEAVE_FACTOR * F, num_rows], [F, INTERLEAVE_FACTOR], [1, num_f]],
            offset=row_offset * INTERLEAVE_FACTOR * F + f_offset,
        ),
        dge_mode=dge_mode.hwdge,
    )
    # x4 element (r, f) byte c = logical row 4 r + c, feature f.
    nisa.tensor_copy(
        dst=data_sbuf.ap(
            pattern=[[dst_stride_bytes, num_rows], [INTERLEAVE_FACTOR, num_f], [1, INTERLEAVE_FACTOR]],
            offset=sbuf_free_offset * INTERLEAVE_FACTOR,
            dtype=nl.uint8,
        ),
        src=rows_sbuf.ap(pattern=[[INTERLEAVE_FACTOR * num_f, num_rows], [1, num_f], [num_f, INTERLEAVE_FACTOR]]),
    )


def _load_f_by_k_logical_scales(
    scales_hbm: nl.NkiTensor,
    scales_sbuf: nl.NkiTensor,
    sbuf_free_offset: int,
    hbm_row: int,
    tile_rows: int,
    num_data_rows: int,
    f_offset: int,
    num_f: int,
    num_packed_tiles: int = 1,
) -> None:
    """
    Load the scales of consecutive data tiles from F-by-K logical [F, K // 32] scales into the
    SBUF scale layout (see load_dense_scales for the layout and packing).

    Each feature's scales are DMAed to the partition they belong to as a column (row 4 q + i of
    packing slot s to column 32 q + 4 s + i of a zeroed staging tile), then one byte transpose per
    128 features moves them onto partitions. Every partition of the SBUF scale tile is written:
    the ones no scale lands on with zeros.

    Args:
        scales_hbm (nl.NkiTensor): [F, K // 32] logical scales on HBM.
        scales_sbuf (nl.NkiTensor): SBUF scale buffer of any rank; dim 0 is the partition.
        sbuf_free_offset (int): Flat free offset of the scale tile's first feature.
        hbm_row (int): Scale column (logical K // 32) of the first tile's first scale.
        tile_rows (int): Swizzled data rows per tile; a multiple of 32, <= 128.
        num_data_rows (int): Valid swizzled data rows across the tiles (less than
            num_packed_tiles * tile_rows only at the tensor end).
        f_offset (int): First feature on HBM.
        num_f (int): Features to load.
        num_packed_tiles (int): Tiles sharing the SBUF scale tile (1 to 4).
    """
    sbm = get_active_sbm()
    scale_cols = scales_hbm.shape[1]
    sbuf_stride = _flat_stride(scales_sbuf)
    rows_per_tile = tile_rows // DATA_ROWS_PER_SCALE

    num_sub_tiles = (num_f + _SUB_TILE - 1) // _SUB_TILE
    staging = sbm.alloc_stack((_P_MAX, num_sub_tiles, tile_rows), dtype=nl.uint8, buffer=nl.sbuf)
    nisa.memset(staging, value=0)
    staging_stride = num_sub_tiles * tile_rows

    for sub_idx in range(num_sub_tiles):
        sub_f = min(_SUB_TILE, num_f - sub_idx * _SUB_TILE)
        for tile in range(num_packed_tiles):
            tile_scale_rows = min(rows_per_tile, (num_data_rows - tile * tile_rows) // DATA_ROWS_PER_SCALE)
            if tile_scale_rows <= 0:
                continue
            src_col = hbm_row + tile * rows_per_tile
            dst_col = sub_idx * tile_rows + tile * SCALE_ROWS_PER_QUADRANT
            full_quadrants = tile_scale_rows // SCALE_ROWS_PER_QUADRANT
            if full_quadrants > 0:
                nisa.dma_copy(
                    dst=staging.ap(
                        pattern=[
                            [staging_stride, sub_f],
                            [MX_PARTITION_SIZE, full_quadrants],
                            [1, SCALE_ROWS_PER_QUADRANT],
                        ],
                        offset=dst_col,
                    ),
                    src=scales_hbm.view(nl.uint8).ap(
                        pattern=[
                            [scale_cols, sub_f],
                            [SCALE_ROWS_PER_QUADRANT, full_quadrants],
                            [1, SCALE_ROWS_PER_QUADRANT],
                        ],
                        offset=(f_offset + sub_idx * _SUB_TILE) * scale_cols + src_col,
                    ),
                    dge_mode=dge_mode.hwdge,
                )
            tail_rows = tile_scale_rows % SCALE_ROWS_PER_QUADRANT
            if tail_rows > 0:
                nisa.dma_copy(
                    dst=staging.ap(
                        pattern=[[staging_stride, sub_f], [1, tail_rows]],
                        offset=dst_col + full_quadrants * MX_PARTITION_SIZE,
                    ),
                    src=scales_hbm.view(nl.uint8).ap(
                        pattern=[[scale_cols, sub_f], [1, tail_rows]],
                        offset=(f_offset + sub_idx * _SUB_TILE) * scale_cols
                        + src_col
                        + full_quadrants * SCALE_ROWS_PER_QUADRANT,
                    ),
                    dge_mode=dge_mode.hwdge,
                )

    for sub_idx in range(num_sub_tiles):
        sub_f = min(_SUB_TILE, num_f - sub_idx * _SUB_TILE)
        wide_sbuf = sbm.alloc_stack((_P_MAX, tile_rows), dtype=nl.uint16, buffer=nl.sbuf)
        nisa.tensor_copy(
            dst=wide_sbuf[nl.ds(0, sub_f), nl.ds(0, tile_rows)],
            src=staging.ap(pattern=[[staging_stride, sub_f], [1, tile_rows]], offset=sub_idx * tile_rows),
        )
        psum_row = _SUB_TILE * _WIDE_STEP  # bytes
        psum_tile = nl.ndarray((_P_MAX, _SUB_TILE), dtype=_WIDE_TRANSPOSE_DTYPE, buffer=nl.psum)
        nisa.nc_transpose(
            dst=psum_tile[nl.ds(0, tile_rows), nl.ds(0, sub_f)],
            data=wide_sbuf.ap(pattern=[[tile_rows, sub_f], [1, tile_rows]], dtype=_WIDE_TRANSPOSE_DTYPE),
        )
        nisa.tensor_copy(
            dst=scales_sbuf.ap(
                pattern=[[sbuf_stride, tile_rows], [1, sub_f]],
                offset=sbuf_free_offset + sub_idx * _SUB_TILE,
                dtype=nl.uint8,
            ),
            src=psum_tile.ap(pattern=[[psum_row, tile_rows], [_WIDE_STEP, sub_f]], dtype=nl.uint8),
        )
