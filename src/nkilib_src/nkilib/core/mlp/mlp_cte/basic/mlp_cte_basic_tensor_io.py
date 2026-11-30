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

"""MLP CTE basic tensor I/O operations for non-MX quantization types."""

from typing import Callable

import nki.isa as nisa
import nki.language as nl

from ....utils.allocator import SbufManager
from ....utils.kernel_assert import kernel_assert
from ....utils.kernel_helpers import get_ceil_quotient
from ....utils.tiled_range import TiledRange
from ...mlp_parameters import (
    MLPParameters,
    mlpp_has_dma_xpose,
    mlpp_has_fused_add,
    mlpp_input_has_packed_scale,
    mlpp_store_fused_add,
)
from ..mlp_cte_constants import MlpBxsIndices, MLPCTEConstants
from ..mlp_cte_sharding import ShardedDim
from .mlp_cte_basic_tile_info import MLPCTEBasicTileInfo


def _calc_vec_crossload_free_dim_len(vector_tensor_hbm: nl.NkiTensor) -> tuple[int, int]:
    kernel_assert(
        (len(vector_tensor_hbm.shape) == 2) and (vector_tensor_hbm.shape[0] == 1 or vector_tensor_hbm.shape[1] == 1),
        f"Unexpected HBM tensor shape of {vector_tensor_hbm.shape}. Expected a vector with shape [1, X] or [X, 1].",
    )
    vec_len = max(vector_tensor_hbm.shape[0], vector_tensor_hbm.shape[1])
    return (vec_len, get_ceil_quotient(vec_len, nl.tile_size.pmax))


def _reshape_io_tensor(constants: MLPCTEConstants, tensor: nl.NkiTensor) -> nl.NkiTensor:
    # BxS and intermediate sharding tile one flat B*S token dimension (MLPCTEConstants.get_bxs_size),
    # so view [B, S, ...] as [1, B*S, ...].
    if constants.sharded_dim not in (ShardedDim.BATCH_X_SEQUENCE_LENGTH, ShardedDim.INTERMEDIATE):
        return tensor
    shape_list = [1, tensor.shape[0] * tensor.shape[1]]
    for i in range(2, len(tensor.shape)):
        shape_list.append(tensor.shape[i])
    new_shape = tuple(shape_list)
    return tensor.reshape(new_shape)


def load_and_transpose_hidden_tensor_tile(
    mlp_params: MLPParameters,
    tile_info: MLPCTEBasicTileInfo,
    constants: MLPCTEConstants,
    indices: MlpBxsIndices,
    output_tile_sbuf_list: list[nl.NkiTensor],
):
    """
    Load one BxS tile of mlp_params.hidden_tensor from HBM into SBUF with a DMA transpose.

    The hidden dimension is split into H_TILE_COUNT tiles of H_TILE_SIZE and placed on the partition dimension.

    Args:
        mlp_params (MLPParameters): MLP configuration parameters.
        tile_info (MLPCTEBasicTileInfo): Tiling information for the computation.
        constants (MLPCTEConstants): MLP CTE constants configuration.
        indices (MlpBxsIndices): Batch, program and BxS tile indices of the current tile.
        output_tile_sbuf_list (list[nl.NkiTensor]): Destination tiles in SBUF, one per BxS subtile. Each is viewed as [BXS_SUBTILE_SIZE, H_TILE_COUNT, H_TILE_SIZE].

    Returns:
        None. The transposed hidden tile is written into output_tile_sbuf_list.
    """
    bxs_dim_tile = tile_info.bxs_dim_tile
    hidden_dim_tile = tile_info.src_proj_hidden_dim_tile
    BXS_SUBTILE_SIZE = bxs_dim_tile.subtile_dim_info.tile_size
    H_TILE_COUNT = hidden_dim_tile.tile_count
    H_TILE_SIZE = hidden_dim_tile.tile_size

    bxs_tiles = TiledRange(constants.get_bxs_size(mlp_params), bxs_dim_tile.tile_size)
    current_bxs_tile = bxs_tiles[indices.bxs_tile_idx]
    tensor_bxs_offset = constants.get_bxs_offset()

    hidden_tensor_hbm_view = _reshape_io_tensor(constants, mlp_params.hidden_tensor)
    new_shape = tuple([hidden_tensor_hbm_view.shape[0], hidden_tensor_hbm_view.shape[1], H_TILE_COUNT, H_TILE_SIZE])
    hidden_tensor_hbm_view = hidden_tensor_hbm_view.reshape(new_shape)

    for bxs_subtile in TiledRange(current_bxs_tile, BXS_SUBTILE_SIZE):
        output_tile_sbuf_view = output_tile_sbuf_list[bxs_subtile.index].reshape(
            (BXS_SUBTILE_SIZE, H_TILE_COUNT, H_TILE_SIZE)
        )
        nisa.dma_transpose(
            dst=output_tile_sbuf_view[:H_TILE_SIZE, :H_TILE_COUNT, : bxs_subtile.size],
            src=hidden_tensor_hbm_view[
                0, nl.ds(tensor_bxs_offset + bxs_subtile.start_offset, bxs_subtile.size), :H_TILE_COUNT, :H_TILE_SIZE
            ],
        )


def load_hidden_tensor_tile(
    mlp_params: MLPParameters,
    tile_info: MLPCTEBasicTileInfo,
    constants: MLPCTEConstants,
    indices: MlpBxsIndices,
    output_tile_sbuf_list: list[nl.NkiTensor],
):
    """
    Load one BxS tile of mlp_params.hidden_tensor from HBM into SBUF with a DMA copy, one BxS subtile at a time.

    Args:
        mlp_params (MLPParameters): MLP configuration parameters.
        tile_info (MLPCTEBasicTileInfo): Tiling information for the computation.
        constants (MLPCTEConstants): MLP CTE constants configuration.
        indices (MlpBxsIndices): Batch, program and BxS tile indices of the current tile.
        output_tile_sbuf_list (list[nl.NkiTensor]): Destination tiles in SBUF, one per BxS subtile. Rows [0:p_bxs_size] and columns [0:hidden_size] are written.

    Returns:
        None. The hidden tile is written into output_tile_sbuf_list.
    """
    bxs_dim_tile = tile_info.bxs_dim_tile

    hidden_tensor_hbm_view = _reshape_io_tensor(constants, mlp_params.hidden_tensor)

    tensor_bxs_offset = constants.get_bxs_offset()

    for bxs_subtile_idx in range(bxs_dim_tile.subtile_dim_info.tile_count):
        p_bxs_size = bxs_dim_tile.get_subtile_bound(indices.bxs_tile_idx, bxs_subtile_idx)
        if p_bxs_size > 0:
            bxs_offset = bxs_dim_tile.get_subtile_start(indices.bxs_tile_idx, bxs_subtile_idx) + tensor_bxs_offset
            nisa.dma_copy(
                dst=output_tile_sbuf_list[bxs_subtile_idx][0:p_bxs_size, 0 : mlp_params.hidden_size],
                src=hidden_tensor_hbm_view[
                    indices.batch_idx,
                    bxs_offset : bxs_offset + p_bxs_size,
                    0 : mlp_params.hidden_size,
                ],
            )


def load_fused_hidden_tensor_tile(
    mlp_params: MLPParameters,
    tile_info: MLPCTEBasicTileInfo,
    constants: MLPCTEConstants,
    indices: MlpBxsIndices,
    output_tile_sbuf_list: list[nl.NkiTensor],
):
    """
    Load one BxS tile of mlp_params.hidden_tensor and mlp_params.fused_add_params.fused_add_tensor from HBM and add them into SBUF.

    The addition is done by the DMA engine (dma_compute with nl.add).

    Args:
        mlp_params (MLPParameters): MLP configuration parameters.
        tile_info (MLPCTEBasicTileInfo): Tiling information for the computation.
        constants (MLPCTEConstants): MLP CTE constants configuration.
        indices (MlpBxsIndices): Batch, program and BxS tile indices of the current tile.
        output_tile_sbuf_list (list[nl.NkiTensor]): Destination tiles in SBUF, one per BxS subtile. Rows [0:p_bxs_size] and columns [0:hidden_size] are written.

    Returns:
        None. The sum of the hidden tensor and the fused add tensor is written into output_tile_sbuf_list.
    """
    bxs_dim_tile = tile_info.bxs_dim_tile

    hidden_tensor_hbm_view = _reshape_io_tensor(constants, mlp_params.hidden_tensor)
    fused_add_tensor_hbm_view = _reshape_io_tensor(constants, mlp_params.fused_add_params.fused_add_tensor)

    tensor_bxs_offset = constants.get_bxs_offset()
    H = mlp_params.hidden_size

    for bxs_subtile_idx in range(bxs_dim_tile.subtile_dim_info.tile_count):
        p_bxs_size = bxs_dim_tile.get_subtile_bound(indices.bxs_tile_idx, bxs_subtile_idx)
        bxs_offset = bxs_dim_tile.get_subtile_start(indices.bxs_tile_idx, bxs_subtile_idx) + tensor_bxs_offset
        if p_bxs_size > 0:
            nisa.dma_compute(
                output_tile_sbuf_list[bxs_subtile_idx][0:p_bxs_size, 0:H],
                [
                    hidden_tensor_hbm_view.ap([[H, p_bxs_size], [1, H]], offset=bxs_offset * H),
                    fused_add_tensor_hbm_view.ap([[H, p_bxs_size], [1, H]], offset=bxs_offset * H),
                ],
                scales=[1.0, 1.0],
                reduce_op=nl.add,
            )


def store_hidden_tensor_tile(
    mlp_params: MLPParameters,
    tile_info: MLPCTEBasicTileInfo,
    constants: MLPCTEConstants,
    indices: MlpBxsIndices,
    hidden_tile_sbuf: list[nl.NkiTensor],
    output_tensor_hbm: nl.NkiTensor,
):
    """
    Store one BxS tile of hidden values from SBUF to HBM, one BxS subtile at a time.

    Subtiles that start at or beyond the end of the BxS range are skipped and the last subtile is clipped to it.

    Args:
        mlp_params (MLPParameters): MLP configuration parameters.
        tile_info (MLPCTEBasicTileInfo): Tiling information for the computation.
        constants (MLPCTEConstants): MLP CTE constants configuration.
        indices (MlpBxsIndices): Batch, program and BxS tile indices of the current tile.
        hidden_tile_sbuf (list[nl.NkiTensor]): Source tiles in SBUF, one per BxS subtile. Each is viewed as [BXS_SUBTILE_SIZE, hidden_size].
        output_tensor_hbm (nl.NkiTensor): Destination tensor in HBM. Dim 1 and dim 2 are used to compute the write offset for the current batch.

    Returns:
        None. The tile is written into output_tensor_hbm.
    """
    bxs_dim_tile = tile_info.bxs_dim_tile
    BXS_SUBTILE_SIZE = bxs_dim_tile.subtile_dim_info.tile_size

    output_tensor_hbm_view = _reshape_io_tensor(constants, output_tensor_hbm)
    tensor_bxs_offset = constants.get_bxs_offset()
    tensor_bxs_size = constants.get_bxs_size(mlp_params)

    for bxs_subtile_idx in range(bxs_dim_tile.subtile_dim_info.tile_count):
        bxs_subtile_start = bxs_dim_tile.get_subtile_start(indices.bxs_tile_idx, bxs_subtile_idx)
        bxs_subtile_rest = tensor_bxs_size - bxs_subtile_start
        if bxs_subtile_rest > 0:
            p_bxs_size = min(bxs_subtile_rest, BXS_SUBTILE_SIZE)
            f_h_size = mlp_params.hidden_size
            bxs_offset = bxs_subtile_start + tensor_bxs_offset
            output_offset = indices.batch_idx * output_tensor_hbm.shape[2] * output_tensor_hbm.shape[1] + (
                (bxs_offset) * output_tensor_hbm.shape[2]
            )
            hidden_tile_sbuf_view = hidden_tile_sbuf[bxs_subtile_idx].reshape(
                (BXS_SUBTILE_SIZE, mlp_params.hidden_size)
            )
            nisa.dma_copy(
                dst=output_tensor_hbm_view.ap([[f_h_size, p_bxs_size], [1, f_h_size]], offset=output_offset),
                src=hidden_tile_sbuf_view[0:p_bxs_size, 0:f_h_size],
            )


def store_half_hidden_tensor_tile(
    mlp_params: MLPParameters,
    tile_info: MLPCTEBasicTileInfo,
    constants: MLPCTEConstants,
    indices: MlpBxsIndices,
    hidden_tile_sbuf: list[nl.NkiTensor],
    output_tensor_hbm: nl.NkiTensor,
):
    """
    Store one BxS tile from SBUF to HBM, covering only half of the hidden dimension.

    The half is selected by indices.program_id and spans columns [program_id * hidden_size // 2, (program_id + 1) * hidden_size // 2).

    Args:
        mlp_params (MLPParameters): MLP configuration parameters.
        tile_info (MLPCTEBasicTileInfo): Tiling information for the computation.
        constants (MLPCTEConstants): MLP CTE constants configuration.
        indices (MlpBxsIndices): Batch, program and BxS tile indices of the current tile.
        hidden_tile_sbuf (list[nl.NkiTensor]): Source tiles in SBUF, one per BxS subtile.
        output_tensor_hbm (nl.NkiTensor): Destination tensor in HBM.

    Returns:
        None. The columns owned by this program are written into output_tensor_hbm.
    """
    bxs_dim_tile = tile_info.bxs_dim_tile

    output_tensor_hbm_view = _reshape_io_tensor(constants, output_tensor_hbm)
    half_hidden_size = mlp_params.hidden_size // 2
    hidden_offset = indices.program_id * half_hidden_size

    for bxs_subtile_idx in range(bxs_dim_tile.subtile_dim_info.tile_count):
        p_bxs_size = bxs_dim_tile.get_subtile_bound(indices.bxs_tile_idx, bxs_subtile_idx)
        if p_bxs_size > 0:
            bxs_offset = bxs_dim_tile.get_subtile_start(indices.bxs_tile_idx, bxs_subtile_idx)
            nisa.dma_copy(
                dst=output_tensor_hbm_view[
                    indices.batch_idx,
                    bxs_offset : bxs_offset + p_bxs_size,
                    hidden_offset : hidden_offset + half_hidden_size,
                ],
                src=hidden_tile_sbuf[bxs_subtile_idx][0:p_bxs_size, hidden_offset : hidden_offset + half_hidden_size],
            )


def load_hidden_tensor_tile_opt_fused_add(
    mlp_params: MLPParameters,
    tile_info: MLPCTEBasicTileInfo,
    constants: MLPCTEConstants,
    indices: MlpBxsIndices,
    output_tile_sbuf_list: list[nl.NkiTensor],
    output_tile_scales_sbuf_list: list[nl.NkiTensor] | None,
    output_stored_add_tensor_hbm: nl.NkiTensor | None,
):
    if mlpp_has_fused_add(mlp_params):
        load_fused_hidden_tensor_tile(
            mlp_params=mlp_params,
            tile_info=tile_info,
            constants=constants,
            indices=indices,
            output_tile_sbuf_list=output_tile_sbuf_list,
        )
        if mlpp_store_fused_add(mlp_params):
            store_hidden_tensor_tile(
                mlp_params=mlp_params,
                tile_info=tile_info,
                constants=constants,
                indices=indices,
                hidden_tile_sbuf=output_tile_sbuf_list,
                output_tensor_hbm=output_stored_add_tensor_hbm,
            )
    else:
        if mlpp_has_dma_xpose(mlp_params):
            load_and_transpose_hidden_tensor_tile(
                mlp_params=mlp_params,
                tile_info=tile_info,
                constants=constants,
                indices=indices,
                output_tile_sbuf_list=output_tile_sbuf_list,
            )
        else:
            load_hidden_tensor_tile(
                mlp_params=mlp_params,
                tile_info=tile_info,
                constants=constants,
                indices=indices,
                output_tile_sbuf_list=output_tile_sbuf_list,
            )
        if mlpp_input_has_packed_scale(mlp_params):
            load_packed_hidden_scales(
                mlp_params=mlp_params,
                tile_info=tile_info,
                constants=constants,
                indices=indices,
                output_tile_scales_sbuf_list=output_tile_scales_sbuf_list,
            )


def load_bias_vector(
    bias_tensor_hbm: nl.NkiTensor,
    data_type: nl.DType,
    allocator: Callable,
    offset: int = 0,
    size: int | None = None,
) -> nl.NkiTensor:
    """
    Load a bias vector from HBM into SBUF and broadcast it across all partitions.

    Row 0 is loaded by DMA and then replicated into each group of 32 partitions with nc_stream_shuffle.

    Args:
        bias_tensor_hbm (nl.NkiTensor): Bias vector in HBM with shape [1, X].
        data_type (nl.DType): Data type of the SBUF tensor.
        allocator (Callable): SBUF allocator used to create the output tensor.
        offset (int): Column offset of the first element to load. Defaults to 0.
        size (int | None): Number of elements to load. When None, all elements from offset to the end are loaded.

    Returns:
        nl.NkiTensor: SBUF tensor of shape [nl.tile_size.pmax, size], or [nl.tile_size.pmax, X - offset] when size is None, where every partition holds a copy of the loaded vector.

    Notes:
        bias_tensor_hbm.shape[0] must be 1 (kernel_assert).
    """
    # Partitions per nc_stream_shuffle group. Row 0 is broadcast into each group of this size.
    shuffle_group_size = 32
    num_broadcasts = nl.tile_size.pmax // shuffle_group_size
    bias_vector_len = bias_tensor_hbm.shape[1] - offset if size is None else size
    bias_tensor_sbuf = allocator((nl.tile_size.pmax, bias_vector_len), dtype=data_type)

    kernel_assert(
        bias_tensor_hbm.shape[0] == 1,
        f"Internal error: Bias vector first dimension should be of length 1 ({bias_tensor_hbm.shape[0]=})",
    )

    shuffle_mask = [0] * shuffle_group_size
    nisa.dma_copy(
        dst=bias_tensor_sbuf[0:1, 0:bias_vector_len],
        src=bias_tensor_hbm[0:1, offset : offset + bias_vector_len],
    )
    for b in range(num_broadcasts):
        nisa.nc_stream_shuffle(
            src=bias_tensor_sbuf[0:1, 0:bias_vector_len],
            dst=bias_tensor_sbuf[b * shuffle_group_size : (b + 1) * shuffle_group_size, 0:bias_vector_len],
            shuffle_mask=shuffle_mask,
        )

    return bias_tensor_sbuf


def load_packed_hidden_scales(
    mlp_params: MLPParameters,
    tile_info: MLPCTEBasicTileInfo,
    constants: MLPCTEConstants,
    indices: MlpBxsIndices,
    output_tile_scales_sbuf_list: list[nl.NkiTensor],
):
    """
    Load the per-row packed scales of mlp_params.hidden_tensor from HBM into SBUF.

    Each row of the hidden tensor is read as fp32 elements and its last fp32 element is the scale. The row holds hidden_size // 4 + 1 fp32 elements.

    Args:
        mlp_params (MLPParameters): MLP configuration parameters.
        tile_info (MLPCTEBasicTileInfo): Tiling information for the computation.
        constants (MLPCTEConstants): MLP CTE constants configuration.
        indices (MlpBxsIndices): Batch, program and BxS tile indices of the current tile.
        output_tile_scales_sbuf_list (list[nl.NkiTensor]): Destination tiles in SBUF, one per BxS subtile. Column 0 of rows [0:p_bxs_size] is written.

    Returns:
        None. The scales are written into output_tile_scales_sbuf_list.
    """
    bxs_dim_tile = tile_info.bxs_dim_tile
    # Packed hidden elements per fp32 element (the packed scale is read as fp32 from the hidden tensor row).
    DTYPE_SIZE_RATIO = 4

    tensor_bxs_offset = constants.get_bxs_offset()

    # +1: trailing fp32 element of the row holds the packed scale (read at hidden_size_fp32 - 1 below).
    hidden_size_fp32 = (mlp_params.hidden_size // DTYPE_SIZE_RATIO) + 1
    hidden_tensor_hbm_view = _reshape_io_tensor(constants, mlp_params.hidden_tensor)

    for bxs_subtile_idx in range(bxs_dim_tile.subtile_dim_info.tile_count):
        p_bxs_size = bxs_dim_tile.get_subtile_bound(indices.bxs_tile_idx, bxs_subtile_idx)
        if p_bxs_size > 0:
            bxs_offset = bxs_dim_tile.get_subtile_start(indices.bxs_tile_idx, bxs_subtile_idx) + tensor_bxs_offset
            nisa.dma_copy(
                dst=output_tile_scales_sbuf_list[bxs_subtile_idx][:p_bxs_size, :1],
                src=hidden_tensor_hbm_view.ap(
                    dtype=nl.float32,
                    pattern=[[hidden_size_fp32, p_bxs_size], [1, 1]],
                    offset=(indices.batch_idx * hidden_tensor_hbm_view.shape[1] * hidden_size_fp32)
                    + (bxs_offset * hidden_size_fp32)
                    + (hidden_size_fp32 - 1),
                ),
            )


def load_source_projection_row_scales(
    mlp_params: MLPParameters,
    tile_info: MLPCTEBasicTileInfo,
    constants: MLPCTEConstants,
    src_proj_scales_hbm: nl.NkiTensor,
    sbm: SbufManager,
    tensor_name: str,
) -> nl.NkiTensor:
    """
    Load the source projection row scales for this core's intermediate shard from HBM into SBUF.

    The tile_info argument is not used by the function body.

    Args:
        mlp_params (MLPParameters): MLP configuration parameters.
        tile_info (MLPCTEBasicTileInfo): Tiling information for the computation.
        constants (MLPCTEConstants): MLP CTE constants configuration.
        src_proj_scales_hbm (nl.NkiTensor): Source projection row scales in HBM. Rows [0:nl.tile_size.pmax] are read starting at column constants.get_intermediate_offset().
        sbm (SbufManager): SBUF manager whose alloc_heap allocates the output tensor. If falsy, nl.NkiTensor is used to allocate it.
        tensor_name (str): Name of the allocated SBUF tensor.

    Returns:
        nl.NkiTensor: float32 SBUF tensor of shape [nl.tile_size.pmax, mlp_params.intermediate_size] holding the loaded scales.
    """
    alloc_heap = sbm.alloc_heap if sbm else nl.NkiTensor

    src_proj_scales_sbuf = alloc_heap(
        (nl.tile_size.pmax, mlp_params.intermediate_size),
        dtype=nl.float32,
        buffer=nl.sbuf,
        name=tensor_name,
    )
    nisa.dma_copy(
        dst=src_proj_scales_sbuf[nl.ds(0, nl.tile_size.pmax), nl.ds(0, mlp_params.intermediate_size)],
        src=src_proj_scales_hbm[
            nl.ds(0, nl.tile_size.pmax), nl.ds(constants.get_intermediate_offset(), mlp_params.intermediate_size)
        ],
    )
    return src_proj_scales_sbuf


def load_vector_across_partitions(
    vector_tensor_hbm: nl.NkiTensor,
    data_type: nl.DType,
    allocator: Callable,
    tensor_name: str,
) -> nl.NkiTensor:
    """
    Load a vector from HBM into SBUF so that consecutive elements are spread across partitions.

    Args:
        vector_tensor_hbm (nl.NkiTensor): Vector in HBM with shape [1, X] or [X, 1].
        data_type (nl.DType): Data type of the SBUF tensor.
        allocator (Callable): SBUF allocator used to create the output tensor.
        tensor_name (str): Name of the allocated SBUF tensor.

    Returns:
        nl.NkiTensor: SBUF tensor of shape [nl.tile_size.pmax, ceil(X / nl.tile_size.pmax)]. Element k of the vector is placed at partition k % nl.tile_size.pmax and column k // nl.tile_size.pmax.

    Notes:
        vector_tensor_hbm must be 2D with shape [1, X] or [X, 1] (kernel_assert).
    """
    vec_len, elements_per_partition = _calc_vec_crossload_free_dim_len(vector_tensor_hbm)
    vector_tensor_hbm_view = vector_tensor_hbm.reshape((vec_len, 1))
    output_tensor_sbuf = allocator(
        (nl.tile_size.pmax, elements_per_partition),
        dtype=data_type,
        name=tensor_name,
    )

    p_size = nl.tile_size.pmax
    for p_element_idx in range(elements_per_partition):
        safe_p_size = min(p_size, vec_len - p_element_idx * p_size)
        nisa.dma_copy(
            src=vector_tensor_hbm_view[nl.ds(p_element_idx * p_size, safe_p_size), 0:1],
            dst=output_tensor_sbuf[0:safe_p_size, p_element_idx],
        )
    return output_tensor_sbuf


def prepare_static_scales(
    mlp_params: MLPParameters,
    constants: MLPCTEConstants,
    gate_up_proj_static_input_scales_sbuf: nl.NkiTensor,
    down_proj_static_input_scales_sbuf: nl.NkiTensor,
    gate_proj_static_weight_scales_sbuf: nl.NkiTensor,
    up_proj_static_weight_scales_sbuf: nl.NkiTensor,
    down_proj_static_weight_scales_sbuf: nl.NkiTensor,
):
    """
    Load the static quantization scales from mlp_params.quant_params into SBUF.

    Each weight scale is multiplied by the matching input scale, and the down projection input scale is replaced by its reciprocal.

    Args:
        mlp_params (MLPParameters): MLP configuration parameters.
        constants (MLPCTEConstants): MLP CTE constants configuration.
        gate_up_proj_static_input_scales_sbuf (nl.NkiTensor): SBUF tensor that receives gate_up_in_scale in rows [0:nl.tile_size.pmax], column 0.
        down_proj_static_input_scales_sbuf (nl.NkiTensor): SBUF tensor that receives down_in_scale in rows [0:nl.tile_size.pmax], column 0. Its reciprocal is stored back in place at the end.
        gate_proj_static_weight_scales_sbuf (nl.NkiTensor): SBUF tensor that receives the gate weight scale multiplied by the gate/up input scale. Untouched when mlp_params.skip_gate_proj is set.
        up_proj_static_weight_scales_sbuf (nl.NkiTensor): SBUF tensor that receives the up weight scale multiplied by the gate/up input scale.
        down_proj_static_weight_scales_sbuf (nl.NkiTensor): SBUF tensor that receives the down weight scale multiplied by the down input scale.

    Returns:
        None. The scales are written into the SBUF tensor arguments.
    """
    nisa.dma_copy(
        dst=gate_up_proj_static_input_scales_sbuf[0 : nl.tile_size.pmax, 0:1],
        src=mlp_params.quant_params.gate_up_in_scale[0 : nl.tile_size.pmax, 0:1],
    )
    nisa.dma_copy(
        dst=down_proj_static_input_scales_sbuf[0 : nl.tile_size.pmax, 0:1],
        src=mlp_params.quant_params.down_in_scale[0 : nl.tile_size.pmax, 0:1],
    )
    if not mlp_params.skip_gate_proj:
        _load_and_multiply_static_weight_scales(
            constants=constants,
            static_weight_scale_hbm=mlp_params.quant_params.gate_w_scale,
            static_input_scale_sbuf=gate_up_proj_static_input_scales_sbuf,
            static_weight_scale_sbuf=gate_proj_static_weight_scales_sbuf,
        )
    _load_and_multiply_static_weight_scales(
        constants=constants,
        static_weight_scale_hbm=mlp_params.quant_params.up_w_scale,
        static_input_scale_sbuf=gate_up_proj_static_input_scales_sbuf,
        static_weight_scale_sbuf=up_proj_static_weight_scales_sbuf,
    )
    _load_and_multiply_static_weight_scales(
        constants=constants,
        static_weight_scale_hbm=mlp_params.quant_params.down_w_scale,
        static_input_scale_sbuf=down_proj_static_input_scales_sbuf,
        static_weight_scale_sbuf=down_proj_static_weight_scales_sbuf,
    )
    nisa.reciprocal(
        dst=down_proj_static_input_scales_sbuf[0 : nl.tile_size.pmax, 0:1],
        data=down_proj_static_input_scales_sbuf[0 : nl.tile_size.pmax, 0:1],
    )


def _load_and_multiply_static_weight_scales(
    constants: MLPCTEConstants,
    static_weight_scale_hbm: nl.NkiTensor,
    static_input_scale_sbuf: nl.NkiTensor,
    static_weight_scale_sbuf: nl.NkiTensor,
) -> nl.NkiTensor:
    nisa.dma_copy(
        dst=static_weight_scale_sbuf[0 : nl.tile_size.pmax, 0:1],
        src=static_weight_scale_hbm[0 : nl.tile_size.pmax, 0:1],
    )
    nisa.activation(
        dst=static_weight_scale_sbuf[0 : nl.tile_size.pmax, 0:1],
        op=nl.copy,
        data=static_weight_scale_sbuf[0 : nl.tile_size.pmax, 0:1],
        bias=constants.bxs_dim_subtile_zero_bias_vector_sbuf[0 : nl.tile_size.pmax, 0:1],
        scale=static_input_scale_sbuf[0 : nl.tile_size.pmax, 0:1],
    )
