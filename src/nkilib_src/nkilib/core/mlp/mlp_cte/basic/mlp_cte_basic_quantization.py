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

"""MLP CTE basic quantization functions for ROW and STATIC quantization types."""

import nki.isa as nisa
import nki.language as nl

from ....utils.allocator import SbufManager
from ....utils.kernel_helpers import get_max_positive_value_for_dtype
from ....utils.tiled_range import TiledRange
from ...mlp_parameters import MLPParameters
from ..mlp_cte_constants import MlpBxsIndices, MLPCTEConstants
from .mlp_cte_basic_allocation import allocate_intermediate_tensor_tile
from .mlp_cte_basic_tile_info import MLPCTEBasicTileInfo

# Lower bound clamped onto the per-row dequantization scale (row abs-max / max_pos_val) before the reciprocal.
_MINVAL = 1e-6


def perform_intermediate_quantization(
    mlp_params: MLPParameters,
    tile_info: MLPCTEBasicTileInfo,
    constants: MLPCTEConstants,
    indices: MlpBxsIndices,
    bxs_tile_idx: int,
    src_proj_res_sbuf_list: list[nl.NkiTensor],
    quantized_output_sbuf_list: list[nl.NkiTensor],
    dequant_scales_output_sbuf_list: list[nl.NkiTensor] | None,
    static_input_quant_scale_sbuf: nl.NkiTensor | None,
    sbm: SbufManager,
):
    if mlp_params.quant_params.is_logical_quant_static():
        _perform_intermediate_static_quantization(
            mlp_params=mlp_params,
            tile_info=tile_info,
            constants=constants,
            bxs_tile_idx=bxs_tile_idx,
            src_proj_res_sbuf_list=src_proj_res_sbuf_list,
            quantized_output_sbuf_list=quantized_output_sbuf_list,
            static_input_quant_scale_sbuf=static_input_quant_scale_sbuf,
        )
    elif (
        mlp_params.quant_params.is_quant_row()
    ):  # pragma: no branch - quant is STATIC or ROW under is_quant(), exhaustive elif false arc dead
        _perform_intermediate_row_quantization(
            mlp_params=mlp_params,
            tile_info=tile_info,
            constants=constants,
            indices=indices,
            bxs_tile_idx=bxs_tile_idx,
            src_proj_res_sbuf_list=src_proj_res_sbuf_list,
            quantized_output_sbuf_list=quantized_output_sbuf_list,
            row_dequant_scales_sbuf_list=dequant_scales_output_sbuf_list,
            sbm=sbm,
        )


def _perform_intermediate_static_quantization(
    mlp_params: MLPParameters,
    tile_info: MLPCTEBasicTileInfo,
    constants: MLPCTEConstants,
    bxs_tile_idx: int,
    src_proj_res_sbuf_list: list[nl.NkiTensor],
    quantized_output_sbuf_list: list[nl.NkiTensor],
    static_input_quant_scale_sbuf: nl.NkiTensor | None,
):
    bxs_dim_tile = tile_info.bxs_dim_tile
    intermediate_dim_tile = tile_info.src_proj_intermediate_dim_tile
    bias_vector = constants.bxs_dim_subtile_zero_bias_vector_sbuf
    BXS_SUBTILE_SIZE = bxs_dim_tile.subtile_dim_info.tile_size
    max_positive_value = get_max_positive_value_for_dtype(constants.down_proj_quant_data_type)

    tensor_bxs_size = constants.get_bxs_size(mlp_params)
    bxs_tiles = TiledRange(tensor_bxs_size, bxs_dim_tile.tile_size)
    current_bxs_tile = bxs_tiles[bxs_tile_idx]

    buffer_shape = (
        bxs_dim_tile.subtile_dim_info.tile_size,
        intermediate_dim_tile.tile_count,
        intermediate_dim_tile.tile_size,
    )

    for bxs_subtile in TiledRange(current_bxs_tile, BXS_SUBTILE_SIZE):
        src_proj_res_sbuf_view = src_proj_res_sbuf_list[bxs_subtile.index].reshape(buffer_shape)
        quantized_output_sbuf_view = quantized_output_sbuf_list[bxs_subtile.index].reshape(buffer_shape)

        for intermediate_tile in TiledRange(mlp_params.intermediate_size, intermediate_dim_tile.tile_size):
            p_size = bxs_subtile.size
            f_size = intermediate_tile.size

            nisa.activation(
                dst=src_proj_res_sbuf_view[:p_size, intermediate_tile.index, :f_size],
                op=nl.copy,
                data=src_proj_res_sbuf_view[:p_size, intermediate_tile.index, :f_size],
                scale=static_input_quant_scale_sbuf[:p_size, 0:1],
                bias=bias_vector[:p_size, 0:1],
            )
            nisa.tensor_scalar(
                dst=quantized_output_sbuf_view[:p_size, intermediate_tile.index, :f_size],
                data=src_proj_res_sbuf_view[:p_size, intermediate_tile.index, :f_size],
                op0=nl.minimum,
                operand0=max_positive_value,
                op1=nl.maximum,
                operand1=-max_positive_value,
            )


def _perform_intermediate_row_quantization(
    mlp_params: MLPParameters,
    tile_info: MLPCTEBasicTileInfo,
    constants: MLPCTEConstants,
    indices: MlpBxsIndices,
    bxs_tile_idx: int,
    src_proj_res_sbuf_list: list[nl.NkiTensor],
    quantized_output_sbuf_list: list[nl.NkiTensor],
    row_dequant_scales_sbuf_list: list[nl.NkiTensor] | None,
    sbm: SbufManager,
):
    bxs_dim_tile = tile_info.bxs_dim_tile
    int_dim_tile = tile_info.src_proj_intermediate_dim_tile
    bias_vector = constants.bxs_dim_subtile_zero_bias_vector_sbuf
    BXS_SUBTILE_COUNT = bxs_dim_tile.subtile_dim_info.tile_count
    max_pos_val = get_max_positive_value_for_dtype(constants.down_proj_quant_data_type)
    rounded_intermediate_dim = int_dim_tile.tile_count * int_dim_tile.tile_size

    if sbm != None:  # pragma: no branch - sbm always non-None (alloc used unconditionally), sbm-None arc dead
        sbm.open_scope("row_quantization")

    quant_abs_sbuf_list = []
    allocate_intermediate_tensor_tile(
        mlp_params=mlp_params,
        tile_info=tile_info,
        constants=constants,
        indices=indices,
        name='row_quant_reduction_res',
        dtype=constants.compute_data_type,
        intermediate_tensor_sbuf_list=quant_abs_sbuf_list,
        alloc=sbm.alloc_stack,
    )
    quant_scales_sbuf_list = []
    for bxs_subtile_idx in range(BXS_SUBTILE_COUNT):
        quant_scales_sbuf = sbm.alloc_stack(
            (bxs_dim_tile.subtile_dim_info.tile_size, 1),
            dtype=nl.float32,
            name=indices.get_tensor_name('intermediate_quant_scale_tensor', f'subbxs{bxs_subtile_idx}'),
        )
        quant_scales_sbuf_list.append(quant_scales_sbuf)

    src_proj_res_sbuf_view_list = []
    quantized_output_sbuf_view_list = []
    for bxs_subtile_idx in range(BXS_SUBTILE_COUNT):
        src_proj_res_sbuf_view = src_proj_res_sbuf_list[bxs_subtile_idx].reshape(
            (
                bxs_dim_tile.subtile_dim_info.tile_size,
                rounded_intermediate_dim,
            )
        )
        src_proj_res_sbuf_view_list.append(src_proj_res_sbuf_view)
        quantized_output_sbuf_view = quantized_output_sbuf_list[bxs_subtile_idx].reshape(
            (
                bxs_dim_tile.subtile_dim_info.tile_size,
                rounded_intermediate_dim,
            )
        )
        quantized_output_sbuf_view_list.append(quantized_output_sbuf_view)

    for bxs_subtile_idx in range(BXS_SUBTILE_COUNT):
        p_bxs_size = bxs_dim_tile.get_subtile_bound(bxs_tile_idx, bxs_subtile_idx)

        # The last BxS tile can be partial, leaving trailing subtiles with no valid rows.
        # Skip them: engines require a partition count in [1, 128], zero is rejected.
        if p_bxs_size <= 0:
            continue

        if mlp_params.quant_params.has_clipping_bound():
            nisa.tensor_scalar(
                dst=src_proj_res_sbuf_view_list[bxs_subtile_idx][:p_bxs_size, : mlp_params.intermediate_size],
                data=src_proj_res_sbuf_view_list[bxs_subtile_idx][:p_bxs_size, : mlp_params.intermediate_size],
                op0=nl.minimum,
                operand0=mlp_params.quant_params.clipping_bound,
                op1=nl.maximum,
                operand1=-mlp_params.quant_params.clipping_bound,
            )

        nisa.tensor_scalar_reduce(
            dst=quant_abs_sbuf_list[bxs_subtile_idx][:p_bxs_size, : mlp_params.intermediate_size],
            data=src_proj_res_sbuf_view_list[bxs_subtile_idx][:p_bxs_size, : mlp_params.intermediate_size],
            op0=nl.abs,
            operand0=0.0,
            reduce_op=nl.maximum,
            reduce_res=row_dequant_scales_sbuf_list[bxs_subtile_idx][:p_bxs_size, 0:1],
        )
        nisa.tensor_scalar(
            dst=row_dequant_scales_sbuf_list[bxs_subtile_idx][:p_bxs_size, 0:1],
            data=row_dequant_scales_sbuf_list[bxs_subtile_idx][:p_bxs_size, 0:1],
            op0=nl.multiply,
            operand0=1.0 / max_pos_val,
            op1=nl.maximum,
            operand1=_MINVAL,
        )
        nisa.reciprocal(
            dst=quant_scales_sbuf_list[bxs_subtile_idx][:p_bxs_size, 0:1],
            data=row_dequant_scales_sbuf_list[bxs_subtile_idx][:p_bxs_size, 0:1],
        )

        nisa.activation(
            dst=quantized_output_sbuf_view_list[bxs_subtile_idx][:p_bxs_size, : mlp_params.intermediate_size],
            data=src_proj_res_sbuf_view_list[bxs_subtile_idx][:p_bxs_size, : mlp_params.intermediate_size],
            op=nl.copy,
            scale=quant_scales_sbuf_list[bxs_subtile_idx][:p_bxs_size, 0:1],
            bias=bias_vector[:p_bxs_size, 0:1],
        )

    if sbm != None:  # pragma: no branch - sbm always non-None, sbm-None arc dead
        sbm.close_scope()  # row_quantization
