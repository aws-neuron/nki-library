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

"""MLP CTE basic projection operations for non-MX quantization types."""

import nki.isa as nisa
import nki.language as nl

from ....utils.allocator import SbufManager
from ....utils.common_types import GateUpDim
from ....utils.kernel_assert import kernel_assert
from ....utils.kernel_helpers import NUM_HW_PSUM_BANKS, PSUM_BANK_SIZE, get_nl_act_fn_from_type
from ....utils.tiled_range import TiledRange, TiledRangeIterator
from ...mlp_parameters import MLPParameters
from ..mlp_cte_constants import MlpBxsIndices, MLPCTEConstants
from ..mlp_cte_multi_lora import _accumulate_cte_gate_up_lora
from .mlp_cte_basic_allocation import allocate_intermediate_tensor_tile
from .mlp_cte_basic_tile_info import (
    MLPCTEBasicTileInfo,
    get_down_proj_weights_row_scales_ring_buffer_count,
    get_down_weights_row_scales_tensor_info,
)


def perform_down_projection(
    mlp_params: MLPParameters,
    tile_info: MLPCTEBasicTileInfo,
    constants: MLPCTEConstants,
    indices: MlpBxsIndices,
    source_tile_sbuf_list: list[nl.NkiTensor],
    weights_tensor_hbm: nl.NkiTensor,
    weights_sbuf_list: list[nl.NkiTensor],
    bias_tensor_sbuf: nl.NkiTensor | None,
    static_scales_sbuf: nl.NkiTensor | None,
    source_dequant_scales_sbuf_list: list[nl.NkiTensor] | None,
    output_tile_sbuf_list: list[nl.NkiTensor],
    sbm: SbufManager,
):
    """
    Perform down projection [BxS, I] -> [BxS, H] with optional dequantization.

    Routes to standard or quantized implementation based on quantization type.

    Args:
        mlp_params (MLPParameters): MLP configuration parameters.
        tile_info (MLPCTEBasicTileInfo): Tiling information for the computation.
        constants (MLPCTEConstants): MLP CTE constants configuration.
        indices (MlpBxsIndices): Batch x sequence indices for tensor naming.
        source_tile_sbuf_list (list[nl.NkiTensor]): Transposed intermediate tensors in SBUF.
        weights_tensor_hbm (nl.NkiTensor): Down projection weight matrix on HBM.
        weights_sbuf_list (list[nl.NkiTensor]): Weight buffers in SBUF.
        bias_tensor_sbuf (Optional[nl.NkiTensor]): Optional bias tensor in SBUF.
        static_scales_sbuf (Optional[nl.NkiTensor]): Optional static dequant scales in SBUF.
        source_dequant_scales_sbuf_list (Optional[list[nl.NkiTensor]]): Optional per-row dequant scales.
        output_tile_sbuf_list (list[nl.NkiTensor]): Output buffers in SBUF.
        sbm (SbufManager): SBUF memory manager.
    """
    if mlp_params.quant_params.is_quant_row() or mlp_params.quant_params.is_quant_static():
        _perform_doublerow_down_projection(
            mlp_params=mlp_params,
            tile_info=tile_info,
            constants=constants,
            indices=indices,
            source_tile_sbuf_list=source_tile_sbuf_list,
            weights_tensor_hbm=weights_tensor_hbm,
            weights_sbuf_list=weights_sbuf_list,
            bias_tensor_sbuf=bias_tensor_sbuf,
            static_scales_sbuf=static_scales_sbuf,
            source_row_scales_sbuf_list=source_dequant_scales_sbuf_list,
            output_tile_sbuf_list=output_tile_sbuf_list,
            sbm=sbm,
        )
    else:
        _perform_standard_down_projection(
            mlp_params=mlp_params,
            tile_info=tile_info,
            constants=constants,
            indices=indices,
            source_tile_sbuf_list=source_tile_sbuf_list,
            weights_tensor_hbm=weights_tensor_hbm,
            weights_sbuf_list=weights_sbuf_list,
            bias_tensor_sbuf=bias_tensor_sbuf,
            output_tile_sbuf_list=output_tile_sbuf_list,
            sbm=sbm,
        )


def _perform_standard_down_projection(
    mlp_params: MLPParameters,
    tile_info: MLPCTEBasicTileInfo,
    constants: MLPCTEConstants,
    indices: MlpBxsIndices,
    source_tile_sbuf_list: list[nl.NkiTensor],
    weights_tensor_hbm: nl.NkiTensor,
    weights_sbuf_list: list[nl.NkiTensor],
    bias_tensor_sbuf: nl.NkiTensor | None,
    output_tile_sbuf_list: list[nl.NkiTensor],
    sbm: SbufManager,
):
    """
    Perform non-quantized down projection matmul: intermediate[BxS, I] @ weights[I, H] + bias -> output[BxS, H].

    Iterates over H DMA tiles (outer) and I tiles (inner), accumulating partial products in PSUM.
    Evicts final result with optional bias addition after all I tiles are processed. Each weight DMA
    covers several H tiles, one per PSUM bank the BxS subtiles leave free.
    """
    apply_bias = bias_tensor_sbuf != None
    bxs_dim_tile = tile_info.bxs_dim_tile
    hidden_dma_dim_tile = tile_info.down_proj_weights_hidden_dma_tile
    int_dim_tile = tile_info.down_proj_intermediate_dim_tile
    BXS_SUBTILE_SIZE = bxs_dim_tile.subtile_dim_info.tile_size
    H_TILE_SIZE = hidden_dma_dim_tile.subtile_dim_info.tile_size
    HIDDEN_TILES_PER_DMA = hidden_dma_dim_tile.subtile_dim_info.tile_count
    I_SHARD_OFFSET = constants.get_intermediate_offset()

    tensor_bxs_size = constants.get_bxs_size(mlp_params)
    bxs_tiles = TiledRange(tensor_bxs_size, bxs_dim_tile.tile_size)
    current_bxs_tile = bxs_tiles[indices.bxs_tile_idx]

    hidden_dma_tiles = TiledRange(mlp_params.hidden_size, hidden_dma_dim_tile.tile_size)
    int_tiles = TiledRange(mlp_params.intermediate_size, int_dim_tile.tile_size)

    for hidden_dma_tile in hidden_dma_tiles:
        proj_results_psum_list = []
        for psum_idx in range(NUM_HW_PSUM_BANKS):
            psum_tensor = nl.ndarray(
                (nl.tile_size.pmax, nl.tile_size.psum_bank_fmax),
                dtype=nl.float32,
                buffer=nl.psum,
                address=(0, psum_idx * PSUM_BANK_SIZE) if sbm else None,
                name=indices.get_tensor_name("down_psum_tensor", f"hiddendma{hidden_dma_tile.index}__bank{psum_idx}"),
            )
            proj_results_psum_list.append(psum_tensor)

        for int_tile in int_tiles:
            weights_buffer_idx = (hidden_dma_tile.index * len(int_tiles) + int_tile.index) % len(weights_sbuf_list)

            nisa.dma_copy(
                src=weights_tensor_hbm[
                    nl.ds(I_SHARD_OFFSET + int_tile.start_offset, int_tile.size),
                    nl.ds(hidden_dma_tile.start_offset, hidden_dma_tile.size),
                ],
                dst=weights_sbuf_list[weights_buffer_idx][: int_tile.size, : hidden_dma_tile.size],
                dge_mode=nisa.dge_mode.hwdge,
            )

            for bxs_subtile in TiledRange(current_bxs_tile, BXS_SUBTILE_SIZE):
                source_tile_sbuf_view = source_tile_sbuf_list[bxs_subtile.index]

                for hidden_tile in TiledRange(hidden_dma_tile, H_TILE_SIZE):
                    psum_bank = bxs_subtile.index * HIDDEN_TILES_PER_DMA + hidden_tile.index

                    nisa.nc_matmul(
                        dst=proj_results_psum_list[psum_bank][0 : bxs_subtile.size, 0 : hidden_tile.size],
                        stationary=source_tile_sbuf_view.ap(
                            [
                                [source_tile_sbuf_view.shape[1], int_tile.size],
                                [1, bxs_subtile.size],
                            ],
                            offset=int_tile.start_offset,
                        ),
                        moving=weights_sbuf_list[weights_buffer_idx][
                            0 : int_tile.size,
                            nl.ds(hidden_tile.index * H_TILE_SIZE, hidden_tile.size),
                        ],
                    )

                    if int_tile.index == (int_dim_tile.tile_count - 1):
                        if apply_bias:
                            bias_tile = bias_tensor_sbuf[
                                : bxs_subtile.size,
                                nl.ds(hidden_tile.start_offset, hidden_tile.size),
                            ]

                            nisa.tensor_tensor(
                                dst=output_tile_sbuf_list[bxs_subtile.index][
                                    : bxs_subtile.size,
                                    nl.ds(hidden_tile.start_offset, hidden_tile.size),
                                ],
                                data1=proj_results_psum_list[psum_bank][: bxs_subtile.size, : hidden_tile.size],
                                data2=bias_tile,
                                op=nl.add,
                            )
                        else:
                            nisa.tensor_copy(
                                output_tile_sbuf_list[bxs_subtile.index][
                                    : bxs_subtile.size,
                                    nl.ds(hidden_tile.start_offset, hidden_tile.size),
                                ],
                                src=proj_results_psum_list[psum_bank][: bxs_subtile.size, : hidden_tile.size],
                                engine=nisa.vector_engine,
                            )


def _perform_doublerow_down_projection(
    mlp_params: MLPParameters,
    tile_info: MLPCTEBasicTileInfo,
    constants: MLPCTEConstants,
    indices: MlpBxsIndices,
    source_tile_sbuf_list: list[nl.NkiTensor],
    weights_tensor_hbm: nl.NkiTensor,
    weights_sbuf_list: list[nl.NkiTensor],
    bias_tensor_sbuf: nl.NkiTensor | None,
    static_scales_sbuf: nl.NkiTensor | None,
    source_row_scales_sbuf_list: list[nl.NkiTensor] | None,
    output_tile_sbuf_list: list[nl.NkiTensor],
    sbm: SbufManager,
):
    """
    Perform quantized (ROW/STATIC) down projection with double-row matmul optimization.

    Uses fp8 inputs with double-row perf mode where possible, applying dequantization
    scales (weight row scales and/or static scales) after accumulation.
    """
    kernel_assert(bias_tensor_sbuf == None, "Down projection bias is not supported with quantization")
    bxs_dim_tile = tile_info.bxs_dim_tile
    hidden_dma_dim_tile = tile_info.down_proj_weights_hidden_dma_tile
    int_dim_tile = tile_info.down_proj_intermediate_dim_tile
    BXS_SUBTILE_SIZE = bxs_dim_tile.subtile_dim_info.tile_size
    H_DMA_TILE_SIZE = hidden_dma_dim_tile.tile_size
    H_TILE_SIZE = hidden_dma_dim_tile.subtile_dim_info.tile_size
    HIDDEN_TILES_PER_DMA = hidden_dma_dim_tile.subtile_dim_info.tile_count
    I_TILE_SIZE = int_dim_tile.tile_size
    I_SHARD_OFFSET = constants.get_intermediate_offset()
    src_proj_int_dim_tile = tile_info.src_proj_intermediate_dim_tile
    ROUNDED_INT_DIM = src_proj_int_dim_tile.tile_count * src_proj_int_dim_tile.tile_size

    tensor_bxs_size = constants.get_bxs_size(mlp_params)
    bxs_tiles = TiledRange(tensor_bxs_size, bxs_dim_tile.tile_size)
    current_bxs_tile = bxs_tiles[indices.bxs_tile_idx]

    hidden_dma_tiles = TiledRange(mlp_params.hidden_size, H_DMA_TILE_SIZE)

    int_doublerow_tiles = TiledRange(mlp_params.intermediate_size, 2 * I_TILE_SIZE)

    if mlp_params.quant_params.is_quant_row():
        scales_shape, scales_dtype = get_down_weights_row_scales_tensor_info(hidden_dma_dim_tile)
        scales_buffer_count = get_down_proj_weights_row_scales_ring_buffer_count(constants, hidden_dma_dim_tile)
        weight_row_scales_sbuf_list = []
        for scales_buffer_idx in range(scales_buffer_count):
            weight_row_scales_sbuf = sbm.alloc_stack(
                scales_shape,
                dtype=scales_dtype,
                name=indices.get_tensor_name('down_weight_scale', f'buffer{scales_buffer_idx}'),
            )
            weight_row_scales_sbuf_list.append(weight_row_scales_sbuf)

    for hidden_dma_tile in hidden_dma_tiles:
        proj_results_psum_list = []
        for psum_idx in range(NUM_HW_PSUM_BANKS):
            psum_tensor = nl.ndarray(
                (nl.tile_size.pmax, nl.tile_size.psum_bank_fmax),
                dtype=nl.float32,
                buffer=nl.psum,
                address=(0, psum_idx * PSUM_BANK_SIZE) if sbm else None,
                name=indices.get_tensor_name('down_psum_tensor', f'hiddendma{hidden_dma_tile.index}__bank{psum_idx}'),
            )
            proj_results_psum_list.append(psum_tensor)

        if mlp_params.quant_params.is_quant_row():
            scale_buffer_idx = hidden_dma_tile.index % len(weight_row_scales_sbuf_list)
            nisa.dma_copy(
                src=mlp_params.quant_params.down_w_scale[
                    nl.ds(0, nl.tile_size.pmax), nl.ds(hidden_dma_tile.start_offset, hidden_dma_tile.size)
                ],
                dst=weight_row_scales_sbuf_list[scale_buffer_idx][: nl.tile_size.pmax, : hidden_dma_tile.size],
                dge_mode=nisa.dge_mode.hwdge,
            )

        for int_doublerow_tile in int_doublerow_tiles:
            # The intermediate transpose lays each tile out as two equally sized column blocks,
            # except a trailing tile of at most I_TILE_SIZE rows which stays a single block. As
            # double_row needs two equally sized row groups, it applies exactly when the tile spans
            # two blocks.
            perform_doublerow_matmul = int_doublerow_tile.size > I_TILE_SIZE
            int_group_count = 2 if perform_doublerow_matmul else 1
            int_group_size = int_doublerow_tile.size // int_group_count

            weights_buffer_idx = (hidden_dma_tile.index * len(int_doublerow_tiles) + int_doublerow_tile.index) % len(
                weights_sbuf_list
            )

            weights_sbuf_view = weights_sbuf_list[weights_buffer_idx].reshape(
                (int_dim_tile.tile_size, 2, H_DMA_TILE_SIZE)
            )

            in_load_pattern = [
                [mlp_params.hidden_size, int_group_size],
                [int_group_size * mlp_params.hidden_size, int_group_count],
                [1, hidden_dma_tile.size],
            ]
            in_load_offset = (
                int_doublerow_tile.start_offset + I_SHARD_OFFSET
            ) * mlp_params.hidden_size + hidden_dma_tile.start_offset

            out_load_pattern = [
                [2 * H_DMA_TILE_SIZE, int_group_size],
                [H_DMA_TILE_SIZE, int_group_count],
                [1, hidden_dma_tile.size],
            ]

            nisa.dma_copy(
                src=weights_tensor_hbm.ap(
                    pattern=in_load_pattern, offset=in_load_offset, dtype=constants.down_proj_quant_data_type
                ),
                dst=weights_sbuf_view.ap(pattern=out_load_pattern, offset=0, dtype=constants.down_proj_quant_data_type),
            )

            for bxs_subtile in TiledRange(current_bxs_tile, BXS_SUBTILE_SIZE):
                source_tile_sbuf_view = source_tile_sbuf_list[bxs_subtile.index].reshape(
                    (
                        BXS_SUBTILE_SIZE,
                        ROUNDED_INT_DIM,
                    )
                )

                st_pattern = (
                    [[ROUNDED_INT_DIM, int_group_size], [BXS_SUBTILE_SIZE, int_group_count], [1, bxs_subtile.size]]
                    if perform_doublerow_matmul
                    else [[ROUNDED_INT_DIM, int_group_size], [1, bxs_subtile.size]]
                )
                st_offset = int_doublerow_tile.index * 2 * BXS_SUBTILE_SIZE
                intermediate_mm_in = source_tile_sbuf_view.ap(pattern=st_pattern, offset=st_offset)

                for hidden_tile in TiledRange(hidden_dma_tile, H_TILE_SIZE):
                    psum_bank = bxs_subtile.index * HIDDEN_TILES_PER_DMA + hidden_tile.index

                    dst_tile = proj_results_psum_list[psum_bank][: bxs_subtile.size, : hidden_tile.size]

                    hidden_start = hidden_tile.index * H_TILE_SIZE
                    if perform_doublerow_matmul:
                        weights_mm_in = weights_sbuf_view[
                            0:int_group_size,
                            0:int_group_count,
                            hidden_start : hidden_start + hidden_tile.size,
                        ]
                    else:
                        weights_mm_in = weights_sbuf_view[
                            0:int_group_size,
                            0,
                            hidden_start : hidden_start + hidden_tile.size,
                        ]

                    nisa.nc_matmul(
                        dst=dst_tile,
                        stationary=intermediate_mm_in,
                        moving=weights_mm_in,
                        perf_mode=('double_row' if perform_doublerow_matmul else 'none'),
                    )

                    if int_doublerow_tile.index == len(int_doublerow_tiles) - 1:
                        output_tile = output_tile_sbuf_list[bxs_subtile.index][
                            : bxs_subtile.size,
                            nl.ds(hidden_tile.start_offset, hidden_tile.size),
                        ]
                        if mlp_params.quant_params.is_quant_row():
                            nisa.tensor_tensor(
                                dst=output_tile,
                                data1=proj_results_psum_list[psum_bank][: bxs_subtile.size, : hidden_tile.size],
                                data2=weight_row_scales_sbuf_list[scale_buffer_idx][
                                    : bxs_subtile.size,
                                    nl.ds(hidden_tile.index * H_TILE_SIZE, hidden_tile.size),
                                ],
                                op=nl.multiply,
                            )
                            nisa.activation(
                                dst=output_tile,
                                op=nl.copy,
                                data=output_tile,
                                scale=source_row_scales_sbuf_list[bxs_subtile.index][: bxs_subtile.size, 0:1],
                                bias=constants.bxs_dim_subtile_zero_bias_vector_sbuf[: bxs_subtile.size, 0:1],
                            )
                        elif (
                            mlp_params.quant_params.is_quant_static()
                        ):  # pragma: no branch - exhaustive down-proj dequant dispatch, else-assert arc dead
                            nisa.tensor_scalar(
                                dst=output_tile,
                                data=proj_results_psum_list[psum_bank][: bxs_subtile.size, : hidden_tile.size],
                                op0=nl.multiply,
                                operand0=static_scales_sbuf[: bxs_subtile.size, 0:1],
                                engine=nisa.vector_engine if bxs_subtile.index % 2 == 0 else nisa.scalar_engine,
                            )
                        else:
                            kernel_assert(False, "Unrecognized quantization type")


def sync_down_proj_results_across_int_dim(
    mlp_params: MLPParameters,
    tile_info: MLPCTEBasicTileInfo,
    constants: MLPCTEConstants,
    indices: MlpBxsIndices,
    output_tile_sbuf_list: list[nl.NkiTensor],
    sbm: SbufManager,
):
    """
    Synchronize partial down projection results across cores when sharding on the intermediate dimension.

    Each core computes a partial sum over its I-shard. This function uses send/receive to
    exchange and accumulate partial results between cores to produce the final output.

    Args:
        mlp_params (MLPParameters): MLP configuration parameters.
        tile_info (MLPCTEBasicTileInfo): Tiling information for the computation.
        constants (MLPCTEConstants): MLP CTE constants configuration.
        indices (MlpBxsIndices): Batch, program and BxS tile indices of the current tile.
        output_tile_sbuf_list (list[nl.NkiTensor]): Down projection result tiles in SBUF, one per BxS subtile. The hidden_size // constants.total_programs columns owned by this core are updated in place.
        sbm (SbufManager): SBUF manager used to heap-allocate the buffers that receive the other core's partial results.

    Returns:
        None. The accumulated sum is written into output_tile_sbuf_list.

    Notes:
        The partial results are exchanged with the other core, whose program id is 1 - indices.program_id.
    """
    bxs_dim_tile = tile_info.bxs_dim_tile
    PIPE_ID_INT_SHARD_COLLECT_RESULTS = 1
    hidden_size_per_core = mlp_params.hidden_size // constants.total_programs
    other_core_program_id = 1 - indices.program_id

    tensor_bxs_size = constants.get_bxs_size(mlp_params)
    bxs_tiles = TiledRange(tensor_bxs_size, bxs_dim_tile.tile_size)
    current_bxs_tile = bxs_tiles[indices.bxs_tile_idx]

    other_core_result_tensor_sbuf_list = []
    for bxs_subtile_idx in range(bxs_dim_tile.subtile_dim_info.tile_count):
        tensor = sbm.alloc_heap(
            (bxs_dim_tile.subtile_dim_info.tile_size, hidden_size_per_core),
            dtype=constants.compute_data_type,
            buffer=nl.sbuf,
            name=indices.get_tensor_name("other_core_result_tensor_sbuf", f"subbxs{bxs_subtile_idx}"),
        )
        other_core_result_tensor_sbuf_list.append(tensor)

    for bxs_subtile in TiledRange(current_bxs_tile, bxs_dim_tile.subtile_dim_info.tile_size):
        nisa.sendrecv(
            send_to_rank=other_core_program_id,
            recv_from_rank=other_core_program_id,
            src=output_tile_sbuf_list[bxs_subtile.index][
                : bxs_subtile.size,
                nl.ds(
                    hidden_size_per_core * other_core_program_id,
                    hidden_size_per_core,
                ),
            ],
            dst=other_core_result_tensor_sbuf_list[bxs_subtile.index][: bxs_subtile.size, :hidden_size_per_core],
            pipe_id=PIPE_ID_INT_SHARD_COLLECT_RESULTS,
        )
        nisa.tensor_tensor(
            dst=output_tile_sbuf_list[bxs_subtile.index][
                : bxs_subtile.size,
                nl.ds(
                    (hidden_size_per_core * indices.program_id),
                    hidden_size_per_core,
                ),
            ],
            data1=output_tile_sbuf_list[bxs_subtile.index][
                : bxs_subtile.size,
                nl.ds(hidden_size_per_core * indices.program_id, hidden_size_per_core),
            ],
            data2=other_core_result_tensor_sbuf_list[bxs_subtile.index][: bxs_subtile.size, :hidden_size_per_core],
            op=nl.add,
        )

    for bxs_subtile_idx in range(bxs_dim_tile.subtile_dim_info.tile_count):
        sbm.pop_heap()


def _get_src_proj_weights_tensor_hbm(mlp_params: MLPParameters, gate_or_up: GateUpDim) -> nl.NkiTensor:
    return mlp_params.gate_proj_weights_tensor if gate_or_up == GateUpDim.GATE else mlp_params.up_proj_weights_tensor


def _get_src_proj_weights_buffer_idx(
    int_dma_tile: TiledRangeIterator,
    hidden_tile: TiledRangeIterator,
    hidden_tile_count: int,
    weights_buffer_count: int,
) -> int:
    return (int_dma_tile.index * hidden_tile_count + hidden_tile.index) % weights_buffer_count


def _load_standard_src_proj_weights_tile(
    constants: MLPCTEConstants,
    weights_tensor_hbm: nl.NkiTensor,
    weights_sbuf: nl.NkiTensor,
    hidden_tile: TiledRangeIterator,
    int_dma_tile: TiledRangeIterator,
):
    """Load one (H tile, I DMA tile) block of a non-quantized source projection weight matrix into SBUF.

    The weights are contiguous along I, so the I DMA tile spans several of the I tiles the matmuls
    consume to keep the contiguous run each descriptor covers as long as PSUM allows.
    """
    nisa.dma_copy(
        dst=weights_sbuf[: hidden_tile.size, : int_dma_tile.size],
        src=weights_tensor_hbm[
            nl.ds(hidden_tile.start_offset, hidden_tile.size),
            nl.ds(constants.get_intermediate_offset() + int_dma_tile.start_offset, int_dma_tile.size),
        ],
        dge_mode=nisa.dge_mode.hwdge,
    )


def _load_doublerow_src_proj_weights_tile(
    constants: MLPCTEConstants,
    weights_tensor_hbm: nl.NkiTensor,
    weights_sbuf: nl.NkiTensor,
    hidden_doublerow_tile: TiledRangeIterator,
    int_dma_tile: TiledRangeIterator,
    hidden_tile_size: int,
    int_dma_tile_size: int,
):
    """Load one (H double-row tile, I DMA tile) block of a quantized source projection weight matrix.

    Loads 2 H tiles x I_DMA_TILE_SIZE into a buffer of shape (H_TILE_SIZE, 2 * I_DMA_TILE_SIZE), laid
    out as [h_inner, row_idx * I_DMA_TILE_SIZE + i] for row_idx in {0, 1}.
    """
    I = weights_tensor_hbm.shape[-1]
    perform_doublerow_matmul = hidden_doublerow_tile.size == 2 * hidden_tile_size

    in_load_pattern = (
        [[I, hidden_tile_size], [I * hidden_tile_size, 2], [1, int_dma_tile.size]]
        if perform_doublerow_matmul
        else [[I, hidden_tile_size], [1, int_dma_tile.size]]
    )
    in_load_offset = (
        hidden_doublerow_tile.start_offset * I + constants.get_intermediate_offset() + int_dma_tile.start_offset
    )

    out_load_pattern = (
        [[2 * int_dma_tile_size, hidden_tile_size], [int_dma_tile_size, 2], [1, int_dma_tile.size]]
        if perform_doublerow_matmul
        else [[2 * int_dma_tile_size, hidden_tile_size], [1, int_dma_tile.size]]
    )

    nisa.dma_copy(
        src=weights_tensor_hbm.ap(
            pattern=in_load_pattern,
            offset=in_load_offset,
            dtype=constants.src_proj_quant_data_type,
        ),
        dst=weights_sbuf.ap(
            pattern=out_load_pattern,
            offset=0,
            dtype=constants.src_proj_quant_data_type,
        ),
        dge_mode=nisa.dge_mode.hwdge,
    )


def _perform_gate_up_projection(
    mlp_params: MLPParameters,
    tile_info: MLPCTEBasicTileInfo,
    constants: MLPCTEConstants,
    indices: MlpBxsIndices,
    gate_or_up: GateUpDim,
    source_tile_sbuf_list: list[nl.NkiTensor],
    weights_sbuf_list: list[nl.NkiTensor],
    bias_sbuf: nl.NkiTensor | None,
    static_scales_sbuf: nl.NkiTensor | None,
    weight_row_scales_sbuf: nl.NkiTensor | None,
    hidden_scales_sbuf_list: list[nl.NkiTensor] | None,
    proj_results_sbuf_list: list[nl.NkiTensor],
    sbm: SbufManager,
    lora_delta: dict | None = None,
):
    """
    Perform a single gate or up source projection [BxS, H] -> [BxS, I] with activation and elementwise multiply.

    Routes to standard (non-quantized) or double-row (quantized fp8) implementation. For the gate
    pass, applies activation and stores in proj_results_sbuf_list. For the up pass, multiplies
    with the previously stored gate result to produce the gated intermediate.

    ``lora_delta`` is the optional LoRA delta of this projection (non-quantized path only):
    ``{"inter": inter[selection][subtile][rank_tile], "B": B[selection][rank_tile], "rank": rank}``, one
    entry per adapter selection. Every selection is accumulated into the projection PSUM before the
    activation (gate) or the elementwise multiply (up).
    """
    if mlp_params.quant_params.is_quant():
        _perform_doublerow_gate_up_projection(
            mlp_params=mlp_params,
            tile_info=tile_info,
            constants=constants,
            indices=indices,
            gate_or_up=gate_or_up,
            source_tile_sbuf_list=source_tile_sbuf_list,
            weights_sbuf_list=weights_sbuf_list,
            bias_sbuf=bias_sbuf,
            static_scales_sbuf=static_scales_sbuf,
            weight_row_scales_sbuf=weight_row_scales_sbuf,
            hidden_scales_sbuf_list=hidden_scales_sbuf_list,
            proj_results_sbuf_list=proj_results_sbuf_list,
            sbm=sbm,
        )
    else:
        _perform_standard_gate_up_projection(
            mlp_params=mlp_params,
            tile_info=tile_info,
            constants=constants,
            indices=indices,
            gate_or_up=gate_or_up,
            source_tile_sbuf_list=source_tile_sbuf_list,
            weights_sbuf_list=weights_sbuf_list,
            bias_sbuf=bias_sbuf,
            proj_results_sbuf_list=proj_results_sbuf_list,
            sbm=sbm,
            lora_delta=lora_delta,
        )


def _perform_standard_gate_up_projection(
    mlp_params: MLPParameters,
    tile_info: MLPCTEBasicTileInfo,
    constants: MLPCTEConstants,
    indices: MlpBxsIndices,
    gate_or_up: GateUpDim,
    source_tile_sbuf_list: list[nl.NkiTensor],
    weights_sbuf_list: list[nl.NkiTensor],
    bias_sbuf: nl.NkiTensor | None,
    proj_results_sbuf_list: list[nl.NkiTensor],
    sbm: SbufManager,
    lora_delta: dict | None = None,
):
    """
    Perform non-quantized gate or up projection: hidden[BxS, H] @ weights[H, I] -> result[BxS, I].

    Iterates over I DMA tiles (outer) and H tiles (inner), accumulating partial products in PSUM.
    After the last H tile, evicts the result with activation (gate) or elementwise multiply (up).
    Each weight DMA covers several I tiles, one per PSUM bank the BxS subtiles leave free.
    With ``lora_delta``, the LoRA delta is accumulated into each PSUM tile after its last base matmul.
    """
    bxs_dim_tile = tile_info.bxs_dim_tile
    hidden_dim_tile = tile_info.src_proj_hidden_dim_tile
    int_dma_dim_tile = tile_info.src_proj_weights_int_dma_tile
    BXS_SUBTILE_SIZE = bxs_dim_tile.subtile_dim_info.tile_size
    I_DMA_TILE_SIZE = int_dma_dim_tile.tile_size
    I_TILE_SIZE = int_dma_dim_tile.subtile_dim_info.tile_size
    INT_TILES_PER_DMA = int_dma_dim_tile.subtile_dim_info.tile_count

    weights_tensor_hbm = _get_src_proj_weights_tensor_hbm(mlp_params, gate_or_up)

    requires_bias_output_buffer = bias_sbuf is not None and gate_or_up == GateUpDim.UP and not mlp_params.skip_gate_proj
    if requires_bias_output_buffer:
        sbm.open_scope('up_projection')
        bias_output_buffer_sbuf_list = []
        allocate_intermediate_tensor_tile(
            mlp_params=mlp_params,
            tile_info=tile_info,
            constants=constants,
            indices=indices,
            name='up_proj_bias_output',
            dtype=constants.compute_data_type,
            intermediate_tensor_sbuf_list=bias_output_buffer_sbuf_list,
            alloc=sbm.alloc_stack,
        )
    else:
        bias_output_buffer_sbuf_list = None

    # Create TiledRange for dimensions
    tensor_bxs_size = constants.get_bxs_size(mlp_params)
    bxs_tiles = TiledRange(tensor_bxs_size, bxs_dim_tile.tile_size)
    current_bxs_tile = bxs_tiles[indices.bxs_tile_idx]

    hidden_tiles = TiledRange(mlp_params.hidden_size, hidden_dim_tile.tile_size)
    for int_dma_tile in TiledRange(mlp_params.intermediate_size, I_DMA_TILE_SIZE):  # up to 4 x 512 in I
        psum_list = []
        for psum_idx in range(NUM_HW_PSUM_BANKS):
            psum_name_prefix = f"{'gate' if gate_or_up == GateUpDim.GATE else 'up'}_proj_psum"
            psum_list.append(
                nl.ndarray(
                    (nl.tile_size.pmax, constants.psum_fmax),
                    dtype=constants.psum_accumulation_data_type,
                    buffer=nl.psum,
                    address=(0, psum_idx * PSUM_BANK_SIZE) if sbm else None,
                    name=indices.get_tensor_name(psum_name_prefix, f"intdma{int_dma_tile.index}__bank{psum_idx}"),
                )
            )

        for hidden_tile in hidden_tiles:  # 128 in H
            weights_buffer_idx = _get_src_proj_weights_buffer_idx(
                int_dma_tile=int_dma_tile,
                hidden_tile=hidden_tile,
                hidden_tile_count=len(hidden_tiles),
                weights_buffer_count=len(weights_sbuf_list),
            )
            _load_standard_src_proj_weights_tile(
                constants=constants,
                weights_tensor_hbm=weights_tensor_hbm,
                weights_sbuf=weights_sbuf_list[weights_buffer_idx],
                hidden_tile=hidden_tile,
                int_dma_tile=int_dma_tile,
            )
            for bxs_subtile in TiledRange(current_bxs_tile, BXS_SUBTILE_SIZE):  # 128 in BxS
                for int_tile in TiledRange(int_dma_tile, I_TILE_SIZE):  # 512 in I
                    psum_bank_idx = bxs_subtile.index * INT_TILES_PER_DMA + int_tile.index
                    nisa.nc_matmul(
                        dst=psum_list[psum_bank_idx][: bxs_subtile.size, : int_tile.size],
                        stationary=source_tile_sbuf_list[bxs_subtile.index][
                            : hidden_tile.size,
                            nl.ds(hidden_tile.start_offset, bxs_subtile.size),
                        ],
                        moving=weights_sbuf_list[weights_buffer_idx][
                            : hidden_tile.size,
                            nl.ds(int_tile.index * I_TILE_SIZE, int_tile.size),
                        ],
                    )

                    if hidden_tile.index == len(hidden_tiles) - 1:
                        # Accumulate the LoRA delta into the PSUM tile, at the global I column
                        # (accounts for INTERMEDIATE sharding), before the eviction reads it.
                        if lora_delta != None:
                            for sel_inter, sel_b in zip(lora_delta["inter"], lora_delta["B"]):
                                _accumulate_cte_gate_up_lora(
                                    psum_tile=psum_list[psum_bank_idx],
                                    inter_tiles=sel_inter[bxs_subtile.index],
                                    b_tiles=sel_b,
                                    rank=lora_delta["rank"],
                                    t_size=bxs_subtile.size,
                                    int_col=constants.get_intermediate_offset() + int_tile.start_offset,
                                    i_size=int_tile.size,
                                )
                        if gate_or_up == GateUpDim.GATE or (gate_or_up == GateUpDim.UP and mlp_params.skip_gate_proj):
                            _evict_gate_res_tile(
                                mlp_params=mlp_params,
                                constants=constants,
                                psum_bank=psum_list[psum_bank_idx],
                                proj_results_sbuf_list=proj_results_sbuf_list,
                                bxs_subtile=bxs_subtile,
                                int_tile=int_tile,
                                bias_sbuf=bias_sbuf,
                                static_scales_sbuf=None,  # static_scales_sbuf
                                weight_row_scales_sbuf=None,  # weight_row_scales_sbuf
                                hidden_scales_sbuf_list=None,  # hidden_scales_sbuf_list
                            )
                        else:
                            _evict_up_res_tile(
                                mlp_params=mlp_params,
                                constants=constants,
                                psum_bank=psum_list[psum_bank_idx],
                                proj_results_sbuf_list=proj_results_sbuf_list,
                                bxs_subtile=bxs_subtile,
                                int_tile=int_tile,
                                bias_sbuf=bias_sbuf,
                                bias_output_buffer_sbuf_list=bias_output_buffer_sbuf_list,
                                static_scales_sbuf=None,  # static_scales_sbuf
                                weight_row_scales_sbuf=None,  # weight_row_scales_sbuf
                                hidden_scales_sbuf_list=None,  # hidden_scales_sbuf_list
                            )
    if requires_bias_output_buffer:
        sbm.close_scope()  # up_projection


def _perform_doublerow_gate_up_projection(
    mlp_params: MLPParameters,
    tile_info: MLPCTEBasicTileInfo,
    constants: MLPCTEConstants,
    indices: MlpBxsIndices,
    gate_or_up: GateUpDim,
    source_tile_sbuf_list: list[nl.NkiTensor],
    weights_sbuf_list: list[nl.NkiTensor],
    bias_sbuf: nl.NkiTensor | None,
    static_scales_sbuf: nl.NkiTensor | None,
    weight_row_scales_sbuf: nl.NkiTensor | None,
    hidden_scales_sbuf_list: list[nl.NkiTensor] | None,
    proj_results_sbuf_list: list[nl.NkiTensor],
    sbm: SbufManager,
):
    """
    Perform quantized (ROW/STATIC) gate or up projection with double-row matmul optimization.

    Uses fp8 hidden and weight inputs with double-row perf mode (2 H tiles per matmul).
    Iterates over I DMA tiles (outer) and H double-row tiles (inner), accumulating in PSUM.
    Applies dequantization scales and activation/multiply during eviction.
    Each weight DMA covers several I tiles, one per PSUM bank the BxS subtiles leave free.
    """
    bxs_dim_tile = tile_info.bxs_dim_tile
    hidden_dim_tile = tile_info.src_proj_hidden_dim_tile
    int_dma_dim_tile = tile_info.src_proj_weights_int_dma_tile
    BXS_SUBTILE_SIZE = bxs_dim_tile.subtile_dim_info.tile_size
    H_TILE_SIZE = hidden_dim_tile.tile_size
    I_DMA_TILE_SIZE = int_dma_dim_tile.tile_size
    I_TILE_SIZE = int_dma_dim_tile.subtile_dim_info.tile_size
    INT_TILES_PER_DMA = int_dma_dim_tile.subtile_dim_info.tile_count

    weights_tensor_hbm = _get_src_proj_weights_tensor_hbm(mlp_params, gate_or_up)

    requires_bias_output_buffer = bias_sbuf is not None and gate_or_up == GateUpDim.UP and not mlp_params.skip_gate_proj
    if requires_bias_output_buffer:
        sbm.open_scope('up_projection')
        bias_output_buffer_sbuf_list = []
        allocate_intermediate_tensor_tile(
            mlp_params=mlp_params,
            tile_info=tile_info,
            constants=constants,
            indices=indices,
            name='up_proj_bias_output',
            dtype=constants.compute_data_type,
            intermediate_tensor_sbuf_list=bias_output_buffer_sbuf_list,
            alloc=sbm.alloc_stack,
        )
    else:
        bias_output_buffer_sbuf_list = None

    tensor_bxs_size = constants.get_bxs_size(mlp_params)
    bxs_tiles = TiledRange(tensor_bxs_size, bxs_dim_tile.tile_size)
    current_bxs_tile = bxs_tiles[indices.bxs_tile_idx]

    hidden_doublerow_tiles = TiledRange(mlp_params.hidden_size, 2 * H_TILE_SIZE)

    for int_dma_tile in TiledRange(mlp_params.intermediate_size, I_DMA_TILE_SIZE):  # up to 4 x 512 in I
        psum_list = []
        for psum_idx in range(NUM_HW_PSUM_BANKS):
            psum_name_prefix = f"{'gate' if gate_or_up == GateUpDim.GATE else 'up'}_proj_psum"
            psum_list.append(
                nl.ndarray(
                    (nl.tile_size.pmax, constants.psum_fmax),
                    dtype=constants.psum_accumulation_data_type,
                    buffer=nl.psum,
                    address=(0, psum_idx * PSUM_BANK_SIZE) if sbm else None,
                    name=indices.get_tensor_name(psum_name_prefix, f"intdma{int_dma_tile.index}__bank{psum_idx}"),
                )
            )

        for hidden_doublerow_tile in hidden_doublerow_tiles:  # 256 in H (double-row)
            perform_doublerow_matmul = hidden_doublerow_tile.size == 2 * H_TILE_SIZE
            weights_buffer_idx = _get_src_proj_weights_buffer_idx(
                int_dma_tile=int_dma_tile,
                hidden_tile=hidden_doublerow_tile,
                hidden_tile_count=len(hidden_doublerow_tiles),
                weights_buffer_count=len(weights_sbuf_list),
            )

            _load_doublerow_src_proj_weights_tile(
                constants=constants,
                weights_tensor_hbm=weights_tensor_hbm,
                weights_sbuf=weights_sbuf_list[weights_buffer_idx],
                hidden_doublerow_tile=hidden_doublerow_tile,
                int_dma_tile=int_dma_tile,
                hidden_tile_size=H_TILE_SIZE,
                int_dma_tile_size=I_DMA_TILE_SIZE,
            )

            for bxs_subtile in TiledRange(current_bxs_tile, BXS_SUBTILE_SIZE):  # 128 in BxS
                st_pattern = (
                    [[mlp_params.hidden_size, H_TILE_SIZE], [BXS_SUBTILE_SIZE, 2], [1, bxs_subtile.size]]
                    if perform_doublerow_matmul
                    else [[mlp_params.hidden_size, H_TILE_SIZE], [1, bxs_subtile.size]]
                )
                st_offset = hidden_doublerow_tile.index * 2 * BXS_SUBTILE_SIZE
                hidden_mm_in = source_tile_sbuf_list[bxs_subtile.index].ap(pattern=st_pattern, offset=st_offset)

                for int_tile in TiledRange(int_dma_tile, I_TILE_SIZE):  # 512 in I
                    psum_bank_idx = bxs_subtile.index * INT_TILES_PER_DMA + int_tile.index

                    moving_pattern = (
                        [[2 * I_DMA_TILE_SIZE, H_TILE_SIZE], [I_DMA_TILE_SIZE, 2], [1, int_tile.size]]
                        if perform_doublerow_matmul
                        else [[2 * I_DMA_TILE_SIZE, H_TILE_SIZE], [1, int_tile.size]]
                    )
                    weights_mm_in = weights_sbuf_list[weights_buffer_idx].ap(
                        pattern=moving_pattern, offset=int_tile.index * I_TILE_SIZE
                    )

                    nisa.nc_matmul(
                        dst=psum_list[psum_bank_idx][: bxs_subtile.size, : int_tile.size],
                        stationary=hidden_mm_in,
                        moving=weights_mm_in,
                        perf_mode=('double_row' if perform_doublerow_matmul else 'none'),
                    )

                    if hidden_doublerow_tile.index == len(hidden_doublerow_tiles) - 1:
                        if gate_or_up == GateUpDim.GATE or (gate_or_up == GateUpDim.UP and mlp_params.skip_gate_proj):
                            _evict_gate_res_tile(
                                mlp_params=mlp_params,
                                constants=constants,
                                psum_bank=psum_list[psum_bank_idx],
                                proj_results_sbuf_list=proj_results_sbuf_list,
                                bxs_subtile=bxs_subtile,
                                int_tile=int_tile,
                                bias_sbuf=bias_sbuf,
                                static_scales_sbuf=static_scales_sbuf,
                                weight_row_scales_sbuf=weight_row_scales_sbuf,
                                hidden_scales_sbuf_list=hidden_scales_sbuf_list,
                            )
                        else:
                            _evict_up_res_tile(
                                mlp_params=mlp_params,
                                constants=constants,
                                psum_bank=psum_list[psum_bank_idx],
                                proj_results_sbuf_list=proj_results_sbuf_list,
                                bxs_subtile=bxs_subtile,
                                int_tile=int_tile,
                                bias_sbuf=bias_sbuf,
                                bias_output_buffer_sbuf_list=bias_output_buffer_sbuf_list,
                                static_scales_sbuf=static_scales_sbuf,
                                weight_row_scales_sbuf=weight_row_scales_sbuf,
                                hidden_scales_sbuf_list=hidden_scales_sbuf_list,
                            )
    if requires_bias_output_buffer:
        sbm.close_scope()  # up_projection


def _dequantize_gate_up_res_tile(
    mlp_params: MLPParameters,
    constants: MLPCTEConstants,
    src_tile: nl.NkiTensor,
    dst_tile: nl.NkiTensor,
    bxs_subtile: TiledRangeIterator,
    int_tile: TiledRangeIterator,
    static_scales_sbuf: nl.NkiTensor | None,
    weight_row_scales_sbuf: nl.NkiTensor | None,
    hidden_scales_sbuf_list: list[nl.NkiTensor] | None,
):
    """Dequantize a gate/up projection tile, so that a bias can be added in real units."""
    if mlp_params.quant_params.is_quant_static():
        scale = static_scales_sbuf[: bxs_subtile.size, 0:1]
    else:
        nisa.tensor_tensor(
            dst=dst_tile,
            op=nl.multiply,
            data1=src_tile,
            data2=weight_row_scales_sbuf[: bxs_subtile.size, nl.ds(int_tile.start_offset, int_tile.size)],
        )
        src_tile = dst_tile
        scale = hidden_scales_sbuf_list[bxs_subtile.index][: bxs_subtile.size, 0:1]
    nisa.activation(
        dst=dst_tile,
        op=nl.copy,
        data=src_tile,
        scale=scale,
        bias=constants.bxs_dim_subtile_zero_bias_vector_sbuf[: bxs_subtile.size, 0:1],
    )


def _evict_gate_res_tile(
    mlp_params: MLPParameters,
    constants: MLPCTEConstants,
    psum_bank: nl.NkiTensor,
    proj_results_sbuf_list: list[nl.NkiTensor],
    bxs_subtile: TiledRangeIterator,
    int_tile: TiledRangeIterator,
    bias_sbuf: nl.NkiTensor | None,
    static_scales_sbuf: nl.NkiTensor | None,
    weight_row_scales_sbuf: nl.NkiTensor | None,
    hidden_scales_sbuf_list: list[nl.NkiTensor] | None,
):
    """
    Evict gate projection PSUM result to SBUF with dequantization and activation.

    Applies: dst = activation(dequant(psum) + bias). For non-quantized: activation(psum + bias).
    For STATIC quant: activation(psum * static_scale). For ROW quant: activation(psum * row_scale * hidden_scale).
    """
    bias_vector = constants.bxs_dim_subtile_zero_bias_vector_sbuf
    dst_tile = proj_results_sbuf_list[bxs_subtile.index][
        : bxs_subtile.size, nl.ds(int_tile.start_offset, int_tile.size)
    ]

    # Apply bias if necessary and evict to SBUF
    # Signal to downstream operations whether to read the projection result from SBUF or PSUM
    if bias_sbuf is not None:
        unbiased_tile = psum_bank[: bxs_subtile.size, : int_tile.size]
        if mlp_params.quant_params.is_quant():
            _dequantize_gate_up_res_tile(
                mlp_params=mlp_params,
                constants=constants,
                src_tile=unbiased_tile,
                dst_tile=dst_tile,
                bxs_subtile=bxs_subtile,
                int_tile=int_tile,
                static_scales_sbuf=static_scales_sbuf,
                weight_row_scales_sbuf=weight_row_scales_sbuf,
                hidden_scales_sbuf_list=hidden_scales_sbuf_list,
            )
            unbiased_tile = dst_tile
        nisa.tensor_tensor(
            dst=dst_tile,
            op=nl.add,
            data1=unbiased_tile,
            data2=bias_sbuf[: bxs_subtile.size, nl.ds(int_tile.start_offset, int_tile.size)],
        )
        proj_res = dst_tile
    else:
        proj_res = psum_bank[: bxs_subtile.size, : int_tile.size]

    if bias_sbuf is None and mlp_params.quant_params.is_quant_static():
        nisa.activation(
            dst=dst_tile,
            op=get_nl_act_fn_from_type(mlp_params.activation_fn),
            data=proj_res,
            scale=static_scales_sbuf[: bxs_subtile.size, 0:1],
            bias=bias_vector[: bxs_subtile.size, 0:1],
        )
    elif bias_sbuf is None and mlp_params.quant_params.is_quant_row():
        nisa.tensor_tensor(
            dst=dst_tile,
            op=nl.multiply,
            data1=proj_res,
            data2=weight_row_scales_sbuf[: bxs_subtile.size, nl.ds(int_tile.start_offset, int_tile.size)],
        )
        nisa.activation(
            dst=dst_tile,
            op=get_nl_act_fn_from_type(mlp_params.activation_fn),
            data=dst_tile,
            scale=hidden_scales_sbuf_list[bxs_subtile.index][: bxs_subtile.size, 0:1],
            bias=bias_vector[: bxs_subtile.size, 0:1],
        )
    else:  # no quant
        nisa.activation(
            dst=dst_tile,
            op=get_nl_act_fn_from_type(mlp_params.activation_fn),
            data=proj_res,
            bias=bias_vector[: bxs_subtile.size, 0:1],
        )


def _evict_up_res_tile(
    mlp_params: MLPParameters,
    constants: MLPCTEConstants,
    psum_bank: nl.NkiTensor,
    proj_results_sbuf_list: list[nl.NkiTensor],
    bxs_subtile: TiledRangeIterator,
    int_tile: TiledRangeIterator,
    bias_sbuf: nl.NkiTensor | None,
    bias_output_buffer_sbuf_list: list[nl.NkiTensor] | None,
    static_scales_sbuf: nl.NkiTensor | None,
    weight_row_scales_sbuf: nl.NkiTensor | None,
    hidden_scales_sbuf_list: list[nl.NkiTensor] | None,
):
    """
    Evict up projection PSUM result to SBUF with dequantization and elementwise multiply.

    When skip_gate_proj is True, applies activation directly (same as gate evict).
    Otherwise, multiplies the gate result (already in proj_results_sbuf_list) by the dequantized
    up PSUM: dst = gate_activated * dequant(up_psum).
    """
    bias_vector = constants.bxs_dim_subtile_zero_bias_vector_sbuf
    dst_tile = proj_results_sbuf_list[bxs_subtile.index][
        : bxs_subtile.size, nl.ds(int_tile.start_offset, int_tile.size)
    ]

    # Apply bias if necessary and evict to SBUF
    # Signal to downstream operations whether to read the projection result from SBUF or PSUM
    if bias_sbuf is not None:
        bias_buffer_tile = bias_output_buffer_sbuf_list[bxs_subtile.index][
            : bxs_subtile.size, nl.ds(int_tile.start_offset, int_tile.size)
        ]
        unbiased_tile = psum_bank[: bxs_subtile.size, : int_tile.size]
        if mlp_params.quant_params.is_quant():
            _dequantize_gate_up_res_tile(
                mlp_params=mlp_params,
                constants=constants,
                src_tile=unbiased_tile,
                dst_tile=bias_buffer_tile,
                bxs_subtile=bxs_subtile,
                int_tile=int_tile,
                static_scales_sbuf=static_scales_sbuf,
                weight_row_scales_sbuf=weight_row_scales_sbuf,
                hidden_scales_sbuf_list=hidden_scales_sbuf_list,
            )
            unbiased_tile = bias_buffer_tile
        nisa.tensor_tensor(
            dst=bias_buffer_tile,
            op=nl.add,
            data1=unbiased_tile,
            data2=bias_sbuf[: bxs_subtile.size, nl.ds(int_tile.start_offset, int_tile.size)],
        )
        proj_res = bias_buffer_tile
    else:
        proj_res = psum_bank[: bxs_subtile.size, : int_tile.size]

    # elementwise multiply gate result
    nisa.tensor_tensor(
        dst=dst_tile,
        data1=dst_tile,
        data2=proj_res,
        op=nl.multiply,
    )

    # dequantize
    if bias_sbuf is None and mlp_params.quant_params.is_quant_static():
        nisa.activation(
            dst=dst_tile,
            op=nl.copy,
            data=dst_tile,
            scale=static_scales_sbuf[: bxs_subtile.size, 0:1],
            bias=bias_vector[: bxs_subtile.size, 0:1],
        )
    elif bias_sbuf is None and mlp_params.quant_params.is_quant_row():
        nisa.tensor_tensor(
            dst=dst_tile,
            op=nl.multiply,
            data1=dst_tile,
            data2=weight_row_scales_sbuf[: bxs_subtile.size, nl.ds(int_tile.start_offset, int_tile.size)],
        )
        nisa.activation(
            dst=dst_tile,
            op=nl.copy,
            data=dst_tile,
            scale=hidden_scales_sbuf_list[bxs_subtile.index][: bxs_subtile.size, 0:1],
            bias=bias_vector[: bxs_subtile.size, 0:1],
        )


def perform_gate_up_projection(
    mlp_params: MLPParameters,
    tile_info: MLPCTEBasicTileInfo,
    constants: MLPCTEConstants,
    indices: MlpBxsIndices,
    gate_or_up: GateUpDim,
    source_tile_sbuf_list: list[nl.NkiTensor],
    weights_sbuf_list: list[nl.NkiTensor],
    bias_sbuf: nl.NkiTensor | None,
    static_scales_sbuf: nl.NkiTensor | None,
    weight_row_scales_sbuf: nl.NkiTensor | None,
    hidden_scales_sbuf_list: list[nl.NkiTensor] | None,
    proj_results_sbuf_list: list[nl.NkiTensor],
    sbm: SbufManager,
):
    """
    Perform a single gate or up source projection [BxS, H] -> [BxS, I] with activation and elementwise multiply.

    Public entry point of ``_perform_gate_up_projection``.
    """
    return _perform_gate_up_projection(
        mlp_params=mlp_params,
        tile_info=tile_info,
        constants=constants,
        indices=indices,
        gate_or_up=gate_or_up,
        source_tile_sbuf_list=source_tile_sbuf_list,
        weights_sbuf_list=weights_sbuf_list,
        bias_sbuf=bias_sbuf,
        static_scales_sbuf=static_scales_sbuf,
        weight_row_scales_sbuf=weight_row_scales_sbuf,
        hidden_scales_sbuf_list=hidden_scales_sbuf_list,
        proj_results_sbuf_list=proj_results_sbuf_list,
        sbm=sbm,
    )
