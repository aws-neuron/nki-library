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

"""MLP CTE basic transpose operations for non-MX quantization types."""

import nki.isa as nisa
import nki.language as nl

from ....utils.allocator import SbufManager
from ....utils.kernel_assert import kernel_assert
from ....utils.kernel_helpers import NUM_HW_PSUM_BANKS, PSUM_BANK_SIZE, get_ceil_quotient
from ....utils.tile_info import TiledDimInfo
from ....utils.tiled_range import TiledRange
from ...mlp_parameters import MLPParameters, mlpp_has_quantized_weights
from ..mlp_cte_constants import MlpBxsIndices, MLPCTEConstants
from .mlp_cte_basic_tile_info import MLPCTEBasicTileInfo


def transpose_source_tensor_tile(
    mlp_params: MLPParameters,
    tile_info: MLPCTEBasicTileInfo,
    constants: MLPCTEConstants,
    indices: MlpBxsIndices,
    source_tile_sbuf_list: list[nl.NkiTensor],
    scale_sbuf: nl.NkiTensor | None,
    bias_sbuf: nl.NkiTensor | None,
    output_tile_sbuf_list: list[nl.NkiTensor],
    sbm: SbufManager | None = None,
):
    """
    Transpose one BxS tile of the source tensor from [BxS, H] to [H, BxS] through PSUM.

    Scale and bias are applied while copying the result out of PSUM when they are provided.

    Args:
        mlp_params (MLPParameters): MLP configuration parameters.
        tile_info (MLPCTEBasicTileInfo): Tiling information for the computation.
        constants (MLPCTEConstants): MLP CTE constants configuration.
        indices (MlpBxsIndices): Batch, program and BxS tile indices of the current tile.
        source_tile_sbuf_list (list[nl.NkiTensor]): Source tiles in SBUF, one per BxS subtile, with BxS on the partition dimension and hidden_size in dim 1.
        scale_sbuf (nl.NkiTensor | None): Optional per-hidden-element scale in SBUF. When given, the transposed values are multiplied by it.
        bias_sbuf (nl.NkiTensor | None): Optional per-hidden-element bias in SBUF. When given, it is added to the transposed values.
        output_tile_sbuf_list (list[nl.NkiTensor]): Destination tiles in SBUF, one per BxS subtile, with the hidden dimension on the partition dimension.
        sbm (SbufManager | None): SBUF manager. When given, the PSUM bank tensors are allocated at fixed bank addresses. Defaults to None.

    Returns:
        None. The transposed tile is written into output_tile_sbuf_list.

    Notes:
        When scale_sbuf or bias_sbuf is given, its shape[0] and the hidden subtile size must both equal nl.tile_size.pmax (kernel_assert).
    """
    apply_scale = scale_sbuf != None
    apply_bias = bias_sbuf != None

    bxs_dim_tile = tile_info.bxs_dim_tile
    hidden_dim_tile = tile_info.xpose_hidden_dim_tile
    BXS_SUBTILE_COUNT = bxs_dim_tile.subtile_dim_info.tile_count
    H_SUBTILE_SIZE = hidden_dim_tile.subtile_dim_info.tile_size

    psum_tile_info = TiledDimInfo.build(nl.tile_size.psum_bank_fmax, H_SUBTILE_SIZE)

    # 1-byte dtype PE transpose requires a step size of 2
    psum_step_size = 2 if mlpp_has_quantized_weights(mlp_params) else 1

    tensor_bxs_size = constants.get_bxs_size(mlp_params)

    if apply_scale or apply_bias:
        if apply_scale:  # pragma: no branch - apply_bias implies apply_scale (LayerNorm weights), false arc dead
            kernel_assert(
                (scale_sbuf.shape[0] == nl.tile_size.pmax) and (H_SUBTILE_SIZE == nl.tile_size.pmax),
                f"Scale tile must equal the hidden dimension subtile size and they must equal PMAX ({scale_sbuf.shape[0]=}, {H_SUBTILE_SIZE=})",
            )
        if apply_bias:
            kernel_assert(
                (bias_sbuf.shape[0] == nl.tile_size.pmax) and (H_SUBTILE_SIZE == nl.tile_size.pmax),
                f"Bias tile must equal the hidden dimension subtile size and they must equal PMAX ({bias_sbuf.shape[0]=}, {H_SUBTILE_SIZE=})",
            )

    res_psum_list = []
    for bank in range(NUM_HW_PSUM_BANKS):
        res_psum_list.append(
            nl.ndarray(
                (
                    H_SUBTILE_SIZE,
                    psum_tile_info.tile_count,
                    psum_tile_info.tile_size,
                    psum_step_size,
                ),
                dtype=constants.xpose_data_type,
                buffer=nl.psum,
                address=(0, bank * PSUM_BANK_SIZE) if sbm else None,
                name=indices.get_tensor_name("src_transpose_res_psum", f"bank{bank}"),
            )
        )

    for bxs_subtile_idx in range(BXS_SUBTILE_COUNT):
        bxs_start = bxs_dim_tile.get_subtile_start(indices.bxs_tile_idx, bxs_subtile_idx)
        bxs_subtile_rest = tensor_bxs_size - bxs_start

        if bxs_subtile_rest <= 0:
            continue

        for hidden_tile_idx in range(hidden_dim_tile.tile_count):
            hidden_tile_rest = mlp_params.hidden_size - (hidden_tile_idx * hidden_dim_tile.tile_size)
            if hidden_tile_rest > 0:  # pragma: no branch - tile index < tile_count implies remainder>0, false arc dead
                psum_bank = (bxs_subtile_idx * hidden_dim_tile.tile_count + hidden_tile_idx) % NUM_HW_PSUM_BANKS

                _perform_hidden_transpose(
                    mlp_params=mlp_params,
                    tile_info=tile_info,
                    constants=constants,
                    tensor_bxs_size=tensor_bxs_size,
                    bxs_tile_idx=indices.bxs_tile_idx,
                    bxs_subtile_idx=bxs_subtile_idx,
                    hidden_tile_idx=hidden_tile_idx,
                    psum_step_size=psum_step_size,
                    source_tile_sbuf=source_tile_sbuf_list[bxs_subtile_idx],
                    res_psum_tensor=res_psum_list[psum_bank],
                    psum_tile_info=psum_tile_info,
                )

                _apply_scale_bias_if_necessary(
                    apply_scale=apply_scale,
                    apply_bias=apply_bias,
                    tile_info=tile_info,
                    tensor_bxs_size=tensor_bxs_size,
                    bxs_tile_idx=indices.bxs_tile_idx,
                    bxs_subtile_idx=bxs_subtile_idx,
                    hidden_tile_idx=hidden_tile_idx,
                    hidden_tile_rest=hidden_tile_rest,
                    psum_step_size=psum_step_size,
                    res_psum_tensor=res_psum_list[psum_bank],
                    output_tile_sbuf=output_tile_sbuf_list[bxs_subtile_idx],
                    scale_sbuf=scale_sbuf,
                    bias_sbuf=bias_sbuf,
                )


def transpose_intermediate_tensor_tile(
    mlp_params: MLPParameters,
    tile_info: MLPCTEBasicTileInfo,
    constants: MLPCTEConstants,
    indices: MlpBxsIndices,
    int_tile_sbuf_list: list[nl.NkiTensor],
    output_tile_sbuf_list: list[nl.NkiTensor],
    sbm: SbufManager,
):
    """
    Transpose one BxS tile of the intermediate tensor from [BxS, I] to [I, BxS] through PSUM.

    Args:
        mlp_params (MLPParameters): MLP configuration parameters.
        tile_info (MLPCTEBasicTileInfo): Tiling information for the computation.
        constants (MLPCTEConstants): MLP CTE constants configuration.
        indices (MlpBxsIndices): Batch, program and BxS tile indices of the current tile.
        int_tile_sbuf_list (list[nl.NkiTensor]): Intermediate tiles in SBUF, one per BxS subtile, with BxS on the partition dimension and intermediate_size in dim 1.
        output_tile_sbuf_list (list[nl.NkiTensor]): Destination tiles in SBUF, one per BxS subtile. Dim 1 is viewed as [int_dim_tile.tile_count, I_SUBTILE_COUNT, BXS_SUBTILE_SIZE].
        sbm (SbufManager): SBUF manager. When truthy, the PSUM bank tensors are allocated at fixed bank addresses.

    Returns:
        None. The transposed tile is written into output_tile_sbuf_list.

    Notes:
        With row or static quantization, each group of more than I_SUBTILE_SIZE intermediate rows (groups are up to 2*I_SUBTILE_SIZE rows) must have an even size (kernel_assert in the helper).
    """
    bxs_dim_tile = tile_info.bxs_dim_tile
    intermediate_dim_tile = tile_info.xpose_intermediate_dim_tile
    BXS_SUBTILE_COUNT = bxs_dim_tile.subtile_dim_info.tile_count
    I_SUBTILE_SIZE = intermediate_dim_tile.subtile_dim_info.tile_size

    psum_tile_info = TiledDimInfo.build(nl.tile_size.psum_bank_fmax, I_SUBTILE_SIZE)

    # 1-byte dtype PE transpose requires a step size of 2
    psum_step_size = 2 if mlpp_has_quantized_weights(mlp_params) else 1

    tensor_bxs_size = constants.get_bxs_size(mlp_params)

    res_psum_list = []
    for bank in range(NUM_HW_PSUM_BANKS):
        psum_tensor = nl.ndarray(
            (
                I_SUBTILE_SIZE,
                psum_tile_info.tile_count,
                psum_tile_info.tile_size,
                psum_step_size,
            ),
            dtype=constants.xpose_data_type,
            buffer=nl.psum,
            address=(0, bank * PSUM_BANK_SIZE) if sbm else None,
            name=indices.get_tensor_name("int_transpose_res_psum", f"bank{bank}"),
        )
        res_psum_list.append(psum_tensor)

    for bxs_subtile_idx in range(BXS_SUBTILE_COUNT):
        bxs_start = bxs_dim_tile.get_subtile_start(indices.bxs_tile_idx, bxs_subtile_idx)
        bxs_subtile_rest = tensor_bxs_size - bxs_start

        if bxs_subtile_rest > 0:
            for intermediate_tile_idx in range(intermediate_dim_tile.tile_count):
                intermediate_tile_rest = mlp_params.intermediate_size - (
                    intermediate_tile_idx * intermediate_dim_tile.tile_size
                )

                if (
                    intermediate_tile_rest > 0
                ):  # pragma: no branch - tile index < tile_count implies remainder>0, false arc dead
                    psum_bank = (
                        bxs_subtile_idx * intermediate_dim_tile.tile_count + intermediate_tile_idx
                    ) % NUM_HW_PSUM_BANKS

                    _perform_intermediate_transpose(
                        mlp_params=mlp_params,
                        tile_info=tile_info,
                        constants=constants,
                        int_tile_idx=intermediate_tile_idx,
                        int_tile_rest=intermediate_tile_rest,
                        bxs_subtile_rest=bxs_subtile_rest,
                        psum_step_size=psum_step_size,
                        intermediate_tile_sbuf=int_tile_sbuf_list[bxs_subtile_idx],
                        res_psum_tensor=res_psum_list[psum_bank],
                        psum_tile_info=psum_tile_info,
                    )

                    _copy_intermediate_transpose_result(
                        tile_info=tile_info,
                        tensor_bxs_size=tensor_bxs_size,
                        bxs_tile_idx=indices.bxs_tile_idx,
                        bxs_subtile_idx=bxs_subtile_idx,
                        int_tile_idx=intermediate_tile_idx,
                        int_tile_rest=intermediate_tile_rest,
                        psum_step_size=psum_step_size,
                        res_psum_tensor=res_psum_list[psum_bank],
                        output_tile_sbuf=output_tile_sbuf_list[bxs_subtile_idx],
                    )


def _perform_hidden_transpose(
    mlp_params: MLPParameters,
    tile_info: MLPCTEBasicTileInfo,
    constants: MLPCTEConstants,
    tensor_bxs_size: int,
    bxs_tile_idx: int,
    bxs_subtile_idx: int,
    hidden_tile_idx: int,
    psum_step_size: int,
    source_tile_sbuf: nl.NkiTensor,
    res_psum_tensor: nl.NkiTensor,
    psum_tile_info: TiledDimInfo,
):
    bxs_dim_tile = tile_info.bxs_dim_tile
    hidden_dim_tile = tile_info.xpose_hidden_dim_tile
    BXS_SUBTILE_SIZE = bxs_dim_tile.subtile_dim_info.tile_size
    H_SUBTILE_COUNT = hidden_dim_tile.subtile_dim_info.tile_count
    H_SUBTILE_SIZE = hidden_dim_tile.subtile_dim_info.tile_size

    hidden_tile_rest = mlp_params.hidden_size - (hidden_tile_idx * hidden_dim_tile.tile_size)

    for hidden_subtile_idx in range(H_SUBTILE_COUNT):
        hidden_subtile_tile_rest = hidden_tile_rest - (hidden_subtile_idx * H_SUBTILE_SIZE)
        if hidden_subtile_tile_rest > 0:
            bxs_subtile_bound = bxs_dim_tile.get_subtile_bound(bxs_tile_idx, bxs_subtile_idx)
            hidden_subtile_bound = min(hidden_subtile_tile_rest, H_SUBTILE_SIZE)

            nisa.nc_transpose(
                dst=res_psum_tensor.ap(
                    [
                        [psum_tile_info.tile_count * psum_tile_info.tile_size * psum_step_size, hidden_subtile_bound],
                        [1, 1],
                        [psum_step_size, bxs_subtile_bound],
                    ],
                    offset=hidden_subtile_idx * H_SUBTILE_SIZE * psum_step_size,
                ),
                data=source_tile_sbuf[
                    0:bxs_subtile_bound,
                    hidden_dim_tile.get_subtile_indices(hidden_tile_idx, hidden_subtile_idx, hidden_subtile_bound),
                ],
            )


def _apply_scale_bias_if_necessary(
    apply_scale: bool,
    apply_bias: bool,
    tile_info: MLPCTEBasicTileInfo,
    tensor_bxs_size: int,
    bxs_tile_idx: int,
    bxs_subtile_idx: int,
    hidden_tile_idx: int,
    hidden_tile_rest: int,
    psum_step_size: int,
    res_psum_tensor: nl.NkiTensor,
    output_tile_sbuf: nl.NkiTensor,
    scale_sbuf: nl.NkiTensor | None,
    bias_sbuf: nl.NkiTensor | None,
):
    bxs_dim_tile = tile_info.bxs_dim_tile
    hidden_dim_tile = tile_info.xpose_hidden_dim_tile
    BXS_SUBTILE_SIZE = bxs_dim_tile.subtile_dim_info.tile_size
    H_SUBTILE_COUNT = hidden_dim_tile.subtile_dim_info.tile_count
    H_SUBTILE_SIZE = hidden_dim_tile.subtile_dim_info.tile_size

    if apply_scale or apply_bias:
        op0 = nl.multiply if apply_scale else nl.add
        operand0 = scale_sbuf if apply_scale else bias_sbuf
        op1 = nl.add if apply_scale and apply_bias else None
        operand1 = bias_sbuf if apply_scale and apply_bias else None

        for hidden_subtile_idx in range(H_SUBTILE_COUNT):
            hidden_subtile_tile_rest = hidden_tile_rest - (hidden_subtile_idx * H_SUBTILE_SIZE)
            if hidden_subtile_tile_rest > 0:
                hidden_subtile_bound = min(hidden_subtile_tile_rest, H_SUBTILE_SIZE)
                bxs_subtile_bound = bxs_dim_tile.get_subtile_bound(bxs_tile_idx, bxs_subtile_idx)

                nisa.tensor_scalar(
                    dst=output_tile_sbuf[
                        :hidden_subtile_bound,
                        hidden_dim_tile.get_subtile_indices(hidden_tile_idx, hidden_subtile_idx, bxs_subtile_bound),
                    ],
                    data=res_psum_tensor[:hidden_subtile_bound, hidden_subtile_idx, :bxs_subtile_bound, 0],
                    op0=op0,
                    operand0=operand0[
                        : operand0.shape[0],
                        nl.ds(hidden_tile_idx * H_SUBTILE_COUNT + hidden_subtile_idx, 1),
                    ],
                    op1=op1,
                    operand1=(
                        operand1[
                            : operand1.shape[0],
                            nl.ds(hidden_tile_idx * H_SUBTILE_COUNT + hidden_subtile_idx, 1),
                        ]
                        if operand1 != None
                        else None
                    ),
                    engine=nisa.vector_engine if hidden_tile_idx % 2 == 0 else nisa.scalar_engine,
                )
    else:
        hidden_subtile_bound = min(hidden_tile_rest, hidden_dim_tile.tile_size)
        res_psum_view = res_psum_tensor.reshape((nl.tile_size.pmax, nl.tile_size.psum_bank_fmax, psum_step_size))

        nisa.tensor_copy(
            dst=output_tile_sbuf.ap(
                [
                    [output_tile_sbuf.shape[1], BXS_SUBTILE_SIZE],
                    [1, hidden_subtile_bound],
                ],
                offset=hidden_tile_idx * hidden_dim_tile.tile_size,
            ),
            src=res_psum_view[:BXS_SUBTILE_SIZE, :hidden_subtile_bound, 0],
            engine=nisa.vector_engine if hidden_tile_idx % 2 == 0 else nisa.scalar_engine,
        )


def _perform_intermediate_transpose(
    mlp_params: MLPParameters,
    tile_info: MLPCTEBasicTileInfo,
    constants: MLPCTEConstants,
    int_tile_idx: int,
    int_tile_rest: int,
    bxs_subtile_rest: int,
    psum_step_size: int,
    intermediate_tile_sbuf: nl.NkiTensor,
    res_psum_tensor: nl.NkiTensor,
    psum_tile_info: TiledDimInfo,
):
    bxs_dim_tile = tile_info.bxs_dim_tile
    int_dim_tile = tile_info.xpose_intermediate_dim_tile
    BXS_SUBTILE_SIZE = bxs_dim_tile.subtile_dim_info.tile_size
    I_SUBTILE_SIZE = int_dim_tile.subtile_dim_info.tile_size

    bxs_subtile_bound = min(bxs_subtile_rest, BXS_SUBTILE_SIZE)
    int_tile_bound = min(int_tile_rest, int_dim_tile.tile_size)

    # Each block of rows is transposed into its own I_SUBTILE_SIZE-wide column block, so a down
    # projection matmul can only contract rows that share a block. The quantized down projection
    # contracts 2 * I_SUBTILE_SIZE rows in one double_row matmul, which requires two equally sized
    # row groups, so those rows are split into two equal blocks instead of a full block plus a
    # remainder. A trailing group that already fits on the partitions is contracted by a plain
    # matmul and stays a single block.
    if mlp_params.quant_params.is_quant_row() or mlp_params.quant_params.is_quant_static():
        int_blocks = []
        for int_group in TiledRange(int_tile_bound, 2 * I_SUBTILE_SIZE):
            block_count = 2 if int_group.size > I_SUBTILE_SIZE else 1
            kernel_assert(
                int_group.size % block_count == 0,
                f'Intermediate size per core must be even for the double row down projection, got {int_group.size}',
            )
            block_size = int_group.size // block_count
            int_blocks += [(int_group.start_offset + i * block_size, block_size) for i in range(block_count)]
    else:
        int_blocks = [
            (intermediate_subtile.start_offset, intermediate_subtile.size)
            for intermediate_subtile in TiledRange(int_tile_bound, I_SUBTILE_SIZE)
        ]

    for block_idx, (block_start, block_size) in enumerate(int_blocks):
        nisa.nc_transpose(
            dst=res_psum_tensor.ap(
                pattern=[
                    [psum_tile_info.tile_count * psum_tile_info.tile_size * psum_step_size, block_size],
                    [1, 1],
                    [psum_step_size, bxs_subtile_bound],
                ],
                offset=block_idx * I_SUBTILE_SIZE * psum_step_size,
            ),
            data=intermediate_tile_sbuf[
                :bxs_subtile_bound,
                nl.ds(int_tile_idx * int_dim_tile.tile_size + block_start, block_size),
            ],
        )


def _copy_intermediate_transpose_result(
    tile_info: MLPCTEBasicTileInfo,
    tensor_bxs_size: int,
    bxs_tile_idx: int,
    bxs_subtile_idx: int,
    int_tile_idx: int,
    int_tile_rest: int,
    psum_step_size: int,
    res_psum_tensor: nl.NkiTensor,
    output_tile_sbuf: nl.NkiTensor,
):
    bxs_dim_tile = tile_info.bxs_dim_tile
    int_dim_tile = tile_info.xpose_intermediate_dim_tile
    BXS_SUBTILE_SIZE = bxs_dim_tile.subtile_dim_info.tile_size
    I_SUBTILE_COUNT = int_dim_tile.subtile_dim_info.tile_count
    I_SUBTILE_SIZE = int_dim_tile.subtile_dim_info.tile_size

    actual_int_tile = min(int_tile_rest, int_dim_tile.tile_size)
    actual_int_tiles = get_ceil_quotient(actual_int_tile, I_SUBTILE_SIZE)
    bxs_subtile_bound = bxs_dim_tile.get_subtile_bound(bxs_tile_idx, bxs_subtile_idx)
    int_subtile_bound = min(int_tile_rest, I_SUBTILE_SIZE)

    res_psum_view = res_psum_tensor.reshape((BXS_SUBTILE_SIZE, I_SUBTILE_COUNT * I_SUBTILE_SIZE, psum_step_size))

    nisa.tensor_copy(
        dst=output_tile_sbuf.reshape_dim(1, (int_dim_tile.tile_count, I_SUBTILE_COUNT, BXS_SUBTILE_SIZE))[
            0:int_subtile_bound,
            int_tile_idx,
            0:actual_int_tiles,
            0:bxs_subtile_bound,
        ],
        src=res_psum_view.reshape_dim(1, (I_SUBTILE_COUNT, BXS_SUBTILE_SIZE))[
            0:int_subtile_bound,
            0:actual_int_tiles,
            0:bxs_subtile_bound,
            0,
        ],
        engine=nisa.vector_engine,
    )
