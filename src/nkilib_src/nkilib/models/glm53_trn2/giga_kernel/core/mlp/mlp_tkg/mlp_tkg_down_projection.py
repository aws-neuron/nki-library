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

"""Column-tiled Down projection sub-kernels for the bf16 decode MLP."""

import nki.isa as nisa
import nki.language as nl

from ...utils.allocator import SbufManager, unique_tensor_name
from ...utils.interleave_copy import interleave_copy
from ...utils.kernel_helpers import div_ceil
from ...utils.tiled_range import TiledRange
from ..mlp_parameters import MLPParameters
from .mlp_tkg_constants import (
    MLPTKGConstants,
    MLPTKGConstantsDimensionSizes,
    MLPTKGConstantsDownTileCounts,
    MLPTKGConstantsGateUpTileCounts,
)

_DGE_MODE_NONE = 3  # Use STATIC DMA mode


def down_projection(
    hidden: nl.NkiTensor,
    weight: nl.NkiTensor,
    output_tile: nl.NkiTensor,
    weight_tiles: list[nl.NkiTensor],
    dims: MLPTKGConstantsDimensionSizes,
    tiles: MLPTKGConstantsDownTileCounts,
    sbm: SbufManager,
) -> None:
    """
    Performs a single Down projection shard on the H, written to ``output_tile``.

    All weight inputs are pre-sharded NkiTensor instances — callers handle LNC/shard slicing.

    Computes: Hidden[I, T] @ Weight[I, H_per_shard] → [T, H_per_shard]
    - Hidden is the stationary tensor, Weight is the moving tensor.

    Tiled computation:
    H/512 * [ I/128 * (Hidden[128, T] @ Weight[128, 512]) ]

    Tile Load:
    Weight tiles are loaded [128, HTile] (128 rows of I) at a time for efficient memory access:
    H/HTile * [ HTile/512 * [ I/128 * (Hidden[128, T] @ Weight[128, 512]) ] ]

    Column Tiling:
    The hidden tile [128, T] uses only T of the PE array's 128 columns, so consecutive 512-wide
    H tiles run in four disjoint 32-column bands (``column_tiling_factor``) of one PSUM bank:
    H/HTile * HTile/column_tiling_factor(parallel execution) * column_tile/512 * [ I/128 * (Hidden[128, T] @ Weight[128, 512]) ]

    Args:
        hidden (nl.NkiTensor): [I0, I1, T] — hidden activations in SBUF
        weight (NkiTensor): [I, H_per_shard] — pre-sharded weight matrix
        output_tile (nl.NkiTensor): [T, H_per_shard] — output buffer in SBUF
    """

    # ---------- Configuration and Dimension Setup ----------
    I0, I1, T = hidden.shape
    I = weight.shape[0]
    H = dims.H_per_shard
    num_Itiles = div_ceil(I, I0)

    weight_base_idx = tiles.weight_base_idx

    # ---------- Compute matmul  ----------
    num_required_psums_per_HTile = div_ceil(tiles.HTile, dims._psum_fmax)
    num_required_psum_after_column_tiling = div_ceil(num_required_psums_per_HTile, dims.column_tiling_factor)

    # Total PSUM banks divided by PSUMs needed per HTile
    num_available_psum_group = dims._psum_bmax // num_required_psum_after_column_tiling

    for hidden_tiles in TiledRange(H, tiles.HTile):
        h_offset = hidden_tiles.start_offset

        # Allocate PSUM
        psum_offset = (hidden_tiles.index % num_available_psum_group) * num_required_psum_after_column_tiling
        result_psums = []
        for psum_idx in range(num_required_psum_after_column_tiling):
            result_psum = nl.ndarray(
                shape=(dims._pmax, dims._psum_fmax),
                dtype=nl.float32,
                name=unique_tensor_name(
                    f"down_psum_{sbm.get_name_prefix()}_{hidden_tiles.index}_{psum_offset + psum_idx}"
                ),
                buffer=nl.psum,
                address=(0, (psum_offset + psum_idx) * dims._psum_fmax * 4),
            )
            result_psums.append(result_psum)

        for i_tile in TiledRange(I, I0):
            weight_idx = (weight_base_idx + hidden_tiles.index * num_Itiles + i_tile.index) % tiles.num_allocated_w_tile

            hidden_sb_tile_slice = hidden.slice(dim=0, start=0, end=i_tile.size).slice(
                dim=1, start=i_tile.index, end=i_tile.index + 1
            )
            weight_sb_tile_slice = (
                weight_tiles[weight_idx]
                .slice(dim=0, start=0, end=i_tile.size)
                .slice(dim=1, start=0, end=hidden_tiles.size)
            )

            # Load weight [I0, HTile] from HBM into SBUF tile
            weight_view = weight.slice(dim=0, start=i_tile.start_offset, end=i_tile.end_offset).slice(
                dim=1, start=h_offset, end=h_offset + hidden_tiles.size
            )
            nisa.dma_copy(
                dst=weight_sb_tile_slice,
                src=weight_view,
                dge_mode=_DGE_MODE_NONE,
            )

            # Matmul with column tiling: distribute tiles across columns and PSUM banks
            for compute_tile in TiledRange(hidden_tiles.size, dims._psum_fmax):
                psum_bank_index, column_tile_index = divmod(compute_tile.index, dims.column_tiling_factor)
                nisa.nc_matmul(
                    dst=result_psums[psum_bank_index][
                        nl.ds(dims.column_tiling_dim * column_tile_index, T),
                        0 : compute_tile.size,
                    ],
                    stationary=hidden_sb_tile_slice,
                    moving=weight_sb_tile_slice.slice(
                        dim=1, start=compute_tile.start_offset, end=compute_tile.end_offset
                    ),
                    tile_position=(0, dims.column_tiling_dim * column_tile_index),
                    tile_size=(I0, dims.column_tiling_dim),
                )

        # ---------- Copy PSUM output to SBUF, alternating the Scalar and Vector engines ----------
        for compute_tile in TiledRange(hidden_tiles.size, dims._psum_fmax):
            psum_bank_index, column_tile_index = divmod(compute_tile.index, dims.column_tiling_factor)
            dst_offset = h_offset + compute_tile.index * dims._psum_fmax
            interleave_copy(
                index=column_tile_index,
                dst=output_tile.slice(dim=1, start=dst_offset, end=dst_offset + compute_tile.size),
                src=result_psums[psum_bank_index][
                    nl.ds(dims.column_tiling_dim * column_tile_index, T),
                    0 : compute_tile.size,
                ],
            )


def process_down_projection(
    hidden: nl.NkiTensor,
    output: nl.NkiTensor,
    params: MLPParameters,
    dims: MLPTKGConstantsDimensionSizes,
    gate_tile_info: MLPTKGConstantsGateUpTileCounts,
    sbm: SbufManager,
) -> None:
    """
    Performs the Down projection for MLP (T = BxS) into this program's H shard, written to ``output``.
    Expected hidden tensor shape is [128(I0), I/128, T],
    with a remainder tile shape of [res_I, I/128, T] if I is not a multiple of 128.

    hidden[128, T] @ down_weight[128, H_per_shard] → [T, H_per_shard], column-tiled (``down_projection``).

    Based on experiments, Static DMA provides better performance, so weight loads use Static DMA.
    """
    down_w = params.down_proj_weights_tensor
    down_w_view = down_w.slice(dim=1, start=dims.H1_offset * dims.H0, end=dims.H1_offset * dims.H0 + dims.H_per_shard)

    # ---------------- Allocate Weight Tiles ----------------
    tiles = MLPTKGConstants.calculate_down_tiles(params, dims, gate_tile_info, sbm)

    weight_tiles = []
    for w_tile_idx in range(tiles.num_allocated_w_tile):
        weight_tile = sbm.alloc_stack(
            (dims.I0, tiles.HTile),
            name=f"down_w_tile_{w_tile_idx}",
            dtype=down_w.dtype,
            buffer=nl.sbuf,
        )
        weight_tiles.append(weight_tile)

    # ---------------- Down Projection ----------------
    down_projection(
        hidden=hidden,
        weight=down_w_view,
        output_tile=output,
        weight_tiles=weight_tiles,
        dims=dims,
        tiles=tiles,
        sbm=sbm,
    )
