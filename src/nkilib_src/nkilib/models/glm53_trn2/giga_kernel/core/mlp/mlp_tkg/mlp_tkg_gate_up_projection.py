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

"""Column-tiled Gate and Up projection sub-kernels for the bf16 decode MLP."""

import nki.isa as nisa
import nki.language as nl

from ...utils.allocator import SbufManager, unique_tensor_name
from ...utils.kernel_assert import kernel_assert
from ...utils.kernel_helpers import div_ceil
from ...utils.tiled_range import TiledRange
from ..mlp_parameters import MLPParameters
from .mlp_tkg_constants import (
    MLPTKGConstants,
    MLPTKGConstantsDimensionSizes,
    MLPTKGConstantsGateUpTileCounts,
)

_DGE_MODE_NONE = 3  # Use STATIC DMA mode

_HIDDEN_H1_DIM = 2
"""H1 axis of the RMS norm's [H0, T, H1_shard] output."""


def gate_up_projection(
    hidden: nl.NkiTensor,
    weight: nl.NkiTensor,
    output_tile: nl.NkiTensor,
    weight_tiles: list[nl.NkiTensor],
    dims: MLPTKGConstantsDimensionSizes,
    tiles: MLPTKGConstantsGateUpTileCounts,
    op_name: str,
    sbm: SbufManager,
):
    """
    Performs a single Gate or Up projection shard on the H.

    All inputs are pre-sharded NkiTensor instances — callers handle LNC/shard slicing.

    Computes: Hidden[H, T] @ Weight[H, I] → [T, I]
    - Hidden is the stationary tensor, Weight is the moving tensor.

    Tiled computation:
    H/128 * [ I/512 * (Hidden[128, T] @ Weight[128, 512]) ]

    Tile Load:
    Weight tiles are loaded [HTile, I] at a time for efficient memory access:
    H/HTile * [ HTile/128 * [ I/512 * (Hidden[128, T] @ Weight[128, 512]) ] ]

    Column Tiling:
    The hidden tile [128, T] uses only T of the PE array's 128 columns, so four 32-column tiles
    (column_tiling_factor) of H run in parallel in disjoint column bands and are summed
    when PSUM is drained:
    H/HTile * HTile/column_tiling_factor(parallel execution) * column_tile/128 * [ I/512 * (Hidden[128, T] @ Weight[128, 512]) ]

    Intermediate projection tensors are fp32.

    Args:
        hidden (NkiTensor): [H0, T, H1_shard] — pre-sharded hidden activations
        weight (NkiTensor): [H_per_shard, I_shard] — pre-sharded weight matrix
        output_tile (NkiTensor): [T, I_shard] — pre-sharded output buffer in SBUF
    """

    # ---------- Configuration and Dimension Setup ----------
    H0 = dims.H0
    T = dims.T
    H = dims.H_per_shard
    I = weight.shape[1]
    H1_shard = H // H0
    num_allocated_w_tile = tiles.num_allocated_w_tile
    is_up_proj = "up" in op_name

    # Sanity checks for sharding
    kernel_assert(
        I <= dims.max_I_shard_size,
        f"{op_name}_projection supports I <= {dims.max_I_shard_size}",
    )

    # For 'up' projection, offset weight index to avoid anti-dependencies with gate weights.
    # The kernel shares weight tiles as a ring buffer so up weights load after gate weights.
    weight_base_idx = div_ceil(H, tiles.HTile) % num_allocated_w_tile if is_up_proj else 0

    # ---------- Allocate PSUM buffers ----------
    result_psums = []
    for i_tile in TiledRange(I, dims._psum_fmax):
        psum_idx = (i_tile.index + tiles.up_psum_base_bank) % dims._psum_bmax if is_up_proj else i_tile.index
        result_psum = nl.ndarray(
            shape=(dims._pmax, dims._psum_fmax),
            dtype=nl.float32,
            name=unique_tensor_name(f"{op_name}_{sbm.get_name_prefix()}_psum_{psum_idx}"),
            buffer=nl.psum,
            address=(0, psum_idx * dims._psum_fmax * 4),
        )
        result_psums.append(result_psum)

    # ---------- Matrix multiplication ----------
    used_columns = 0

    # Gate Up Projection
    for hidden_tiles in TiledRange(H, tiles.HTile):
        # Compute start offset
        h_offset = hidden_tiles.index * (tiles.HTile // H0)
        h1_tiles = hidden_tiles.size // H0

        # Load weight tile [HTile, I] → SBUF layout [H0, HTile/H0, I]
        weight_idx = (weight_base_idx + hidden_tiles.index) % num_allocated_w_tile
        weight_view = weight.reshape_dim(dim=0, shape=(H0, H1_shard)).slice(
            dim=1, start=h_offset, end=h_offset + h1_tiles
        )
        # Slice weight tile
        weight_sb_tile_slice = weight_tiles[weight_idx].slice(dim=1, start=0, end=h1_tiles).slice(dim=2, start=0, end=I)

        nisa.dma_copy(
            dst=weight_sb_tile_slice,
            src=weight_view,
            dge_mode=_DGE_MODE_NONE,
        )

        # Matmul
        for i_tile in TiledRange(I, dims._psum_fmax):
            for column_tile in TiledRange(h1_tiles, dims.column_tiling_factor):
                for column_idx in range(column_tile.size):
                    column_tile_offset = dims.column_tiling_factor * column_tile.index + column_idx
                    nisa.nc_matmul(
                        dst=result_psums[i_tile.index][
                            nl.ds(dims.column_tiling_dim * column_idx, T),
                            0 : i_tile.size,
                        ],
                        stationary=hidden.select(dim=_HIDDEN_H1_DIM, index=h_offset + column_tile_offset),
                        moving=weight_sb_tile_slice.select(dim=1, index=column_tile_offset).slice(
                            dim=1, start=i_tile.start_offset, end=i_tile.end_offset
                        ),
                        tile_position=(0, dims.column_tiling_dim * column_idx),
                        tile_size=(H0, dims.column_tiling_dim),
                    )
            # Update used column numbers
            used_columns = max(used_columns, column_tile.size)

    # ---------- Accumulate PSUMs into output ----------
    for i_tile in TiledRange(I, dims._psum_fmax):
        # Create sliced output view for this I tile
        sliced_output = output_tile.slice(dim=1, start=i_tile.start_offset, end=i_tile.end_offset)
        # Copy PSUM to SBUF
        nisa.activation(
            dst=sliced_output,
            data=result_psums[i_tile.index][0:T, 0 : i_tile.size],
            op=nl.copy,
        )

        # Accumulate PSUMs to SBUF
        for factor_idx in range(1, used_columns):
            nisa.tensor_tensor(
                dst=sliced_output,
                data1=result_psums[i_tile.index][nl.ds(dims.column_tiling_dim * factor_idx, T), 0 : i_tile.size],
                data2=sliced_output,
                op=nl.add,
            )


def run_gate_up_projection(
    hidden: nl.NkiTensor,
    params: MLPParameters,
    dims: MLPTKGConstantsDimensionSizes,
    sbm: SbufManager,
):
    """
    Runs this program's H shard of the Gate and Up projections into one fp32 [T, 2I] buffer.

    Returns:
        tiles, gate_sb_view, up_sb_view, gate_up_recv, gate_up_sb_fp32
    """
    gate_w, up_w = params.gate_proj_weights_tensor, params.up_proj_weights_tensor

    tile_shape = (dims.T, dims.I)

    # Gate and Up share one buffer so the two programs exchange their partial sums in one sendrecv.
    gate_up_tile_shape = (dims.T, 2 * dims.I)
    gate_up_sb_fp32 = sbm.alloc_stack(
        gate_up_tile_shape,
        dtype=nl.float32,
        name="gate_up_sbuf_fp32",
        buffer=nl.sbuf,
        align=4,
    )
    gate_sb_view = gate_up_sb_fp32.slice(dim=1, start=0, end=tile_shape[1])
    up_sb_view = gate_up_sb_fp32.slice(dim=1, start=tile_shape[1], end=2 * tile_shape[1])

    # ---------------- Allocate Receive Buffer for the other program's partial sums ----------------
    gate_up_recv = sbm.alloc_stack(
        gate_up_sb_fp32.shape,
        dtype=nl.float32,
        buffer=nl.sbuf,
        name="gate_up_recv_buffer_fp32",
    )

    # ---------------- Allocate Weight Tiles ----------------
    tiles = MLPTKGConstants.calculate_gate_up_tiles(params, dims, sbm)

    weight_tiles = []
    for w_tile_idx in range(tiles.num_allocated_w_tile):
        weight_tile = sbm.alloc_stack(
            (dims.H0, div_ceil(tiles.HTile, dims.H0), tiles.I_shard_size),
            name=f"gate_up_w_tile_{w_tile_idx}",
            dtype=up_w.dtype,
        )
        weight_tiles.append(weight_tile)

    # ---------------- Pre-shard weights on H dimension ----------------
    h_offset = dims.H1_offset * dims.H0
    up_w_h_sharded = up_w.slice(dim=0, start=h_offset, end=h_offset + dims.H_per_shard)
    gate_w_h_sharded = gate_w.slice(dim=0, start=h_offset, end=h_offset + dims.H_per_shard)

    # ---------------- Gate/Up Projection (column tiling) ----------------
    for i_tile in TiledRange(dims.I, tiles.I_shard_size):
        I_start = i_tile.start_offset
        I_end = i_tile.end_offset

        gate_up_projection(
            hidden=hidden,
            weight=gate_w_h_sharded.slice(dim=1, start=I_start, end=I_end),
            output_tile=gate_sb_view.slice(dim=1, start=I_start, end=I_end),
            weight_tiles=weight_tiles,
            dims=dims,
            tiles=tiles,
            op_name=f"gate_i{i_tile.index}",
            sbm=sbm,
        )

        gate_up_projection(
            hidden=hidden,
            weight=up_w_h_sharded.slice(dim=1, start=I_start, end=I_end),
            output_tile=up_sb_view.slice(dim=1, start=I_start, end=I_end),
            weight_tiles=weight_tiles,
            dims=dims,
            tiles=tiles,
            op_name=f"up_i{i_tile.index}",
            sbm=sbm,
        )

    return tiles, gate_sb_view, up_sb_view, gate_up_recv, gate_up_sb_fp32


def process_gate_up_projection(
    hidden: nl.NkiTensor,
    output: nl.NkiTensor,
    params: MLPParameters,
    dims: MLPTKGConstantsDimensionSizes,
    sbm: SbufManager,
):
    """
    Performs the Gate/Up projection for MLP (T = BxS): the two programs' partial sums are exchanged
    and added, then SiLU(gate) * up is transposed into output [I0, I/I0, T].
    """
    tiles, gate_sb_view, up_sb_view, gate_up_recv, gate_up_sb_fp32 = run_gate_up_projection(
        hidden=hidden,
        params=params,
        dims=dims,
        sbm=sbm,
    )

    nisa.sendrecv(
        src=gate_up_sb_fp32,
        dst=gate_up_recv,
        send_to_rank=(1 - dims.shard_id),
        recv_from_rank=(1 - dims.shard_id),
        pipe_id=0,
    )
    nisa.tensor_tensor(dst=gate_up_sb_fp32, data1=gate_up_sb_fp32, data2=gate_up_recv, op=nl.add)

    nisa.activation(
        dst=gate_sb_view,
        op=nl.silu,
        data=gate_sb_view,
        scale=1.0,
    )

    nisa.tensor_tensor(dst=up_sb_view, data1=gate_sb_view, data2=up_sb_view, op=nl.multiply)

    # ---------- Transpose [T, I] -> [I0, I/I0, T] ----------
    for i_tile in TiledRange(dims.I, dims.I0):
        psum_idx = i_tile.index % dims._psum_bmax
        tp_psum = nl.ndarray(
            (i_tile.size, dims.T),
            dtype=up_sb_view.dtype,
            buffer=nl.psum,
            name=unique_tensor_name(f"{sbm.get_name_prefix()}transpose_psum_{i_tile.index}"),
            address=(0, psum_idx * dims._psum_fmax * 4),
        )
        nisa.nc_transpose(
            dst=tp_psum,
            data=up_sb_view.slice(dim=0, start=0, end=dims.T).slice(
                dim=1, start=i_tile.index * dims.I0, end=i_tile.index * dims.I0 + i_tile.size
            ),
        )
        nisa.tensor_copy(
            dst=output.slice(dim=0, start=0, end=i_tile.size)
            .slice(dim=1, start=i_tile.index, end=i_tile.index + 1)
            .slice(dim=2, start=0, end=dims.T),
            src=tp_psum,
        )

    return tiles
