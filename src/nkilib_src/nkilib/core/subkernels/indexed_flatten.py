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

"""Indexed flatten kernel for MoE blockwise matmul operations."""

import nki
import nki.isa as nisa
import nki.language as nl

from ..utils.kernel_assert import kernel_assert
from ..utils.kernel_helpers import div_ceil

# T // f_len must be a multiple of this for the DMAs to work
_DMA_BLOCK_COUNT_MULTIPLE = 16


@nki.jit
def indexed_flatten(
    input_tensor: nl.NkiTensor,
    f_len: int,
    output_len: int,
    row_offsets: nl.NkiTensor,
    row_offsets_start: nl.NkiTensor | None = None,
    padding_val: int = -1,
) -> nl.NkiTensor:
    """
    Indexed flatten kernel for MoE blockwise matmul operations.

    For an input_tensor of shape [E, T] and a set of row_offsets, this kernel
    reshapes the input to [E, T//f_len, f_len] and writes each row's data into
    the output tensor at the specified block offsets. Out-of-bounds offsets are
    skipped via nisa.oob_mode.skip. Optimized for LNC2 execution with all-reduce
    max aggregation between NeuronCores. Best performance for T <= 10240 elements
    per row. Using T > 10240 may result in degraded performance compared to smaller
    configurations.

    Dimensions:
        E: Number of rows (experts) in input tensor
        T: Number of elements per row
        N: Number of row offsets provided
        f_len: Block size in free dimension for DMA copies

    Args:
        input_tensor (nl.NkiTensor): [E, T], Input tensor on HBM
        f_len (int): Number of elements in each DMA copy in the free dimension
        output_len (int): Length of the output array
        row_offsets (nl.NkiTensor): [N,], Block offsets for each row on HBM
        row_offsets_start (Optional[nl.NkiTensor]): Optional start index for row_offsets
        padding_val (int): Value to fill unwritten positions (default: -1)

    Returns:
        flattened_array (nl.NkiTensor): [output_len,], Flattened output array on shared HBM

    Notes:
        - Runs at LNC1 or LNC2
        - output_len must be divisible by P_MAX (128)
        - output_len must be divisible by f_len
        - T must be divisible by f_len
        - (T // f_len) must be divisible by 16 for DMAs to work
        - When row_offsets_start is None, N must equal E
        - When row_offsets_start is provided, N must be >= E

    Pseudocode:
        output = full(output_len, padding_val)
        output_blocks = output.reshape(output_len // f_len, f_len)
        input_reshaped = input_tensor.reshape(E, T // f_len, f_len)

        for e in range(E):
            block_offset = row_offsets[e]
            for p in range(T // f_len):
                out_block_idx = block_offset + p
                if out_block_idx < output_len // f_len:
                    output_blocks[out_block_idx] = input_reshaped[e, p]

        return output
    """
    index_dtype = input_tensor.dtype
    P_MAX = nl.tile_size.pmax
    E, T = input_tensor.shape
    N = row_offsets.shape[0]

    # Input validation
    kernel_assert(output_len % P_MAX == 0, f"output_len must be divisible by P_MAX ({P_MAX}), got {output_len}")
    kernel_assert(output_len % f_len == 0, f"output_len must be divisible by f_len, got {output_len=}, {f_len=}")
    kernel_assert(T % f_len == 0, f"T must be divisible by f_len, got {T=}, {f_len=}")
    kernel_assert(
        (T // f_len) % _DMA_BLOCK_COUNT_MULTIPLE == 0,
        f"(T // f_len) must be divisible by {_DMA_BLOCK_COUNT_MULTIPLE}, got {T // f_len}",
    )

    # Handle row_offsets_start
    if row_offsets_start is None:
        kernel_assert(N == E, f"When row_offsets_start is None, N ({N}) must equal E ({E})")
        row_offsets_start_val = 0
    else:
        kernel_assert(N >= E, f"When row_offsets_start is provided, N ({N}) must be >= E ({E})")
        row_offsets_start_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=row_offsets_start_sb, src=row_offsets_start.reshape((1, 1)))
        row_offsets_start_val = row_offsets_start_sb

    num_shards = nl.num_programs(0)
    shard_id = nl.program_id(0)

    # Calculate rows per shard, handling odd E
    # Shard 0 gets ceiling(E/2), Shard 1 gets floor(E/2)
    E_per_shard_0 = div_ceil(E, num_shards)
    E_per_shard_1 = E // num_shards
    E_per_shard = E_per_shard_0 if shard_id == 0 else E_per_shard_1
    E_offset = 0 if shard_id == 0 else E_per_shard_0

    num_output_blocks = output_len // f_len
    partitions_per_row = T // f_len
    partition_tile_count = div_ceil(partitions_per_row, P_MAX)

    # Each NC has its own private HBM buffer for partial results, over-allocated by
    # partitions_per_row blocks. Each expert writes a fused partitions_per_row-block tile at a
    # dynamic offset; if that tile straddles the buffer end, the LNC2 oob_mode.skip drops the
    # WHOLE tile (not just the OOB lanes), losing the last expert's in-bounds blocks. The extra
    # blocks guarantee no in-range write straddles; only the real region is read back.
    num_padded_blocks = num_output_blocks + partitions_per_row
    flattened_array_partial = nl.ndarray((num_padded_blocks, f_len), dtype=index_dtype, buffer=nl.private_hbm)
    # Real (non-padding) region, used for the init and all-reduce whole-buffer ops.
    flattened_array_real = flattened_array_partial[0:num_output_blocks, :]

    """
    Tiling Strategy:
    - Input [E, T] is reshaped to [E, partitions_per_row, f_len]
    - Each NC processes E_per_shard rows (shard 0 gets ceiling, shard 1 gets floor)
    - Partitions are processed in tiles of P_MAX (128) partitions
    - Each tile writes to output at dynamic offset via scalar_offset
    - Output is accumulated via all-reduce max between NCs
    """

    # Initialize output with padding
    sbuf_init = nl.ndarray((P_MAX, output_len // P_MAX), dtype=index_dtype, buffer=nl.sbuf)
    nisa.memset(dst=sbuf_init, value=padding_val)
    nisa.dma_copy(dst=flattened_array_real.reshape((P_MAX, output_len // P_MAX)), src=sbuf_init)

    input_tensor_reshape = input_tensor.reshape((E, partitions_per_row, f_len))
    row_offsets_2d = row_offsets.reshape((1, N))

    # Use the maximum E_per_shard for loop bounds (both NCs iterate same number of times)
    max_E_per_shard = E_per_shard_0

    """
    Load offsets for this shard.
    Use a large negative value for invalid offsets to ensure all indices are OOB and skipped.
    """
    INVALID_OFFSET_VALUE = -1000000
    row_offsets_local = nl.ndarray((1, max_E_per_shard), dtype=nl.int32, buffer=nl.sbuf)
    nisa.memset(dst=row_offsets_local, value=INVALID_OFFSET_VALUE)
    if E_per_shard > 0:
        if row_offsets_start is None:
            nisa.dma_copy(
                dst=row_offsets_local[0:1, 0:E_per_shard],
                src=row_offsets_2d[0:1, E_offset : E_offset + E_per_shard],
            )
        else:
            nisa.dma_copy(
                dst=row_offsets_local[0:1, 0:E_per_shard],
                src=row_offsets_2d.ap(
                    pattern=[[N, 1], [1, E_per_shard]],
                    offset=E_offset,
                    scalar_offset=row_offsets_start_val,
                    indirect_dim=1,
                ),
            )

    for row_idx_local in nl.sequential_range(max_E_per_shard):
        row_offset_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=row_offset_sb, src=row_offsets_local[0:1, row_idx_local : row_idx_local + 1])

        # Clamp row_idx to valid range
        row_idx = min(row_idx_local + E_offset, E - 1)

        for partition_tile_idx in nl.sequential_range(partition_tile_count):
            partition_start = partition_tile_idx * P_MAX
            partition_count = min(P_MAX, partitions_per_row - partition_start)

            if partition_count > 0:
                input_tile = nl.ndarray((partition_count, f_len), dtype=index_dtype, buffer=nl.sbuf)
                nisa.dma_copy(
                    dst=input_tile,
                    src=input_tensor_reshape[row_idx, partition_start : partition_start + partition_count, 0:f_len],
                )

                # Use nisa.oob_mode.skip to skip writes for out-of-bounds offsets
                nisa.dma_copy(
                    dst=flattened_array_partial.ap(
                        pattern=[[f_len, partition_count], [1, f_len]],
                        offset=partition_start * f_len,
                        scalar_offset=row_offset_sb,
                        indirect_dim=0,
                    ),
                    src=input_tile,
                    oob_mode=nisa.oob_mode.skip,
                )

    # All-reduce max between the two NCs (only the real region is read back; padding is discarded).
    reshaped_reload = flattened_array_real.reshape((P_MAX, output_len // P_MAX))
    reshaped_reload_local = nl.ndarray((P_MAX, output_len // P_MAX), dtype=index_dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=reshaped_reload_local, src=reshaped_reload)

    if num_shards == 1:
        # One shard already covers every expert row, and sendrecv needs a peer rank.
        result_sb = reshaped_reload_local
    else:
        reshaped_reload_remote = nl.ndarray((P_MAX, output_len // P_MAX), dtype=index_dtype, buffer=nl.sbuf)
        nisa.sendrecv(
            src=reshaped_reload_local,
            dst=reshaped_reload_remote,
            send_to_rank=(1 - shard_id),
            recv_from_rank=(1 - shard_id),
            pipe_id=0,
        )

        result_sb = nl.ndarray((P_MAX, output_len // P_MAX), dtype=index_dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=result_sb, data1=reshaped_reload_local, data2=reshaped_reload_remote, op=nl.maximum)

    flattened_array = nl.ndarray((output_len,), dtype=index_dtype, buffer=nl.shared_hbm)
    if shard_id == 0:
        nisa.dma_copy(dst=flattened_array.reshape((P_MAX, output_len // P_MAX)), src=result_sb)

    return flattened_array
