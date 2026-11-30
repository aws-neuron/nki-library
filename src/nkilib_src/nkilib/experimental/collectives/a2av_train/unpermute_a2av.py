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
"""Capacity-bounded all-to-all-v combine and unpermute for MoE training."""

import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl
from nki.collectives import ReplicaGroup
from nki.isa.constants import oob_mode

from ....core.utils.kernel_assert import kernel_assert
from ....core.utils.kernel_helpers import div_ceil
from .a2av_train_utils import (
    _A2AV_METADATA_NUM_ROWS,
    _LNC2_CORE_IDS,
    _exclusive_cumsum_u32,
    _received_tile_loop_bounds,
    _validate_metadata_extent,
    _validate_packed_indices_counts,
    _validate_trn3_a2av_group_size,
    _write_packed_a2av_v_metadata,
)

TILE_SIZE = 128


def _copy_received_rows(
    data: nl.NkiTensor,
    row_indices,
    send_buffer: nl.NkiTensor,
    total_rows_sb,
):
    """Copy the received rows of ``data`` into the communication send buffer.

    With ``row_indices`` each expert-major row is scattered to its source-major position;
    without, rows are copied in place. Only the received rows, rounded up to whole
    128-row tiles, are copied: the A2AV sends only those. The rows of the last partial
    tile past the receive count go to unused positions, since the unused tail of the
    permutation is the identity. Program ``p`` of ``P`` copies tiles ``p, p + P, ...``;
    every program runs the same number of iterations, and a tile past the capacity is a
    padding iteration that copies nothing.
    """
    rows, hidden = data.shape
    num_programs = nl.num_programs(axes=0) if nl.program_ndim() != 0 else 1
    program_id = nl.program_id(axis=0) if nl.program_ndim() != 0 else 0
    indices_2d = row_indices.reshape((rows, 1)) if row_indices is not None else None
    bound_reg, in_fragment_reg = _received_tile_loop_bounds(total_rows_sb, rows, num_programs)

    def _row_tile(tensor, row_offset):
        return tensor.ap(
            pattern=[[hidden, TILE_SIZE], [1, hidden]],
            offset=program_id * TILE_SIZE * hidden,
            scalar_offset=row_offset,
            indirect_dim=0,
        )

    def _copy_tile(row_offset):
        data_sb = nl.ndarray((TILE_SIZE, hidden), dtype=data.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=data_sb, src=_row_tile(data, row_offset), oob_mode=oob_mode.skip)
        if indices_2d is None:
            nisa.dma_copy(dst=_row_tile(send_buffer, row_offset), src=data_sb, oob_mode=oob_mode.skip)
            return
        indices_sb = nl.ndarray((TILE_SIZE, 1), dtype=nl.uint32, buffer=nl.sbuf)
        nisa.memset(dst=indices_sb, value=rows)
        nisa.dma_copy(
            dst=indices_sb,
            src=indices_2d.ap(
                pattern=[[1, TILE_SIZE], [1, 1]],
                offset=program_id * TILE_SIZE,
                scalar_offset=row_offset,
                indirect_dim=0,
            ),
            oob_mode=oob_mode.skip,
        )
        nisa.dma_copy(
            dst=send_buffer.ap(
                pattern=[[hidden, TILE_SIZE], [1, hidden]], offset=0, vector_offset=indices_sb, indirect_dim=0
            ),
            src=data_sb,
            oob_mode=oob_mode.skip,
        )

    capacity_full_rows = rows // TILE_SIZE * TILE_SIZE
    # A capacity under one tile has no full tiles; the fragment copy below covers it.
    if capacity_full_rows:
        nl.fori_loop(0, bound_reg, _copy_tile, step=num_programs * TILE_SIZE)

    fragment_rows = rows - capacity_full_rows
    if fragment_rows:
        # A scalar-offset DMA that crosses the capacity end is skipped whole, so the final
        # capacity fragment is copied with static bounds, each program taking its columns.
        kernel_assert(hidden % num_programs == 0, f"H={hidden} must split across {num_programs} programs")
        columns = hidden // num_programs
        cols = slice(program_id * columns, (program_id + 1) * columns)

        def _copy_capacity_fragment(_):
            data_sb = nl.ndarray((TILE_SIZE, columns), dtype=data.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=data_sb[0:fragment_rows, :], src=data[capacity_full_rows:rows, cols])
            if indices_2d is None:
                nisa.dma_copy(dst=send_buffer[capacity_full_rows:rows, cols], src=data_sb[0:fragment_rows, :])
                return
            indices_sb = nl.ndarray((TILE_SIZE, 1), dtype=nl.uint32, buffer=nl.sbuf)
            nisa.dma_copy(dst=indices_sb[0:fragment_rows, :], src=indices_2d[capacity_full_rows:rows, :])
            nisa.dma_copy(
                dst=send_buffer.ap(
                    pattern=[[hidden, fragment_rows], [1, columns]],
                    offset=program_id * columns,
                    vector_offset=indices_sb[0:fragment_rows, :],
                    indirect_dim=0,
                ),
                src=data_sb[0:fragment_rows, :],
                oob_mode=oob_mode.skip,
            )

        nl.fori_loop(0, in_fragment_reg, _copy_capacity_fragment)


@nki.jit
def unpermute_a2av(
    output: nl.NkiTensor,
    packed_source_indices: nl.NkiTensor,
    send_counts: nl.NkiTensor,
    recv_counts: nl.NkiTensor,
    replica_group: ReplicaGroup,
    regroup_indices: nl.NkiTensor = None,
    num_local_experts: int = 1,
    graph_owned_buffers: bool = False,
    *,
    name_prefix: str = "",
) -> nl.NkiTensor:
    """Return packed expert output to origin ranks and restore routed rows.

    Summary:
        Reverses packed dispatch for Trn3 LNC=2 by sending only active rows
        from ``[C, H]``, receiving the ``S <= N`` routed rows the dispatch sent
        with explicit displacements, and restoring routed-row order. Supports ``EP >= 8`` in
        complete four-rank device groups and count totals below ``2**24`` so
        float32 prefix scans remain exact.

    This reverses :func:`permute_a2av`. Dispatch receive counts and
    displacements become combine send metadata; dispatch send counts and
    displacements become explicit combine receive metadata. ``packed_source_indices`` must be a permutation of the routed-row IDs:
    indirect DMA stores are not atomic duplicate-safe scatter-add operations.
    The dispatch routing vector satisfies this invariant. The kernel requires
    an LNC=2 launch and a sequential
    replica-group rank list that contains all four ranks from each of at least
    two participating devices.

    Dimensions:
        N:  Number of original local routed rows.
        H:  Hidden dimension.
        EP: Number of expert-parallel ranks.
        C:  Static packed expert-output capacity; may be smaller than N when
            the local dispatch receive total fits C.

    Args:
        output (nl.NkiTensor): [C, H]@HBM packed expert output.
        packed_source_indices (nl.NkiTensor): [N]@HBM, int32 permutation
            mapping packed return rows to original routed-row indices, in the
            same destination-major order used for dispatch.
        send_counts (nl.NkiTensor): [1, EP]@HBM original dispatch send counts.
            They sum to ``S <= N``: after a partial-prefix dispatch (see
            :func:`permute_a2av`) only the rows of the first ``S`` entries of
            ``packed_source_indices`` come back.
        recv_counts (nl.NkiTensor): [1, EP]@HBM original dispatch receive counts.
        replica_group (ReplicaGroup): EP replica group.
        regroup_indices (nl.NkiTensor): Required int32/uint32 [C] permutation
            for ``num_local_experts > 1``. Maps each expert-major row to its
            source-major send-buffer position. Every position must occur once, and
            the received rows ``[0, R)`` must map onto ``[0, R)`` (``R`` the receive
            total), as the indices from ``permute_a2av`` do: only the received
            128-row tiles are copied.
        num_local_experts (int): Number of local experts, in [1, 128]. Values
            above one select expert-major input and internal row scatter.
            The default retains the source-major input contract.
        graph_owned_buffers (bool): True sends a graph-owned input directly
            for num_local_experts == 1. Otherwise retain the staging copy
            or expert scatter.
        name_prefix (str): Prefix for every internal buffer name. Give each
            call a distinct prefix to call the kernel more than once in one
            trace. Without a prefix the names are as before.

    Returns:
        result (nl.NkiTensor): [N, H]@HBM in original routed-row order.
            Only the rows ``packed_source_indices[:S]`` are defined; with a
            partial-prefix send (``S < N``) the other rows are undefined.

    Notes:
        Active routing entries must assign every routed-row index exactly once.
        For multiple local experts, the inverse indices returned by dispatch
        restore source-major order directly in the communication send buffer.
        The unused capacity tail must also be covered by the permutation.
        Every count and displacement multiplied by ``H`` must fit uint32
        because A2AV metadata is measured in elements.

    Pseudocode:
        Prefix-sum dispatch send and receive counts.
        Reverse dispatch metadata for combine A2AV.
        Copy the active prefix of packed expert output into the send buffer,
        scattering expert-major rows to source-major positions when NLE > 1.
        Send only that prefix.
        Receive source-major returned rows into a packed N-row buffer.
        Scatter packed rows to their unique original routed-row indices.
        Return routed-row order.
    """
    C, H = output.shape
    N = packed_source_indices.shape[0]
    EP = send_counts.shape[1]
    dtype = output.dtype
    NUM_TILES = div_ceil(N, TILE_SIZE)

    _validate_packed_indices_counts(packed_source_indices, send_counts, N, EP)
    _validate_trn3_a2av_group_size(EP)
    kernel_assert(
        tuple(recv_counts.shape) == (1, EP),
        f"recv_counts must be (1, EP={EP}), got {tuple(recv_counts.shape)}",
    )
    kernel_assert(
        recv_counts.dtype in (nl.int32, nl.uint32),
        f"recv_counts must be int32/uint32, got {recv_counts.dtype}",
    )
    kernel_assert(C >= 1, f"output capacity must be >= 1, got C={C}")
    kernel_assert(
        1 <= num_local_experts <= TILE_SIZE,
        f"num_local_experts must be in [1, {TILE_SIZE}], got {num_local_experts}",
    )
    if num_local_experts > 1:
        kernel_assert(regroup_indices is not None, "regroup_indices is required when num_local_experts > 1")
        kernel_assert(regroup_indices.shape == (C,), f"regroup_indices must have shape ({C},)")
        kernel_assert(
            regroup_indices.dtype in (nl.int32, nl.uint32),
            "regroup_indices must be int32/uint32",
        )
    _validate_metadata_extent(C, H, "output")
    _validate_metadata_extent(N, H, "result")

    send_counts_sb, send_displs_sb = _exclusive_cumsum_u32(send_counts, EP)
    recv_counts_sb, recv_displs_sb = _exclusive_cumsum_u32(recv_counts, EP)

    metadata = nl.ndarray(
        (_A2AV_METADATA_NUM_ROWS, EP),
        dtype=nl.uint32,
        buffer=nl.shared_hbm,
        name=f"{name_prefix}packed_combine_meta",
    )
    _write_packed_a2av_v_metadata(
        metadata,
        recv_counts_sb,
        recv_displs_sb,
        send_counts_sb,
        send_displs_sb,
        H,
        EP,
    )
    nisa.core_barrier(metadata, _LNC2_CORE_IDS)

    if graph_owned_buffers and num_local_experts == 1:
        output_hbm = output
    else:
        output_hbm = nl.ndarray((C, H), dtype=dtype, buffer=nl.shared_hbm, name=f"{name_prefix}packed_combine_send")
        # The A2AV sends only the received rows, so only those are copied.
        received_rows_sb = nl.ndarray((1, 1), dtype=nl.uint32, buffer=nl.sbuf)
        nisa.tensor_tensor(
            dst=received_rows_sb,
            data1=recv_displs_sb[0:1, EP - 1 : EP],
            data2=recv_counts_sb[0:1, EP - 1 : EP],
            op=nl.add,
        )
        _copy_received_rows(
            output,
            regroup_indices if num_local_experts > 1 else None,
            output_hbm,
            received_rows_sb,
        )
    # Reverse receive counts sum to S <= N; C bounds only the local send buffer.
    got_hbm = nl.ndarray((N, H), dtype=dtype, buffer=nl.shared_hbm, name=f"{name_prefix}packed_combine_recv")
    nisa.core_barrier(output_hbm, _LNC2_CORE_IDS)
    nisa.core_barrier(metadata, _LNC2_CORE_IDS)
    ncc.all_to_all_v(
        srcs=[output_hbm],
        dsts=[got_hbm],
        replica_group=replica_group,
        metadata_tensor=metadata,
        recv_counts_known=True,
        has_rdispls=True,
    )
    nisa.core_barrier(got_hbm, _LNC2_CORE_IDS)

    n_prgs = nl.num_programs(axes=0) if nl.program_ndim() != 0 else 1
    prg_id = nl.program_id(axis=0) if nl.program_ndim() != 0 else 0
    result = nl.ndarray((N, H), dtype=dtype, buffer=nl.shared_hbm, name=f"{name_prefix}packed_combine_result")
    # The permutation gives each result row one writer across both cores.
    for tile_idx in nl.affine_range(NUM_TILES):
        if tile_idx % n_prgs == prg_id:
            start = tile_idx * TILE_SIZE
            end = min(start + TILE_SIZE, N)
            tile_rows = end - start
            scatter_indices = nl.ndarray((tile_rows, 1), dtype=nl.uint32, buffer=nl.sbuf)
            nisa.dma_copy(
                dst=scatter_indices,
                src=packed_source_indices[start:end].reshape((tile_rows, 1)),
            )
            data_sb = nl.ndarray((tile_rows, H), dtype=dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=data_sb, src=got_hbm[start:end, :])
            nisa.dma_copy(
                dst=result.ap(
                    pattern=[[N, tile_rows], [1, H]],
                    offset=0,
                    vector_offset=scatter_indices,
                    indirect_dim=0,
                ),
                src=data_sb,
            )
    nisa.core_barrier(result, _LNC2_CORE_IDS)
    return result
