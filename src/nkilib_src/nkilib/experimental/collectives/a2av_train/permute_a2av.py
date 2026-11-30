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
"""Capacity-bounded all-to-all-v dispatch for MoE training."""

import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl
from nki.collectives import ReplicaGroup
from nki.isa.constants import oob_mode

from ....core.utils.kernel_assert import kernel_assert
from ....core.utils.kernel_helpers import div_ceil
from ._packed_metadata import _build_packed_regroup_indices
from .a2av_train_utils import (
    _A2AV_METADATA_NUM_ROWS,
    _LNC2_CORE_IDS,
    _exclusive_cumsum_u32,
    _mask_indices_past_count,
    _prefixed_name,
    _received_tile_loop_bounds,
    _start_count_exchange,
    _validate_metadata_extent,
    _validate_packed_indices_counts,
    _validate_trn3_a2av_group_size,
    _write_packed_a2av_v_metadata,
)

TILE_SIZE = 128
_FLOAT32_EXACT_INT_LIMIT = 1 << 24


def _load_expert_counts_and_rank_totals(
    expert_counts_hbm: nl.NkiTensor,
    num_peers: int,
    num_local_experts: int,
    hbm_name: str,
) -> tuple[nl.NkiTensor, nl.NkiTensor]:
    """Load ``[peer, expert]`` counts and materialize ``[1, peer]`` totals."""
    expert_counts_sb = nl.ndarray(
        (num_peers, num_local_experts),
        dtype=nl.uint32,
        buffer=nl.sbuf,
    )
    nisa.dma_copy(dst=expert_counts_sb, src=expert_counts_hbm)

    expert_counts_f = nl.ndarray(
        (num_peers, num_local_experts),
        dtype=nl.float32,
        buffer=nl.sbuf,
    )
    nisa.tensor_copy(dst=expert_counts_f, src=expert_counts_sb)
    rank_counts_f = nl.ndarray(
        (num_peers, 1),
        dtype=nl.float32,
        buffer=nl.sbuf,
    )
    nisa.tensor_reduce(
        dst=rank_counts_f,
        data=expert_counts_f,
        op=nl.add,
        axis=1,
    )
    rank_counts_t_psum = nl.ndarray(
        (1, num_peers),
        dtype=nl.float32,
        buffer=nl.psum,
    )
    nisa.nc_transpose(dst=rank_counts_t_psum, data=rank_counts_f)
    rank_counts_t_f = nl.ndarray(
        (1, num_peers),
        dtype=nl.float32,
        buffer=nl.sbuf,
    )
    nisa.tensor_copy(dst=rank_counts_t_f, src=rank_counts_t_psum)
    rank_counts_sb = nl.ndarray(
        (1, num_peers),
        dtype=nl.uint32,
        buffer=nl.sbuf,
    )
    nisa.tensor_copy(dst=rank_counts_sb, src=rank_counts_t_f)

    rank_counts_hbm = nl.ndarray(
        (1, num_peers),
        dtype=nl.uint32,
        buffer=nl.shared_hbm,
        name=hbm_name,
    )
    nisa.dma_copy(dst=rank_counts_hbm, src=rank_counts_sb)
    nisa.core_barrier(rank_counts_hbm, _LNC2_CORE_IDS)
    return expert_counts_sb, rank_counts_hbm


def _gather_received_expert_rows(
    source_buffer: nl.NkiTensor,
    row_indices: nl.NkiTensor,
    expert_buffer: nl.NkiTensor,
    total_rows_sb,
    zero_tail: bool,
) -> None:
    """Gather the received source-major rows into expert-major order.

    Only the received 128-row tiles are copied, so the cost follows the receive count
    rather than the capacity. Program ``p`` of ``P`` copies tiles ``p, p + P, ...``; every
    program runs the same number of iterations, and a tile past the received rows is a
    padding iteration that copies nothing. The rows of the last partial tile past the
    receive count get zeros. With ``zero_tail`` the rows past it are zero, else they are
    not written. A capacity fragment (``C % 128 != 0``) is copied with static bounds, its
    columns split across the programs.

    The loop bodies carry no explicit dependency edges: an edge from outside a dynamic
    loop into its body does not compile. The caller's barriers on the source buffer and
    the indices, and the zeroing barrier on the expert buffer, order these accesses.
    """
    rows, hidden = expert_buffer.shape
    source_rows = source_buffer.shape[0]
    num_programs = nl.num_programs(axes=0) if nl.program_ndim() != 0 else 1
    program_id = nl.program_id(axis=0) if nl.program_ndim() != 0 else 0
    indices_2d = row_indices.reshape((rows, 1))
    bound_reg, in_fragment_reg = _received_tile_loop_bounds(total_rows_sb, rows, num_programs)

    if zero_tail:
        zero_tile = nl.ndarray((TILE_SIZE, hidden), dtype=expert_buffer.dtype, buffer=nl.sbuf)
        nisa.memset(dst=zero_tile, value=0)
        zero_stores = []
        full_tiles = rows // TILE_SIZE
        for tile_idx in nl.affine_range(full_tiles):
            if tile_idx % num_programs == program_id:
                start = tile_idx * TILE_SIZE
                zero_stores.append(nisa.dma_copy(dst=expert_buffer[start : start + TILE_SIZE, :], src=zero_tile))
        if rows % TILE_SIZE:
            # Each program zeros the capacity-fragment columns its fragment gather writes.
            kernel_assert(hidden % num_programs == 0, f"H={hidden} must split across {num_programs} programs")
            columns = hidden // num_programs
            start = full_tiles * TILE_SIZE
            zero_stores.append(
                nisa.dma_copy(
                    dst=expert_buffer[start:rows, program_id * columns : (program_id + 1) * columns],
                    src=zero_tile[0 : rows - start, 0:columns],
                )
            )
        zeros_ready = nisa.core_barrier(expert_buffer, _LNC2_CORE_IDS)
        for store in zero_stores:
            zeros_ready.depends_on(store)

    def _gather(indices_sb, store_dst, col_start, columns, num_rows):
        _mask_indices_past_count(indices_sb, total_rows_sb, source_rows)
        payload = nl.ndarray((TILE_SIZE, columns), dtype=source_buffer.dtype, buffer=nl.sbuf)
        # Rows whose index is out of bounds are skipped and keep these zeros.
        nisa.memset(dst=payload, value=0)
        nisa.dma_copy(
            dst=payload,
            src=source_buffer.ap(
                pattern=[[hidden, TILE_SIZE], [1, columns]],
                offset=col_start,
                vector_offset=indices_sb,
                indirect_dim=0,
            ),
            oob_mode=oob_mode.skip,
        )
        # A padding tile past the capacity is skipped.
        nisa.dma_copy(dst=store_dst, src=payload[0:num_rows, :], oob_mode=oob_mode.skip)

    def _gather_tile(row_offset):
        indices_sb = nl.ndarray((TILE_SIZE, 1), dtype=nl.uint32, buffer=nl.sbuf)
        nisa.memset(dst=indices_sb, value=source_rows)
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
        _gather(
            indices_sb,
            expert_buffer.ap(
                pattern=[[hidden, TILE_SIZE], [1, hidden]],
                offset=program_id * TILE_SIZE * hidden,
                scalar_offset=row_offset,
                indirect_dim=0,
            ),
            0,
            hidden,
            TILE_SIZE,
        )

    capacity_full_rows = rows // TILE_SIZE * TILE_SIZE
    # A capacity under one tile has no full tiles; the fragment gather below covers it.
    if capacity_full_rows:
        nl.fori_loop(0, bound_reg, _gather_tile, step=num_programs * TILE_SIZE)

    fragment_rows = rows - capacity_full_rows
    if fragment_rows:
        # A scalar-offset DMA that crosses the capacity end is skipped whole, so the final
        # capacity fragment is copied with static bounds, each program taking its columns.
        kernel_assert(hidden % num_programs == 0, f"H={hidden} must split across {num_programs} programs")
        columns = hidden // num_programs
        col_start = program_id * columns

        def _gather_capacity_fragment(_):
            indices_sb = nl.ndarray((TILE_SIZE, 1), dtype=nl.uint32, buffer=nl.sbuf)
            nisa.memset(dst=indices_sb, value=source_rows)
            nisa.dma_copy(dst=indices_sb[0:fragment_rows, :], src=indices_2d[capacity_full_rows:rows, :])
            _gather(
                indices_sb,
                expert_buffer[capacity_full_rows:rows, col_start : col_start + columns],
                col_start,
                columns,
                fragment_rows,
            )

        nl.fori_loop(0, in_fragment_reg, _gather_capacity_fragment)


@nki.jit
def permute_a2av(
    hidden_states: nl.NkiTensor,
    packed_source_indices: nl.NkiTensor,
    send_counts: nl.NkiTensor,
    recv_capacity: int,
    replica_group: ReplicaGroup,
    graph_owned_buffers: bool = False,
    zero_tail: bool = True,
    given_regroup_indices: nl.NkiTensor = None,
    *,
    name_prefix: str = "",
    read_ready_gate: bool = False,
) -> tuple[nl.NkiTensor, nl.NkiTensor, nl.NkiTensor, nl.NkiTensor, nl.NkiTensor]:
    """Gather and exchange routed rows into a local-expert-major buffer.

    Summary:
        Dispatch ``N`` routed rows for Trn3 LNC=2 expert-parallel groups with
        ``8 <= EP <= 128`` and ``1 <= NLE <= 128``. One count exchange and one
        rank-level A2AV transfer all expert segments together. A local gather
        then places the received source-major rows in local-expert-major order.
        With ``NLE == 1``, the local gather reduces to a contiguous copy,
        which aligned graph-owned outputs can skip. Only the received rows
        are copied, so the copy cost follows the receive count.

    Dimensions:
        N: Number of routed rows on the local rank.
        H: Hidden dimension.
        EP: Number of expert-parallel ranks.
        NLE: Number of local experts per rank.

    Args:
        hidden_states (nl.NkiTensor): ``[N, H]`` routed input rows.
        packed_source_indices (nl.NkiTensor): ``[N]`` int32 source-row
            permutation in destination-major order. Each destination segment
            must be grouped by local expert according to ``send_counts``.
        send_counts (nl.NkiTensor): ``[EP, NLE]`` int32/uint32 rows sent to
            each destination-local-expert pair. The matrix sums to ``S <= N``:
            only the first ``S`` entries of ``packed_source_indices`` are sent
            (a partial-prefix send, such as one round of a chunked dispatch;
            ``S`` may be zero). The other ``N - S`` entries are not sent but
            must still complete the permutation of ``[0, N)``.
        recv_capacity (int): Static row capacity of the expert-major output.
            The runtime receive total must fit this capacity, and the capacity
            must be below ``2**24`` so float32 prefix scans remain exact.
        replica_group (ReplicaGroup): EP replica group.
        graph_owned_buffers (bool): True receives directly into an aligned
            graph-owned output for NLE == 1. False retains eager staging;
            unaligned capacities and NLE > 1 retain their copy or gather.
        zero_tail (bool): Zero the rows of ``recv_data`` past the receive count.
            Callers that never read those rows can pass False to skip zeroing the
            capacity; the rows past the count in the last partial 128-row tile, and
            in a few more tiles up to the copy loop's bound (none for an aligned
            graph-owned output, which skips the copy), are still written with
            zeros, and the rest are undefined.
        given_regroup_indices (nl.NkiTensor, optional): int32 ``[recv_capacity]``
            permutation returned as ``regroup_indices`` by an earlier call with the same send counts on
            every rank, such as the forward dispatch of the same routing. With
            ``NLE > 1`` it replaces building the permutation; the returned
            ``regroup_indices`` and ``bwmm_counts`` are then int32 ``[1]``
            placeholders.
        name_prefix (str): Prefix for every internal buffer and instruction
            name. Give each call a distinct prefix to call the kernel more than
            once in one trace. Without a prefix the names are as before: buffers
            that had no name stay unnamed, so the compiled kernel is unchanged.
        read_ready_gate (bool): Read the NLE > 1 rendezvous buffer once after
            the all-reduce writes it. neuronx-cc can place an HBM buffer that
            is written and never read at the address of a buffer that is live
            during the write, and the write then clobbers that buffer. The
            default leaves the compiled kernel unchanged.

    Returns:
        recv_data (nl.NkiTensor): ``[recv_capacity, H]``. Active rows are
            local-expert-major, with sources contiguous inside each expert;
            unused tail rows are zero, or undefined past the last partial tile
            without ``zero_tail``.
        metadata (nl.NkiTensor): ``[4, EP]`` uint32 logical rank-level send
            and receive counts/displacements, measured in elements.
        recv_counts (nl.NkiTensor): ``[EP, NLE]`` uint32 rows received from
            each source for each local expert.
        regroup_indices (nl.NkiTensor): int32 ``[recv_capacity]`` permutation
            mapping expert-major rows to source-major positions for ``NLE > 1``.
            For ``NLE == 1``, an unused int32 ``[1]`` zero placeholder.
        bwmm_counts (nl.NkiTensor): int32 ``[NLE]`` expert row totals with
            unused capacity assigned to the final local expert.

    Notes:
        ``send_counts[destination, local_expert]`` describes the contiguous
        expert segments in each destination segment of
        ``packed_source_indices``.
        ``N`` and ``recv_capacity`` must be below ``2**24`` so float32 prefix
        scans remain exact. The internal receive allocation is rounded to a
        full 128-row tile. Aligned graph-owned NLE == 1 outputs alias this
        allocation; other outputs retain the copy or expert gather.

    Pseudocode:
        Exchange the ``[EP, NLE]`` count matrix once.
        Reduce expert counts to rank totals and pack rows by destination.
        A2AV all expert segments once using rank totals and displacements.
        Build inverse row indices and padded expert counts in the same launch.
        Gather the received source-major rows into the expert-major output.
        Return expert-major rows, rank metadata, receive counts and layout metadata.
    """
    N, H = hidden_states.shape
    EP = send_counts.shape[0]
    NLE = send_counts.shape[1]
    dtype = hidden_states.dtype
    num_tiles = div_ceil(N, TILE_SIZE)
    num_programs = nl.num_programs(axes=0) if nl.program_ndim() != 0 else 1
    program_id = nl.program_id(axis=0) if nl.program_ndim() != 0 else 0

    kernel_assert(
        tuple(send_counts.shape) == (EP, NLE),
        f"send_counts must be [EP, NLE], got {tuple(send_counts.shape)}",
    )
    kernel_assert(
        send_counts.dtype in (nl.int32, nl.uint32),
        f"send_counts must be int32/uint32, got {send_counts.dtype}",
    )
    kernel_assert(
        1 <= NLE <= TILE_SIZE,
        f"NLE must be in [1, {TILE_SIZE}], got {NLE}",
    )
    kernel_assert(
        EP <= TILE_SIZE,
        f"EP must be <= {TILE_SIZE}, got {EP}",
    )
    _validate_trn3_a2av_group_size(EP)
    kernel_assert(
        1 <= recv_capacity < _FLOAT32_EXACT_INT_LIMIT,
        (f"recv_capacity must be in [1, 2**24), got {recv_capacity}"),
    )
    kernel_assert(
        N < _FLOAT32_EXACT_INT_LIMIT,
        f"N must be below 2**24, got {N}",
    )
    _validate_metadata_extent(N, H, "hidden_states")
    _validate_metadata_extent(recv_capacity, H, "recv_data")

    recv_expert_counts_hbm = _start_count_exchange(
        send_counts,
        EP,
        replica_group,
        counts_per_peer=NLE,
        name_prefix=name_prefix,
    )
    _, send_rank_counts_hbm = _load_expert_counts_and_rank_totals(
        send_counts,
        EP,
        NLE,
        hbm_name=f"{name_prefix}packed_send_rank_counts",
    )
    _validate_packed_indices_counts(
        packed_source_indices,
        send_rank_counts_hbm,
        N,
        EP,
    )
    send_rank_counts_sb, send_rank_displs_sb = _exclusive_cumsum_u32(
        send_rank_counts_hbm,
        EP,
    )

    send_hbm = nl.ndarray(
        (N, H),
        dtype=dtype,
        buffer=nl.shared_hbm,
        name=f"{name_prefix}packed_dispatch_send",
    )
    pack_stores = []
    for tile_idx in nl.affine_range(num_tiles):
        if tile_idx % num_programs == program_id:
            start = tile_idx * TILE_SIZE
            end = min(start + TILE_SIZE, N)
            tile_rows = end - start
            gather_indices = nl.ndarray(
                (tile_rows, 1),
                dtype=nl.uint32,
                buffer=nl.sbuf,
            )
            nisa.dma_copy(
                dst=gather_indices,
                src=packed_source_indices[start:end].reshape((tile_rows, 1)),
            )
            tile_sb = nl.ndarray(
                (tile_rows, H),
                dtype=dtype,
                buffer=nl.sbuf,
            )
            nisa.dma_copy(
                dst=tile_sb,
                src=hidden_states.ap(
                    pattern=[[N, tile_rows], [1, H]],
                    offset=0,
                    vector_offset=gather_indices,
                    indirect_dim=0,
                ),
            )
            pack_stores.append(nisa.dma_copy(dst=send_hbm[start:end, :], src=tile_sb))
    packed_ready = nisa.core_barrier(send_hbm, _LNC2_CORE_IDS)
    for store in pack_stores:
        packed_ready.depends_on(store)

    _, recv_rank_counts_hbm = _load_expert_counts_and_rank_totals(
        recv_expert_counts_hbm,
        EP,
        NLE,
        hbm_name=f"{name_prefix}packed_recv_rank_counts",
    )
    recv_rank_counts_sb, recv_rank_displs_sb = _exclusive_cumsum_u32(
        recv_rank_counts_hbm,
        EP,
    )
    # Receive totals, and the first row of the partial last tile.
    recv_total_rows_sb = nl.ndarray((1, 1), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.tensor_tensor(
        dst=recv_total_rows_sb,
        data1=recv_rank_displs_sb[0:1, EP - 1 : EP],
        data2=recv_rank_counts_sb[0:1, EP - 1 : EP],
        op=nl.add,
    )
    recv_full_tile_rows_sb = nl.ndarray((1, 1), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=recv_full_tile_rows_sb,
        data=recv_total_rows_sb,
        op0=nl.right_shift,
        operand0=7,
    )
    nisa.tensor_scalar(
        dst=recv_full_tile_rows_sb,
        data=recv_full_tile_rows_sb,
        op0=nl.left_shift,
        operand0=7,
    )
    recv_total_rows_reg = nisa.register_alloc()
    nisa.register_load(recv_total_rows_reg, recv_total_rows_sb)
    recv_capacity_full_rows = recv_capacity // TILE_SIZE * TILE_SIZE
    recv_capacity_tail_rows = recv_capacity - recv_capacity_full_rows
    if recv_capacity_tail_rows:
        recv_in_capacity_tail_sb = nl.ndarray((1, 1), dtype=nl.uint32, buffer=nl.sbuf)
        nisa.tensor_scalar(
            dst=recv_in_capacity_tail_sb,
            data=recv_total_rows_sb,
            op0=nl.greater,
            operand0=recv_capacity_full_rows,
        )
        recv_in_capacity_tail_reg = nisa.register_alloc()
        nisa.register_load(recv_in_capacity_tail_reg, recv_in_capacity_tail_sb)
    else:
        recv_in_capacity_tail_reg = None

    metadata_hbm = nl.ndarray(
        (_A2AV_METADATA_NUM_ROWS, EP),
        dtype=nl.uint32,
        buffer=nl.shared_hbm,
        name=f"{name_prefix}packed_dispatch_meta",
    )
    metadata_writes = _write_packed_a2av_v_metadata(
        metadata_hbm,
        send_rank_counts_sb,
        send_rank_displs_sb,
        recv_rank_counts_sb,
        recv_rank_displs_sb,
        H,
        EP,
    )

    recv_hbm_capacity = div_ceil(recv_capacity, TILE_SIZE) * TILE_SIZE
    recv_hbm = nl.ndarray(
        (recv_hbm_capacity, H),
        dtype=dtype,
        buffer=nl.shared_hbm,
        name=f"{name_prefix}packed_dispatch_recv",
    )
    zero_tile = nl.ndarray(
        (TILE_SIZE, H),
        dtype=dtype,
        buffer=nl.sbuf,
    )
    nisa.memset(dst=zero_tile, value=0)
    # The expert-major gather reads only received rows, so with several local experts the
    # internal receive buffer is not zeroed.
    zero_stores = []
    if NLE == 1:
        # Zero the returned capacity (with zero_tail) and only the partial receive tile.
        direct_recv = graph_owned_buffers and recv_capacity_tail_rows == 0
        if direct_recv:
            recv_data = recv_hbm
        else:
            recv_data = nl.ndarray(
                (recv_capacity, H),
                dtype=dtype,
                buffer=nl.shared_hbm,
                **_prefixed_name(name_prefix, "packed_dispatch_out"),
            )
        if zero_tail:
            capacity_zero_stores = []
            for tile_idx in nl.affine_range(div_ceil(recv_capacity, TILE_SIZE)):
                if tile_idx % num_programs == program_id:
                    tile_start = tile_idx * TILE_SIZE
                    tile_end = min(tile_start + TILE_SIZE, recv_capacity)
                    capacity_zero_stores.append(
                        nisa.dma_copy(
                            dst=recv_data[tile_start:tile_end, :],
                            src=zero_tile[0 : tile_end - tile_start, :],
                        )
                    )
            if direct_recv:
                # recv_data is the A2A-v destination: the transfer waits for these zeros.
                zero_stores.extend(capacity_zero_stores)
            else:
                capacity_zeros_ready = nisa.core_barrier(recv_data, _LNC2_CORE_IDS)
                for store in capacity_zero_stores:
                    capacity_zeros_ready.depends_on(store)

        # Zero the tile holding the last received row. Without a partial tile this is the
        # tile past the received rows, which the copy does not read (an aligned graph-owned
        # output returns it as rows past the count), or past the capacity, skipped.
        zero_stores.append(
            nisa.dma_copy(
                dst=recv_hbm.ap(pattern=[[H, TILE_SIZE], [1, H]], scalar_offset=recv_full_tile_rows_sb, indirect_dim=0),
                src=zero_tile,
                oob_mode=oob_mode.skip,
                name=f"{name_prefix}zero_recv_partial_tile",
            )
        )

    send_ready = nisa.core_barrier(send_hbm, _LNC2_CORE_IDS)
    send_ready.depends_on(packed_ready)
    zero_ready = nisa.core_barrier(recv_hbm, _LNC2_CORE_IDS)
    for store in zero_stores:
        zero_ready.depends_on(store)
    metadata_ready = nisa.core_barrier(metadata_hbm, _LNC2_CORE_IDS)
    for write in metadata_writes:
        metadata_ready.depends_on(write)

    if NLE > 1:
        # Rendezvous after each rank's packed payload and metadata are ready.
        gate_src = nl.ndarray(
            (2, 1), dtype=nl.float32, buffer=nl.shared_hbm, name=f"{name_prefix}dispatch_ready_gate_src"
        )
        gate_dst = nl.ndarray(
            (2, 1), dtype=nl.float32, buffer=nl.shared_hbm, name=f"{name_prefix}dispatch_ready_gate_dst"
        )
        gate_value = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=gate_value, value=1.0)
        gate_store = nisa.dma_copy(dst=gate_src[program_id : program_id + 1, :], src=gate_value)
        gate_ready = nisa.core_barrier(gate_src, _LNC2_CORE_IDS)
        gate_ready.depends_on(gate_store, send_ready, zero_ready, metadata_ready)
        gate = ncc.all_reduce(
            srcs=[gate_src],
            dsts=[gate_dst],
            replica_group=replica_group,
            op=nl.add,
            name=f"{name_prefix}dispatch_ready_gate",
        )
        gate.depends_on(gate_ready)
        gate_complete = nisa.core_barrier(gate_dst, _LNC2_CORE_IDS)
        gate_complete.depends_on(gate)
        if read_ready_gate:
            gate_read = nl.ndarray((2, 1), dtype=nl.float32, buffer=nl.sbuf)
            gate_read_copy = nisa.dma_copy(dst=gate_read, src=gate_dst)
            gate_read_copy.depends_on(gate_complete)

    transfer = ncc.all_to_all_v(
        srcs=[send_hbm],
        dsts=[recv_hbm],
        replica_group=replica_group,
        metadata_tensor=metadata_hbm,
        recv_counts_known=True,
        has_rdispls=True,
        name=f"{name_prefix}packed_dispatch",
    )
    if NLE > 1:
        transfer.depends_on(send_ready, zero_ready, metadata_ready, gate_complete)
    else:
        transfer.depends_on(send_ready, zero_ready, metadata_ready)
    receive_ready = nisa.core_barrier(recv_hbm, _LNC2_CORE_IDS)
    receive_ready.depends_on(transfer)

    recv_expert_counts_out = nl.ndarray(
        (EP, NLE),
        dtype=nl.uint32,
        buffer=nl.shared_hbm,
        **_prefixed_name(name_prefix, "packed_dispatch_recv_counts"),
    )
    if program_id == 0:
        nisa.dma_copy(
            dst=recv_expert_counts_out,
            src=recv_expert_counts_hbm,
        )
    reuse_regroup_indices = NLE > 1 and given_regroup_indices is not None
    gather_indices = given_regroup_indices
    if reuse_regroup_indices:
        kernel_assert(
            tuple(given_regroup_indices.shape) == (recv_capacity,),
            f"given_regroup_indices must be [{recv_capacity}], got {tuple(given_regroup_indices.shape)}",
        )
        kernel_assert(
            given_regroup_indices.dtype in (nl.int32, nl.uint32),
            f"given_regroup_indices must be int32 or uint32, got {given_regroup_indices.dtype}",
        )
    if NLE > 1 and not reuse_regroup_indices:
        regroup_indices, bwmm_counts = _build_packed_regroup_indices(
            recv_expert_counts_hbm,
            recv_capacity,
            num_programs,
            program_id,
            name_prefix=name_prefix,
        )
        # Each core must see the complete map before reading another core's rows.
        nisa.core_barrier(regroup_indices, _LNC2_CORE_IDS)
        gather_indices = regroup_indices
    else:
        regroup_indices_2d = nl.ndarray(
            (1, 1), dtype=nl.int32, buffer=nl.shared_hbm, **_prefixed_name(name_prefix, "packed_regroup_indices")
        )
        bwmm_counts_2d = nl.ndarray(
            (1, 1), dtype=nl.int32, buffer=nl.shared_hbm, **_prefixed_name(name_prefix, "packed_bwmm_counts")
        )
        if program_id == 0:
            value = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
            nisa.memset(dst=value, value=0)
            nisa.dma_copy(dst=regroup_indices_2d, src=value)
            nisa.memset(dst=value, value=recv_capacity)
            nisa.dma_copy(dst=bwmm_counts_2d, src=value)
        regroup_indices = regroup_indices_2d.reshape((1,))
        nisa.core_barrier(regroup_indices, _LNC2_CORE_IDS)
        bwmm_counts = bwmm_counts_2d.reshape((1,))
    if NLE > 1:
        recv_data = nl.ndarray(
            (recv_capacity, H),
            dtype=dtype,
            buffer=nl.shared_hbm,
            **_prefixed_name(name_prefix, "packed_dispatch_out"),
        )
        _gather_received_expert_rows(
            recv_hbm,
            gather_indices,
            recv_data,
            recv_total_rows_sb,
            zero_tail,
        )
    else:
        # Parent NLE=1 path: copy only the received prefix.
        copy_columns = H // num_programs if H % num_programs == 0 else H
        copy_column_offset = program_id * copy_columns if H % num_programs == 0 else 0

        def _copy_recv_tile(row_offset):
            nisa.dma_copy(
                dst=recv_data.ap(
                    pattern=[[H, TILE_SIZE], [1, copy_columns]],
                    offset=copy_column_offset,
                    scalar_offset=row_offset,
                    indirect_dim=0,
                ),
                src=recv_hbm.ap(
                    pattern=[[H, TILE_SIZE], [1, copy_columns]],
                    offset=copy_column_offset,
                    scalar_offset=row_offset,
                    indirect_dim=0,
                ),
                oob_mode=oob_mode.skip,
                name=f"{name_prefix}copy_recv_tile",
            )

        if not direct_recv and recv_capacity_full_rows > 0:
            nl.fori_loop(0, recv_total_rows_reg, _copy_recv_tile, step=TILE_SIZE)
        if recv_capacity_tail_rows:
            # A scalar OOB DMA skips the whole tile, so copy the final capacity fragment explicitly.

            def _copy_recv_capacity_tail(_):
                nisa.dma_copy(
                    dst=recv_data[recv_capacity_full_rows:recv_capacity, :],
                    src=recv_hbm[recv_capacity_full_rows:recv_capacity, :],
                    name=f"{name_prefix}copy_recv_capacity_tail",
                )

            nl.fori_loop(0, recv_in_capacity_tail_reg, _copy_recv_capacity_tail)

    # Collective metadata must be internal, separate from the returned tensor.
    metadata_out = nl.ndarray(
        (_A2AV_METADATA_NUM_ROWS, EP),
        dtype=nl.uint32,
        buffer=nl.shared_hbm,
        **_prefixed_name(name_prefix, "packed_dispatch_meta_out"),
    )
    if program_id == 0:
        nisa.dma_copy(dst=metadata_out, src=metadata_hbm)
    nisa.core_barrier(recv_data, _LNC2_CORE_IDS)
    nisa.core_barrier(metadata_out, _LNC2_CORE_IDS)
    nisa.core_barrier(recv_expert_counts_out, _LNC2_CORE_IDS)
    # Metadata has physical 2D allocations for CoreBarrier and public 1D views.
    nisa.core_barrier(bwmm_counts, _LNC2_CORE_IDS)
    return recv_data, metadata_out, recv_expert_counts_out, regroup_indices, bwmm_counts
