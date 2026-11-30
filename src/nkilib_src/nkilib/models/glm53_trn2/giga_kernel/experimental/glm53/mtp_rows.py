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

"""Row selection and row-tile helpers shared by the GLM5.3 MTP draft chain and verify pass, at LNC2.

Every index here is a device value -- a sequence's live row depends on how many drafts it kept -- so rows
move through indirect DMAs rather than Python slices. ``name`` arguments must each denote one shape: the
backend pairs the two programs' shared-HBM tensors by name, and the programs' name counters can drift apart
(a program-0-only allocation in the MoE layer), so a name reused for several shapes can pair two different
tensors.
"""

import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl
from nki.collectives import ReplicaGroup

from ...core.attention.mla_tkg.mla_decode_constants import P_MAX
from ...core.attention.mla_tkg.mla_proj_primitives import broadcast_row_values
from ...core.utils.kernel_assert import kernel_assert
from ...core.utils.trace_names import unique_name
from .attention_block import assemble_full_input
from .moe_block import relay_from_program0

_ERROR_PREFIX = "[GLM5.3 MTP Draft Layer]"
_HEAD_ROWS_RELAY_PIPE_ID = 18
"""LNC2 sendrecv pipe relaying the head's gathered rows from program 0 to program 1."""


def repeat_row_lnc2(row: nl.NkiTensor, rows: int, name: str) -> nl.NkiTensor:
    """[rows, H] shared HBM, every row ``row``'s [1, H]; each program copies its own column half."""
    H = row.shape[1]
    lane = H // 2
    half = slice(nl.program_id(0) * lane, (nl.program_id(0) + 1) * lane)
    row_sb = nl.ndarray((1, lane), dtype=row.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=row_sb, src=row[0:1, half])
    out = nl.ndarray((rows, H), dtype=row.dtype, buffer=nl.shared_hbm, name=unique_name(name))
    for r in range(rows):
        nisa.dma_copy(dst=out[r : r + 1, half], src=row_sb)
    nisa.core_barrier(data=out, cores=(0, 1))
    return out


def rms_norm_rows(
    src: nl.NkiTensor, starts: list, count: int, gamma: nl.NkiTensor, eps: float, name: str
) -> nl.NkiTensor:
    """RMSNorm of rows ``start .. start + count`` of ``src`` [R, H] for each device value in ``starts``,
    stacked in order into [len(starts) * count, H].

    Bit-identical to ``rmsnorm_inplace`` on the row lanes, with the scaling on all 128 partitions: each
    row's squares reduce along its own lane in the same order, and the same fp32 ``(x * inv_rms) * gamma``
    then runs on the rows in ``residual_stream``'s tile layout (element ``p * H1 + j`` on partition ``p``),
    loaded a second time from HBM. On the row lanes the scaling was an H-element pass per partition.

    ``name`` must denote one shape: see ``select_rows``.
    """
    H = src.shape[1]
    h1 = H // P_MAX
    rows = len(starts) * count
    x_sb = nl.ndarray((P_MAX, H), dtype=src.dtype, buffer=nl.sbuf)
    x_tile = nl.ndarray((P_MAX, rows, h1), dtype=src.dtype, buffer=nl.sbuf)
    for i, start in enumerate(starts):
        start_sb = nl.ndarray((1, 1), dtype=nl.uint32, buffer=nl.sbuf)
        nisa.dma_copy(dst=start_sb[0:1, 0:1], src=start[0:1, 0:1])
        nisa.dma_copy(
            dst=x_sb[i * count : (i + 1) * count, 0:H],
            src=src.ap(pattern=[[H, count], [1, H]], offset=0, scalar_offset=start_sb, indirect_dim=0),
        )
        nisa.dma_copy(
            dst=x_tile[0:P_MAX, i * count : (i + 1) * count, 0:h1],
            src=src.ap(pattern=[[h1, P_MAX], [H, count], [1, h1]], offset=0, scalar_offset=start_sb, indirect_dim=0),
        )
    squares = nl.ndarray((P_MAX, H), dtype=nl.float32, buffer=nl.sbuf)
    inv_rms = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation_reduce(
        dst=squares[0:rows, 0:H],
        op=nl.square,
        data=x_sb[0:rows, 0:H],
        reduce_op=nl.add,
        reduce_res=inv_rms[0:rows, 0:1],
    )
    nisa.activation(inv_rms[0:rows, 0:1], op=nl.rsqrt, data=inv_rms[0:rows, 0:1], scale=1.0 / H, bias=eps)
    inv_bc = broadcast_row_values(inv_rms, rows)
    gamma_t = nl.ndarray((P_MAX, h1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=gamma_t, src=gamma.reshape((P_MAX, h1)))
    normed = nl.ndarray((P_MAX, rows, h1), dtype=src.dtype, buffer=nl.sbuf)
    for r in range(rows):
        nisa.scalar_tensor_tensor(
            dst=normed.select(dim=1, index=r),
            data=x_tile.select(dim=1, index=r),
            op0=nl.multiply,
            operand0=inv_bc[0:P_MAX, r : r + 1],
            op1=nl.multiply,
            operand1=gamma_t,
        )
    out = nl.ndarray((rows, H), dtype=src.dtype, buffer=nl.shared_hbm, name=unique_name(name))
    nisa.dma_copy(dst=out.ap(pattern=[[h1, P_MAX], [H, rows], [1, h1]], offset=0), src=normed)
    return out


def select_rows(
    src: nl.NkiTensor, index: nl.NkiTensor, name: str, copies: int = 1, count: int = 1, out: nl.NkiTensor = None
) -> nl.NkiTensor:
    """Rows ``index .. index + count`` of ``src`` [R, C] into [count, C], or row ``index`` repeated ``copies``
    times into [copies, C]; the index is a device value. ``out`` is the destination, or None to allocate it.

    ``name`` must denote one shape. The backend pairs the two programs' shared-HBM tensors by
    name, and the programs' name counters can drift apart (a program-0-only allocation in the
    hierarchical MoE), so a name reused for several shapes can pair two different tensors.
    """
    kernel_assert(count == 1 or copies == 1, f"{_ERROR_PREFIX} select either several rows or several copies")
    C = src.shape[1]
    idx_sb = nl.ndarray((1, 1), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.dma_copy(dst=idx_sb[0:1, 0:1], src=index[0:1, 0:1])
    row_sb = nl.ndarray((count, C), dtype=src.dtype, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=row_sb[0:count, 0:C],
        src=src.ap(pattern=[[C, count], [1, C]], offset=0, scalar_offset=idx_sb, indirect_dim=0),
    )
    if out is None:
        out = nl.ndarray((max(copies, count), C), dtype=src.dtype, buffer=nl.shared_hbm, name=unique_name(name))
    if copies == 1:
        nisa.dma_copy(dst=out[0:count, 0:C], src=row_sb[0:count, 0:C])
        return out

    # A partition broadcast is only legal at the DMA boundary, so bounce the row through HBM.
    row = nl.ndarray((1, C), dtype=src.dtype, buffer=nl.private_hbm, name=unique_name(f"{name}_bounce"))
    nisa.dma_copy(dst=row[0:1, 0:C], src=row_sb[0:1, 0:C])
    rows_sb = nl.ndarray((copies, C), dtype=src.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=rows_sb[0:copies, 0:C], src=row[0:1, 0:C].broadcast(0, copies))
    nisa.dma_copy(dst=out[0:copies, 0:C], src=rows_sb[0:copies, 0:C])
    return out


def select_row_copies(src: nl.NkiTensor, indices: list, copies: int, name: str) -> nl.NkiTensor:
    """Row ``indices[i]`` of ``src`` [R, C], repeated ``copies`` times, on rows ``[i * copies, (i + 1) *
    copies)`` of a [len(indices) * copies, C] tensor; the indices are device values.

    ``name`` must denote one shape: see ``select_rows``.
    """
    if len(indices) == 1:
        return select_rows(src, indices[0], name, copies=copies)
    C = src.shape[1]
    out = nl.ndarray((len(indices) * copies, C), dtype=src.dtype, buffer=nl.shared_hbm, name=unique_name(name))
    for i, index in enumerate(indices):
        select_rows(src, index, name, copies=copies, out=out[i * copies : (i + 1) * copies])
    return out


def repeat_rows(src: nl.NkiTensor, copies: int, name: str) -> nl.NkiTensor:
    """[R * copies, C] shared HBM: each row of ``src`` [R, C] on ``copies`` consecutive rows."""
    R, C = src.shape
    out = nl.ndarray((R * copies, C), dtype=src.dtype, buffer=nl.shared_hbm, name=unique_name(name))
    for r in range(R):
        # A partition broadcast is only legal at the DMA boundary, so bounce the row through HBM.
        row = nl.ndarray((1, C), dtype=src.dtype, buffer=nl.private_hbm, name=unique_name(f"{name}_bounce"))
        row_sb = nl.ndarray((1, C), dtype=src.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=row_sb[0:1, 0:C], src=src[r : r + 1, 0:C])
        nisa.dma_copy(dst=row[0:1, 0:C], src=row_sb[0:1, 0:C])
        rows_sb = nl.ndarray((copies, C), dtype=src.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=rows_sb[0:copies, 0:C], src=row[0:1, 0:C].broadcast(0, copies))
        nisa.dma_copy(dst=out[r * copies : (r + 1) * copies, 0:C], src=rows_sb[0:copies, 0:C])
    return out


def int32_add(a: nl.NkiTensor, b: nl.NkiTensor = None, offset: int = 0) -> nl.NkiTensor:
    """``a + b + offset`` for [1, 1] int32 HBM tensors ``a`` and ``b`` (None: zero)."""
    a_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=a_sb[0:1, 0:1], src=a[0:1, 0:1])
    if b is not None:
        b_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=b_sb[0:1, 0:1], src=b[0:1, 0:1])
        nisa.tensor_tensor(dst=a_sb[0:1, 0:1], data1=a_sb[0:1, 0:1], data2=b_sb[0:1, 0:1], op=nl.add)
    if offset:
        nisa.tensor_scalar(dst=a_sb[0:1, 0:1], data=a_sb[0:1, 0:1], op0=nl.add, operand0=offset)
    out = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.shared_hbm, name=unique_name("mtp_live_row"))
    nisa.dma_copy(dst=out[0:1, 0:1], src=a_sb[0:1, 0:1])
    return out


def sequence_first_rows(seq_base: nl.NkiTensor, num_seqs: int, spec: int) -> list:
    """Each of the group's sequences' first row, ``seq_base + spec * s``, as [1, 1] int32 tensors."""
    return [seq_base if seq == 0 else int32_add(seq_base, offset=seq * spec) for seq in range(num_seqs)]


def live_row_indices(seq_base: nl.NkiTensor | None, accepted: nl.NkiTensor, spec: int) -> list:
    """Each sequence's live row, ``seq_base + spec * s + accepted[s]``, as [1, 1] int32 tensors.

    ``accepted`` is [S, 1]; ``seq_base`` None counts rows from the group's first.
    """
    rows = []
    for seq in range(accepted.shape[0]):
        row = accepted[seq : seq + 1, 0:1]
        if seq_base is not None or seq > 0:
            row = int32_add(row, seq_base, offset=seq * spec)
        rows.append(row)
    return rows


def shift_positions(positions: nl.NkiTensor, shift: int) -> nl.NkiTensor:
    """``positions + shift`` for a [T] int32 HBM tensor."""
    T = positions.shape[0]
    pos_sb = nl.ndarray((1, T), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=pos_sb[0:1, 0:T], src=positions.reshape((1, T))[0:1, 0:T])
    nisa.tensor_scalar(dst=pos_sb[0:1, 0:T], data=pos_sb[0:1, 0:T], op0=nl.add, operand0=shift)
    out = nl.ndarray((T,), dtype=nl.int32, buffer=nl.shared_hbm, name=unique_name("mtp_step_positions"))
    nisa.dma_copy(dst=out.reshape((1, T))[0:1, 0:T], src=pos_sb[0:1, 0:T])
    return out


def int32_constant(shape: tuple, value: int, name: str) -> nl.NkiTensor:
    """A [rows, cols] int32 HBM tensor filled with ``value``."""
    rows, cols = shape
    fill_sb = nl.ndarray((rows, cols), dtype=nl.int32, buffer=nl.sbuf)
    nisa.memset(dst=fill_sb[0:rows, 0:cols], value=value)
    out = nl.ndarray((rows, cols), dtype=nl.int32, buffer=nl.shared_hbm, name=unique_name(name))
    nisa.dma_copy(dst=out[0:rows, 0:cols], src=fill_sb[0:rows, 0:cols])
    return out


def gather_head_rows(src: nl.NkiTensor, group: ReplicaGroup, rows: int, H: int) -> nl.NkiTensor:
    """Every head-group rank's [rows, H] in group order: the replicated input of a vocab-parallel head.

    ``src`` is a residual whose column halves each program owns, so each program first reassembles its
    full rows over SBUF. The gather then runs on program 0's HBM buffers and program 0 relays the rows to
    program 1.
    """
    degree = len(group._value[0])
    kernel_assert(rows * degree <= 128, f"{_ERROR_PREFIX} head gather of {rows * degree} rows exceeds one tile")
    full_sb = assemble_full_input(x_shard=src, rows=rows, columns=H, prg_id=nl.program_id(0))
    # An HBM collective on program 0's buffers, relayed to program 1: the 64-rank SBUF gather can
    # deliver another lane's rows.
    own = nl.ndarray((rows, H), dtype=src.dtype, buffer=nl.private_hbm, name=unique_name("mtp_head_own"))
    nisa.dma_copy(dst=own[0:rows, 0:H], src=full_sb[0:rows, 0:H])
    gathered = nl.ndarray(
        (rows * degree, H), dtype=src.dtype, buffer=nl.private_hbm, name=unique_name("mtp_head_gathered")
    )
    ncc.all_gather(srcs=[own], dsts=[gathered], replica_group=group, collective_dim=0)
    rows_sb = nl.ndarray((rows * degree, H), dtype=src.dtype, buffer=nl.sbuf)
    if nl.program_id(0) == 0:
        nisa.dma_copy(dst=rows_sb, src=gathered)
    rows_sb = relay_from_program0(rows_sb, _HEAD_ROWS_RELAY_PIPE_ID, after=full_sb[0:1, 0:1])
    out = nl.ndarray((rows * degree, H), dtype=src.dtype, buffer=nl.private_hbm, name=unique_name("mtp_head_rows"))
    nisa.dma_copy(dst=out[0 : rows * degree, 0:H], src=rows_sb[0 : rows * degree, 0:H])
    return out


__all__ = [
    "gather_head_rows",
    "int32_add",
    "int32_constant",
    "live_row_indices",
    "repeat_row_lnc2",
    "repeat_rows",
    "rms_norm_rows",
    "select_row_copies",
    "select_rows",
    "sequence_first_rows",
    "shift_positions",
]
