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

"""Kernel-lifetime state and row helpers shared by the GLM5.3 attention layer and its indexer."""

import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl
from nki.collectives import ReplicaGroup

from ...core.utils.kernel_assert import kernel_assert
from ...core.utils.trace_names import unique_name

_ERROR_PREFIX = "[GLM5.3 DSA Attention Decode Layer Trn2 Kernel]"
_P_MAX = 128


class AttentionState:
    """Kernel-lifetime attention state: the SBUF destinations of the token-group collectives
    (``kernel_sbuf_tile``) and the resident select's constant tiles.

    Build it once per kernel, before the first layer.
    """

    def __init__(self):
        self.cc_tiles = {}
        # The resident select's constant tiles, built at the first indexer layer that uses them.
        self.resident_consts = None


def kernel_sbuf_tile(state: AttentionState, key: str, shape: tuple, dtype) -> nl.NkiTensor:
    """
    The SBUF tile ``key`` that lives for the whole kernel, allocated on first use; a fresh tile without state.

    For a collective's destination. The compiler drops a collective's pre-handshake (its unique-tensors
    label) only when no other tensor occupies the destination between it and the previous collective of
    its group. A destination allocated per layer shares its addresses with whatever the allocator placed
    there in between -- the projections, the scan, the MoE before the next layer -- so it keeps the
    handshake. A tile that every layer's instance reuses is never shared. Dropping the handshake is
    safe: each layer's readers of the tile feed that layer's later collectives of the same group, so a
    peer has passed those before it can write the next layer's rows.

    The tiles stay allocated across every layer, MoE included, so only small destinations belong here.
    """
    if state is None:
        return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)
    full_key = (key, tuple(shape), str(dtype))
    tile = state.cc_tiles.get(full_key)
    if tile is None:
        tile = nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)
        state.cc_tiles[full_key] = tile
    return tile


def offset_live_positions(
    positions_hbm: nl.NkiTensor,
    offset_hbm: nl.NkiTensor,
    rows: int,
    cols: int,
    dst_sb: nl.NkiTensor,
    rr_block: int = 0,
    rr_ranks: int = 0,
) -> nl.NkiTensor:
    """Offset non-negative positions while preserving -1 sentinels.

    With ``rr_block`` the positions are rows of a cache dealt round-robin over ``rr_ranks`` ranks in
    ``rr_block``-position blocks, and the offset is this rank's ``rank * rr_block``: local row ``l`` is
    position ``l + (l // rr_block) * rr_block * (rr_ranks - 1) + offset``.

    The result is written to ``dst_sb`` (``[rows, cols]`` int32 SBUF) and returned.
    """
    positions_f32 = nl.ndarray((_P_MAX, cols), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=positions_f32[0:rows, 0:cols], src=positions_hbm[0:rows, 0:cols], dge_mode=nisa.dge_mode.none)
    spread_f32 = None
    if rr_block and rr_ranks > 1:
        block = rr_block
        kernel_assert(
            block > 0 and block & (block - 1) == 0, f"{_ERROR_PREFIX} round-robin block must be a power of two"
        )
        rows_i32 = nl.ndarray((_P_MAX, cols), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=rows_i32[0:rows, 0:cols], src=positions_hbm[0:rows, 0:cols], dge_mode=nisa.dge_mode.none)
        nisa.tensor_scalar(
            dst=rows_i32[0:rows, 0:cols],
            data=rows_i32[0:rows, 0:cols],
            op0=nl.right_shift,
            operand0=block.bit_length() - 1,
            engine=nisa.engine.vector,
        )
        spread_f32 = nl.ndarray((_P_MAX, cols), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=spread_f32[0:rows, 0:cols], src=rows_i32[0:rows, 0:cols])
    offset_f32 = nl.ndarray((_P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=offset_f32[0:rows, 0:1], src=offset_hbm[0:1, 0:1].broadcast(0, rows), dge_mode=nisa.dge_mode.none)

    live_f32 = nl.ndarray((_P_MAX, cols), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=live_f32[0:rows, 0:cols],
        data=positions_f32[0:rows, 0:cols],
        op0=nl.greater_equal,
        operand0=0.0,
    )
    shifted_f32 = nl.ndarray((_P_MAX, cols), dtype=nl.float32, buffer=nl.sbuf)
    if spread_f32 is not None:
        # The block index times the rows of the other ranks' blocks; a dead -1 row is zeroed below.
        nisa.scalar_tensor_tensor(
            dst=positions_f32[0:rows, 0:cols],
            data=spread_f32[0:rows, 0:cols],
            op0=nl.multiply,
            operand0=float(rr_block * (rr_ranks - 1)),
            op1=nl.add,
            operand1=positions_f32[0:rows, 0:cols],
        )
    nisa.tensor_scalar(
        dst=shifted_f32[0:rows, 0:cols],
        data=positions_f32[0:rows, 0:cols],
        op0=nl.add,
        operand0=offset_f32[0:rows, 0:1],
        op1=nl.add,
        operand1=1.0,
    )
    nisa.tensor_tensor(
        dst=shifted_f32[0:rows, 0:cols],
        data1=shifted_f32[0:rows, 0:cols],
        data2=live_f32[0:rows, 0:cols],
        op=nl.multiply,
    )
    nisa.tensor_scalar(
        dst=shifted_f32[0:rows, 0:cols],
        data=shifted_f32[0:rows, 0:cols],
        op0=nl.subtract,
        operand0=1.0,
    )

    nisa.tensor_copy(dst=dst_sb, src=shifted_f32[0:rows, 0:cols])
    return dst_sb


def own_rows_view(src: nl.NkiTensor, axis: int, count: int, start_sb: nl.NkiTensor) -> nl.NkiTensor:
    """``src`` cut to ``count`` entries along ``axis`` from the runtime index ``start_sb``.

    ``src`` must be a whole tensor, not a view: the pattern is built from its own strides.
    """
    pattern = [[stride, size] for stride, size in zip(src.strides, src.shape)]
    pattern[axis][1] = count
    return src.ap(pattern=pattern, offset=0, scalar_offset=start_sb, indirect_dim=axis)


def own_rows_hbm(src: nl.NkiTensor, count: int, start_sb: nl.NkiTensor, name: str) -> nl.NkiTensor:
    """Rows ``[start, start + count)`` of the HBM tensor ``src`` [rows, cols], into this program's own HBM."""
    dst = nl.ndarray((count, src.shape[1]), dtype=src.dtype, buffer=nl.private_hbm, name=unique_name(name))
    nisa.dma_copy(dst=dst, src=own_rows_view(src, 0, count, start_sb))
    return dst


def all_gather_columns(
    src: nl.NkiTensor,
    replica_group: ReplicaGroup,
    degree: int,
    name: str,
    dst_sb: nl.NkiTensor = None,
) -> nl.NkiTensor:
    """Give every program a complete column AllGather in its own private HBM.

    ``dst_sb`` is the SBUF destination (a ``kernel_sbuf_tile``); None allocates it here.
    """
    rows, width = src.shape
    src_sb = nl.ndarray((rows, width), dtype=src.dtype, buffer=nl.sbuf)
    if dst_sb is None:
        dst_sb = nl.ndarray((rows, degree * width), dtype=src.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=src_sb, src=src)
    ncc.all_gather(
        srcs=[src_sb],
        dsts=[dst_sb],
        replica_group=replica_group,
        collective_dim=1,
    )
    dst = nl.ndarray(
        (rows, degree * width),
        dtype=src.dtype,
        buffer=nl.private_hbm,
        name=unique_name(name),
    )
    nisa.dma_copy(dst=dst, src=dst_sb)
    return dst
