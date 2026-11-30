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

"""The residual tile: a rank's residual rows in SBUF, laid out across all 128 partitions.

A decode rank holds one or two token rows, so a ``[T, H]`` row tile occupies one or two partitions: the
residual add and the RMSNorm of a layer would run single-lane. Here the residual lives in SBUF as

    tile[p, t, j] = rows[t, p * H1 + j],    tile shape [P_MAX, T, H1],  H1 = H / P_MAX,

so the add and the norm run on every partition. The ``(P_MAX, H1)`` split keeps each partition's slice
of a row contiguous, so the DMAs in and out move ``H1``-element runs.
"""

import nki.isa as nisa
import nki.language as nl

from ...core.utils.kernel_assert import kernel_assert
from ...core.utils.kernel_helpers import get_verified_program_sharding_info
from ...core.utils.trace_names import unique_name

P_MAX = 128
HIDDEN_SIZE = 6144
_LNC_CORES = (0, 1)


def lane_sendrecv(src: nl.NkiTensor, dst: nl.NkiTensor, pipe_id: int) -> None:
    """``sendrecv`` of an SBUF tile to the peer program's ``dst``, receiving the peer's into ours."""
    pid = nl.program_id(0)
    nisa.sendrecv(src=src, dst=dst, send_to_rank=1 - pid, recv_from_rank=1 - pid, pipe_id=pipe_id)


def swap_lane_halves(flat: nl.NkiTensor, own: int, peer: int, half: int, width: int, pipe_id: int) -> None:
    """Send this program's partitions ``[own, own + half)`` of ``flat`` and receive the peer's into
    ``[peer, peer + half)``."""
    lane_sendrecv(flat[own : own + half, 0:width], flat[peer : peer + half, 0:width], pipe_id)


def residual_rows(x: nl.NkiTensor) -> tuple[int, int]:
    """``(T, H)`` of a residual held either as HBM rows ``[T, H]`` or as an SBUF tile."""
    if x.buffer == nl.sbuf:
        partitions, rows, h1 = x.shape
        return rows, partitions * h1
    return x.shape


# Static addresses, so precomputed descriptors: these loads and stores sit on the layer-start and MoE-head
# chains, where generating each one's descriptors held the in-order queue ~0.6 us.
_STATIC_DMA = {"dge_mode": nisa.dge_mode.none}


def _tile_ap(rows_hbm: nl.NkiTensor, rows: int, hidden: int) -> nl.NkiTensor:
    """Address columns ``[0, hidden)`` of HBM rows ``[rows, W]`` in the ``[P_MAX, rows, H1]`` tile layout."""
    kernel_assert(hidden % P_MAX == 0, f"residual width {hidden} must divide by {P_MAX}")
    h1 = hidden // P_MAX
    return rows_hbm.ap(pattern=[[h1, P_MAX], [rows_hbm.shape[1], rows], [1, h1]], offset=0)


def load_lane_residual_lnc2(x_shard: nl.NkiTensor, pipe_id: int) -> nl.NkiTensor:
    """Lane-owned LNC2 rows ``[T, H]`` as a residual tile on both programs.

    In the tile layout program ``p``'s half of the columns is exactly partitions
    ``[p * P_MAX / 2, (p + 1) * P_MAX / 2)``: each program loads its own and the two swap halves over
    ``pipe_id``, so the norm runs on all 128 partitions instead of a row's single lane.
    """
    pid = nl.program_id(0)
    T, H = x_shard.shape
    h1 = H // P_MAX
    half = P_MAX // 2
    flat = nl.ndarray((P_MAX, T * h1), dtype=x_shard.dtype, buffer=nl.sbuf)
    own, peer = pid * half, (1 - pid) * half
    nisa.dma_copy(
        dst=flat[own : own + half, 0 : T * h1],
        src=x_shard.ap(pattern=[[h1, half], [H, T], [1, h1]], offset=own * h1),
        **_STATIC_DMA,
    )
    swap_lane_halves(flat, own, peer, half, T * h1, pipe_id)
    return flat.reshape((P_MAX, T, h1))


def load_lane_residual_sum_lnc2(
    x_shard: nl.NkiTensor, delta: nl.NkiTensor, sum_out: nl.NkiTensor, pipe_id: int
) -> nl.NkiTensor:
    """:func:`load_lane_residual_lnc2` of ``x_shard + delta``, both lane-owned LNC2 rows ``[T, H]``.

    Each program adds its own halves on chip, rounding once to the residual dtype as an HBM add would,
    writes its half of the sum into the lane-owned rows ``sum_out``, and the two swap halves.
    """
    pid = nl.program_id(0)
    T, H = x_shard.shape
    h1 = H // P_MAX
    half = P_MAX // 2
    own, peer = pid * half, (1 - pid) * half
    flat = nl.ndarray((P_MAX, T * h1), dtype=x_shard.dtype, buffer=nl.sbuf)
    # The delta lands on the same partitions as this program's half: elementwise operands must start on one.
    delta_sb = nl.ndarray((P_MAX, T * h1), dtype=delta.dtype, buffer=nl.sbuf)
    lanes = slice(own, own + half)
    pattern = [[h1, half], [H, T], [1, h1]]
    nisa.dma_copy(dst=flat[lanes, 0 : T * h1], src=x_shard.ap(pattern=pattern, offset=own * h1), **_STATIC_DMA)
    nisa.dma_copy(dst=delta_sb[lanes, 0 : T * h1], src=delta.ap(pattern=pattern, offset=own * h1), **_STATIC_DMA)
    nisa.tensor_tensor(
        dst=flat[lanes, 0 : T * h1], data1=flat[lanes, 0 : T * h1], data2=delta_sb[lanes, 0 : T * h1], op=nl.add
    )
    nisa.dma_copy(dst=sum_out.ap(pattern=pattern, offset=own * h1), src=flat[lanes, 0 : T * h1], **_STATIC_DMA)
    swap_lane_halves(flat, own, peer, half, T * h1, pipe_id)
    return flat.reshape((P_MAX, T, h1))


def store_rows(rows_hbm: nl.NkiTensor, tile: nl.NkiTensor) -> None:
    """Write a tile into the first ``H`` columns of HBM rows ``[T, W]``, ``W >= H``."""
    _, T, H1 = tile.shape
    nisa.dma_copy(dst=_tile_ap(rows_hbm, T, P_MAX * H1), src=tile, **_STATIC_DMA)


def rmsnorm_residual(residual: nl.NkiTensor, gamma: nl.NkiTensor, eps: float) -> nl.NkiTensor:
    """Return ``residual * rsqrt(mean(residual^2) + eps) * gamma`` as a new tile; ``gamma`` is ``[1, H]``.

    Each partition reduces its ``H1`` squares, and one fp32 matmul against a ones matrix sums the
    partials across partitions and broadcasts the total back to all of them. The scaling then matches
    the row-tile norm, ``(x * inv_rms) * gamma`` in fp32, rounded once to the residual dtype.
    """
    _, T, H1 = residual.shape
    gamma_sb = nl.ndarray((P_MAX, H1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=gamma_sb, src=gamma.reshape((P_MAX, H1)), **_STATIC_DMA)

    squares = nl.ndarray((P_MAX, H1), dtype=nl.float32, buffer=nl.sbuf)
    partial = nl.ndarray((P_MAX, T), dtype=nl.float32, buffer=nl.sbuf)
    for t in range(T):
        nisa.activation_reduce(
            dst=squares,
            op=nl.square,
            data=residual.select(dim=1, index=t),
            reduce_op=nl.add,
            reduce_res=partial[0:P_MAX, t : t + 1],
        )
    ones = nl.ndarray((P_MAX, P_MAX), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(ones, value=1.0)
    total = nl.ndarray((P_MAX, T), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=total, stationary=ones, moving=partial)
    inv_rms = nl.ndarray((P_MAX, T), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=inv_rms, op=nl.rsqrt, data=total, scale=1.0 / (P_MAX * H1), bias=eps)

    normed = nl.ndarray(residual.shape, dtype=residual.dtype, buffer=nl.sbuf)
    for t in range(T):
        nisa.scalar_tensor_tensor(
            dst=normed.select(dim=1, index=t),
            data=residual.select(dim=1, index=t),
            op0=nl.multiply,
            operand0=inv_rms[0:P_MAX, t : t + 1],
            op1=nl.multiply,
            operand1=gamma_sb,
        )
    return normed


def _residual_add_lnc2(
    out: nl.NkiTensor,
    residual: nl.NkiTensor,
    delta: nl.NkiTensor,
) -> None:
    """Publish one BF16 residual into a caller-owned shared-HBM output."""
    grid_ndim, num_programs, shard_id = get_verified_program_sharding_info(
        "glm53_decode_giga_residual",
        (1,),
        len(_LNC_CORES),
    )
    kernel_assert(
        grid_ndim == 1 and num_programs == len(_LNC_CORES),
        "[GLM5.3 Residual Stream] residual publication requires a one-dimensional LNC2 launch",
    )
    width_per_program = HIDDEN_SIZE // num_programs
    residual_shard = residual.reshape_dim(
        dim=1,
        shape=[num_programs, width_per_program],
    ).select(dim=1, index=shard_id)
    delta_shard = delta.reshape_dim(
        dim=1,
        shape=[num_programs, width_per_program],
    ).select(dim=1, index=shard_id)
    out_shard = out.reshape_dim(
        dim=1,
        shape=[num_programs, width_per_program],
    ).select(dim=1, index=shard_id)
    nisa.dma_compute(
        dst=out_shard,
        srcs=[residual_shard, delta_shard],
        scales=[1.0, 1.0],
        reduce_op=nl.add,
    )
    nisa.core_barrier(data=out, cores=_LNC_CORES)


def residual_add(
    residual: nl.NkiTensor,
    delta: nl.NkiTensor,
    name: str,
) -> nl.NkiTensor:
    """Return ``residual + delta``, published to a new shared-HBM residual."""
    out = nl.ndarray(residual.shape, dtype=nl.bfloat16, buffer=nl.shared_hbm, name=unique_name(name))
    _residual_add_lnc2(out=out, residual=residual, delta=delta)
    return out
