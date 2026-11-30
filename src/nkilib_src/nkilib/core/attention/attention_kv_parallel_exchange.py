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
"""Cross-rank exchange and merge of KV-parallel attention partials.

An all_to_all moves each rank's normalized partials and softmax stats to the rank that owns their heads, which
merges them with online softmax.
"""

import math
from typing import Any, Sequence

import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl

from ..utils.allocator import sizeinbytes
from ..utils.kernel_assert import kernel_assert
from ..utils.kernel_helpers import div_ceil
from ..utils.modular_allocator import ModularAllocator

P_MAX = nl.tile_size.pmax

# Batched merge: many 128-token tiles per instruction.
_MERGE_STATS_COLS = nl.tile_size.psum_bank_fmax  # fp32 stats columns per group: one PSUM bank
_PSUM_BANK_BYTES = nl.tile_size.psum_bank_fmax * 4  # bytes per partition of one PSUM bank (fp32 free size x 4)
_MERGE_PARTIAL_ELEMS = 4096  # partial elements per partition per load
_MERGE_SUB_TILES = 8  # tiles per partial load
_MERGE_PREFETCH = 2  # partial loads issued ahead of the compute


def kvp_exchange_supported(
    group_size: int, seq_len: int, head_dim: int, out_dtype: Any, tp_out: bool, stats_layout: str
) -> bool:
    """Whether kvp_exchange_and_merge takes these buffers ("token": S % 128 == 0; "native": batched-merge shapes)."""
    if stats_layout == "token":
        return seq_len % P_MAX == 0
    return seq_len % (2 * P_MAX) == 0 and _batched_supported(
        group_size=group_size, rows=seq_len // 2, head_dim=head_dim, out_dtype=out_dtype, tp_out=tp_out
    )


def kvp_exchange_and_merge(
    partial: nl.NkiTensor | Sequence[nl.NkiTensor],
    neg_max: nl.NkiTensor | Sequence[nl.NkiTensor],
    sum_recip: nl.NkiTensor | Sequence[nl.NkiTensor],
    out: nl.NkiTensor,
    stats_layout: str,
    replica_groups: ncc.ReplicaGroup,
    collective_hbm: nl.MemoryRegion,
    group_size: int,
    q_heads_per_rank: int,
    lnc_degree: int,
    shard_id: int,
    seq_len: int,
    head_dim: int,
    out_dtype: Any,
    tp_out: bool,
    rows_per_block: int = 0,
) -> None:
    """
    Exchange this rank's partials and stats across the replica group and merge the rows of its own heads.

    Args:
        partial (nl.NkiTensor | list): normalized partial outputs o / l, q.dtype. "token": [total_heads, S, D].
            "native": two [total_heads, S // 2, D] tensors; row r of part p is row (r // B) * 2 * B + p * B + r % B
            of the head, B = rows_per_block.
        neg_max (nl.NkiTensor | list): -max of each row, fp32. "token": [total_heads, S]. "native": two
            [total_heads, 128, S // 256] tensors; element [h, i, g] of part p is part row 128 * g + i.
        sum_recip (nl.NkiTensor | list): 1 / sum of each row, fp32, laid out like neg_max.
        out (nl.NkiTensor): [q_heads_per_rank, D, S] if tp_out else [q_heads_per_rank, S, D], the merged rows.
        stats_layout (str): "native" (two tensors per quantity, since a collective reads whole tensors) or "token".
        replica_groups (ReplicaGroup): the KV-parallel replica group.
        collective_hbm: HBM buffer kind of the receive buffers (private_hbm at LNC1, shared_hbm otherwise).
        group_size (int): ranks in the replica group.
        q_heads_per_rank (int): heads of out on each rank.
        lnc_degree (int): NeuronCores per rank.
        shard_id (int): this NeuronCore's index in the rank.
        seq_len (int): S.
        head_dim (int): D.
        out_dtype: dtype of out.
        tp_out (bool): out is [heads, D, S].
        rows_per_block (int): B of the "native" layout; required for "native", unused for "token".

    Returns:
        None: out is written in place.

    Notes:
        - The merged row is sum_r f_r p_r with f_r = l_r exp(m_r - m) / sum_r' l_r' exp(m_r' - m), m = max_r m_r,
          where p_r, -m_r and 1 / l_r are rank r's partial, neg_max and sum_recip.
        - The stats travel as raw q.dtype bits in the partials' all_to_all. "native" buffers move one part per
          call, so part 0 merges while part 1 moves; "token" buffers move in one call.
        - Every NC of the rank calls it after the attention has written all buffers: a running collective holds
          the GpSimd queue, so nothing in the attention may run during it. It allocates SBUF from address 0, so
          no SBUF data of the caller survives the call.
        - Shapes the batched merge does not take use the per-tile merge ("token" buffers only).
    """
    kernel_assert(stats_layout in ("native", "token"), f"unknown stats layout {stats_layout}")
    kernel_assert(
        kvp_exchange_supported(
            group_size=group_size,
            seq_len=seq_len,
            head_dim=head_dim,
            out_dtype=out_dtype,
            tp_out=tp_out,
            stats_layout=stats_layout,
        ),
        f"{stats_layout} exchange buffers of S {seq_len}, G {group_size}, D {head_dim} are not supported",
    )
    native = stats_layout == "native"
    if native:
        kernel_assert(
            all(isinstance(t, (list, tuple)) and len(t) == 2 for t in (partial, neg_max, sum_recip)),
            "native exchange buffers are two tensors per quantity (a collective reads whole tensors)",
        )
        rows = seq_len // 2
        block = rows_per_block
        kernel_assert(
            block > 0 and rows % block == 0 and block % P_MAX == 0,
            f"rows_per_block {block} must divide {rows} in tiles",
        )
        parts = [(partial[p], neg_max[p], sum_recip[p], p * block, rows, block) for p in range(2)]
    else:
        parts = [(partial, neg_max, sum_recip, 0, seq_len, seq_len)]
    batched = _batched_supported(
        group_size=group_size, rows=parts[0][4], head_dim=head_dim, out_dtype=out_dtype, tp_out=tp_out
    )
    exchange_args = dict(
        replica_groups=replica_groups,
        collective_hbm=collective_hbm,
        group_size=group_size,
        q_heads_per_rank=q_heads_per_rank,
    )
    if native:
        recvs = [_exchange_all_to_all(parts=[part], tag=f"_{p}", **exchange_args)[0] for p, part in enumerate(parts)]
    else:
        recvs = _exchange_all_to_all(parts=parts, tag="", **exchange_args)
    merge_args = dict(
        out=out,
        group_size=group_size,
        q_heads_per_rank=q_heads_per_rank,
        lnc_degree=lnc_degree,
        shard_id=shard_id,
        seq_len=seq_len,
        head_dim=head_dim,
        out_dtype=out_dtype,
        tp_out=tp_out,
    )
    for (recv_out, recv_neg_max, recv_sum_recip), (_, _, _, row0, rows, block) in zip(recvs, parts):
        recv_args = dict(recv_out=recv_out, recv_neg_max=recv_neg_max, recv_sum_recip=recv_sum_recip)
        if batched:
            _merge_batched(**recv_args, **merge_args, native=native, rows=rows, row0=row0, block=block)
        else:
            _merge_per_tile(**recv_args, **merge_args)


def _exchange_all_to_all(
    parts: list,
    replica_groups: ncc.ReplicaGroup,
    collective_hbm: nl.MemoryRegion,
    group_size: int,
    q_heads_per_rank: int,
    tag: str,
) -> list:
    """One coalesced all_to_all of every part's partials and stats; returns each part's received tensors."""
    srcs, dsts, recvs = [], [], []
    for p, (part, neg_max, sum_recip, _, _, _) in enumerate(parts):
        recv = []
        for name, src in (("out", part), ("neg_max", neg_max), ("sum_recip", sum_recip)):
            shape = (group_size, q_heads_per_rank) + tuple(src.shape[1:])
            recv.append(nl.ndarray(shape, dtype=src.dtype, buffer=collective_hbm, name=f"kvp_recv_{name}{tag}_{p}"))
        recvs.append(recv)
        srcs.append(part)
        dsts.append(recv[0])
        # One collective takes one dtype: the fp32 stats travel as raw bits of the partials' dtype.
        for src, dst in ((neg_max, recv[1]), (sum_recip, recv[2])):
            if str(part.dtype) != str(nl.float32):
                src, dst = src.view(part.dtype), dst.view(part.dtype)
            srcs.append(src)
            dsts.append(dst)
    ncc.all_to_all(dsts=dsts, srcs=srcs, replica_group=replica_groups, collective_dim=0)
    return recvs


def _largest_divisor_at_most(n: int, cap: int) -> int:
    """Largest divisor of n that is at most cap (at least 1)."""
    d = max(1, min(n, cap))
    while n % d != 0:
        d -= 1
    return d


def _batched_supported(group_size: int, rows: int, head_dim: int, out_dtype: Any, tp_out: bool) -> bool:
    """Shapes the batched merge handles; the rest take the per-tile merge."""
    return (
        rows % P_MAX == 0
        and group_size <= P_MAX
        and group_size * head_dim <= _MERGE_PARTIAL_ELEMS * 2
        and (head_dim <= P_MAX or not tp_out)
        and str(out_dtype) in (str(nl.bfloat16), str(nl.float16), str(nl.float32))
    )


def _global_row(local: int, row0: int, block: int) -> int:
    """Row of out holding part-local row local of a part that starts at row0 and holds every other block rows."""
    block_idx, offset = divmod(local, block)
    return block_idx * 2 * block + row0 + offset


def _local_heads(shard_id: int, q_heads_per_rank: int, lnc_degree: int) -> list:
    """This NC's share of the rank's output heads."""
    per_nc = div_ceil(q_heads_per_rank, lnc_degree)
    return [pos for pos in range(shard_id * per_nc, (shard_id + 1) * per_nc) if pos < q_heads_per_rank]


def _merge_per_tile(
    recv_out: nl.NkiTensor,
    recv_neg_max: nl.NkiTensor,
    recv_sum_recip: nl.NkiTensor,
    out: nl.NkiTensor,
    group_size: int,
    q_heads_per_rank: int,
    lnc_degree: int,
    shard_id: int,
    seq_len: int,
    head_dim: int,
    out_dtype: Any,
    tp_out: bool,
) -> None:
    """
    Merge one 128-token tile at a time ("token" buffers, shapes the batched merge does not take).

    recv_out [group_size, q_heads_per_rank, S, D], stats [group_size, q_heads_per_rank, S].
    """
    allocator = ModularAllocator()
    neg_max_sbuf = allocator.alloc_sbuf_tensor((P_MAX, group_size), nl.float32)
    sum_recip_sbuf = allocator.alloc_sbuf_tensor((P_MAX, group_size), nl.float32)
    global_neg_max = allocator.alloc_sbuf_tensor((P_MAX, 1), nl.float32)
    factors = allocator.alloc_sbuf_tensor((P_MAX, group_size), nl.float32)
    exp_term = allocator.alloc_sbuf_tensor((P_MAX, group_size), nl.float32)
    recip = allocator.alloc_sbuf_tensor((P_MAX, group_size), nl.float32)
    factor_sum = allocator.alloc_sbuf_tensor((P_MAX, 1), nl.float32)
    factor_sum_recip = allocator.alloc_sbuf_tensor((P_MAX, 1), nl.float32)
    out_tile = allocator.alloc_sbuf_tensor((P_MAX, head_dim), nl.float32)
    partial_tile = allocator.alloc_sbuf_tensor((P_MAX, head_dim), nl.float32)
    scaled = allocator.alloc_sbuf_tensor((P_MAX, head_dim), nl.float32)
    out_tile_cast = allocator.alloc_sbuf_tensor((P_MAX, head_dim), out_dtype)
    out_tile_tp_psum = nl.ndarray((head_dim, P_MAX), dtype=nl.float32, buffer=nl.psum) if tp_out else None
    out_tile_tp_sbuf = allocator.alloc_sbuf_tensor((head_dim, P_MAX), out_dtype) if tp_out else None

    for pos in _local_heads(shard_id=shard_id, q_heads_per_rank=q_heads_per_rank, lnc_degree=lnc_degree):
        for tile_start in range(0, seq_len, P_MAX):
            tile_size = min(P_MAX, seq_len - tile_start)
            # stats[tile, rank]: tokens on partitions, ranks on the free axis.
            for stat_sbuf, recv_stat in ((neg_max_sbuf, recv_neg_max), (sum_recip_sbuf, recv_sum_recip)):
                nisa.dma_copy(
                    dst=stat_sbuf[:tile_size, :],
                    src=recv_stat[:, pos, nl.ds(tile_start, tile_size)].permute((1, 0)),
                )

            nisa.tensor_reduce(
                dst=global_neg_max[:tile_size, :],
                op=nl.minimum,
                data=neg_max_sbuf[:tile_size, :],
                axis=[1],
                keepdims=True,
            )
            nisa.activation(
                dst=exp_term[:tile_size, :],
                op=nl.exp,
                data=neg_max_sbuf[:tile_size, :],
                scale=-1.0,
                bias=global_neg_max[:tile_size, :],
            )
            nisa.activation(dst=recip[:tile_size, :], op=nl.reciprocal, data=sum_recip_sbuf[:tile_size, :])
            nisa.tensor_tensor(
                dst=factors[:tile_size, :], data1=exp_term[:tile_size, :], data2=recip[:tile_size, :], op=nl.multiply
            )
            nisa.tensor_reduce(
                dst=factor_sum[:tile_size, :], op=nl.add, data=factors[:tile_size, :], axis=[1], keepdims=True
            )
            nisa.activation(dst=factor_sum_recip[:tile_size, :], op=nl.reciprocal, data=factor_sum[:tile_size, :])
            nisa.activation(
                dst=factors[:tile_size, :],
                op=nl.copy,
                data=factors[:tile_size, :],
                scale=factor_sum_recip[:tile_size, :],
            )

            nisa.memset(out_tile, 0)
            for rank_idx in range(group_size):
                nisa.dma_copy(
                    dst=partial_tile[:tile_size, :], src=recv_out[rank_idx, pos, nl.ds(tile_start, tile_size), :]
                )
                nisa.tensor_scalar(
                    dst=scaled[:tile_size, :],
                    data=partial_tile[:tile_size, :],
                    op0=nl.multiply,
                    operand0=factors[:tile_size, nl.ds(rank_idx, 1)],
                )
                nisa.tensor_tensor(
                    dst=out_tile[:tile_size, :], data1=out_tile[:tile_size, :], data2=scaled[:tile_size, :], op=nl.add
                )

            nisa.tensor_copy(dst=out_tile_cast[:tile_size, :], src=out_tile[:tile_size, :])
            if tp_out:
                nisa.nc_transpose(out_tile_tp_psum[:, :tile_size], out_tile[:tile_size, :])
                nisa.tensor_copy(dst=out_tile_tp_sbuf[:, :tile_size], src=out_tile_tp_psum[:, :tile_size])
                nisa.dma_copy(dst=out[pos, :, nl.ds(tile_start, tile_size)], src=out_tile_tp_sbuf[:, :tile_size])
            else:
                nisa.dma_copy(dst=out[pos, nl.ds(tile_start, tile_size), :], src=out_tile_cast[:tile_size, :])


def _merge_load_stats_token(
    stats_raw: list[nl.NkiTensor],
    recv_stats: list[nl.NkiTensor],
    pos: int,
    sg_start: int,
    group_size: int,
    st_tiles: int,
    sg_groups: int,
):
    """Token stats, one group: row rank * st_tiles + t, column g * 128 + p holds tile sg_start + g * st_tiles + t."""
    for rank_idx in range(group_size):
        for raw, recv in zip(stats_raw, recv_stats):
            group_rows = recv[rank_idx, pos, nl.ds(sg_start * P_MAX, sg_groups * st_tiles * P_MAX)]
            nisa.dma_copy(
                dst=raw[nl.ds(rank_idx * st_tiles, st_tiles), :],
                src=group_rows.reshape_dim(0, (sg_groups, st_tiles, P_MAX)).permute((1, 0, 2)),
            )


def _merge_load_stats_native(
    stats: list[nl.NkiTensor],
    recv_stats: list[nl.NkiTensor],
    pos: int,
    sg_start: int,
    st_tiles: int,
    sg_groups: int,
):
    """
    Native stats, one group, already one token per partition: column (g * group_size + rank) * st_tiles + t
    holds rank's stat of tile sg_start + g * st_tiles + t.
    """
    for st, recv in zip(stats, recv_stats):
        group_tiles = recv[:, pos, :, nl.ds(sg_start, sg_groups * st_tiles)]
        nisa.dma_copy(dst=st, src=group_tiles.reshape_dim(2, (sg_groups, st_tiles)).permute((1, 2, 0, 3)))


def _merge_stats_weights(
    weights: nl.NkiTensor,
    neg_max_t: nl.NkiTensor,
    sum_recip_t: nl.NkiTensor,
    tile_min: nl.NkiTensor,
    tile_sum: nl.NkiTensor,
    exp_term: nl.NkiTensor,
    recip: nl.NkiTensor,
    group_size: int,
    st_tiles: int,
    sg_groups: int,
):
    """
    Per-rank merge weights of one stats group, one token per partition (the per-tile merge's math, one pass per op).

    Column (g * group_size + rank) * st_tiles + t of the stats and of weights belongs to tile g * st_tiles + t.
    """
    rank_major = (P_MAX, sg_groups, group_size, st_tiles)
    per_tile = (P_MAX, sg_groups, st_tiles)
    neg_max_by_tile = neg_max_t.reshape(rank_major).permute((0, 1, 3, 2))
    nisa.tensor_reduce(dst=tile_min.reshape(per_tile), op=nl.minimum, data=neg_max_by_tile, axis=[3])
    # exp(global_neg_max - neg_max) as exp(-(neg_max - global_neg_max)): the same rounded argument.
    nisa.tensor_tensor(
        dst=exp_term.reshape(rank_major),
        data1=neg_max_t.reshape(rank_major),
        data2=tile_min.reshape(per_tile).expand_dim(2).broadcast(2, group_size),
        op=nl.subtract,
        engine=nisa.engine.vector,
    )
    nisa.activation(dst=exp_term, op=nl.exp, data=exp_term, scale=-1.0)
    nisa.activation(dst=recip, op=nl.reciprocal, data=sum_recip_t)
    nisa.tensor_tensor(dst=weights, data1=exp_term, data2=recip, op=nl.multiply, engine=nisa.engine.vector)
    nisa.tensor_reduce(
        dst=tile_sum.reshape(per_tile), op=nl.add, data=weights.reshape(rank_major).permute((0, 1, 3, 2)), axis=[3]
    )
    nisa.activation(dst=tile_sum, op=nl.reciprocal, data=tile_sum)
    nisa.tensor_tensor(
        dst=weights.reshape(rank_major),
        data1=weights.reshape(rank_major),
        data2=tile_sum.reshape(per_tile).expand_dim(2).broadcast(2, group_size),
        op=nl.multiply,
        engine=nisa.engine.vector,
    )


def _merge_batched(
    recv_out: nl.NkiTensor,
    recv_neg_max: nl.NkiTensor,
    recv_sum_recip: nl.NkiTensor,
    out: nl.NkiTensor,
    native: bool,
    group_size: int,
    q_heads_per_rank: int,
    lnc_degree: int,
    shard_id: int,
    seq_len: int,
    head_dim: int,
    rows: int,
    row0: int,
    block: int,
    out_dtype: Any,
    tp_out: bool,
) -> None:
    """
    Merge the part's rows of this NC's heads (local row r is out row _global_row(r, row0, block)), many 128-token
    tiles per instruction.

    recv_out [group_size, q_heads_per_rank, rows, D]; stats [group_size, q_heads_per_rank, rows] ("token":
    loaded as contiguous rows and transposed on the PE) or [group_size, q_heads_per_rank, 128, rows / 128]
    ("native": loaded one token per partition). Each partial load is merged with one multiply and
    group_size - 1 adds in rank order; partials load in their own dtype and the sum runs in fp32.
    """
    heads = _local_heads(shard_id=shard_id, q_heads_per_rank=q_heads_per_rank, lnc_degree=lnc_degree)
    if len(heads) == 0:
        return
    allocator = ModularAllocator()
    num_tiles = rows // P_MAX
    st_tiles = _largest_divisor_at_most(num_tiles, P_MAX // group_size)
    st_rows = group_size * st_tiles
    # At most 16 transposes per group bounds the raw stats rows to 8 KiB per partition.
    sg_groups = _largest_divisor_at_most(num_tiles // st_tiles, min(_MERGE_STATS_COLS // st_rows, 16))
    sg_tiles = sg_groups * st_tiles
    sg_cols = sg_groups * st_rows
    # A step's tiles stay inside one block of the part, so their out rows are contiguous.
    sub_tiles = _largest_divisor_at_most(
        math.gcd(st_tiles, block // P_MAX), min(_MERGE_SUB_TILES, _MERGE_PARTIAL_ELEMS // (group_size * head_dim))
    )
    # The transposed tiles of one output write share one PSUM bank.
    out_tiles = _largest_divisor_at_most(sub_tiles, _PSUM_BANK_BYTES // (P_MAX * sizeinbytes(out_dtype)))
    # tp_out: tp_tiles adjacent tiles share one transpose when head_dim < 128.
    tp_tiles = _largest_divisor_at_most(out_tiles, max(1, P_MAX // head_dim))
    tp_count = out_tiles // tp_tiles
    num_bufs = _MERGE_PREFETCH + 1

    if native:
        stats_t = [allocator.alloc_sbuf_tensor((P_MAX, sg_cols), nl.float32) for _ in range(2)]
    else:
        stats_raw = [allocator.alloc_sbuf_tensor((st_rows, sg_groups * P_MAX), nl.float32) for _ in range(2)]
        stats_t = [nl.ndarray((P_MAX, sg_cols), dtype=nl.float32, buffer=nl.psum) for _ in range(2)]
    tile_min = allocator.alloc_sbuf_tensor((P_MAX, sg_tiles), nl.float32)
    tile_sum = allocator.alloc_sbuf_tensor((P_MAX, sg_tiles), nl.float32)
    exp_term = allocator.alloc_sbuf_tensor((P_MAX, sg_cols), nl.float32)
    recip = allocator.alloc_sbuf_tensor((P_MAX, sg_cols), nl.float32)
    weights = allocator.alloc_sbuf_tensor((P_MAX, sg_cols), nl.float32, block_dim=[2], num_free_tiles=[2])
    partials = allocator.alloc_sbuf_tensor(
        (P_MAX, group_size * sub_tiles * head_dim), recv_out.dtype, block_dim=[num_bufs], num_free_tiles=[num_bufs]
    )
    acc_bufs = None
    if str(recv_out.dtype) != str(nl.float32):
        acc_bufs = allocator.alloc_sbuf_tensor(
            (P_MAX, group_size * sub_tiles * head_dim), nl.float32, block_dim=[2], num_free_tiles=[2]
        )
    merged = allocator.alloc_sbuf_tensor((P_MAX, sub_tiles * head_dim), out_dtype, block_dim=[2], num_free_tiles=[2])
    if tp_out:
        tp_shape = (tp_tiles * head_dim, tp_count * P_MAX)
        merged_tp_psum = [nl.ndarray(tp_shape, dtype=out_dtype, buffer=nl.psum) for _ in range(2)]
        merged_tp = allocator.alloc_sbuf_tensor(tp_shape, out_dtype, block_dim=[2], num_free_tiles=[2])

    groups = [(pos, sg_start) for pos in heads for sg_start in range(0, num_tiles, sg_tiles)]
    steps = [(group_idx, t0) for group_idx in range(len(groups)) for t0 in range(0, sg_tiles, sub_tiles)]
    mid_t0 = (sg_tiles // sub_tiles // 2) * sub_tiles
    recv_stats = [recv_neg_max, recv_sum_recip]

    def _load_stats(group_idx: int):
        pos, sg_start = groups[group_idx]
        if native:
            _merge_load_stats_native(
                stats=stats_t, recv_stats=recv_stats, pos=pos, sg_start=sg_start, st_tiles=st_tiles, sg_groups=sg_groups
            )
        else:
            _merge_load_stats_token(
                stats_raw=stats_raw,
                recv_stats=recv_stats,
                pos=pos,
                sg_start=sg_start,
                group_size=group_size,
                st_tiles=st_tiles,
                sg_groups=sg_groups,
            )

    def _weights(group_idx: int):
        if not native:
            # Token stats arrive as rows; the PE turns them one token per partition.
            for g in range(sg_groups):
                for st_psum, raw in zip(stats_t, stats_raw):
                    nisa.nc_transpose(dst=st_psum[:, nl.ds(g * st_rows, st_rows)], data=raw[:, nl.ds(g * P_MAX, P_MAX)])
        _merge_stats_weights(
            weights[group_idx % 2], *stats_t, tile_min, tile_sum, exp_term, recip, group_size, st_tiles, sg_groups
        )

    _load_stats(0)
    _weights(0)

    rank_cols = sub_tiles * head_dim
    out_group = 0
    for step_idx in range(len(steps) + _MERGE_PREFETCH):
        # Issue the partial load _MERGE_PREFETCH steps ahead of its compute.
        if step_idx < len(steps):
            group_idx, t0 = steps[step_idx]
            pos, sg_start = groups[group_idx]
            tile_start = (sg_start + t0) * P_MAX
            for rank_idx in range(group_size):
                rank_rows = recv_out[rank_idx, pos, nl.ds(tile_start, sub_tiles * P_MAX), :]
                nisa.dma_copy(
                    dst=partials[step_idx % num_bufs][:, nl.ds(rank_idx * rank_cols, rank_cols)],
                    src=rank_rows.reshape_dim(0, (sub_tiles, P_MAX)).permute((1, 0, 2)),
                )
        k = step_idx - _MERGE_PREFETCH
        if k < 0:
            continue
        group_idx, t0 = steps[k]
        pos, sg_start = groups[group_idx]
        next_group = group_idx + 1
        if next_group < len(groups) and t0 == 0:
            _load_stats(next_group)
        if next_group < len(groups) and t0 == mid_t0:
            _weights(next_group)

        # out = sum_r(weight_r * partial_r): one broadcast multiply for all ranks and tiles,
        # then the ranks added in order, as the per-tile merge does.
        part = partials[k % num_bufs]
        merged_tile = merged[k % 2]
        g, ti0 = divmod(t0, st_tiles)
        weight = (
            weights[group_idx % 2][:, nl.ds(g * st_rows, st_rows)]
            .reshape((P_MAX, group_size, st_tiles))[:, :, nl.ds(ti0, sub_tiles)]
            .expand_dim(3)
            .broadcast(3, head_dim)
        )
        part_view = part.reshape((P_MAX, group_size, sub_tiles, head_dim))
        acc = part if acc_bufs is None else acc_bufs[k % 2]
        nisa.tensor_tensor(
            dst=merged_tile.reshape((P_MAX, 1, sub_tiles, head_dim))
            if group_size == 1
            else acc.reshape((P_MAX, group_size, sub_tiles, head_dim)),
            data1=part_view,
            data2=weight,
            op=nl.multiply,
            engine=nisa.engine.vector,
        )
        for rank_idx in range(1, group_size):
            nisa.tensor_tensor(
                dst=merged_tile if rank_idx == group_size - 1 else acc[:, nl.ds(0, rank_cols)],
                data1=acc[:, nl.ds(0, rank_cols)],
                data2=acc[:, nl.ds(rank_idx * rank_cols, rank_cols)],
                op=nl.add,
                engine=nisa.engine.vector,
            )

        tile_start = _global_row(local=(sg_start + t0) * P_MAX, row0=row0, block=block)
        if tp_out:
            # Transpose i covers tp_tiles adjacent tiles: row j * head_dim + d holds dim d of
            # tile o0 + i * tp_tiles + j (the PE takes one contiguous free dimension).
            for o0 in range(0, sub_tiles, out_tiles):
                tp_psum = merged_tp_psum[out_group % 2]
                tp_sbuf = merged_tp[out_group % 2]
                out_group += 1
                for i in range(tp_count):
                    t_lo = o0 + i * tp_tiles
                    nisa.nc_transpose(
                        dst=tp_psum[:, nl.ds(i * P_MAX, P_MAX)],
                        data=merged_tile[:, nl.ds(t_lo * head_dim, tp_tiles * head_dim)],
                    )
                nisa.tensor_copy(dst=tp_sbuf, src=tp_psum, engine=nisa.engine.scalar)
                o_start = tile_start + o0 * P_MAX
                _write_tp_out(
                    out=out,
                    tp_sbuf=tp_sbuf,
                    pos=pos,
                    o_start=o_start,
                    out_tiles=out_tiles,
                    tp_tiles=tp_tiles,
                    tp_count=tp_count,
                    head_dim=head_dim,
                )
        else:
            # Off the GpSimd queue, so a collective still running does not stall the write.
            out_rows = out[pos, nl.ds(tile_start, sub_tiles * P_MAX), :]
            nisa.dma_copy(
                dst=out_rows.reshape_dim(0, (sub_tiles, P_MAX)).permute((1, 0, 2)),
                src=merged_tile,
                dge_mode=nisa.dge_mode.hwdge,
                engine=nisa.engine.scalar,
            )


def _write_tp_out(
    out: nl.NkiTensor,
    tp_sbuf: nl.NkiTensor,
    pos: int,
    o_start: int,
    out_tiles: int,
    tp_tiles: int,
    tp_count: int,
    head_dim: int,
):
    """Write transposed tiles (row j * head_dim + d of tp_sbuf: dim d of tile o0 + i * tp_tiles + j) to out[pos]."""
    if tp_tiles == 1:
        nisa.dma_copy(
            dst=out[pos, :, nl.ds(o_start, out_tiles * P_MAX)],
            src=tp_sbuf,
            dge_mode=nisa.dge_mode.hwdge,
            engine=nisa.engine.scalar,
        )
        return
    out_tiles_view = out[pos, :, nl.ds(o_start, tp_count * tp_tiles * P_MAX)].reshape_dim(
        1, (tp_count, tp_tiles, P_MAX)
    )
    for j in range(tp_tiles):
        nisa.dma_copy(
            dst=out_tiles_view.select(2, j),
            src=tp_sbuf[nl.ds(j * head_dim, head_dim), :],
            dge_mode=nisa.dge_mode.hwdge,
            engine=nisa.engine.scalar,
        )
