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

"""
Segmented attention operations with block-based KV cache support.

This module provides utilities for attention computation with segmented KV cache,
supporting iterative processing of large sequences through multiple segments.
"""

import itertools
import math

import nki.isa as nisa
import nki.language as nl

from ..utils.allocator import sizeinbytes
from ..utils.attention_reduce import _MAX_FREE_TILES, reduce_one_batch
from ..utils.kernel_assert import kernel_assert
from ..utils.kernel_helpers import div_ceil, get_verified_program_sharding_info
from ..utils.logging import get_logger
from ..utils.modular_allocator import ModularAllocator
from .attention_cte import (
    _D_TILE_SIZE,
    _K_TILE_SIZE,
    _V_D_TILE_SIZE,
    _V_TILE_SIZE,
    _attention_cte,
)
from .fused_segmented_attention import (
    _NORM_TP_CHUNK_STAGES,
    _normalize_and_write_head,
    fused_segmented_attention_impl,
    fused_segmented_attention_impl_multihead,
)

logger = get_logger("attention_segmented_cte")


# KV-parallel loads of small bf16 blocks use indirect row gathers instead of load_kv_cache's one DMA
# per block: V per 32 V tiles, K as one gather-transpose per 32 V tiles in token order.

# V tiles (128 tokens each) per batched gather.
_KV_GATHER_GROUP = 32

# Block-table entries per staging DMA (the per-block path's MAX_BLOCKS_PER_LOAD).
_KV_GATHER_BT_CHUNK = 128

# Unique names for the per-call HBM staging tensors (identically shaped unnamed HBM
# tensors may be aliased by the compiler).
_kv_gather_seq = itertools.count()


def _kv_gather_supported(
    k_cache: nl.NkiTensor,
    v_cache: nl.NkiTensor,
    block_tables: nl.NkiTensor,
    k_sbuf: list[list[nl.NkiTensor]],
    v_sbuf: list[list[nl.NkiTensor]],
    num_blocks: int,
    k_pre_transposed: bool,
    fp8_packed: bool,
):
    """True when the gather path can serve this load."""
    if k_pre_transposed or fp8_packed:
        return False
    block_size = v_cache.shape[2]
    head_dim = v_cache.shape[3]
    k_tile = k_sbuf[0][0]
    v_tile = v_sbuf[0][0]
    num_tokens = num_blocks * block_size
    num_k_tiles, k_tile_rem = divmod(num_tokens, _K_TILE_SIZE)
    return (
        tuple(k_cache.shape) == tuple(v_cache.shape)
        and block_tables.dtype == nl.int32
        and k_cache.dtype == k_tile.dtype
        and v_cache.dtype == v_tile.dtype
        and sizeinbytes(k_cache.dtype) == 2
        and len(k_sbuf[0]) == 1
        and len(v_sbuf[0]) == 1
        and tuple(k_tile.shape) == (head_dim, _K_TILE_SIZE)
        and tuple(v_tile.shape) == (_V_TILE_SIZE, head_dim)
        and block_size < _V_TILE_SIZE
        and (block_size & (block_size - 1)) == 0
        and num_blocks > 0
        and k_tile_rem == 0
        and num_k_tiles <= len(k_sbuf)
        and num_tokens // _V_TILE_SIZE <= min(len(v_sbuf), 128)
    )


def _block_rows(dst: nl.NkiTensor, block_ids: nl.NkiTensor, num_kv_head: int, block_size: int, h_i: int):
    """dst = (block_ids * num_kv_head + h_i) * block_size in exact int32 math."""
    row_mult = num_kv_head * block_size
    if row_mult & (row_mult - 1) == 0:
        # Bit ops are exact and run on the Vector engine, off the GpSimd DMA queue.
        nisa.tensor_scalar(
            dst=dst,
            data=block_ids,
            op0=nl.left_shift,
            operand0=row_mult.bit_length() - 1,
            op1=nl.bitwise_or,
            operand1=h_i * block_size,
            engine=nisa.engine.vector,
        )
    else:
        # Matched as address arithmetic (TENSOR_SCALAR_ADDR), exact in int32.
        nisa.tensor_scalar(
            dst=dst, data=block_ids, op0=nl.multiply, operand0=row_mult, op1=nl.add, operand1=h_i * block_size
        )


def _clamp_block_ids(block_ids: nl.NkiTensor, num_cache_blocks: int):
    """Clamp block ids to [0, num_cache_blocks) on the Vector engine.

    Entries of a skipped block-table read are stale; clamping keeps every gather row in
    bounds, so no row (and no batched gather) depends on out-of-bounds skip handling.
    """
    nisa.tensor_scalar(
        dst=block_ids,
        data=block_ids,
        op0=nl.maximum,
        operand0=0,
        op1=nl.minimum,
        operand1=num_cache_blocks - 1,
        engine=nisa.engine.vector,
    )


def _load_kv_cache_gather(
    k_cache: nl.NkiTensor,
    v_cache: nl.NkiTensor,
    block_tables: nl.NkiTensor,
    k_sbuf: list[list[nl.NkiTensor]],
    v_sbuf: list[list[nl.NkiTensor]],
    b_i: int,
    h_i: int,
    block_table_offset: nl.NkiTensor,
    num_blocks: int,
    allocator: ModularAllocator,
):
    """Gather path of _load_kv_cache_kvp.

    Token ``t`` of the segment is row ``(bt[off + t // block_size] * num_kv_head + h_i) * block_size
    + t % block_size`` of the cache viewed as (rows, head_dim). V tile ``t // 128`` holds it on
    partition ``t % 128``; K tile ``t // 512`` holds it in column ``t % 512``.
    """
    num_kv_head = v_cache.shape[1]
    block_size = v_cache.shape[2]
    head_dim = v_cache.shape[3]
    max_blocks_per_seq = block_tables.shape[1]
    P = _V_TILE_SIZE
    blocks_per_v_tile = P // block_size
    v_tiles_per_k_tile = _K_TILE_SIZE // P
    num_v_tiles = num_blocks // blocks_per_v_tile
    num_rows = k_cache.shape[0] * num_kv_head * block_size
    k_rows = k_cache.reshape((num_rows, head_dim))
    v_rows = v_cache.reshape((num_rows, head_dim))
    i32 = nl.int32

    # V tiles per batched gather into a staging buffer (an indirect DMA has a large fixed cost).
    group = min(_KV_GATHER_GROUP, num_v_tiles)
    batched = (
        num_v_tiles % group == 0
        and (group & (group - 1)) == 0
        and group * block_size >= P
        and group % v_tiles_per_k_tile == 0
    )

    # Stage the block-table entries in the per-block path's 128-block chunks (a read past the end
    # of the table is skipped whole).
    bt_seg = nl.ndarray(
        (num_blocks, 1), dtype=block_tables.dtype, buffer=nl.private_hbm, name=f"kv_gather_bt_{next(_kv_gather_seq)}"
    )
    for chunk_start in range(0, num_blocks, _KV_GATHER_BT_CHUNK):
        chunk_blocks = min(_KV_GATHER_BT_CHUNK, num_blocks - chunk_start)
        chunk_offset = block_table_offset
        if chunk_start > 0:
            chunk_offset = allocator.alloc_sbuf_tensor(shape=(1, 1), dtype=nl.int32)
            nisa.tensor_scalar(dst=chunk_offset, data=block_table_offset, op0=nl.add, operand0=chunk_start)
        nisa.dma_copy(
            dst=bt_seg.ap(pattern=[[num_blocks, 1], [1, chunk_blocks]], offset=chunk_start),
            src=block_tables.ap(
                pattern=[[1, 1], [1, chunk_blocks]],
                offset=b_i * max_blocks_per_seq,
                scalar_offset=chunk_offset,
                indirect_dim=1,
            ),
            oob_mode=nisa.oob_mode.skip,
        )

    # Token-order row table: entry (q, c) is token c * P + q (K gathers and unbatched V gathers).
    win = (num_v_tiles - 1) * blocks_per_v_tile + 1
    pos = allocator.alloc_sbuf_tensor(shape=(P, 1), dtype=i32)
    nisa.iota(pos, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    nisa.tensor_scalar(dst=pos, data=pos, op0=nl.right_shift, operand0=block_size.bit_length() - 1)
    bt_win = allocator.alloc_sbuf_tensor(shape=(P, win), dtype=i32)
    nisa.dma_copy(
        dst=bt_win,
        src=bt_seg.ap(pattern=[[1, P], [1, win]], offset=0, vector_offset=pos),
        oob_mode=nisa.oob_mode.skip,
    )
    _clamp_block_ids(bt_win, k_cache.shape[0])
    in_block = allocator.alloc_sbuf_tensor(shape=(P, num_v_tiles), dtype=i32)
    nisa.iota(in_block, pattern=[[0, num_v_tiles]], offset=0, channel_multiplier=1)
    nisa.tensor_scalar(dst=in_block, data=in_block, op0=nl.bitwise_and, operand0=block_size - 1)
    nat = allocator.alloc_sbuf_tensor(shape=(P, num_v_tiles), dtype=i32)
    _block_rows(
        dst=nat,
        block_ids=bt_win[:, ::blocks_per_v_tile],
        num_kv_head=num_kv_head,
        block_size=block_size,
        h_i=h_i,
    )
    nisa.tensor_tensor(dst=nat, data1=nat, data2=in_block, op=nl.bitwise_or, engine=nisa.engine.vector)

    if not batched:
        # Too few V tiles for the batched order: one gather per K tile and per V tile,
        # straight into the tiles.
        for t in range(0, num_v_tiles, v_tiles_per_k_tile):
            nisa.dma_transpose(
                dst=k_sbuf[t // v_tiles_per_k_tile][0],
                src=k_rows.ap(
                    pattern=[[head_dim, _K_TILE_SIZE], [1, head_dim]],
                    offset=0,
                    vector_offset=nat[:, nl.ds(t, v_tiles_per_k_tile)].view(nl.uint32),
                ),
                axes=(1, 0),
                oob_mode=nisa.oob_mode.skip,
            )
        for t in range(num_v_tiles):
            nisa.dma_copy(
                dst=v_sbuf[t][0],
                src=v_rows.ap(pattern=[[head_dim, P], [1, head_dim]], offset=0, vector_offset=nat[:, nl.ds(t, 1)]),
                oob_mode=nisa.oob_mode.skip,
            )
        return

    # Batched gather order: entry (q, c) of a group is token (q % group) * P + c * a + q // group.
    a = P // group
    rep = group * block_size // P
    snake_r = allocator.alloc_sbuf_tensor(shape=(P, group), dtype=i32)
    snake_t = allocator.alloc_sbuf_tensor(shape=(P, group), dtype=i32)
    nisa.iota(snake_r, pattern=[[0, blocks_per_v_tile], [a, rep]], offset=0, channel_multiplier=0)
    nisa.iota(snake_t, pattern=[[0, group]], offset=0, channel_multiplier=1)
    nisa.tensor_scalar(dst=snake_t, data=snake_t, op0=nl.right_shift, operand0=group.bit_length() - 1)
    nisa.tensor_tensor(dst=snake_r, data1=snake_r, data2=snake_t, op=nl.bitwise_or)
    snake_q = allocator.alloc_sbuf_tensor(shape=(P, 1), dtype=i32)
    nisa.iota(snake_q, pattern=[[0, 1]], offset=0, channel_multiplier=blocks_per_v_tile)
    snake_pos = allocator.alloc_sbuf_tensor(shape=(P, 1), dtype=i32)
    snake_win = allocator.alloc_sbuf_tensor(shape=(P, blocks_per_v_tile), dtype=i32)
    snake = allocator.alloc_sbuf_tensor(shape=(P, group), dtype=i32)
    v_stage = allocator.alloc_sbuf_tensor(shape=(P, group * head_dim), dtype=v_cache.dtype, align_to=32)
    k_stage = allocator.alloc_sbuf_tensor(shape=(head_dim, group * P), dtype=k_cache.dtype, align_to=32)

    copy_engines = (nisa.engine.vector, nisa.engine.scalar)
    n_copy = 0
    for t0 in range(0, num_v_tiles, group):
        nisa.dma_transpose(
            dst=k_stage,
            src=k_rows.ap(
                pattern=[[head_dim, group * P], [1, head_dim]],
                offset=0,
                vector_offset=nat[:, nl.ds(t0, group)].view(nl.uint32),
            ),
            axes=(1, 0),
            oob_mode=nisa.oob_mode.skip,
        )
        for i in range(group // v_tiles_per_k_tile):
            nisa.tensor_copy(
                dst=k_sbuf[t0 // v_tiles_per_k_tile + i][0],
                src=k_stage[:, nl.ds(i * _K_TILE_SIZE, _K_TILE_SIZE)],
                engine=copy_engines[n_copy % 2],
            )
            n_copy += 1

        # t0 * bpv is a multiple of group * bpv, so OR adds it.
        nisa.tensor_scalar(
            dst=snake_pos,
            data=snake_q,
            op0=nl.bitwise_and,
            operand0=group * blocks_per_v_tile - 1,
            op1=nl.bitwise_or,
            operand1=t0 * blocks_per_v_tile,
        )
        nisa.dma_copy(
            dst=snake_win,
            src=bt_seg.ap(pattern=[[1, P], [1, blocks_per_v_tile]], offset=0, vector_offset=snake_pos),
            oob_mode=nisa.oob_mode.skip,
        )
        _clamp_block_ids(snake_win, k_cache.shape[0])
        _block_rows(
            dst=snake,
            block_ids=snake_win.expand_dim(2).broadcast(2, rep),
            num_kv_head=num_kv_head,
            block_size=block_size,
            h_i=h_i,
        )
        nisa.tensor_tensor(dst=snake, data1=snake, data2=snake_r, op=nl.bitwise_or, engine=nisa.engine.vector)
        nisa.dma_copy(
            dst=v_stage,
            src=v_rows.ap(pattern=[[head_dim, P * group], [1, head_dim]], offset=0, vector_offset=snake),
            oob_mode=nisa.oob_mode.skip,
        )
        for c in range(group):
            nisa.tensor_copy(
                dst=v_sbuf[t0 + c][0],
                src=v_stage[:, nl.ds(c * head_dim, head_dim)],
                engine=copy_engines[n_copy % 2],
            )
            n_copy += 1


def _q_head_ap(q: nl.NkiTensor, batch_id: int, num_tokens: int, tp_q: bool, seq_start: int = 0):
    """One head's Q rows as an access pattern over ``q``, honouring ``q``'s real strides.

    ``q``'s declared shape is ``(bs_q, seqlen_q, head_dim)`` when ``tp_q`` and the
    transpose otherwise, but ``q`` may be a *view* of a larger tensor rather than a dense
    one -- a caller that projects Q once over the whole sequence and passes a slice of it
    leaves the stride between heads at the full sequence length. Building the pattern out
    of ``q.shape`` assumes density and reads the wrong rows for every head past the
    first; building it out of ``q.strides`` is correct for any view and identical for a
    dense ``q``.

    ``seq_start`` selects a sub-range of the sequence, for the per-shard remainder copies.
    """
    bs_stride, dim1_stride, dim2_stride = q.strides
    if tp_q:
        # (bs_q, seqlen_q, head_dim): dim 1 is the sequence.
        pattern = [[dim1_stride, num_tokens], [dim2_stride, q.shape[2]]]
        offset = batch_id * bs_stride + seq_start * dim1_stride
    else:
        # (bs_q, head_dim, seqlen_q): dim 2 is the sequence.
        pattern = [[dim1_stride, q.shape[1]], [dim2_stride, num_tokens]]
        offset = batch_id * bs_stride + seq_start * dim2_stride
    return q.ap(pattern=pattern, offset=offset)


def floor_nisa_kernel(src_t: nl.NkiTensor, dst_t: nl.NkiTensor, p_size: int, f_size: int, allocator: ModularAllocator):
    """
    NISA implementation for floor operation using integer casting.

    Algorithm:
        casted = (int) a
        b = (float) casted
        larger = (b > a) * (casted - 1)
        smaller = (b <= a) * casted
        floor(a) = larger + smaller

    Args:
        src_t: Source tensor to compute floor of (dtype: fp32)
        dst_t: Destination tensor for floor result (dtype: int32)
        p_size: First dimension size
        f_size: Second dimension size
        allocator: SBUF allocator for temporary tensors
    """
    orig_addr = allocator.get_current_address()

    dst_cast = allocator.alloc_sbuf_tensor((p_size, f_size), nl.int32, align_to=4)
    dst_cast_back = allocator.alloc_sbuf_tensor((p_size, f_size), nl.float32, align_to=4)
    dst_cast_minus1 = allocator.alloc_sbuf_tensor((p_size, f_size), nl.int32, align_to=4)

    nisa.tensor_copy(dst=dst_cast, src=src_t)
    nisa.tensor_copy(dst=dst_cast_back, src=dst_cast)
    nisa.tensor_scalar(dst=dst_cast_minus1[...], data=dst_cast[...], op0=nl.subtract, operand0=1)

    condition = allocator.alloc_sbuf_tensor((p_size, f_size), nl.int8)
    condition_not = allocator.alloc_sbuf_tensor((p_size, f_size), nl.int8)

    nisa.tensor_tensor(dst=condition[...], data1=dst_cast_back[...], data2=src_t[...], op=nl.greater)
    nisa.tensor_scalar(dst=condition_not[...], data=condition[...], op0=nl.logical_xor, operand0=1)

    smaller = allocator.alloc_sbuf_tensor((p_size, f_size), nl.int32, align_to=4)
    larger = allocator.alloc_sbuf_tensor((p_size, f_size), nl.int32, align_to=4)
    nisa.tensor_tensor(dst=smaller[...], data1=dst_cast[...], data2=condition_not[...], op=nl.multiply)
    nisa.tensor_tensor(dst=larger[...], data1=dst_cast_minus1[...], data2=condition[...], op=nl.multiply)

    nisa.tensor_tensor(dst=dst_t, data1=larger[...], data2=smaller[...], op=nl.add)

    allocator.set_current_address(address=orig_addr)


def ceil_nisa_kernel(src_t: nl.NkiTensor, dst_t: nl.NkiTensor, p_size: int, f_size: int, allocator: ModularAllocator):
    """
    NISA implementation for ceil operation using floor.

    Algorithm:
        ceil(x) = -floor(-x)

    Args:
        src_t: Source tensor to compute ceil of (dtype: fp32)
        dst_t: Destination tensor for ceil result (dtype: int32)
        p_size: First dimension size
        f_size: Second dimension size
        allocator: SBUF allocator for temporary tensors
    """
    orig_addr = allocator.get_current_address()

    neg_src = allocator.alloc_sbuf_tensor((p_size, f_size), nl.float32, align_to=4)
    nisa.tensor_scalar(dst=neg_src[...], data=src_t[...], op0=nl.multiply, operand0=-1.0)

    # Compute floor(-x)
    floor_neg = allocator.alloc_sbuf_tensor((p_size, f_size), nl.int32, align_to=4)
    floor_nisa_kernel(src_t=neg_src, dst_t=floor_neg, p_size=p_size, f_size=f_size, allocator=allocator)

    # Negate result: -floor(-x)
    nisa.tensor_scalar(dst=dst_t[...], data=floor_neg[...], op0=nl.multiply, operand0=-1)

    allocator.set_current_address(address=orig_addr)


def load_kv_cache(
    k_cache: nl.NkiTensor,
    v_cache: nl.NkiTensor,
    block_tables: nl.NkiTensor,
    k_sbuf: list[list[nl.NkiTensor]],
    v_sbuf: list[list[nl.NkiTensor]],
    b_i: int,
    h_i: int,
    block_table_offset: nl.NkiTensor,
    num_blocks: int,
    allocator: ModularAllocator,
    k_pre_transposed: bool = False,
    fp8_packed: bool = False,
):
    """
    Load KV cache from block tables to SBUF for a single KV head.

    Args:
        k_cache: K cache in HBM. Shape depends on k_pre_transposed and fp8_packed:
            - k_pre_transposed=False, fp8_packed=False: (num_blocks_total, num_kv_head, block_size, head_dim)
            - k_pre_transposed=True:  (num_blocks_total * num_kv_head, head_dim, block_size)
            - fp8_packed=True: (num_blocks_total, num_kv_head, block_size // 2, head_dim, 2) fp8
        v_cache: V cache in HBM with shape (num_blocks_total, num_kv_head, block_size, head_dim).
        block_tables: Block table tensor with shape (batch_size, max_blocks_per_seq)
        k_sbuf: K SBUF tiles to load into (dtype must match k_cache.dtype)
        v_sbuf: V SBUF tiles to load into (dtype must match v_cache.dtype)
        b_i: Current sequence index in batch
        h_i: Current KV head index
        block_table_offset: SBUF tensor (1, 1) indicating the block offset for the current segment
        num_blocks: Number of blocks to load
        allocator: SBUF allocator for temporary tensor allocation
        k_pre_transposed: If True, K cache is already stored in transposed layout
            (head_dim, block_size) per block, so no transpose is needed during loading.
        fp8_packed: If True, K cache uses packed FP8 layout where 2 consecutive
            sequence positions are packed into one bf16-width element for dma_transpose.
    """
    num_kv_head = v_cache.shape[1]
    block_size = v_cache.shape[2]
    head_dim = v_cache.shape[3]
    bs, max_blocks_per_seq = block_tables.shape

    # k_sbuf/v_sbuf are 2D lists: [seq_tile][d_tile]
    num_d_tiles_k = len(k_sbuf[0])
    num_d_tiles_v = len(v_sbuf[0])
    d_tile_size_k = k_sbuf[0][0].shape[0]
    d_tile_size_v = v_sbuf[0][0].shape[1]
    K_TILE_SIZE = k_sbuf[0][0].shape[1]
    V_TILE_SIZE = v_sbuf[0][0].shape[0]

    k_needs_cast = k_cache.dtype != k_sbuf[0][0].dtype
    v_needs_cast = v_cache.dtype != v_sbuf[0][0].dtype
    kernel_assert(
        not (k_needs_cast or v_needs_cast) or k_pre_transposed or fp8_packed,
        "FP8 KV cache (dtype mismatch) requires k_pre_transposed=True",
    )

    # Store the original sbuf address
    orig_sbuf_addr = allocator.get_current_address()

    kernel_assert(
        K_TILE_SIZE >= block_size and K_TILE_SIZE % block_size == 0,
        f"K_TILE_SIZE must be >= block_size and divisible by block_size",
    )
    num_blocks_per_k_tile = K_TILE_SIZE // block_size
    num_k_tiles = num_blocks // num_blocks_per_k_tile

    # Chunk the loading into iterations of up to MAX_BLOCKS_PER_LOAD blocks each.
    # This avoids SBUF dimension constraints on block index tensors.
    MAX_BLOCKS_PER_LOAD = 128
    num_chunks = div_ceil(num_blocks, MAX_BLOCKS_PER_LOAD)

    for chunk_i in range(num_chunks):
        chunk_start = chunk_i * MAX_BLOCKS_PER_LOAD
        chunk_num_blocks = min(MAX_BLOCKS_PER_LOAD, num_blocks - chunk_start)

        # Save SBUF address so each chunk's temp allocations are freed
        chunk_sbuf_addr = allocator.get_current_address()

        # Compute the block_table_offset for this chunk
        chunk_block_table_offset = allocator.alloc_sbuf_tensor(shape=(1, 1), dtype=nl.int32)
        if chunk_start == 0:
            nisa.tensor_copy(dst=chunk_block_table_offset, src=block_table_offset)
        else:
            nisa.tensor_scalar(
                dst=chunk_block_table_offset,
                data=block_table_offset,
                op0=nl.add,
                operand0=chunk_start,
            )

        # Load block indices from block table as (1, chunk_num_blocks) for V cache / K fallback scalar_offset usage
        block_table_idx_before_tp = allocator.alloc_sbuf_tensor(shape=(1, chunk_num_blocks), dtype=nl.uint32)
        nisa.dma_copy(
            src=block_tables.ap(
                pattern=[[1, 1], [1, chunk_num_blocks]],
                offset=b_i * max_blocks_per_seq,
                scalar_offset=chunk_block_table_offset,
                indirect_dim=1,
            ),
            dst=block_table_idx_before_tp,
            oob_mode=nisa.oob_mode.skip,
        )

        chunk_num_k_tiles = chunk_num_blocks // num_blocks_per_k_tile
        chunk_k_tile_start = chunk_start // num_blocks_per_k_tile

        # Load K cache: packed FP8, pre-transposed, or original path
        if fp8_packed:
            # Head-major packed K cache: (num_blocks, num_kv_head, block_size // 2, head_dim, 2) fp8.
            # Reshape to (num_blocks * num_kv_head, block_size // 2, head_dim, 2) so the head folds
            # into the leading block dimension, then flatten + view as bf16 to get
            # (num_blocks * num_kv_head * block_size // 2, head_dim) bf16. This is structurally the
            # same per-head as the original packed layout, but with head_dim row width (instead of
            # kv_dim) and the head selected via the row index rather than a column offset.
            # Load per-block with dma_transpose (bf16 is 2-byte, so dma_transpose works),
            # then reinterpret back as fp8 to get [d_head, block_size] per block.
            block_size_half = block_size // 2

            # Flatten to (num_blocks * num_kv_head * block_size_half, head_dim * 2) fp8, then
            # reinterpret as bf16 to get (num_blocks * num_kv_head * block_size_half, head_dim) bf16.
            total_packed_rows = k_cache.shape[0] * num_kv_head * block_size_half
            k_cache_flat = k_cache.reshape((total_packed_rows, head_dim * 2))
            k_cache_bf16_view = k_cache_flat.view(nl.bfloat16)

            use_xbar_transpose = (head_dim % d_tile_size_k == 0) and (chunk_num_blocks % 16 == 0)

            if use_xbar_transpose:
                k_tp_bf16 = allocator.alloc_sbuf_tensor(
                    shape=(d_tile_size_k, 1, block_size_half, chunk_num_blocks),
                    dtype=nl.bfloat16,
                    align_to=32,
                )

                # Load block indices as (chunk_num_blocks, 1) for vector_offset
                block_table_idx_col = allocator.alloc_sbuf_tensor(shape=(chunk_num_blocks, 1), dtype=nl.uint32)
                nisa.dma_copy(
                    dst=block_table_idx_col,
                    src=block_tables.ap(
                        pattern=[[1, chunk_num_blocks], [1, 1]],
                        offset=b_i * max_blocks_per_seq,
                        scalar_offset=chunk_block_table_offset,
                        indirect_dim=1,
                    ),
                    oob_mode=nisa.oob_mode.skip,
                )
                # Head-major packed addressing: the row base for (block b, head h_i) is
                # (b * num_kv_head + h_i) * block_size_half. block_table_idx_col holds b, so
                # scale by num_kv_head * block_size_half; the h_i term is added via the static
                # offset below. Per-row stride is head_dim (not kv_dim) and there is no column
                # head offset.
                nisa.tensor_scalar(
                    dst=block_table_idx_col,
                    data=block_table_idx_col,
                    op0=nl.multiply,
                    operand0=num_kv_head * block_size_half,
                )

                free_dim_size = block_size_half * chunk_num_blocks

                for d_idx in range(num_d_tiles_k):
                    d_offset = d_idx * d_tile_size_k
                    nisa.dma_transpose(
                        src=k_cache_bf16_view.ap(
                            pattern=[
                                [head_dim * block_size_half, chunk_num_blocks],
                                [1, 1],
                                [head_dim, block_size_half],
                                [1, d_tile_size_k],
                            ],
                            offset=h_i * block_size_half * head_dim + d_offset,
                            vector_offset=block_table_idx_col,
                        ),
                        dst=k_tp_bf16,
                        axes=(3, 1, 2, 0),
                        oob_mode=nisa.oob_mode.skip,
                    )

                    for blk_idx in range(chunk_num_blocks):
                        i, j = divmod(blk_idx, num_blocks_per_k_tile)
                        # Gather one block out of the batched dma_transpose output
                        # (k_tp_bf16 interleaves blocks with stride chunk_num_blocks)
                        # directly into its k_sbuf slot. The fp8 destination is viewed
                        # as bf16 so the reinterpret is free: each bf16 lane is the
                        # packed fp8 pair, landing contiguously as two fp8 tokens. The
                        # dst is a plain slice (not .ap) of the view so the partition-
                        # stride validator uses the bf16 extent; this fuses the former
                        # de-interleave + reinterpret copies into one, dropping the
                        # k_blk_bf16 staging tile and its cross-iteration WAR hazard.
                        nisa.tensor_copy(
                            dst=k_sbuf[chunk_k_tile_start + i][d_idx].view(nl.bfloat16)[
                                :, j * block_size_half : (j + 1) * block_size_half
                            ],
                            src=k_tp_bf16.ap(
                                pattern=[
                                    [free_dim_size, d_tile_size_k],
                                    [chunk_num_blocks, block_size_half],
                                ],
                                offset=blk_idx,
                            ),
                        )
            else:
                # Per-block fallback: dma_copy + nc_transpose (no alignment needed).
                # vector_offset requires chunk_num_blocks divisible by 64 (SBUF partition),
                # so we use scalar_offset per block instead.
                # Head-major packed addressing: row base for (block b, head h_i) is
                # (b * num_kv_head + h_i) * block_size_half. Scale block idx by
                # num_kv_head * block_size_half; the h_i term is the static offset below.
                block_table_idx_packed = allocator.alloc_sbuf_tensor(shape=(1, chunk_num_blocks), dtype=nl.uint32)
                nisa.tensor_scalar(
                    dst=block_table_idx_packed,
                    data=block_table_idx_before_tp,
                    op0=nl.multiply,
                    operand0=num_kv_head * block_size_half,
                )

                k_blk_no_tp = allocator.alloc_sbuf_tensor(
                    shape=(block_size_half, d_tile_size_k), dtype=nl.bfloat16, align_to=32
                )
                k_blk_psum_tp = nl.ndarray(
                    (d_tile_size_k, block_size_half), dtype=nl.bfloat16, buffer=nl.psum, address=(0, 0)
                )

                for blk_idx in range(chunk_num_blocks):
                    i, j = divmod(blk_idx, num_blocks_per_k_tile)

                    for d_idx in range(num_d_tiles_k):
                        d_offset = d_idx * d_tile_size_k
                        nisa.dma_copy(
                            dst=k_blk_no_tp,
                            src=k_cache_bf16_view.ap(
                                pattern=[[head_dim, block_size_half], [1, d_tile_size_k]],
                                offset=h_i * block_size_half * head_dim + d_offset,
                                scalar_offset=block_table_idx_packed.ap(
                                    pattern=[[chunk_num_blocks, 1], [1, 1]], offset=blk_idx
                                ),
                            ),
                            dge_mode=nisa.dge_mode.hwdge,
                            oob_mode=nisa.oob_mode.skip,
                        )
                        nisa.nc_transpose(dst=k_blk_psum_tp, data=k_blk_no_tp)
                        nisa.tensor_copy(
                            dst=k_sbuf[chunk_k_tile_start + i][d_idx].ap(
                                pattern=[[K_TILE_SIZE, d_tile_size_k], [1, block_size]], offset=j * block_size
                            ),
                            src=k_blk_psum_tp.view(k_cache.dtype),
                        )

        elif k_pre_transposed:
            # K cache is (num_blocks_total * num_kv_head, head_dim, block_size) — already transposed.
            # Per-block dma_copy with scalar_offset.
            # For block b and head h, the index into dim-0 is b * num_kv_head + h.
            block_table_idx_tp = allocator.alloc_sbuf_tensor(shape=(1, chunk_num_blocks), dtype=nl.uint32)
            nisa.tensor_scalar(
                dst=block_table_idx_tp,
                data=block_table_idx_before_tp,
                op0=nl.multiply,
                operand0=num_kv_head,
            )
            if k_needs_cast:  # pragma: no cover - k_sbuf allocated with k_cache.dtype; cast never needed
                k_tp_tmp = allocator.alloc_sbuf_tensor(
                    shape=(d_tile_size_k, block_size), dtype=k_cache.dtype, align_to=32
                )
            for i in range(chunk_num_k_tiles):
                for j in range(num_blocks_per_k_tile):
                    blk_idx = i * num_blocks_per_k_tile + j

                    for d_idx in range(num_d_tiles_k):
                        d_offset = d_idx * d_tile_size_k
                        if k_needs_cast:  # pragma: no cover - k_sbuf allocated with k_cache.dtype; cast never needed
                            nisa.dma_copy(
                                dst=k_tp_tmp,
                                src=k_cache.ap(
                                    pattern=[[block_size, d_tile_size_k], [1, block_size]],
                                    offset=h_i * head_dim * block_size + d_offset * block_size,
                                    scalar_offset=block_table_idx_tp.ap(
                                        pattern=[[chunk_num_blocks, 1], [1, 1]], offset=blk_idx
                                    ),
                                ),
                                dge_mode=nisa.dge_mode.hwdge,
                                oob_mode=nisa.oob_mode.skip,
                            )
                            nisa.tensor_copy(
                                dst=k_sbuf[chunk_k_tile_start + i][d_idx].ap(
                                    pattern=[[K_TILE_SIZE, d_tile_size_k], [1, block_size]], offset=j * block_size
                                ),
                                src=k_tp_tmp,
                            )
                        else:
                            nisa.dma_copy(
                                dst=k_sbuf[chunk_k_tile_start + i][d_idx].ap(
                                    pattern=[[K_TILE_SIZE, d_tile_size_k], [1, block_size]], offset=j * block_size
                                ),
                                src=k_cache.ap(
                                    pattern=[[block_size, d_tile_size_k], [1, block_size]],
                                    offset=h_i * head_dim * block_size + d_offset * block_size,
                                    scalar_offset=block_table_idx_tp.ap(
                                        pattern=[[chunk_num_blocks, 1], [1, 1]], offset=blk_idx
                                    ),
                                ),
                                dge_mode=nisa.dge_mode.hwdge,
                                oob_mode=nisa.oob_mode.skip,
                            )
        else:
            # Load K cache with dma_transpose when possible (original non-transposed layout).
            # HW DGE indirect dma_transpose requires src.shape[-1] % 128 == 0, so
            # head_dim must be a multiple of 128 (observed 87.9% rel diff with
            # head_dim=64). Fall back to the per-block dma_copy + nc_transpose
            # path otherwise.
            use_dma_transpose = (head_dim % d_tile_size_k == 0) and (chunk_num_blocks % 16 == 0)

            if use_dma_transpose:
                # Load block indices directly as (chunk_num_blocks, 1)
                block_table_idx = allocator.alloc_sbuf_tensor(shape=(chunk_num_blocks, 1), dtype=nl.uint32)
                nisa.dma_copy(
                    src=block_tables.ap(
                        pattern=[[1, chunk_num_blocks], [1, 1]],
                        offset=b_i * max_blocks_per_seq,
                        scalar_offset=chunk_block_table_offset,
                        indirect_dim=1,
                    ),
                    dst=block_table_idx,
                    oob_mode=nisa.oob_mode.skip,
                )

                # dma_transpose per d-tile chunk (partition dim must be <= 128)
                k_sbuf_tmp = allocator.alloc_sbuf_tensor(
                    shape=(d_tile_size_k, 1, block_size, chunk_num_blocks), dtype=k_cache.dtype, align_to=32
                )
                for d_idx in range(num_d_tiles_k):
                    d_offset = d_idx * d_tile_size_k
                    nisa.dma_transpose(
                        src=k_cache.ap(
                            pattern=[
                                [num_kv_head * block_size * head_dim, chunk_num_blocks],
                                [1, 1],
                                [head_dim, block_size],
                                [1, d_tile_size_k],
                            ],
                            offset=h_i * block_size * head_dim + d_offset,
                            vector_offset=block_table_idx,
                        ),
                        dst=k_sbuf_tmp,
                        axes=(3, 1, 2, 0),
                        oob_mode=nisa.oob_mode.skip,
                    )

                    # Rearrange from interleaved to contiguous layout in k_sbuf tiles.
                    # Iterate per-block (flat) so chunk_num_blocks < num_blocks_per_k_tile
                    # (partial tile) still fills the first chunk_num_blocks slots of the
                    # first tile rather than silently skipping (the old nested form
                    # `for i in range(chunk_num_k_tiles)` gave 0 iterations when
                    # chunk_num_k_tiles = chunk_num_blocks // num_blocks_per_k_tile = 0).
                    # Any unwritten K-tile tail is handled by the MM1 num_f bound and
                    # the upstream memset that zeroes k_cache_sbuf.
                    for blk_idx in range(chunk_num_blocks):
                        i, j = divmod(blk_idx, num_blocks_per_k_tile)
                        nisa.tensor_copy(
                            src=k_sbuf_tmp.ap(
                                pattern=[
                                    [block_size * chunk_num_blocks, d_tile_size_k],
                                    [chunk_num_blocks, block_size],
                                ],
                                offset=blk_idx,
                            ),
                            dst=k_sbuf[chunk_k_tile_start + i][d_idx].ap(
                                pattern=[[K_TILE_SIZE, d_tile_size_k], [1, block_size]],
                                offset=j * block_size,
                            ),
                        )
            else:
                if head_dim <= 128:
                    logger.warn(
                        f"WARNING: chunk_num_blocks={chunk_num_blocks} is not a multiple of 16. "
                        f"Falling back to per-block dma_copy + nc_transpose for K cache loading."
                    )

                # Fallback: Load without transpose per block, then transpose each block.
                # Iterate per-block (flat) so partial K tiles (chunk_num_blocks <
                # num_blocks_per_k_tile) still get the first chunk_num_blocks slots
                # written. The previous nested form `for i in range(chunk_num_k_tiles)`
                # silently dropped partial-tile cases since chunk_num_k_tiles =
                # chunk_num_blocks // num_blocks_per_k_tile = 0 when chunk_num_blocks
                # < num_blocks_per_k_tile. The unwritten K-tile tail is handled by
                # the MM1 `num_f = min(seqlen_k, _K_TILE_SIZE)` bound and the
                # up-front memset of the K cache (leaves padding zeroed).
                # For d>128, loads per d-tile chunk and writes to 2D k_sbuf.
                k_sbuf_no_tp = allocator.alloc_sbuf_tensor(
                    shape=(block_size, d_tile_size_k),
                    dtype=k_cache.dtype,
                    align_to=32,
                )
                k_psum_transposed = nl.ndarray(
                    (d_tile_size_k, block_size), dtype=k_cache.dtype, buffer=nl.psum, address=(0, 0)
                )

                for blk_idx in range(chunk_num_blocks):
                    i, j = divmod(blk_idx, num_blocks_per_k_tile)

                    for d_idx in range(num_d_tiles_k):
                        d_offset = d_idx * d_tile_size_k
                        nisa.dma_copy(
                            dst=k_sbuf_no_tp,
                            src=k_cache.ap(
                                pattern=[[head_dim, block_size], [1, d_tile_size_k]],
                                offset=h_i * block_size * head_dim + d_offset,
                                scalar_offset=block_table_idx_before_tp.ap(
                                    pattern=[[chunk_num_blocks, 1], [1, 1]], offset=blk_idx
                                ),
                            ),
                            dge_mode=nisa.dge_mode.hwdge,
                            oob_mode=nisa.oob_mode.skip,
                        )
                        nisa.nc_transpose(dst=k_psum_transposed, data=k_sbuf_no_tp)
                        nisa.tensor_copy(
                            dst=k_sbuf[chunk_k_tile_start + i][d_idx].ap(
                                pattern=[[K_TILE_SIZE, d_tile_size_k], [1, block_size]], offset=j * block_size
                            ),
                            src=k_psum_transposed,
                        )

        # Load V cache without transpose
        if v_needs_cast:  # pragma: no cover - v_sbuf allocated with v_cache.dtype; cast never needed
            v_tmp = allocator.alloc_sbuf_tensor(shape=(V_TILE_SIZE, d_tile_size_v), dtype=v_cache.dtype, align_to=32)
        if block_size >= V_TILE_SIZE:
            # Original path: each block has one or more V tiles
            kernel_assert(
                block_size % V_TILE_SIZE == 0,
                f"block_size must be divisible by V_TILE_SIZE when block_size >= V_TILE_SIZE",
            )
            num_v_tiles_per_block = block_size // V_TILE_SIZE

            for i in range(chunk_num_blocks):
                for j in range(num_v_tiles_per_block):
                    for d_idx in range(num_d_tiles_v):
                        d_offset = d_idx * d_tile_size_v
                        if v_needs_cast:  # pragma: no cover - v_sbuf allocated with v_cache.dtype; cast never needed
                            nisa.dma_copy(
                                dst=v_tmp,
                                src=v_cache.ap(
                                    pattern=[[d_tile_size_v, V_TILE_SIZE], [1, head_dim]],
                                    offset=h_i * block_size * head_dim + j * V_TILE_SIZE * head_dim + d_offset,
                                    scalar_offset=block_table_idx_before_tp.ap(
                                        pattern=[[chunk_num_blocks, 1], [1, 1]], offset=i
                                    ),
                                ),
                                dge_mode=nisa.dge_mode.hwdge,
                                oob_mode=nisa.oob_mode.skip,
                            )
                            nisa.tensor_copy(
                                dst=v_sbuf[(chunk_start + i) * num_v_tiles_per_block + j][d_idx].ap(
                                    pattern=[[d_tile_size_v, V_TILE_SIZE], [1, d_tile_size_v]], offset=0
                                ),
                                src=v_tmp,
                            )
                        else:
                            # Alternate HWDGE descriptor generation between the sync and
                            # scalar engines so V-load descriptor gen isn't serialized on
                            # the (slower) sync engine alone, closing the end-of-iteration
                            # compute gap.
                            nisa.dma_copy(
                                dst=v_sbuf[(chunk_start + i) * num_v_tiles_per_block + j][d_idx].ap(
                                    pattern=[[d_tile_size_v, V_TILE_SIZE], [1, d_tile_size_v]], offset=0
                                ),
                                src=v_cache.ap(
                                    pattern=[[d_tile_size_v, V_TILE_SIZE], [1, head_dim]],
                                    offset=h_i * block_size * head_dim + j * V_TILE_SIZE * head_dim + d_offset,
                                    scalar_offset=block_table_idx_before_tp.ap(
                                        pattern=[[chunk_num_blocks, 1], [1, 1]], offset=i
                                    ),
                                ),
                                dge_mode=nisa.dge_mode.hwdge,
                                engine=nisa.engine.sync if i % 2 == 0 else nisa.engine.scalar,
                                oob_mode=nisa.oob_mode.skip,
                            )
        else:
            # Small block path: each V tile spans multiple blocks
            kernel_assert(
                V_TILE_SIZE % block_size == 0,
                f"V_TILE_SIZE must be divisible by block_size when block_size < V_TILE_SIZE",
            )
            num_blocks_per_v_tile = V_TILE_SIZE // block_size
            chunk_num_v_tiles = chunk_num_blocks // num_blocks_per_v_tile
            chunk_v_tile_start = chunk_start // num_blocks_per_v_tile

            for v_tile_idx in range(chunk_num_v_tiles):
                for blk_in_tile in range(num_blocks_per_v_tile):
                    block_idx = v_tile_idx * num_blocks_per_v_tile + blk_in_tile
                    for d_idx in range(num_d_tiles_v):
                        d_offset = d_idx * d_tile_size_v
                        if v_needs_cast:  # pragma: no cover - v_sbuf allocated with v_cache.dtype; cast never needed
                            nisa.dma_copy(
                                dst=v_tmp[:block_size, :d_tile_size_v],
                                src=v_cache.ap(
                                    pattern=[[d_tile_size_v, block_size], [1, head_dim]],
                                    offset=h_i * block_size * head_dim + d_offset,
                                    scalar_offset=block_table_idx_before_tp.ap(
                                        pattern=[[chunk_num_blocks, 1], [1, 1]], offset=block_idx
                                    ),
                                ),
                                dge_mode=nisa.dge_mode.hwdge,
                                oob_mode=nisa.oob_mode.skip,
                            )
                            nisa.tensor_copy(
                                dst=v_sbuf[chunk_v_tile_start + v_tile_idx][d_idx].ap(
                                    pattern=[[d_tile_size_v, block_size], [1, d_tile_size_v]],
                                    offset=blk_in_tile * block_size * d_tile_size_v,
                                ),
                                src=v_tmp[:block_size, :d_tile_size_v],
                            )
                        else:
                            nisa.dma_copy(
                                dst=v_sbuf[chunk_v_tile_start + v_tile_idx][d_idx].ap(
                                    pattern=[[d_tile_size_v, block_size], [1, d_tile_size_v]],
                                    offset=blk_in_tile * block_size * d_tile_size_v,
                                ),
                                src=v_cache.ap(
                                    pattern=[[d_tile_size_v, block_size], [1, head_dim]],
                                    offset=h_i * block_size * head_dim + d_offset,
                                    scalar_offset=block_table_idx_before_tp.ap(
                                        pattern=[[chunk_num_blocks, 1], [1, 1]], offset=block_idx
                                    ),
                                ),
                                dge_mode=nisa.dge_mode.hwdge,
                                oob_mode=nisa.oob_mode.skip,
                            )

        # Free this chunk's temp allocations
        allocator.set_current_address(address=chunk_sbuf_addr)

    # Restore SBUF address to maintain callee-safe behavior
    # This allows load_kv_cache to be called multiple times without address conflicts
    allocator.set_current_address(address=orig_sbuf_addr)


def _swa_num_prior_blocks(sliding_window: int, block_size: int) -> int:
    """Prior KV blocks the sliding-window path loads: sliding_window - 1 tokens, at least one K tile."""
    return max(div_ceil(sliding_window - 1, block_size), _K_TILE_SIZE // block_size)


def _load_kv_cache_kvp(
    k_cache: nl.NkiTensor,
    v_cache: nl.NkiTensor,
    block_tables: nl.NkiTensor,
    k_sbuf: list[list[nl.NkiTensor]],
    v_sbuf: list[list[nl.NkiTensor]],
    b_i: int,
    h_i: int,
    block_table_offset: nl.NkiTensor,
    num_blocks: int,
    allocator: ModularAllocator,
    k_pre_transposed: bool = False,
    fp8_packed: bool = False,
):
    """load_kv_cache for the KV-parallel caller: the gather path when it can serve the load."""
    if _kv_gather_supported(
        k_cache=k_cache,
        v_cache=v_cache,
        block_tables=block_tables,
        k_sbuf=k_sbuf,
        v_sbuf=v_sbuf,
        num_blocks=num_blocks,
        k_pre_transposed=k_pre_transposed,
        fp8_packed=fp8_packed,
    ):
        orig_sbuf_addr = allocator.get_current_address()
        _load_kv_cache_gather(
            k_cache=k_cache,
            v_cache=v_cache,
            block_tables=block_tables,
            k_sbuf=k_sbuf,
            v_sbuf=v_sbuf,
            b_i=b_i,
            h_i=h_i,
            block_table_offset=block_table_offset,
            num_blocks=num_blocks,
            allocator=allocator,
        )
        allocator.set_current_address(address=orig_sbuf_addr)
        return
    load_kv_cache(
        k_cache=k_cache,
        v_cache=v_cache,
        block_tables=block_tables,
        k_sbuf=k_sbuf,
        v_sbuf=v_sbuf,
        b_i=b_i,
        h_i=h_i,
        block_table_offset=block_table_offset,
        num_blocks=num_blocks,
        allocator=allocator,
        k_pre_transposed=k_pre_transposed,
        fp8_packed=fp8_packed,
    )


def _attention_segmented_cte_swa_impl(
    q: nl.NkiTensor,
    k_cache: nl.NkiTensor,
    v_cache: nl.NkiTensor,
    block_tables: nl.NkiTensor,
    prior_tokens: nl.NkiTensor,
    block_size: int,
    prior_seg_size: int,
    scale: float,
    tp_q: bool,
    tp_out: bool,
    sliding_window: int,
    sink: nl.NkiTensor | None,
    num_q_heads: int = 1,
    k_pre_transposed: bool = False,
    fp8_packed: bool = False,
    k_scale: nl.NkiTensor | None = None,
    v_scale: nl.NkiTensor | None = None,
    allow_vector_exp: bool = True,
):
    """
    Simplified sliding window attention implementation with single-iteration processing.

    With sliding window attention, we only need to attend to at most (sliding_window - 1)
    prior tokens, so everything can be done in a single attention_cte call per batch.

    Strategy:
    1. Load active KV from offset (prior_tokens // block_size)
    2. Always load window-sized prior KV (at most ceil((sw-1)/block_size) blocks)
    3. Call attention_cte with prefix caching; prior_used_len dynamically masks
       (0 when no prior tokens, clamped otherwise)

    Handles LNC2 sharding similar to the normal multi-segment flow.

    Args:
        q: Query tensor
        k_cache: K cache in HBM
        v_cache: V cache in HBM
        block_tables: Block table tensor
        prior_tokens: Prior tokens tensor in HBM
        block_size: Block size
        prior_seg_size: Segment size
        scale: Attention scale factor
        tp_q: Query transpose flag
        tp_out: Output transpose flag
        sliding_window: Sliding window size
        sink: Optional sink tensor

    Returns:
        result: Attention output tensor
    """
    # Extract dimensions
    if tp_q:
        bs_q, seqlen_q, head_dim = q.shape
    else:
        bs_q, head_dim, seqlen_q = q.shape

    kernel_assert(seqlen_q % 128 == 0, f"Query seqlen {seqlen_q} must be a multiple of 128")

    # D-tile parameters for 2D K/V SBUF layout
    num_d_tiles = div_ceil(head_dim, _D_TILE_SIZE)
    d_tile_size_par_dim = min(head_dim, _D_TILE_SIZE)
    num_d_tiles_free_dim = div_ceil(head_dim, _V_D_TILE_SIZE)
    d_tile_size_free_dim = min(head_dim, _V_D_TILE_SIZE)

    # Derive num_kv_heads from v_cache shape for GQA mapping (v_cache's
    # layout is independent of k_pre_transposed).
    num_kv_heads = v_cache.shape[1]

    # Get sharding info for multi-core parallelization
    grid_ndim, num_shard, shard_id = get_verified_program_sharding_info("attention_segmented_cte", max_sharding=2)

    # Primary sharding: divide bs_q evenly across shards
    num_bs_per_shard = bs_q // num_shard
    bs_offset = shard_id * num_bs_per_shard

    # Secondary sharding: handle remainder if bs_q is odd
    has_remainder = (bs_q % num_shard) != 0
    last_batch = bs_q - 1

    # Initialize allocator
    allocator = ModularAllocator(initial_address=0)

    # Load KV dequantization scales into SBUF if provided (FP8 KV cache support)
    if k_scale is not None:
        k_scale_sb = allocator.alloc_sbuf_tensor(shape=(nl.tile_size.pmax, 1), dtype=nl.float32)
        nisa.dma_copy(dst=k_scale_sb, src=k_scale)
    else:
        k_scale_sb = None
    if v_scale is not None:
        v_scale_sb = allocator.alloc_sbuf_tensor(shape=(nl.tile_size.pmax, 1), dtype=nl.float32)
        nisa.dma_copy(dst=v_scale_sb, src=v_scale)
    else:
        v_scale_sb = None

    # Load prior_tokens to SBUF
    prior_tokens_sbuf = allocator.alloc_sbuf_tensor(shape=(1, 1), dtype=nl.int32)
    nisa.dma_copy(dst=prior_tokens_sbuf, src=prior_tokens)

    # Calculate active block offset = prior_tokens // block_size
    block_size_shift = int(math.log2(block_size))
    active_block_offset_swa = allocator.alloc_sbuf_tensor(shape=(1, 1), dtype=nl.int32)
    nisa.tensor_scalar(
        dst=active_block_offset_swa,
        data=prior_tokens_sbuf,
        op0=nl.right_shift,
        operand0=block_size_shift,
    )

    # Prior loading: load ceil((sw-1)/block_size) blocks right before active, and at least
    # _K_TILE_SIZE/block_size blocks so load_kv_cache can fill K tiles.
    # num_prior_blocks_to_load is compile-time since sliding_window is compile-time
    num_prior_blocks_to_load = _swa_num_prior_blocks(sliding_window, block_size)
    kernel_assert(
        num_prior_blocks_to_load <= block_tables.shape[1],
        f"sliding_window {sliding_window} loads {num_prior_blocks_to_load} prior KV blocks, "
        f"more than the {block_tables.shape[1]} block table entries",
    )

    # Calculate effective_prior_len = min(num_prior_blocks_to_load * block_size, prior_tokens)
    # We use the loaded block count (not sw-1) because attention_cte's SWA mask
    # will handle masking the extra tokens beyond the window.
    # When prior_tokens=0, effective_prior_len=0 and attention_cte masks out all prior.
    effective_prior_len_sbuf = allocator.alloc_sbuf_tensor(shape=(1, 1), dtype=nl.int32)
    nisa.tensor_scalar(
        dst=effective_prior_len_sbuf,
        data=prior_tokens_sbuf,
        op0=nl.minimum,
        operand0=num_prior_blocks_to_load * block_size,
    )

    # Re-buffer sink into private_hbm so _attention_cte's DMA load of
    # sink[batch_id, 0] has a buffer tier it can consume. The dynamic-range
    # no-op below is kept for scheduling/allocator parity with the prior>0
    # and prior=0 paths; removing it regressed prior>0 cases empirically.
    # _attention_cte correctly includes the sink in the section-0 softmax
    # even when prior_used_len=0, so no value-masking is needed here.
    if sink is not None:
        sink_masked = nl.ndarray(shape=sink.shape, dtype=sink.dtype, buffer=nl.private_hbm)
        nisa.dma_copy(dst=sink_masked, src=sink)
        no_prior_sbuf = allocator.alloc_sbuf_tensor(shape=(1, 1), dtype=nl.int32)
        nisa.tensor_scalar(dst=no_prior_sbuf, data=effective_prior_len_sbuf, op0=nl.less_equal, operand0=0)
        no_prior_reg = nisa.register_alloc()
        nisa.register_load(dst=no_prior_reg, src=no_prior_sbuf)
        sink_reload_sbuf = allocator.alloc_sbuf_tensor(shape=sink.shape, dtype=sink.dtype, align_to=4)
        nisa.dma_copy(dst=sink_reload_sbuf, src=sink)

        def _mask_sink_prior(_: nisa.VirtualRegister):
            nisa.dma_copy(dst=sink_masked, src=sink_reload_sbuf)

        nl.fori_loop(0, no_prior_reg, _mask_sink_prior)
        sink = sink_masked

    # prior_block_offset = max(0, active_block_offset - num_prior_blocks_to_load) (dynamic)
    # Clamp to 0 to avoid negative offset when prior_tokens < sliding_window
    prior_block_offset_swa = allocator.alloc_sbuf_tensor(shape=(1, 1), dtype=nl.uint32, align_to=4)
    nisa.tensor_scalar(
        dst=prior_block_offset_swa,
        data=active_block_offset_swa,
        op0=nl.subtract,
        operand0=num_prior_blocks_to_load,
        op1=nl.maximum,
        operand1=0,
    )
    # Allocate K/V sbuf for active segment (sized by seqlen_q, not prior_seg_size)
    num_active_blocks_swa = seqlen_q // block_size
    num_k_tiles_active_swa = div_ceil(seqlen_q, _K_TILE_SIZE)
    num_v_tiles_active_swa = num_k_tiles_active_swa * (_K_TILE_SIZE // _V_TILE_SIZE)
    num_groups = div_ceil(seqlen_q, 128)

    k_sbuf_dtype = k_cache.dtype
    v_sbuf_dtype = v_cache.dtype
    k_cache_sbuf = allocator.alloc_sbuf_tensor(
        shape=(d_tile_size_par_dim, _K_TILE_SIZE),
        dtype=k_sbuf_dtype,
        block_dim=[num_k_tiles_active_swa, num_d_tiles],
        num_free_tiles=[num_k_tiles_active_swa, num_d_tiles],
        align_to=32,
    )
    v_cache_sbuf = allocator.alloc_sbuf_tensor(
        shape=(_V_TILE_SIZE, d_tile_size_free_dim),
        dtype=v_sbuf_dtype,
        block_dim=[num_v_tiles_active_swa, num_d_tiles_free_dim],
        num_free_tiles=[num_v_tiles_active_swa, num_d_tiles_free_dim],
    )

    # Allocate HBM buffers for unnormalized output and softmax stats (single batch, reused)
    # Intermediate uses tp_out=False so per-Q-position normalization (tensor_scalar with
    # 128-element partition vector) works correctly. When tp_out=True, nc_transpose at
    # final write. This constraint comes from tensor_scalar requiring the correction
    # vector to match the tile's partition dimension (128 Q positions, not head_dim).
    softmax_shape_swa = (1, 128, num_groups)
    out_o_hbm_swa = nl.ndarray(shape=(1, seqlen_q, head_dim), dtype=q.dtype, buffer=nl.private_hbm)
    out_neg_max_hbm_swa = nl.ndarray(shape=softmax_shape_swa, dtype=nl.float32, buffer=nl.private_hbm)
    out_sum_hbm_swa = nl.ndarray(shape=softmax_shape_swa, dtype=nl.float32, buffer=nl.private_hbm)

    # Allocate result
    if tp_out:
        result = nl.ndarray(shape=(bs_q, head_dim, seqlen_q), dtype=q.dtype, buffer=nl.shared_hbm)
    else:
        result = nl.ndarray(shape=(bs_q, seqlen_q, head_dim), dtype=q.dtype, buffer=nl.shared_hbm)

    # Workaround for NCC_IBIR251: Allocate Q buffer for single batch
    # Makes Q "internal" so access patterns work in dynamic loops
    if tp_q:
        q_internal = nl.ndarray(shape=(1, seqlen_q, head_dim), dtype=q.dtype, buffer=nl.private_hbm)
    else:
        q_internal = nl.ndarray(shape=(1, head_dim, seqlen_q), dtype=q.dtype, buffer=nl.private_hbm)

    # Prior KV tile counts (compile-time, used by both primary and remainder paths)
    # attention_cte derives seqlen_k_prior = len(k_prior_sbuf) * _K_TILE_SIZE
    # V tiles must be consistent: num_v_tiles = num_k_tiles * (_K_TILE_SIZE // _V_TILE_SIZE)
    num_prior_k_tiles = div_ceil(num_prior_blocks_to_load * block_size, _K_TILE_SIZE)
    num_prior_v_tiles = num_prior_k_tiles * (_K_TILE_SIZE // _V_TILE_SIZE)

    # Allocate prior KV SBUF once outside the loop (reused across iterations)
    k_prior_sbuf_swa = allocator.alloc_sbuf_tensor(
        shape=(d_tile_size_par_dim, _K_TILE_SIZE),
        dtype=nl.bfloat16,
        block_dim=[num_prior_k_tiles, num_d_tiles],
        num_free_tiles=[num_prior_k_tiles, num_d_tiles],
        align_to=32,
    )
    v_prior_sbuf_swa = allocator.alloc_sbuf_tensor(
        shape=(_V_TILE_SIZE, d_tile_size_free_dim),
        dtype=nl.bfloat16,
        block_dim=[num_prior_v_tiles, num_d_tiles_free_dim],
        num_free_tiles=[num_prior_v_tiles, num_d_tiles_free_dim],
    )

    # Process primary batches (one at a time)
    for b in range(num_bs_per_shard):
        batch_id = b + bs_offset  # Global bs_q index

        # Derive batch index and KV head index from batch_id for GQA
        b_i, q_h_i = divmod(batch_id, num_q_heads)
        h_i = q_h_i * num_kv_heads // num_q_heads

        # Copy this batch's query data (layout matches tp_q)
        nisa.dma_copy(
            dst=q_internal[0, :, :],
            src=_q_head_ap(q=q, batch_id=batch_id, num_tokens=seqlen_q, tp_q=tp_q),
        )

        # Load active KV cache
        load_kv_cache(
            k_cache=k_cache,
            v_cache=v_cache,
            block_tables=block_tables,
            k_sbuf=k_cache_sbuf,
            v_sbuf=v_cache_sbuf,
            b_i=b_i,
            h_i=h_i,
            block_table_offset=active_block_offset_swa,
            num_blocks=num_active_blocks_swa,
            allocator=allocator,
            k_pre_transposed=k_pre_transposed,
            fp8_packed=fp8_packed,
        )

        # Load at most window-sized prior KV; prior_used_len dynamically masks
        # (0 when no prior tokens, clamped to actual prior otherwise).
        load_kv_cache(
            k_cache=k_cache,
            v_cache=v_cache,
            block_tables=block_tables,
            k_sbuf=k_prior_sbuf_swa,
            v_sbuf=v_prior_sbuf_swa,
            b_i=b_i,
            h_i=h_i,
            block_table_offset=prior_block_offset_swa,
            num_blocks=num_prior_blocks_to_load,
            allocator=allocator,
            k_pre_transposed=k_pre_transposed,
            fp8_packed=fp8_packed,
        )

        init_sbuf_addr = allocator.get_current_address()

        _attention_cte(
            q=q_internal,
            k=None,
            v=None,
            scale=scale,
            causal_mask=True,
            tp_q=tp_q,
            tp_k=False,
            tp_out=False,
            cache_softmax=True,
            skip_output_normalization=True,
            sliding_window=sliding_window,
            sink=sink[batch_id : batch_id + 1] if sink is not None else None,
            k_cache_sbuf=k_cache_sbuf,
            v_cache_sbuf=v_cache_sbuf,
            k_prior_sbuf=k_prior_sbuf_swa,
            v_prior_sbuf=v_prior_sbuf_swa,
            prior_used_len=effective_prior_len_sbuf,
            out_o_hbm=out_o_hbm_swa,
            out_neg_max_hbm=out_neg_max_hbm_swa,
            out_sum_hbm=out_sum_hbm_swa,
            init_sbuf_addr=init_sbuf_addr,
            k_scale_sb=k_scale_sb,
            allow_vector_exp=allow_vector_exp,
        )
        allocator.set_current_address(init_sbuf_addr)

        # Normalize (divide by S) and write to result
        sbuf_partition_count = nl.tile_size.pmax
        softmax_pattern = [[num_groups, sbuf_partition_count], [1, num_groups]]
        o_tile_pattern = [[head_dim, sbuf_partition_count], [1, head_dim]]

        norm_addr = allocator.get_current_address()
        sum_sb = allocator.alloc_sbuf_tensor(shape=(sbuf_partition_count, num_groups), dtype=nl.float32)
        nisa.dma_copy(dst=sum_sb, src=out_sum_hbm_swa.ap(pattern=softmax_pattern, offset=0))
        sum_recip_sb = allocator.alloc_sbuf_tensor(shape=(sbuf_partition_count, num_groups), dtype=nl.float32)
        nisa.reciprocal(sum_recip_sb, sum_sb)

        num_free_group_tiles = min(num_groups, _MAX_FREE_TILES)
        # Batched output load: load up to num_free_group_tiles contiguous Q-groups per DMA into a
        # contiguous (sbuf_partition_count, num_free_group_tiles, head_dim) ring buffer (see primary multihead path
        # for details). Preserves the fp32->bf16 downcast, byte-identical to per-group loads.
        o_batch = allocator.alloc_sbuf_tensor(
            shape=(sbuf_partition_count, num_free_group_tiles, head_dim),
            dtype=nl.bfloat16,
        )
        if tp_out:
            o_tp_psum = nl.ndarray(
                (d_tile_size_par_dim, sbuf_partition_count), dtype=nl.bfloat16, buffer=nl.psum, address=(0, 0)
            )
            o_tp_sb = allocator.alloc_sbuf_tensor(shape=(d_tile_size_par_dim, sbuf_partition_count), dtype=nl.bfloat16)
        for chunk_base in range(0, num_groups, num_free_group_tiles):
            cur_chunk = min(num_free_group_tiles, num_groups - chunk_base)
            nisa.dma_copy(
                dst=o_batch[:, 0:cur_chunk, :],
                src=out_o_hbm_swa.reshape((num_groups, sbuf_partition_count, head_dim)).permute((1, 0, 2))[
                    :, chunk_base : chunk_base + cur_chunk, :
                ],
            )
            for k in range(cur_chunk):
                group_i = chunk_base + k
                for d_idx in range(num_d_tiles):
                    d_offset = d_idx * d_tile_size_par_dim
                    o_tile = o_batch[:, k, d_offset : d_offset + d_tile_size_par_dim]
                    # Delayed V dequant: fold v_scale multiply into normalization tensor_scalar
                    if v_scale_sb is not None:
                        nisa.tensor_scalar(
                            dst=o_tile,
                            data=o_tile,
                            op0=nl.multiply,
                            operand0=sum_recip_sb[:, group_i],
                            op1=nl.multiply,
                            operand1=v_scale_sb,
                        )
                    else:
                        nisa.tensor_scalar(
                            dst=o_tile,
                            data=o_tile,
                            op0=nl.multiply,
                            operand0=sum_recip_sb[:, group_i],
                        )
                    if tp_out:
                        nisa.nc_transpose(dst=o_tp_psum, data=o_tile)
                        nisa.tensor_copy(dst=o_tp_sb, src=o_tp_psum)
                        nisa.dma_copy(
                            dst=result[
                                batch_id,
                                d_offset : d_offset + d_tile_size_par_dim,
                                group_i * sbuf_partition_count : (group_i + 1) * sbuf_partition_count,
                            ],
                            src=o_tp_sb,
                        )
                    else:
                        nisa.dma_copy(
                            dst=result[
                                batch_id,
                                group_i * sbuf_partition_count : (group_i + 1) * sbuf_partition_count,
                                d_offset : d_offset + d_tile_size_par_dim,
                            ],
                            src=o_tile,
                        )
        allocator.set_current_address(norm_addr)

    # Handle remainder batch (if bs_q is odd) with asymmetric sequence sharding.
    #
    # Core 0 handles Q[0 : ceil(num_groups/2)*128], Core 1 handles Q[ceil(num_groups/2)*128 :
    # num_groups*128]. For num_groups == 1 the split is degenerate — Core 0 does the full
    # remainder and Core 1 short-circuits.
    core0_group_length = div_ceil(num_groups, 2)
    core1_group_length = num_groups // 2
    if shard_id == 0:
        group_length = core0_group_length
        group_start = 0
    else:
        group_length = core1_group_length
        group_start = core0_group_length

    run_remainder = has_remainder and group_length > 0

    if run_remainder:
        # Per-shard active-segment sizing (Core 0's sizing also used by Core 1's
        # active-offset math to step past Core 0's active region).
        effective_q_tokens = group_length * 128
        num_blocks_per_effective_seg = effective_q_tokens // block_size
        num_k_tiles_per_effective_seg = div_ceil(effective_q_tokens, _K_TILE_SIZE)
        num_v_tiles_per_effective_seg = div_ceil(effective_q_tokens, _V_TILE_SIZE)
        num_groups_effective = div_ceil(effective_q_tokens, 128)

        core0_q_tokens = core0_group_length * 128
        core0_num_blocks_per_effective_seg = core0_q_tokens // block_size

        # Calculate sequence start position for this core's Q slice
        seq_start = group_start * 128

        # Copy only this core's portion of Q to q_internal_remainder
        if tp_q:
            q_internal_remainder = nl.ndarray(
                shape=(1, effective_q_tokens, head_dim), dtype=q.dtype, buffer=nl.private_hbm
            )
        else:
            q_internal_remainder = nl.ndarray(
                shape=(1, head_dim, effective_q_tokens), dtype=q.dtype, buffer=nl.private_hbm
            )
        nisa.dma_copy(
            dst=q_internal_remainder[0, :, :],
            src=_q_head_ap(q=q, batch_id=last_batch, num_tokens=effective_q_tokens, tp_q=tp_q, seq_start=seq_start),
        )

        # Allocate K/V sbuf for effective segment
        k_cache_sbuf_rem = allocator.alloc_sbuf_tensor(
            shape=(d_tile_size_par_dim, _K_TILE_SIZE),
            dtype=k_sbuf_dtype,
            block_dim=[num_k_tiles_per_effective_seg, num_d_tiles],
            num_free_tiles=[num_k_tiles_per_effective_seg, num_d_tiles],
            align_to=32,
        )
        v_cache_sbuf_rem = allocator.alloc_sbuf_tensor(
            shape=(_V_TILE_SIZE, d_tile_size_free_dim),
            dtype=v_sbuf_dtype,
            block_dim=[num_v_tiles_per_effective_seg, num_d_tiles_free_dim],
            num_free_tiles=[num_v_tiles_per_effective_seg, num_d_tiles_free_dim],
        )
        # Allocate HBM buffers for remainder batch (per-shard Q length)
        rem_softmax_shape_swa = (1, 128, num_groups_effective)
        out_o_hbm_rem = nl.ndarray(shape=(1, effective_q_tokens, head_dim), dtype=q.dtype, buffer=nl.private_hbm)
        out_neg_max_hbm_rem = nl.ndarray(shape=rem_softmax_shape_swa, dtype=nl.float32, buffer=nl.private_hbm)
        out_sum_hbm_rem = nl.ndarray(shape=rem_softmax_shape_swa, dtype=nl.float32, buffer=nl.private_hbm)

        # Adjust active_block_offset and prior parameters for each core.
        # Core 0: same as primary batch (its Q is the leading portion of the remainder).
        # Core 1: active starts after Core 0's active region; prior must cover
        # Core 0's active as part of its sliding-window prior context.
        active_block_offset_rem = allocator.alloc_sbuf_tensor(shape=(1, 1), dtype=nl.int32)
        prior_block_offset_rem = allocator.alloc_sbuf_tensor(shape=(1, 1), dtype=nl.uint32)
        effective_prior_len_rem = allocator.alloc_sbuf_tensor(shape=(1, 1), dtype=nl.int32)

        if shard_id == 0:
            # Core 0: Loads leading active KV, prior same as primary batch
            nisa.tensor_copy(dst=active_block_offset_rem, src=active_block_offset_swa)
            nisa.tensor_copy(dst=prior_block_offset_rem, src=prior_block_offset_swa)
            nisa.tensor_copy(dst=effective_prior_len_rem, src=effective_prior_len_sbuf)
        else:
            # Core 1: Loads trailing active KV, starting at
            # active_block_offset_swa + core0_num_blocks_per_effective_seg
            nisa.tensor_scalar(
                dst=active_block_offset_rem,
                data=active_block_offset_swa,
                op0=nl.add,
                operand0=core0_num_blocks_per_effective_seg,
            )
            # Core 1's prior: blocks right before its active segment
            # prior_block_offset = max(0, active_block_offset_rem - num_prior_blocks_to_load)
            nisa.tensor_scalar(
                dst=prior_block_offset_rem,
                data=active_block_offset_rem,
                op0=nl.subtract,
                operand0=num_prior_blocks_to_load,
                op1=nl.maximum,
                operand1=0,
            )
            # Core 1's effective_prior_len = min(num_prior_blocks_to_load * block_size,
            #                                    prior_tokens + core0_q_tokens)
            # prior_tokens + core0_q_tokens = total tokens before Core 1's active
            nisa.tensor_scalar(
                dst=effective_prior_len_rem,
                data=prior_tokens_sbuf,
                op0=nl.add,
                operand0=core0_q_tokens,
                op1=nl.minimum,
                operand1=num_prior_blocks_to_load * block_size,
            )
        # Derive batch/head indices for the remainder batch
        rem_b_i, rem_q_h_i = divmod(last_batch, num_q_heads)
        rem_h_i = rem_q_h_i * num_kv_heads // num_q_heads

        # Load active KV cache for this core's portion
        load_kv_cache(
            k_cache=k_cache,
            v_cache=v_cache,
            block_tables=block_tables,
            k_sbuf=k_cache_sbuf_rem,
            v_sbuf=v_cache_sbuf_rem,
            b_i=rem_b_i,
            h_i=rem_h_i,
            block_table_offset=active_block_offset_rem,
            num_blocks=num_blocks_per_effective_seg,
            allocator=allocator,
            k_pre_transposed=k_pre_transposed,
            fp8_packed=fp8_packed,
        )

        # Load at most window-sized prior KV for remainder; prior_used_len dynamically masks
        # (0 when no prior tokens, clamped to actual prior otherwise).
        k_prior_sbuf_rem = allocator.alloc_sbuf_tensor(
            shape=(d_tile_size_par_dim, _K_TILE_SIZE),
            dtype=nl.bfloat16,
            block_dim=[num_prior_k_tiles, num_d_tiles],
            num_free_tiles=[num_prior_k_tiles, num_d_tiles],
            align_to=32,
        )
        v_prior_sbuf_rem = allocator.alloc_sbuf_tensor(
            shape=(_V_TILE_SIZE, d_tile_size_free_dim),
            dtype=nl.bfloat16,
            block_dim=[num_prior_v_tiles, num_d_tiles_free_dim],
            num_free_tiles=[num_prior_v_tiles, num_d_tiles_free_dim],
        )
        load_kv_cache(
            k_cache=k_cache,
            v_cache=v_cache,
            block_tables=block_tables,
            k_sbuf=k_prior_sbuf_rem,
            v_sbuf=v_prior_sbuf_rem,
            b_i=rem_b_i,
            h_i=rem_h_i,
            block_table_offset=prior_block_offset_rem,
            num_blocks=num_prior_blocks_to_load,
            allocator=allocator,
            k_pre_transposed=k_pre_transposed,
            fp8_packed=fp8_packed,
        )

        init_sbuf_addr = allocator.get_current_address()

        _attention_cte(
            q=q_internal_remainder,
            k=None,
            v=None,
            scale=scale,
            causal_mask=True,
            tp_q=tp_q,
            tp_k=False,
            tp_out=False,
            cache_softmax=True,
            skip_output_normalization=True,
            sliding_window=sliding_window,
            sink=sink[last_batch : last_batch + 1] if sink is not None else None,
            k_cache_sbuf=k_cache_sbuf_rem,
            v_cache_sbuf=v_cache_sbuf_rem,
            k_prior_sbuf=k_prior_sbuf_rem,
            v_prior_sbuf=v_prior_sbuf_rem,
            prior_used_len=effective_prior_len_rem,
            out_o_hbm=out_o_hbm_rem,
            out_neg_max_hbm=out_neg_max_hbm_rem,
            out_sum_hbm=out_sum_hbm_rem,
            init_sbuf_addr=init_sbuf_addr,
            k_scale_sb=k_scale_sb,
            allow_vector_exp=allow_vector_exp,
        )
        allocator.set_current_address(init_sbuf_addr)

        # Normalize and write results to HBM for remainder batch
        rem_sbuf_partition_count = nl.tile_size.pmax
        rem_softmax_pattern = [[num_groups_effective, rem_sbuf_partition_count], [1, num_groups_effective]]
        rem_o_tile_pattern = [[head_dim, rem_sbuf_partition_count], [1, head_dim]]

        rem_norm_addr = allocator.get_current_address()
        rem_sum_sb = allocator.alloc_sbuf_tensor(
            shape=(rem_sbuf_partition_count, num_groups_effective), dtype=nl.float32
        )
        nisa.dma_copy(dst=rem_sum_sb, src=out_sum_hbm_rem.ap(pattern=rem_softmax_pattern, offset=0))
        rem_sum_recip_sb = allocator.alloc_sbuf_tensor(
            shape=(rem_sbuf_partition_count, num_groups_effective), dtype=nl.float32
        )
        nisa.reciprocal(rem_sum_recip_sb, rem_sum_sb)

        rem_num_free = min(num_groups_effective, _MAX_FREE_TILES)
        # Batched output load: load up to rem_num_free contiguous groups per DMA into a
        # contiguous (rem_sbuf_partition_count, rem_num_free, head_dim) ring buffer (see primary multihead
        # path). HBM source is indexed by local_group_i (contiguous from 0). Preserves the
        # fp32->bf16 downcast, byte-identical to per-group loads.
        rem_o_batch = allocator.alloc_sbuf_tensor(
            shape=(rem_sbuf_partition_count, rem_num_free, head_dim),
            dtype=nl.bfloat16,
        )
        if tp_out:
            rem_o_tp_psum = nl.ndarray(
                (d_tile_size_par_dim, rem_sbuf_partition_count), dtype=nl.bfloat16, buffer=nl.psum, address=(0, 0)
            )
            rem_o_tp_sb = allocator.alloc_sbuf_tensor(
                shape=(d_tile_size_par_dim, rem_sbuf_partition_count), dtype=nl.bfloat16
            )
        for chunk_base in range(0, num_groups_effective, rem_num_free):
            cur_chunk = min(rem_num_free, num_groups_effective - chunk_base)
            nisa.dma_copy(
                dst=rem_o_batch[:, 0:cur_chunk, :],
                src=out_o_hbm_rem.reshape((num_groups_effective, rem_sbuf_partition_count, head_dim)).permute(
                    (1, 0, 2)
                )[:, chunk_base : chunk_base + cur_chunk, :],
            )
            for k in range(cur_chunk):
                local_group_i = chunk_base + k
                global_group_i = group_start + local_group_i
                group_start_pos = global_group_i * 128

                for d_idx in range(num_d_tiles):
                    d_offset = d_idx * d_tile_size_par_dim
                    rem_o_tile = rem_o_batch[:, k, d_offset : d_offset + d_tile_size_par_dim]
                    # Delayed V dequant: fold v_scale multiply into normalization tensor_scalar
                    if v_scale_sb is not None:
                        nisa.tensor_scalar(
                            dst=rem_o_tile,
                            data=rem_o_tile,
                            op0=nl.multiply,
                            operand0=rem_sum_recip_sb[:, local_group_i],
                            op1=nl.multiply,
                            operand1=v_scale_sb,
                        )
                    else:
                        nisa.tensor_scalar(
                            dst=rem_o_tile,
                            data=rem_o_tile,
                            op0=nl.multiply,
                            operand0=rem_sum_recip_sb[:, local_group_i],
                        )
                    if tp_out:
                        nisa.nc_transpose(dst=rem_o_tp_psum, data=rem_o_tile)
                        nisa.tensor_copy(dst=rem_o_tp_sb, src=rem_o_tp_psum)
                        nisa.dma_copy(
                            dst=result[
                                last_batch,
                                d_offset : d_offset + d_tile_size_par_dim,
                                group_start_pos : group_start_pos + rem_sbuf_partition_count,
                            ],
                            src=rem_o_tp_sb,
                        )
                    else:
                        nisa.dma_copy(
                            dst=result[
                                last_batch,
                                global_group_i * rem_sbuf_partition_count : (global_group_i + 1)
                                * rem_sbuf_partition_count,
                                d_offset : d_offset + d_tile_size_par_dim,
                            ],
                            src=rem_o_tile,
                        )
        allocator.set_current_address(rem_norm_addr)

    return result


def _pad_block_tables(block_tables: nl.NkiTensor, num_blocks_per_seg: int, allocator: ModularAllocator):
    """Copy block_tables to a private HBM table, zero-padded to one segment past its last whole segment.

    Keeps the fused partial-prior helper's compile-time-traced one-past read at
    (num_full_prior_segments + 1) * num_blocks_per_seg in bounds. Unconditional: the NKI compiler's
    pessimistic bound check on dynamic scalar_offset into block_tables makes any conditional predicate
    incomplete.
    """
    bs, max_blocks_per_seq = block_tables.shape
    padded_width = (max_blocks_per_seq // num_blocks_per_seg + 1) * num_blocks_per_seg
    block_tables_internal = nl.ndarray(shape=(bs, padded_width), dtype=block_tables.dtype, buffer=nl.private_hbm)
    pad_addr = allocator.get_current_address()
    pad_scratch = allocator.alloc_sbuf_tensor(shape=(bs, padded_width), dtype=block_tables.dtype)
    nisa.memset(pad_scratch[...], value=0)
    nisa.dma_copy(dst=block_tables_internal, src=pad_scratch)
    nisa.dma_copy(
        dst=block_tables_internal[:, 0:max_blocks_per_seq],
        src=block_tables,
    )
    allocator.set_current_address(pad_addr)
    return block_tables_internal


def attention_segmented_cte(
    q: nl.NkiTensor,
    k_cache: nl.NkiTensor,
    v_cache: nl.NkiTensor,
    block_tables: nl.NkiTensor,
    prior_tokens: nl.NkiTensor,
    block_size: int,
    prior_seg_size: int,
    scale: float = 1.0,
    tp_q: bool = True,
    tp_out: bool = False,
    sliding_window: int | None = None,
    sink: nl.NkiTensor | None = None,
    num_q_heads: int = 1,
    k_pre_transposed: bool = False,
    fp8_packed: bool = False,
    k_scale: nl.NkiTensor | None = None,
    v_scale: nl.NkiTensor | None = None,
    kvp_q_offset: nl.NkiTensor | None = None,
    kvp_rank_id: nl.NkiTensor | None = None,
    kvp_group_size: int = 0,
    kvp_cp_offset_int: int = 0,
    kvp_seg_block_offset_int: int = 0,
    kvp_prior_load_blocks: int = 0,
    kvp_prior_fully_visible: bool = False,
    allow_vector_exp: bool = True,
    kvp_fast_paths: bool = False,
):
    """
    Segmented attention computation with block-based KV cache and prefix caching.

    Intended for context encoding (prefill) with seqlen_q a multiple of 128 and of block_size,
    prior_seg_size a multiple of block_size, and head_dim up to 512 (at most 128, or a multiple
    of 128; at most 256 when prior_seg_size > 2048).

    SEGMENTED ATTENTION OVERVIEW:
    ================================

    Case 1: Partial Prior (prior_tokens=640, prior_seg_size=512, block_size=128)
    -----------------------------------------------------------------------
    KV Cache Block Layout:
    ┌────────┬────────┬────────┬────────┬────────┬────────┬────────┬────────┬────────┐
    │   0    │   1    │   2    │   3    │   4    │   5    │   6    │   7    │   8    │  Block indices
    └────────┴────────┴────────┴────────┴────────┴────────┴────────┴────────┴────────┘
    └────Full Prior 0 (4 blks)──────────┴Partial ┴─────────Active (4 blks)───────────┘  Segments
         offset=0                        Prior             offset=5
                                         offset=4

    Iteration: Active+Partial(causal) → Prior0(no causal)

    Case 2: Full Prior Only (prior_tokens=1024, prior_seg_size=512, block_size=128)
    --------------------------------------------------------------------------
    KV Cache Block Layout:
    ┌────────┬────────┬────────┬────────┬────────┬────────┬────────┬────────┬────────┬────────┬────────┬────────┐
    │   0    │   1    │   2    │   3    │   4    │   5    │   6    │   7    │   8    │   9    │   10   │   11   │  Block indices
    └────────┴────────┴────────┴────────┴────────┴────────┴────────┴────────┴────────┴────────┴────────┴────────┘
    └────Full Prior 0 (4 blks)──────────┴────Full Prior 1 (4 blks)──────────┴──────Active (4 blks)──────────────┘  Segments
         offset=0                            offset=4                              offset=8

    Iteration: Active(causal) → Prior1(no causal) → Prior0(no causal)

    LNC2 SHARDING STRATEGY:
    ======================

    Primary Sharding (Even bs_q):
    ------------------------------
    Divides bs_q evenly across 2 cores. Example with bs_q=4:

        Core 0: Q[0], Q[1]  (num_bs_per_shard = 2)
        Core 1: Q[2], Q[3]  (num_bs_per_shard = 2)

    Secondary Sharding (Odd bs_q with Remainder):
    ----------------------------------------------
    Primary batches divided evenly, remainder batch uses 50/50 sequence sharding.
    Example with bs_q=3, prior_seg_size=2048 (16 groups of 128 tokens):

        Core 0: Q[0] (primary)
        Core 1: Q[1] (primary)

        Q[2] (remainder) - 50/50 SEQUENCE SPLIT:
        ┌─────────────────────────────────────────────────────────────┐
        │                 Q[2]: 2048 tokens (16 groups)               │
        ├──────────────────────────────┬──────────────────────────────┤
        │  Core 0: Groups [0-7]        │  Core 1: Groups [8-15]       │
        │  Tokens [0-1023]             │  Tokens [1024-2047]          │
        │  effective_prior_seg_size = 1024   │  effective_prior_seg_size = 1024   │
        └──────────────────────────────┴──────────────────────────────┘

    Prior Segment Handling (with prior_tokens > 0):
    ------------------------------------------------
    When original segment has N prior segments, effective segments double.
    Example: prior_seg_size=2048, prior=2048 (1 segment), remainder with 50/50 split:

        Original (prior_seg_size=2048):
        ┌────────────┬─────────────┐
        │ Prior Seg 0│ Active Seg 1│
        │ (2048 tok) │ (2048 tok)  │
        └────────────┴─────────────┘

        After 50/50 split (effective_prior_seg_size=1024):
        ┌──────┬──────┬──────┬──────┐
        │ P0.0 │ P0.1 │ A1.0 │ A1.1 │  (Each = 1024 tokens)
        └──────┴──────┴──────┴──────┘

        Core 0's view (segments from Core 0's perspective):
        - Seg 0: Prior tokens [0-1023]      (P0.0)
        - Seg 1: Prior tokens [1024-2047]   (P0.1)
        - Seg 2: Active tokens [0-1023]     (A1.0) ← Core 0's active
        Total: 2 prior segments (2N where N=1)

        Core 1's view (segments from Core 1's perspective):
        - Seg 0: Prior tokens [0-1023]      (P0.0)
        - Seg 1: Prior tokens [1024-2047]   (P0.1)
        - Seg 2: Active tokens [0-1023]     (A1.0) ← Core 0's active (prior for Core 1!)
        - Seg 3: Active tokens [1024-2047]  (A1.1) ← Core 1's active
        Total: 3 prior segments (2N+1)

        Implementation:
        - Both cores do 2N iterations in main loop
        - Core 1 does +1 extra iteration at block_offset=0 to process Seg 0


    Dimensions:
        batch_size: Number of sequences, one block table row each (= block_tables.shape[0])
        num_q_heads: Query heads per sequence (the num_q_heads argument)
        bs_q: Query heads of all sequences, batch_size * num_q_heads (= q.shape[0]). Row i is
            query head i % num_q_heads of sequence i // num_q_heads.
        seqlen_q: Query (active) tokens per sequence
        head_dim: Head dimension of Q, K and V
        num_blocks: Number of blocks in the KV cache (= v_cache.shape[0])
        num_kv_head: KV heads in the cache (= v_cache.shape[1]). Query head h reads KV head
            h * num_kv_head // num_q_heads.
        block_size: Tokens per KV cache block (the block_size argument)
        max_blocks_per_seq: Block table entries per sequence (= block_tables.shape[1])

    Args:
        q (nl.NkiTensor): [bs_q, seqlen_q, head_dim] when tp_q=True, else [bs_q, head_dim, seqlen_q],
            where bs_q = batch_size * num_q_heads. Query tensor.
        k_cache (nl.NkiTensor): K cache in HBM. [num_blocks, num_kv_head, block_size, head_dim] by default;
            [num_blocks * num_kv_head, head_dim, block_size] when k_pre_transposed=True;
            [num_blocks, num_kv_head, block_size // 2, head_dim, 2] fp8 when fp8_packed=True.
        v_cache (nl.NkiTensor): [num_blocks, num_kv_head, block_size, head_dim], V cache in HBM.
        block_tables (nl.NkiTensor): [batch_size, max_blocks_per_seq] int32, block table.
            max_blocks_per_seq only needs to cover
            ceil((prior_tokens + seqlen_q) / block_size); the kernel pads
            internally when seqlen_q < prior_seg_size so the traced
            partial-prior speculative read stays in-bounds.
        prior_tokens (nl.NkiTensor): [1, 1] int32, total number of prior (cached) tokens.
            Must be multiple of block_size.
        block_size (int): Size of each block in the KV cache.
        prior_seg_size (int): Size of each KV segment to process iteratively.
        scale (float): Scaling factor for attention scores (default 1.0).
        tp_q (bool): Query tensor transpose flag (default True).
        tp_out (bool): Output tensor transpose flag (default False).
        sliding_window (int | None): Optional sliding window size for attention (default None = disabled).
            A window whose prior KV does not fit in the block table masks nothing and is
            computed as full attention.
        sink (nl.NkiTensor | None): [bs_q, 1], optional sink token tensor (default None).
        num_q_heads (int): Number of query heads per batch item (default 1).
        k_pre_transposed (bool): If True, K cache is already stored in transposed layout
            (head_dim, block_size) per block, written by _quantize_and_store_k_transposed in qkv_cte.
        fp8_packed (bool): If True, K cache uses the packed FP8 layout, where 2 consecutive
            sequence positions are packed into one bf16-width element (default False).
        k_scale (nl.NkiTensor | None): [128, 1] float32, optional per-head-dim dequantization scale for K cache.
            When provided, Q is scaled by k_scale before QK^T matmul (delayed dequant).
        v_scale (nl.NkiTensor | None): [128, 1] float32, optional replicated-scalar dequantization
            scale for V cache. All entries must be identical because the output
            scale is applied along the query partition after PV normalization,
            not along the head dimension.
        kvp_q_offset (nl.NkiTensor | None): [1, 1] int32, optional causal mask offset for KV-parallel mode.
            When set, enables KV-parallel mode and returns softmax stats for merging.
        kvp_rank_id (nl.NkiTensor | None): [1, 1] int32, optional index of this rank within the
            KV-parallel group. Required when kvp_group_size > 0 for interleaved KV distribution.
        kvp_group_size (int): Number of ranks sharing KV cache in round-robin fashion (0 = disabled).
            When > 0, enables interleaved mode where rank r holds global blocks r, r+R, r+2R, ...
        kvp_cp_offset_int (int): Compile-time Q global offset for tile visibility checks (default 0).
        kvp_seg_block_offset_int (int): Compile-time segment block offset for tile visibility checks
            (default 0).
        kvp_prior_load_blocks (int): Number of blocks to load for partial prior in boundary-aligned mode
            (default 0).
        kvp_prior_fully_visible (bool): If True, prior segments are fully visible and skip causal masking
            (default False).
        allow_vector_exp (bool): Allow the Vector Engine exp on trn3. False uses the Scalar Engine
            (default True).
        kvp_fast_paths: KV-parallel only. Load paged K/V with indirect gathers where the shape allows,
            mask interleaved KV with range_select, and spread the per-head Q copies and the stats
            writes over more DMA queues (default False).

    Returns:
        If kvp_q_offset is None: output tensor with attention results. Shape depends on tp_out parameter.
        If kvp_q_offset is set: tuple of (output, out_neg_max_hbm, out_sum_recip_hbm) for softmax stat
            reduction by the caller.

    Example calculations:
        prior_tokens=0:    prior_last_segment_tokens=0,   iterations=1
        prior_tokens=640:  prior_last_segment_tokens=128, iterations=2 (prior_seg_size=512)
        prior_tokens=1024: prior_last_segment_tokens=512, iterations=2 (prior_seg_size=512)

    Pseudocode:
        num_full_prior_segments = floor(prior_tokens / prior_seg_size)
        partial_prior_tokens = prior_tokens - num_full_prior_segments * prior_seg_size

        # Load active segment KV
        k_active, v_active = load_kv_cache(block_tables, offset=prior_tokens // block_size)

        # First iteration: Process active segment with causal mask
        if partial_prior_tokens > 0:
            # Partial segment prior exists
            k_prior, v_prior = load_kv_cache(block_tables, offset=num_full_prior_segments * num_blocks_per_segment)
            output = _attention_cte(q, k_prior, v_prior, k_active, v_active,
                                  causal_mask=True, prior_used_len=partial_prior_tokens)
        else:
            # Full segment prior or no prior
            output = _attention_cte(q, k_active, v_active, causal_mask=True)

        # Remaining iterations: Process full prior segments without causal mask
        for i in range(num_full_prior_segments):
            k_seg, v_seg = load_kv_cache(block_tables, offset=decremented_offset)
            seg_output = _attention_cte(q, k_seg, v_seg, causal_mask=False)
            output = reduce_one_batch(output, seg_output)  # Online softmax rescaling

        return output
    """
    # Extract dimensions
    if tp_q:
        bs_q, seqlen_q, d = q.shape
    else:
        bs_q, d, seqlen_q = q.shape

    # Derive dims from v_cache so we don't depend on k_cache's shape, which
    # varies by layout (see k_pre_transposed argument on load_kv_cache).
    num_kv_head = v_cache.shape[1]
    head_dim = v_cache.shape[3]
    bs, max_blocks_per_seq = block_tables.shape

    # D-tile parameters for 2D K/V SBUF layout
    num_d_tiles = div_ceil(head_dim, _D_TILE_SIZE)
    d_tile_size_par_dim = min(head_dim, _D_TILE_SIZE)
    num_d_tiles_free_dim = div_ceil(head_dim, _V_D_TILE_SIZE)
    d_tile_size_free_dim = min(head_dim, _V_D_TILE_SIZE)

    # Get sharding info for multi-core parallelization
    grid_ndim, num_shard, shard_id = get_verified_program_sharding_info("attention_segmented_cte", max_sharding=2)

    # When kvp_q_offset is set (KV-parallel mode), the KVP kernel already handles LNC sharding
    # externally. Override to single-core mode.
    if kvp_q_offset is not None:
        num_shard = 1
        shard_id = 0
    internal_buffer = nl.private_hbm
    result_buffer = nl.hbm if kvp_q_offset != None else nl.shared_hbm

    # Primary sharding: divide bs_q (batch_size * num_q_heads) evenly across shards
    num_bs_per_shard = bs_q // num_shard
    bs_offset = shard_id * num_bs_per_shard

    # Secondary sharding: handle remainder on sequence dimension if bs_q is odd
    has_remainder = (bs_q % num_shard) != 0
    last_batch = bs_q - 1

    # Validate inputs
    kernel_assert(seqlen_q % 128 == 0, f"Query seqlen {seqlen_q} must be a multiple of 128")
    kernel_assert(seqlen_q % block_size == 0, f"Query seqlen {seqlen_q} must be divisible by block_size {block_size}")
    kernel_assert(d == head_dim, f"Query head_dim {d} must match cache head_dim {head_dim}")
    kernel_assert(
        prior_seg_size % block_size == 0,
        f"prior_seg_size {prior_seg_size} must be divisible by block_size {block_size}",
    )
    kernel_assert(head_dim <= 512, f"head_dim must be <= 512 (got {head_dim}). Larger head_dim not yet supported.")
    kernel_assert(
        head_dim <= _D_TILE_SIZE or head_dim % _D_TILE_SIZE == 0,
        f"head_dim must be <= {_D_TILE_SIZE} or a multiple of {_D_TILE_SIZE}, because it is processed in whole tiles of "
        f"{_D_TILE_SIZE}. Got head_dim={head_dim}.",
    )
    # TODO: Fix d>256 + large prior_seg_size
    kernel_assert(
        not (head_dim > 256 and prior_seg_size > 2048),
        f"head_dim > 256 with prior_seg_size > 2048 is not supported. "
        f"Got head_dim={head_dim}, prior_seg_size={prior_seg_size}.",
    )

    num_blocks_per_segment = prior_seg_size // block_size
    # Caller's table width; the padding below widens max_blocks_per_seq.
    num_table_blocks = max_blocks_per_seq

    allocator = ModularAllocator(initial_address=0)

    # Done before the SWA dispatch so both paths read the padded table.
    block_tables = _pad_block_tables(
        block_tables=block_tables, num_blocks_per_seg=num_blocks_per_segment, allocator=allocator
    )

    # Sliding window attention: use simplified single-iteration path (contiguous only).
    # For round-robin KV distribution, the normal segmented path with bound conversion handles SWA.
    if sliding_window is not None and sliding_window > 0 and kvp_group_size == 0:
        kernel_assert(
            sliding_window % block_size == 0,
            f"sliding_window {sliding_window} must be divisible by block_size {block_size}",
        )
        swa_prior_blocks = _swa_num_prior_blocks(sliding_window, block_size)
        padded_table_blocks = block_tables.shape[1]
        # KV-parallel mode (kvp_q_offset set) is left on this path: its queries sit at
        # kvp_q_offset, so the distance bound below does not hold.
        if swa_prior_blocks <= padded_table_blocks or kvp_q_offset is not None:
            return _attention_segmented_cte_swa_impl(
                q=q,
                k_cache=k_cache,
                v_cache=v_cache,
                block_tables=block_tables,
                prior_tokens=prior_tokens,
                block_size=block_size,
                prior_seg_size=prior_seg_size,
                scale=scale,
                tp_q=tp_q,
                tp_out=tp_out,
                sliding_window=sliding_window,
                sink=sink,
                num_q_heads=num_q_heads,
                k_pre_transposed=k_pre_transposed,
                fp8_packed=fp8_packed,
                k_scale=k_scale,
                v_scale=v_scale,
                allow_vector_exp=allow_vector_exp,
            )
        # The window's prior KV load would read past the padded block table. Queries follow
        # the prior tokens of the caller's table, so every query-key distance is below
        # num_table_blocks * block_size: a window at least that wide masks nothing, and
        # full attention gives the same result.
        kernel_assert(
            sliding_window >= num_table_blocks * block_size,
            f"sliding_window {sliding_window} needs {swa_prior_blocks} prior KV blocks (at least one "
            f"{_K_TILE_SIZE}-token K tile), but the block table holds {padded_table_blocks} after padding. "
            f"Use a block table of at least {_K_TILE_SIZE // block_size} blocks or a prior_seg_size of at "
            f"least {_K_TILE_SIZE}.",
        )
        sliding_window = None

    num_k_tiles_per_seg = div_ceil(prior_seg_size, _K_TILE_SIZE)
    num_v_tiles_per_seg = num_k_tiles_per_seg * (_K_TILE_SIZE // _V_TILE_SIZE)
    num_groups = div_ceil(seqlen_q, 128)

    # Active segment tile/block counts (may differ from prior when seqlen_q != prior_seg_size)
    num_active_blocks = seqlen_q // block_size
    num_k_tiles_active = div_ceil(seqlen_q, _K_TILE_SIZE)
    num_v_tiles_active = num_k_tiles_active * (_K_TILE_SIZE // _V_TILE_SIZE)

    # K/V sbuf must be large enough for both active and prior segments
    num_k_tiles_sbuf = max(num_k_tiles_per_seg, num_k_tiles_active)
    num_v_tiles_sbuf = max(num_v_tiles_per_seg, num_v_tiles_active)

    # Load KV dequantization scales into SBUF if provided (FP8 KV cache support)
    if k_scale is not None:
        k_scale_sb = allocator.alloc_sbuf_tensor(shape=(nl.tile_size.pmax, 1), dtype=nl.float32)
        nisa.dma_copy(dst=k_scale_sb, src=k_scale)
    else:
        k_scale_sb = None
    if v_scale is not None:
        v_scale_sb = allocator.alloc_sbuf_tensor(shape=(nl.tile_size.pmax, 1), dtype=nl.float32)
        nisa.dma_copy(dst=v_scale_sb, src=v_scale)
    else:
        v_scale_sb = None

    # Compute segment offsets ONCE (both cores execute this for consistent control flow)
    prior_tokens_sbuf = allocator.alloc_sbuf_tensor(shape=(1, 1), dtype=nl.int32)
    nisa.dma_copy(dst=prior_tokens_sbuf, src=prior_tokens)

    # num_full_prior_segments = floor(prior_tokens / prior_seg_size)
    num_full_prior_segments_f32 = allocator.alloc_sbuf_tensor(shape=(1, 1), dtype=nl.float32)
    num_full_prior_segments_i32 = allocator.alloc_sbuf_tensor(shape=(1, 1), dtype=nl.int32)
    nisa.tensor_scalar(
        dst=num_full_prior_segments_f32, data=prior_tokens_sbuf, op0=nl.multiply, operand0=1 / prior_seg_size
    )
    floor_nisa_kernel(
        src_t=num_full_prior_segments_f32, dst_t=num_full_prior_segments_i32, p_size=1, f_size=1, allocator=allocator
    )

    # Compute block offsets
    block_size_shift = int(math.log2(block_size))
    active_block_offset = allocator.alloc_sbuf_tensor(shape=(1, 1), dtype=nl.int32)
    nisa.tensor_scalar(dst=active_block_offset, data=prior_tokens_sbuf, op0=nl.right_shift, operand0=block_size_shift)

    # prior_block_offset is allocated per-batch inside the processing loop
    # (see comment below). Allocating here instead would cause cross-batch
    # compiler scheduling hazards: fused_impl decrements this tensor every
    # full-prior iteration, and the compiler can schedule later batches'
    # DMA descriptors using the previous batch's decremented value.

    # Compute partial prior and flags
    temp_seg_tokens = allocator.alloc_sbuf_tensor(shape=(1, 1), dtype=nl.int32)
    nisa.tensor_scalar(dst=temp_seg_tokens, data=num_full_prior_segments_i32, op0=nl.multiply, operand0=prior_seg_size)

    partial_prior_tokens = allocator.alloc_sbuf_tensor(shape=(1, 1), dtype=nl.int32)
    nisa.tensor_tensor(dst=partial_prior_tokens, data1=prior_tokens_sbuf, data2=temp_seg_tokens, op=nl.subtract)

    is_partial_prior_segment = allocator.alloc_sbuf_tensor(shape=(1, 1), dtype=nl.int32)
    nisa.tensor_scalar(dst=is_partial_prior_segment, data=partial_prior_tokens, op0=nl.greater, operand0=0)

    is_not_partial_prior_segment = allocator.alloc_sbuf_tensor(shape=(1, 1), dtype=nl.int32)
    nisa.tensor_scalar(
        dst=is_not_partial_prior_segment, data=is_partial_prior_segment, op0=nl.subtract, operand0=1, reverse0=True
    )

    # opt5 (peel-the-last-segment): region C trip-count sources for the two fixed
    # fori_loop loops in the multihead impl. Barrier-free integer math on the
    # existing SBUF scalar num_full_prior_segments_i32.
    #   num_full_minus_one = max(num_full_prior_segments - 1, 0)  -> accumulate-only loop
    #   has_full_prior  = (num_full_prior_segments >= 1) ? 1 : 0 -> final (normalize) loop
    num_full_prior_segments_minus_one_i32 = allocator.alloc_sbuf_tensor(shape=(1, 1), dtype=nl.int32)
    nisa.tensor_scalar(
        dst=num_full_prior_segments_minus_one_i32,
        data=num_full_prior_segments_i32,
        op0=nl.subtract,
        operand0=1,
        op1=nl.maximum,
        operand1=0,
    )
    has_full_prior_i32 = allocator.alloc_sbuf_tensor(shape=(1, 1), dtype=nl.int32)
    nisa.tensor_scalar(dst=has_full_prior_i32, data=num_full_prior_segments_i32, op0=nl.greater, operand0=0)

    # Allocate K/V sbuf for max(active, prior) tiles (reused across iterations).
    # fused_segmented_attention_impl aliases k_prior_sbuf / v_prior_sbuf onto
    # these buffers via list slicing, saving ~48 KB per partition on the hot
    # non-KVP path.
    # Allocate SBUF in the cache's native dtype so dma_copy loads directly
    # without tensor_copy widening. nc_matmul accepts fp8 natively.
    k_sbuf_dtype = k_cache.dtype
    v_sbuf_dtype = v_cache.dtype
    k_cache_sbuf = allocator.alloc_sbuf_tensor(
        shape=(d_tile_size_par_dim, _K_TILE_SIZE),
        dtype=k_sbuf_dtype,
        block_dim=[num_k_tiles_sbuf, num_d_tiles],
        num_free_tiles=[num_k_tiles_sbuf, num_d_tiles],
        align_to=32,
    )
    v_cache_sbuf = allocator.alloc_sbuf_tensor(
        shape=(_V_TILE_SIZE, d_tile_size_free_dim),
        dtype=v_sbuf_dtype,
        block_dim=[num_v_tiles_sbuf, num_d_tiles_free_dim],
        num_free_tiles=[num_v_tiles_sbuf, num_d_tiles_free_dim],
    )

    # Primary batches run through the multihead impl, which nests the head loop
    # inside the dynamic regions so each engine-quiescing barrier is entered once
    # instead of once per head. It covers every primary case (non-KVP and KVP,
    # fp8 KV, pre-transposed/packed K, sink). The odd-bs_q secondary-sharding
    # remainder is a single Q item with its own LNC2 50/50-split scaffolding and
    # no per-head barrier to amortize, so it stays on the per-head impl below.
    # SWA returns early above.

    # One accumulator slot per head so each head's running state survives across
    # the shared dynamic regions; HBM is cheap. Clamp to >=1 for the bs_q==1 case
    # (num_bs_per_shard==0, all work happens in the remainder path). Intermediates
    # use tp_out=False to match the reduce_one_batch layout.
    n_hbm_slots = max(num_bs_per_shard, 1)
    softmax_shape = (n_hbm_slots, 128, num_groups)
    o_prev_hbm = nl.ndarray(shape=(n_hbm_slots, seqlen_q, head_dim), dtype=nl.float32, buffer=internal_buffer)
    neg_max_prev_hbm = nl.ndarray(shape=softmax_shape, dtype=nl.float32, buffer=internal_buffer)
    sum_prev_hbm = nl.ndarray(shape=softmax_shape, dtype=nl.float32, buffer=internal_buffer)
    o_curr_hbm = nl.ndarray(shape=(n_hbm_slots, seqlen_q, head_dim), dtype=nl.float32, buffer=internal_buffer)
    neg_max_curr_hbm = nl.ndarray(shape=softmax_shape, dtype=nl.float32, buffer=internal_buffer)
    sum_curr_hbm = nl.ndarray(shape=softmax_shape, dtype=nl.float32, buffer=internal_buffer)

    # Copy final results to HBM (allocate for full bs_q, write only assigned portion)
    # Intermediates always use non-transposed layout (tp_out=False) for reduce_one_batch compatibility.
    # When tp_out=True, we transpose during the final normalize+write step.
    if tp_out:
        result = nl.ndarray(shape=(bs_q, head_dim, seqlen_q), dtype=q.dtype, buffer=result_buffer)
    else:
        result = nl.ndarray(shape=(bs_q, seqlen_q, head_dim), dtype=q.dtype, buffer=result_buffer)

    # Allocate softmax stats tensors for KV-parallel mode
    if kvp_q_offset != None:
        out_neg_max_hbm = nl.ndarray(shape=(bs_q, seqlen_q), dtype=nl.float32, buffer=result_buffer)
        out_sum_recip_hbm = nl.ndarray(shape=(bs_q, seqlen_q), dtype=nl.float32, buffer=result_buffer)

    # Load kvp_q_offset into SBUF once (reused per batch)
    kvp_offset_sbuf = None
    if kvp_q_offset != None:
        kvp_offset_sbuf = allocator.alloc_sbuf_tensor(shape=(1, 1), dtype=nl.int32)
        nisa.dma_copy(dst=kvp_offset_sbuf, src=kvp_q_offset)

    # Workaround for NCC_IBIR251: Q lives in internal (private_hbm) so transpose
    # and access patterns work inside dynamic loops (LNC2). One slice per head so
    # each head's Q survives across the shared dynamic regions.
    n_q_slots = max(num_bs_per_shard, 1)
    if tp_q:
        q_internal = nl.ndarray(shape=(n_q_slots, seqlen_q, head_dim), dtype=q.dtype, buffer=internal_buffer)
    else:
        q_internal = nl.ndarray(shape=(n_q_slots, head_dim, seqlen_q), dtype=q.dtype, buffer=internal_buffer)

    if num_bs_per_shard > 0:
        # Copy every head's Q into its own q_internal[h] slot and build the
        # per-head index / offset lists consumed inside the dynamic regions.
        # prior_block_offset is allocated fresh per head (the full-prior region
        # decrements it in place; distinct tensors prevent the compiler from
        # scheduling one head's DMA descriptors against another
        # head's decremented value — the cross-batch aliasing hazard).
        b_i_list = []
        h_i_list = []
        prior_block_offset_list = []
        sink_list = [] if sink is not None else None
        for b_idx in range(num_bs_per_shard):
            batch_id = b_idx + bs_offset
            batch_b_i, batch_q_h_i = divmod(batch_id, num_q_heads)
            batch_h_i = batch_q_h_i * num_kv_head // num_q_heads
            b_i_list.append(batch_b_i)
            h_i_list.append(batch_h_i)
            # KVP: alternate the issuing engine so the per-head copies use two queues.
            q_copy_engine = {}
            if kvp_q_offset is not None and kvp_fast_paths:
                q_copy_engine["dge_mode"] = nisa.dge_mode.hwdge
                q_copy_engine["engine"] = nisa.engine.sync if b_idx % 2 == 0 else nisa.engine.scalar
            nisa.dma_copy(
                dst=q_internal[b_idx, :, :],
                src=_q_head_ap(q=q, batch_id=batch_id, num_tokens=seqlen_q, tp_q=tp_q),
                **q_copy_engine,
            )
            prior_block_offset = allocator.alloc_sbuf_tensor(shape=(1, 1), dtype=nl.uint32)
            nisa.tensor_scalar(
                dst=prior_block_offset,
                data=num_full_prior_segments_i32,
                op0=nl.multiply,
                operand0=num_blocks_per_segment,
            )
            prior_block_offset_list.append(prior_block_offset)
            if sink is not None:
                sink_list.append(sink[batch_id : batch_id + 1])

        # One call processes all heads; the head loop is inside each dynamic region.
        fused_segmented_attention_impl_multihead(
            q_hbm=q_internal,
            num_heads=num_bs_per_shard,
            k_cache=k_cache,
            v_cache=v_cache,
            block_tables=block_tables,
            k_cache_sbuf=k_cache_sbuf,
            v_cache_sbuf=v_cache_sbuf,
            o_prev_hbm=o_prev_hbm,
            neg_max_prev_hbm=neg_max_prev_hbm,
            sum_prev_hbm=sum_prev_hbm,
            o_curr_hbm=o_curr_hbm,
            neg_max_curr_hbm=neg_max_curr_hbm,
            sum_curr_hbm=sum_curr_hbm,
            num_full_prior_segments_i32=num_full_prior_segments_i32,
            num_full_minus1_i32=num_full_prior_segments_minus_one_i32,
            has_full_prior_i32=has_full_prior_i32,
            partial_prior_tokens=partial_prior_tokens,
            is_partial_prior_segment=is_partial_prior_segment,
            is_not_partial_prior_segment=is_not_partial_prior_segment,
            active_block_offset=active_block_offset,
            prior_block_offset_list=prior_block_offset_list,
            b_i_list=b_i_list,
            h_i_list=h_i_list,
            allocator=allocator,
            prior_seg_size=prior_seg_size,
            block_size=block_size,
            scale=scale,
            head_dim=head_dim,
            num_grps=num_groups,
            num_active_blocks=num_active_blocks,
            num_k_tiles_active=num_k_tiles_active,
            num_v_tiles_active=num_v_tiles_active,
            num_blocks_per_seg=num_blocks_per_segment,
            num_k_tiles_per_seg=num_k_tiles_per_seg,
            num_v_tiles_per_seg=num_v_tiles_per_seg,
            prior_tokens_sbuf=prior_tokens_sbuf,
            tp_q=tp_q,
            load_kv_cache_fn=_load_kv_cache_kvp if kvp_q_offset is not None and kvp_fast_paths else load_kv_cache,
            attention_cte_fn=_attention_cte,
            sink_list=sink_list,
            k_pre_transposed=k_pre_transposed,
            fp8_packed=fp8_packed,
            k_scale_sb=k_scale_sb,
            kvp_q_offset=kvp_offset_sbuf,
            kvp_rank_id=kvp_rank_id,
            kvp_group_size=kvp_group_size,
            sliding_window=sliding_window if sliding_window is not None else 0,
            kvp_cp_offset_int=kvp_cp_offset_int,
            kvp_seg_block_offset_int=kvp_seg_block_offset_int,
            kvp_prior_load_blocks=kvp_prior_load_blocks,
            kvp_prior_fully_visible=kvp_prior_fully_visible,
            # opt4: enable the interleaved per-head normalize only for non-KVP.
            # When enabled, the impl writes result directly on the no-partial-prior
            # path (final iff prior_tokens==0); the post-pass below re-runs and
            # overwrites when a prior exists. KVP always normalizes in the post-pass.
            do_interleaved_normalize=(kvp_q_offset is None),
            result=result,
            v_scale_sb=v_scale_sb,
            tp_out=tp_out,
            bs_offset=bs_offset,
            allow_vector_exp=allow_vector_exp,
            kvp_range_mask=kvp_fast_paths,
        )

        # Normalize each head's output by its softmax sum and write to result.
        #
        # opt5 (peel-the-last-segment) coverage: the impl now interleaves the
        # per-head normalize at EXACTLY ONE FINAL write per head, for every non-KVP
        # num_full/partial combination:
        #   - num_full==0, partial==0 -> region "active no-partial" writes the final
        #                                result (region 1011). Region C is a no-op
        #                                (num_full_minus_one==0 AND has_full_prior==0).
        #   - num_full==0, partial>0  -> region A (active + partial prior) writes the
        #                                final result. Region C is a no-op.
        #   - num_full>=1             -> region C's peeled FINAL loop (has_full_prior
        #                                loop, do_normalize=True) writes the final
        #                                result exactly once on the last prior
        #                                segment. The (num_full-1) accumulate-only
        #                                iterations do NOT write result.
        # Every non-KVP combination is therefore covered by exactly one interleaved
        # final write, so the non-KVP serial post-pass is fully redundant and is
        # removed (no dynamic loop, no dead register). KVP has interleaving disabled
        # (do_interleaved_normalize=False), so it still runs its post-pass below,
        # which also writes the token-ordered softmax stats.
        sb_p = nl.tile_size.pmax
        softmax_pattern = [[num_groups, sb_p], [1, num_groups]]
        num_free_post_pass = min(num_groups, _MAX_FREE_TILES)
        is_kvp = kvp_q_offset is not None

        if is_kvp:
            for b_idx in range(num_bs_per_shard):
                _pp_addr = allocator.get_current_address()
                _pp_sum_sb = allocator.alloc_sbuf_tensor(shape=(sb_p, num_groups), dtype=nl.float32)
                nisa.dma_copy(dst=_pp_sum_sb, src=sum_prev_hbm[b_idx : b_idx + 1].ap(pattern=softmax_pattern, offset=0))
                _pp_sum_recip_sb = allocator.alloc_sbuf_tensor(shape=(sb_p, num_groups), dtype=nl.float32)
                nisa.reciprocal(_pp_sum_recip_sb, _pp_sum_sb)
                # Both shapes are dictated by _normalize_and_write_head, which stages
                # _NORM_TP_CHUNK_STAGES chunks so chunk n+1's o-load DMA does not wait on
                # chunk n's normalize. The pre-staging 3-D/2-D shapes made the o-load's
                # destination silently collapse to sb_p * cur_chunk elements -- the trailing
                # head_dim index has no dimension left to apply to -- which surfaced as
                # "dma_copy requires src and dst to have the same number of elements,
                # got src=65536, dst=512" on every KV-parallel param.
                _pp_o_batch = allocator.alloc_sbuf_tensor(
                    shape=(sb_p, _NORM_TP_CHUNK_STAGES, num_free_post_pass, head_dim),
                    dtype=nl.bfloat16,
                    # Source of the callee's DMA XBar transpose, which needs a 32B-aligned base.
                    align_to=32,
                )
                _pp_o_tp_sb = None
                if tp_out:
                    _pp_o_tp_sb = allocator.alloc_sbuf_tensor(
                        shape=(d_tile_size_par_dim, num_d_tiles, _NORM_TP_CHUNK_STAGES, num_free_post_pass * sb_p),
                        dtype=nl.bfloat16,
                        # dma_transpose requires a 32B-aligned destination offset.
                        align_to=32,
                    )
                _normalize_and_write_head(
                    result=result,
                    o_src_hbm=o_prev_hbm[b_idx : b_idx + 1],
                    sum_recip_sb=_pp_sum_recip_sb,
                    v_scale_sb=v_scale_sb,
                    o_batch=_pp_o_batch,
                    o_tp_sb=_pp_o_tp_sb,
                    batch_id=b_idx + bs_offset,
                    tp_out=tp_out,
                    head_dim=head_dim,
                    sb_p=sb_p,
                    num_groups=num_groups,
                    seqlen_q=seqlen_q,
                    num_d_tiles=num_d_tiles,
                    d_tile_size_par_dim=d_tile_size_par_dim,
                    num_free=num_free_post_pass,
                )
                allocator.set_current_address(_pp_addr)

                # KVP: write per-head softmax stats in token-ordered layout (mirrors
                # the per-head impl's kvp_q_offset branch).
                batch_id = b_idx + bs_offset
                stats_addr = allocator.get_current_address()
                neg_max_sb_kvp = allocator.alloc_sbuf_tensor(shape=(sb_p, num_groups), dtype=nl.float32)
                sum_sb_kvp = allocator.alloc_sbuf_tensor(shape=(sb_p, num_groups), dtype=nl.float32)
                sum_recip_sb_kvp = allocator.alloc_sbuf_tensor(shape=(sb_p, num_groups), dtype=nl.float32)
                nisa.dma_copy(
                    dst=neg_max_sb_kvp, src=neg_max_prev_hbm[b_idx : b_idx + 1].ap(pattern=softmax_pattern, offset=0)
                )
                nisa.dma_copy(dst=sum_sb_kvp, src=sum_prev_hbm[b_idx : b_idx + 1].ap(pattern=softmax_pattern, offset=0))
                nisa.reciprocal(sum_recip_sb_kvp, sum_sb_kvp)
                if kvp_fast_paths and num_groups <= sb_p:
                    # Token order is the transpose of the (sb_p, num_groups) layout: write contiguous rows.
                    for stat_sb, stat_hbm in ((neg_max_sb_kvp, out_neg_max_hbm), (sum_recip_sb_kvp, out_sum_recip_hbm)):
                        stat_t_psum = nl.ndarray((num_groups, sb_p), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_transpose(stat_t_psum, stat_sb)
                        stat_t_sb = allocator.alloc_sbuf_tensor(shape=(num_groups, sb_p), dtype=nl.float32)
                        nisa.tensor_copy(dst=stat_t_sb, src=stat_t_psum)
                        nisa.dma_copy(dst=stat_hbm[batch_id].reshape((num_groups, sb_p)), src=stat_t_sb)
                else:
                    nisa.dma_copy(
                        dst=out_neg_max_hbm[batch_id].reshape((num_groups, sb_p)).permute((1, 0)), src=neg_max_sb_kvp
                    )
                    nisa.dma_copy(
                        dst=out_sum_recip_hbm[batch_id].reshape((num_groups, sb_p)).permute((1, 0)),
                        src=sum_recip_sb_kvp,
                    )
                allocator.set_current_address(stats_addr)

    # Secondary sharding: handle remainder bs_q item with asymmetric sequence sharding.
    #
    # Core 0 handles Q[0 : ceil(num_groups/2)*128], Core 1 handles Q[ceil(num_groups/2)*128 :
    # num_groups*128]. For num_groups == 1 the split is degenerate — Core 0 does the full
    # remainder and Core 1 short-circuits.
    #
    # Prior-segment chunking reuses the top-level prior_seg_size on both cores so
    # num_full_prior_segments_i32 is identical across cores; this keeps the 3
    # nl.fori_loop loops inside fused_segmented_attention_impl iterating the
    # same number of times (LNC2 sync requirement).
    core0_group_length = div_ceil(num_groups, 2)
    core1_group_length = num_groups // 2
    if shard_id == 0:
        group_length = core0_group_length
        group_start = 0
    else:
        group_length = core1_group_length
        group_start = core0_group_length

    # Both cores must enter the remainder block with matching fori_loop
    # iteration counts to satisfy LNC2 basic-block symmetry (NCC_IXGM002).
    # When num_groups == 1, Core 1's group_length == 0 — instead of short-
    # circuiting (which would leave Core 1's IR with fewer basic blocks
    # than Core 0's), we use effective_group_length = max(group_length, 1) for
    # sizing and have Core 1 trace the same code paths against private_hbm
    # scratch. Its final result-write is redirected away from the shared
    # `result` at the HBM normalization step below.
    run_remainder = has_remainder
    # Static-Python predicate: Core 0 always has real work; Core 1 has real
    # work only when core1_group_length > 0.
    run_work = group_length > 0
    effective_group_length = max(group_length, 1)
    # Core 1's dummy path needs group_start=0 so its (discarded) DMA writes
    # target a valid in-bounds offset of its scratch buffer.
    effective_group_start = group_start if run_work else 0

    if run_remainder:
        # Per-shard active-segment token/tile counts (drive load_kv_cache + fused_impl's
        # active processing; NOT the dynamic prior-segment loops).
        # Uses effective_group_length so Core 1's dummy path still has valid
        # (non-zero) sizing for the allocations and fori_loop parameters.
        effective_q_tokens = effective_group_length * 128
        num_blocks_per_effective_seg = effective_q_tokens // block_size
        num_k_tiles_per_effective_seg = div_ceil(effective_q_tokens, _K_TILE_SIZE)
        num_v_tiles_per_effective_seg = num_k_tiles_per_effective_seg * (_K_TILE_SIZE // _V_TILE_SIZE)

        # Core 0's active-segment sizing — used by Core 1's "+1 extra iteration" to
        # attend over Core 0's active KV region, and as the shared effective
        # segment size below (ceil so it's >= core1's).
        core0_q_tokens = core0_group_length * 128
        core0_num_blocks_per_effective_seg = core0_q_tokens // block_size
        core0_num_k_tiles_per_effective_seg = div_ceil(core0_q_tokens, _K_TILE_SIZE)
        core0_num_v_tiles_per_effective_seg = core0_num_k_tiles_per_effective_seg * (_K_TILE_SIZE // _V_TILE_SIZE)

        # Shared effective prior-segment size for the remainder's fused_impl call.
        # Both cores pass the same value so num_full_prior_segments (computed from
        # prior_tokens / effective_prior_seg_size_shared) is identical across
        # cores and the 3 inner nl.fori_loop loops iterate in lockstep
        # (LNC2 sync requirement).
        #
        # Use the top-level prior_seg_size so the remainder path iterates the
        # SAME number of prior segments as the primary path (e.g. 3 iterations
        # for prior_tokens=32512, prior_seg_size=8192). Using a smaller size
        # here (e.g. core0_q_tokens=128) would balloon the iteration count to
        # prior_tokens/core0_q_tokens ≈ 254, amplifying bf16 accumulation
        # drift in the flash-attention online softmax to ~15% rel error. The
        # k_cache_sbuf / v_cache_sbuf allocations above (lines 1708–1722) are
        # already sized for max(num_k_tiles_per_seg, num_k_tiles_active), so
        # using prior_seg_size fits.
        effective_prior_seg_size_shared = prior_seg_size
        num_blocks_per_effective_seg_shared = effective_prior_seg_size_shared // block_size
        num_k_tiles_per_effective_seg_shared = div_ceil(effective_prior_seg_size_shared, _K_TILE_SIZE)
        num_v_tiles_per_effective_seg_shared = num_k_tiles_per_effective_seg_shared * (_K_TILE_SIZE // _V_TILE_SIZE)

        # Sequence start position for this core's Q slice. Core 1's dummy
        # path (run_work=False) clamps to 0 so the DMA source offset
        # below stays in-bounds (reads bytes overlapping Core 0's Q slice;
        # result is discarded downstream).
        seq_start = group_start * 128 if run_work else 0

        # Copy only this core's portion of Q to q_internal_remainder.
        if tp_q:
            q_internal_remainder = nl.ndarray(
                shape=(1, effective_q_tokens, head_dim), dtype=q.dtype, buffer=nl.private_hbm
            )
        else:
            q_internal_remainder = nl.ndarray(
                shape=(1, head_dim, effective_q_tokens), dtype=q.dtype, buffer=nl.private_hbm
            )
        nisa.dma_copy(
            dst=q_internal_remainder[0, :, :],
            src=_q_head_ap(q=q, batch_id=last_batch, num_tokens=effective_q_tokens, tp_q=tp_q, seq_start=seq_start),
        )

        # Allocate HBM buffers for remainder (per-shard Q length).
        # Use effective_group_length so Core 1's dummy path gets valid
        # non-zero shapes; its writes are isolated in private_hbm.
        #
        # Intermediate unnormalized output buffers are f32 to match the
        # primary batch path (lines 1732/1735) and avoid bf16 quantization
        # on every flash-attention online-softmax combine. With many prior
        # segments (num_full >= 128), accumulated bf16 quantization error
        # on each segment's o_rem_prev_hbm round-trip causes systematic
        # drift (observed 7–22% rel diff for num_full >= 128).
        rem_softmax_shape = (1, 128, effective_group_length)
        o_rem_prev_hbm = nl.ndarray(shape=(1, effective_q_tokens, head_dim), dtype=nl.float32, buffer=nl.private_hbm)
        neg_max_rem_prev_hbm = nl.ndarray(shape=rem_softmax_shape, dtype=nl.float32, buffer=nl.private_hbm)
        sum_rem_prev_hbm = nl.ndarray(shape=rem_softmax_shape, dtype=nl.float32, buffer=nl.private_hbm)
        o_rem_curr_hbm = nl.ndarray(shape=(1, effective_q_tokens, head_dim), dtype=nl.float32, buffer=nl.private_hbm)
        neg_max_rem_curr_hbm = nl.ndarray(shape=rem_softmax_shape, dtype=nl.float32, buffer=nl.private_hbm)
        sum_rem_curr_hbm = nl.ndarray(shape=rem_softmax_shape, dtype=nl.float32, buffer=nl.private_hbm)

        # Recompute num_full_prior_segments, partial_prior_tokens, and the
        # associated flags using the SHARED effective_prior_seg_size so both
        # cores see identical values → dynamic loops inside fused_impl iterate
        # the same count.
        num_full_prior_segments_remainder_f32 = allocator.alloc_sbuf_tensor(shape=(1, 1), dtype=nl.float32)
        num_full_prior_segments_remainder_i32 = allocator.alloc_sbuf_tensor(shape=(1, 1), dtype=nl.int32)
        nisa.tensor_scalar(
            dst=num_full_prior_segments_remainder_f32,
            data=prior_tokens_sbuf,
            op0=nl.multiply,
            operand0=1.0 / effective_prior_seg_size_shared,
        )
        floor_nisa_kernel(
            src_t=num_full_prior_segments_remainder_f32,
            dst_t=num_full_prior_segments_remainder_i32,
            p_size=1,
            f_size=1,
            allocator=allocator,
        )

        # prior_block_offset_remainder = num_full_prior_segments_remainder * num_blocks_per_effective_seg_shared
        prior_block_offset_remainder = allocator.alloc_sbuf_tensor(shape=(1, 1), dtype=nl.uint32)
        nisa.tensor_scalar(
            dst=prior_block_offset_remainder,
            data=num_full_prior_segments_remainder_i32,
            op0=nl.multiply,
            operand0=num_blocks_per_effective_seg_shared,
        )

        # partial_prior_tokens_remainder = prior_tokens - num_full_prior_segments_remainder * effective_prior_seg_size_shared
        temp_seg_tokens_remainder = allocator.alloc_sbuf_tensor(shape=(1, 1), dtype=nl.int32)
        nisa.tensor_scalar(
            dst=temp_seg_tokens_remainder,
            data=num_full_prior_segments_remainder_i32,
            op0=nl.multiply,
            operand0=effective_prior_seg_size_shared,
        )
        partial_prior_tokens_remainder = allocator.alloc_sbuf_tensor(shape=(1, 1), dtype=nl.int32)
        nisa.tensor_tensor(
            dst=partial_prior_tokens_remainder,
            data1=prior_tokens_sbuf,
            data2=temp_seg_tokens_remainder,
            op=nl.subtract,
        )

        is_partial_prior_segment_remainder = allocator.alloc_sbuf_tensor(shape=(1, 1), dtype=nl.int32)
        nisa.tensor_scalar(
            dst=is_partial_prior_segment_remainder,
            data=partial_prior_tokens_remainder,
            op0=nl.greater,
            operand0=0,
        )
        is_not_partial_prior_segment_remainder = allocator.alloc_sbuf_tensor(shape=(1, 1), dtype=nl.int32)
        nisa.tensor_scalar(
            dst=is_not_partial_prior_segment_remainder,
            data=is_partial_prior_segment_remainder,
            op0=nl.subtract,
            operand0=1,
            reverse0=True,
        )

        # Adjust active_block_offset per core: Core 0 uses the primary offset,
        # Core 1 steps past Core 0's active region (size = core0_num_blocks_per_effective_seg).
        # When run_work=False (Core 1's dummy path at num_groups=1), use the
        # primary offset so the KV cache read stays in-bounds; Core 1's
        # output is discarded via the private_hbm scratch redirect below.
        active_block_offset_remainder = allocator.alloc_sbuf_tensor(shape=(1, 1), dtype=nl.int32)
        if shard_id == 0 or not run_work:
            nisa.tensor_copy(dst=active_block_offset_remainder, src=active_block_offset)
        else:
            nisa.tensor_scalar(
                dst=active_block_offset_remainder,
                data=active_block_offset,
                op0=nl.add,
                operand0=core0_num_blocks_per_effective_seg,
            )

        # Derive batch/head indices for remainder batch
        rem_b_i, rem_q_h_i = divmod(last_batch, num_q_heads)
        rem_h_i = rem_q_h_i * num_kv_head // num_q_heads

        # Process this core's portion. The remainder is a single Q item with
        # LNC2 secondary-sharding scaffolding (50/50 sequence split, dummy-core
        # path, a separate "Core 1 extra iteration" below) that the multihead
        # impl does not model — and with one head there is no per-head barrier to
        # amortize, so it stays on the proven per-head impl. Pass the full
        # k/v_cache_sbuf (allocated earlier with
        # max(num_k_tiles_per_seg, num_k_tiles_active) tiles) so the impl can
        # address num_k_tiles_per_seg_shared tiles during the prior loop and
        # num_k_tiles_per_effective_seg tiles during the per-shard active segment.
        fused_segmented_attention_impl(
            q_hbm=q_internal_remainder,
            num_batches=1,
            k_cache=k_cache,
            v_cache=v_cache,
            block_tables=block_tables,
            k_cache_sbuf=k_cache_sbuf,
            v_cache_sbuf=v_cache_sbuf,
            o_prev_hbm=o_rem_prev_hbm,
            neg_max_prev_hbm=neg_max_rem_prev_hbm,
            sum_prev_hbm=sum_rem_prev_hbm,
            o_curr_hbm=o_rem_curr_hbm,
            neg_max_curr_hbm=neg_max_rem_curr_hbm,
            sum_curr_hbm=sum_rem_curr_hbm,
            prior_tokens_sbuf=prior_tokens_sbuf,
            # Prior-driven params use the SHARED effective values so
            # num_full_prior_segments is identical on both cores.
            num_full_prior_segments_i32=num_full_prior_segments_remainder_i32,
            partial_prior_tokens=partial_prior_tokens_remainder,
            is_partial_prior_segment=is_partial_prior_segment_remainder,
            is_not_partial_prior_segment=is_not_partial_prior_segment_remainder,
            active_block_offset=active_block_offset_remainder,
            prior_block_offset=prior_block_offset_remainder,
            allocator=allocator,
            prior_seg_size=effective_prior_seg_size_shared,
            block_size=block_size,
            scale=scale,
            head_dim=head_dim,
            num_grps=effective_group_length,
            # Active-driven params use per-shard Q length.
            num_active_blocks=num_blocks_per_effective_seg,
            num_k_tiles_active=num_k_tiles_per_effective_seg,
            num_v_tiles_active=num_v_tiles_per_effective_seg,
            # Prior-segment chunk sizing uses the shared effective value.
            num_blocks_per_seg=num_blocks_per_effective_seg_shared,
            num_k_tiles_per_seg=num_k_tiles_per_effective_seg_shared,
            num_v_tiles_per_seg=num_v_tiles_per_effective_seg_shared,
            b_i=rem_b_i,
            h_i=rem_h_i,
            tp_q=tp_q,
            tp_out=tp_out,
            load_kv_cache_fn=load_kv_cache,
            attention_cte_fn=_attention_cte,
            sink=sink[last_batch : last_batch + 1] if sink is not None else None,
            k_pre_transposed=k_pre_transposed,
            fp8_packed=fp8_packed,
            k_scale_sb=k_scale_sb,
            kvp_q_offset=kvp_offset_sbuf,
            kvp_rank_id=kvp_rank_id,
            kvp_group_size=kvp_group_size,
            sliding_window=sliding_window if sliding_window != None else 0,
            kvp_cp_offset_int=kvp_cp_offset_int,
            kvp_seg_block_offset_int=kvp_seg_block_offset_int,
            kvp_prior_load_blocks=kvp_prior_load_blocks,
            kvp_prior_fully_visible=kvp_prior_fully_visible,
            allow_vector_exp=allow_vector_exp,
            kvp_range_mask=kvp_fast_paths,
        )

        # Core 1 does one extra iteration to process Core 0's active segment.
        # Core 0's active region covers active_block_offset .. active_block_offset +
        # core0_num_blocks_per_effective_seg blocks (the first core0_q_tokens tokens
        # of active K). Core 1 needs to attend to these positions (they're
        # causally before Core 1's own Q) — fused_impl's active segment only
        # covered Core 1's own slice (blocks starting at active_block_offset +
        # core0_num_blocks_per_effective_seg).
        if shard_id == 1:
            init_sbuf_addr = allocator.get_current_address()
            # Block offset = active_block_offset (start of all active blocks);
            # load_kv_cache will load core0_num_blocks_per_effective_seg blocks
            # starting from there, which is exactly Core 0's active region.
            extra_offset = allocator.alloc_sbuf_tensor(shape=(1, 1), dtype=nl.uint32)
            nisa.tensor_copy(dst=extra_offset, src=active_block_offset)

            # Zero ALL K/V tiles that the extra iteration will read.
            # k_cache_sbuf / v_cache_sbuf still hold data from the prior-segment
            # loop. load_kv_cache writes core0_num_blocks_per_effective_seg blocks
            # starting at tile 0 — when this doesn't fill all tiles (e.g. 1 block
            # into a 4-block K tile), the unwritten portions remain stale.
            # Zero all consumed tiles so any unwritten tail is 0, not NaN/stale.
            for k_idx in range(core0_num_k_tiles_per_effective_seg):
                for d_idx in range(len(k_cache_sbuf[0])):
                    nisa.memset(k_cache_sbuf[k_idx][d_idx][...], value=0.0)
            for v_idx in range(core0_num_v_tiles_per_effective_seg):
                for d_idx in range(len(v_cache_sbuf[0])):
                    nisa.memset(v_cache_sbuf[v_idx][d_idx][...], value=0.0)

            # Load Core 0's active KV segment.
            load_kv_cache(
                k_cache=k_cache,
                v_cache=v_cache,
                block_tables=block_tables,
                k_sbuf=k_cache_sbuf,
                v_sbuf=v_cache_sbuf,
                b_i=rem_b_i,
                h_i=rem_h_i,
                block_table_offset=extra_offset,
                num_blocks=core0_num_blocks_per_effective_seg,
                allocator=allocator,
                k_pre_transposed=k_pre_transposed,
                fp8_packed=fp8_packed,
            )
            allocator.set_current_address(init_sbuf_addr)

            extra_kv_used_len = allocator.alloc_sbuf_tensor(shape=(1, 1), dtype=nl.float32)
            nisa.memset(extra_kv_used_len, value=float(core0_q_tokens))
            inner_init_sbuf_addr = allocator.get_current_address()

            # Compute attention for this extra segment
            _attention_cte(
                q=q_internal_remainder,
                k=None,
                v=None,
                scale=scale,
                causal_mask=False,
                tp_q=tp_q,
                tp_k=False,
                tp_out=False,
                cache_softmax=True,
                skip_output_normalization=True,
                k_cache_sbuf=k_cache_sbuf[:core0_num_k_tiles_per_effective_seg],
                v_cache_sbuf=v_cache_sbuf[:core0_num_v_tiles_per_effective_seg],
                kv_used_len=extra_kv_used_len,
                out_o_hbm=o_rem_curr_hbm,
                out_neg_max_hbm=neg_max_rem_curr_hbm,
                out_sum_hbm=sum_rem_curr_hbm,
                init_sbuf_addr=inner_init_sbuf_addr,
                k_scale_sb=k_scale_sb,
                allow_vector_exp=allow_vector_exp,
            )
            allocator.set_current_address(init_sbuf_addr)

            # HBM-based reduction: combine extra segment into accumulated results.
            # Uses effective_group_length so Core 1's dummy path (num_groups=1) has
            # valid non-zero shapes/iteration counts.
            rem_sb_p = nl.tile_size.pmax
            rem_softmax_pat = [[effective_group_length, rem_sb_p], [1, effective_group_length]]
            rem_o_pat = [[head_dim, rem_sb_p], [1, head_dim]]
            rem_num_free = min(effective_group_length, _MAX_FREE_TILES)

            rem_neg_max_prev_sb = allocator.alloc_sbuf_tensor(
                shape=(rem_sb_p, effective_group_length), dtype=nl.float32
            )
            rem_sum_prev_sb = allocator.alloc_sbuf_tensor(shape=(rem_sb_p, effective_group_length), dtype=nl.float32)
            rem_neg_max_curr_sb = allocator.alloc_sbuf_tensor(
                shape=(rem_sb_p, effective_group_length), dtype=nl.float32
            )
            rem_sum_curr_sb = allocator.alloc_sbuf_tensor(shape=(rem_sb_p, effective_group_length), dtype=nl.float32)
            rem_o_prev_sb = allocator.alloc_sbuf_tensor(
                shape=(rem_sb_p, head_dim),
                dtype=nl.float32,
                block_dim=[effective_group_length],
                num_free_tiles=[rem_num_free],
            )
            rem_o_curr_sb = allocator.alloc_sbuf_tensor(
                shape=(rem_sb_p, head_dim),
                dtype=nl.float32,
                block_dim=[effective_group_length],
                num_free_tiles=[rem_num_free],
            )
            rem_o_new_sb = allocator.alloc_sbuf_tensor(
                shape=(rem_sb_p, head_dim),
                dtype=nl.float32,
                block_dim=[effective_group_length],
                num_free_tiles=[rem_num_free],
            )
            rem_batch_loop_addr = allocator.get_current_address()

            reduce_one_batch(
                o_rem_prev_hbm,
                neg_max_rem_prev_hbm,
                sum_rem_prev_hbm,
                o_rem_curr_hbm,
                neg_max_rem_curr_hbm,
                sum_rem_curr_hbm,
                0,
                0,
                effective_group_length,
                head_dim,
                effective_group_length,
                rem_sb_p,
                rem_softmax_pat,
                rem_o_pat,
                rem_neg_max_prev_sb,
                rem_sum_prev_sb,
                rem_neg_max_curr_sb,
                rem_sum_curr_sb,
                rem_o_prev_sb,
                rem_o_curr_sb,
                rem_o_new_sb,
                rem_batch_loop_addr,
                allocator,
            )
            allocator.set_current_address(init_sbuf_addr)
        else:
            # Core 0 does dummy ops for control flow consistency
            rng_seeds_sb = allocator.alloc_sbuf_tensor(shape=(1, 1), dtype=nl.uint32)
            nisa.memset(rng_seeds_sb, 0.0)
            nisa.set_rng_seed(rng_seeds_sb)

        # Normalize and write each core's portion to result[last_batch].
        # Core 1's dummy path (run_work=False, i.e. num_groups=1) redirects
        # the result write to a private_hbm scratch tensor so it doesn't
        # corrupt the shared `result`. Both cores trace the same static
        # Python for-loop so the IR stays symmetric for LNC2.
        rem_norm_addr = allocator.get_current_address()
        rem_sb_p2 = nl.tile_size.pmax
        rem_sm_pat = [[effective_group_length, rem_sb_p2], [1, effective_group_length]]
        rem_o_tile_pat = [[head_dim, rem_sb_p2], [1, head_dim]]

        # Scratch result buffer for Core 1's dummy path. Core 0 points to
        # the shared `result`; Core 1 points to a fresh private_hbm with
        # matching shape so the DMA writes don't corrupt shared state.
        if run_work:
            result_write_target = result
        else:
            result_write_target = nl.ndarray(shape=result.shape, dtype=result.dtype, buffer=nl.private_hbm)

        rem_sum_sb_final = allocator.alloc_sbuf_tensor(shape=(rem_sb_p2, effective_group_length), dtype=nl.float32)
        nisa.dma_copy(dst=rem_sum_sb_final, src=sum_rem_prev_hbm.ap(pattern=rem_sm_pat, offset=0))
        rem_sum_recip_sb_final = allocator.alloc_sbuf_tensor(
            shape=(rem_sb_p2, effective_group_length), dtype=nl.float32
        )
        nisa.reciprocal(rem_sum_recip_sb_final, rem_sum_sb_final)

        rem_num_free_final = min(effective_group_length, _MAX_FREE_TILES)
        # Batched output load: load up to rem_num_free_final contiguous groups per DMA into a
        # contiguous (rem_sb_p2, rem_num_free_final, head_dim) ring buffer (see primary multihead
        # path). HBM source is indexed by local_group_i (contiguous from 0). Preserves the
        # fp32->bf16 downcast, byte-identical to per-group loads.
        rem_o_batch_final = allocator.alloc_sbuf_tensor(
            shape=(rem_sb_p2, rem_num_free_final, head_dim),
            dtype=nl.bfloat16,
        )
        if tp_out:
            rem_o_tp_psum_final = nl.ndarray(
                (d_tile_size_par_dim, rem_sb_p2), dtype=nl.bfloat16, buffer=nl.psum, address=(0, 0)
            )
            rem_o_tp_sb_final = allocator.alloc_sbuf_tensor(shape=(d_tile_size_par_dim, rem_sb_p2), dtype=nl.bfloat16)
        for chunk_base in range(0, effective_group_length, rem_num_free_final):
            cur_chunk = min(rem_num_free_final, effective_group_length - chunk_base)
            nisa.dma_copy(
                dst=rem_o_batch_final[:, 0:cur_chunk, :],
                src=o_rem_prev_hbm.reshape((effective_group_length, rem_sb_p2, head_dim)).permute((1, 0, 2))[
                    :, chunk_base : chunk_base + cur_chunk, :
                ],
            )
            for i_group_in_chunk in range(cur_chunk):
                local_group_i = chunk_base + i_group_in_chunk
                global_group_i = effective_group_start + local_group_i
                group_start_pos = global_group_i * 128

                for d_idx in range(num_d_tiles):
                    d_offset = d_idx * d_tile_size_par_dim
                    rem_o_tile_final = rem_o_batch_final[:, i_group_in_chunk, d_offset : d_offset + d_tile_size_par_dim]
                    # Delayed V dequant: fold v_scale multiply into normalization tensor_scalar
                    if v_scale_sb is not None:
                        nisa.tensor_scalar(
                            dst=rem_o_tile_final,
                            data=rem_o_tile_final,
                            op0=nl.multiply,
                            operand0=rem_sum_recip_sb_final[:, local_group_i],
                            op1=nl.multiply,
                            operand1=v_scale_sb,
                        )
                    else:
                        nisa.tensor_scalar(
                            dst=rem_o_tile_final,
                            data=rem_o_tile_final,
                            op0=nl.multiply,
                            operand0=rem_sum_recip_sb_final[:, local_group_i],
                        )
                    # Write to result[last_batch] at global group position (or scratch
                    # on Core 1's dummy path). For Core 1's dummy path, group_start=0
                    # and local_group_i=0, so group_start_pos=0 — writes to the scratch
                    # buffer's beginning, which is safe.
                    if tp_out:
                        nisa.nc_transpose(dst=rem_o_tp_psum_final, data=rem_o_tile_final)
                        nisa.tensor_copy(dst=rem_o_tp_sb_final, src=rem_o_tp_psum_final)
                        nisa.dma_copy(
                            dst=result_write_target[
                                last_batch,
                                d_offset : d_offset + d_tile_size_par_dim,
                                group_start_pos : group_start_pos + rem_sb_p2,
                            ],
                            src=rem_o_tp_sb_final,
                        )
                    else:
                        nisa.dma_copy(
                            dst=result_write_target[
                                last_batch,
                                global_group_i * rem_sb_p2 : (global_group_i + 1) * rem_sb_p2,
                                d_offset : d_offset + d_tile_size_par_dim,
                            ],
                            src=rem_o_tile_final,
                        )
        allocator.set_current_address(rem_norm_addr)

    if kvp_q_offset is not None:
        return result, out_neg_max_hbm, out_sum_recip_hbm
    return result
