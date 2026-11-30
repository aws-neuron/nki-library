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

"""GLM5.3 vocab-sharded embedding gather: zero-or-row lookup plus one ``all_reduce(add)``.

    token id -> (in my slice ? embed_table[id - vocab_base] : 0) -> all_reduce(add) -> [T, H]

This is the input side of the MTP draft loop. It exists because the drafted token is produced ON
DEVICE by the head, so the embedding cannot be looked up on the host and handed in as ``x_shard``:
the lookup sits inside the same trace, once per draft step, on the serial path.

WHY A REDUCE AND NOT A GATHER
-----------------------------
``embed_tokens`` is ``[154880, 6144]`` bf16 = 1.9 GB, far too large to replicate. Sharded over W
ranks, only ONE rank holds any given row, and no rank can know in advance whether it is that rank
-- the id is a device value. So every rank speculatively looks up its own slice and contributes
either the row or zeros, and a sum over the group delivers the row to everyone. Exactly one
addend is non-zero by construction, so the "sum" is a select and introduces no numerical error at
all: the surviving row is bit-identical to the table's.

The zero contribution is free. ``oob_mode.skip`` moves no bytes for an out-of-range index, so a
rank that does not own the id issues the same instruction and transfers nothing; the destination
was memset to zero and simply stays that way. That is why the index is clamped TO ``V_s`` -- the
first out-of-bounds row -- rather than to a real row that would have to be masked afterwards.

W IS THE QUERY GROUP, NOT THE WORLD
-----------------------------------
The lookup reads ONE ROW (12 KB) whatever W is, so narrowing W costs footprint and nothing else,
while the reduce's payload is (rows the group needs) x H. The gigakernel shards the vocab over its
8-rank query group -- one CP8 group, or the two CP4 groups of a chip pair -- which owns exactly the
sequences whose tokens it embeds. That keeps the reduce on 8 ranks and makes it node-count-invariant,
which a world-sized group is not once EP crosses a node boundary. ``V_s`` = 19360 at W = 8.

This is the OPPOSITE choice from the sibling head kernel, deliberately: ``mtp_greedy_tail`` reads
its whole ``[H, V_s]`` shard every step, so its cost divides by W and it wants W as wide as
possible. Same tensor axis, opposite optimum. Do not "unify" the two groups.

BOTH RANK-VARIANT SCALARS ARE TENSORS
-------------------------------------
``vocab_base`` and ``seq_base`` are ``[1, 1]`` int32 INPUTS, not Python ints. One NEFF is traced
from rank 0 and shipped to all 128 ranks, so an int folds to rank 0's value everywhere: every CP
group would then embed sequence 0's token out of shard 0. The failure is silent and the output
still reads as text. Same trap ``mtp_greedy_tail`` documents for ``vocab_base``.

LNC2 only. Both programs run the whole lookup on their own lane. An SBUF collective is lane-local,
so the reduce is an SBUF AllGather of every rank's contribution plus an on-chip sum, and each
program ends with the full embedding without reading the other's HBM.
"""

import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl

from ..attention.mla_tkg.mla_decode_constants import P_MAX
from ..utils.kernel_assert import kernel_assert
from ..utils.trace_names import unique_name

_ERROR_PREFIX = "[GLM5.3 MTP Embed Gather Kernel]"

MAX_TOKENS = P_MAX
"""Row cap. Each embedded row is one SBUF partition."""

_PSUM_BANK_FP32 = 512


@nki.jit
def glm53_mtp_embed_gather(
    token_ids: nl.NkiTensor,
    embed_table: nl.NkiTensor,
    vocab_base: nl.NkiTensor,
    seq_base: nl.NkiTensor,
    embed_replica_group: ncc.ReplicaGroup,
    num_rows: int = 1,
    output_dtype: nki.dtype = None,
) -> nl.NkiTensor:
    """
    Embed this rank's drafted token ids out of a vocab-sharded table, reducing over the group.

    Usage:
        Tuned for: GLM5.3 MTP draft loop and verify entry on Trn2, vocab sharded over the 8-rank query group, LNC=2
        Applicable to: any vocab-parallel embedding lookup whose ids are device values

    Dimensions:
        T: Rows to embed: the query group's sequences' rows (8 S at MTP_0 and the verify entry, S at
            a later draft step, S = 1 at CP8 and 2 at the CP4 pair); bounded by 128
        V_s: This rank's vocab slice, ``V / W``
        H: Hidden dimension (6144)

    Args:
        token_ids (nl.NkiTensor): [T_all, 1] int32/uint32 @ HBM. The head's token output,
            REPLICATED across the group -- every rank holds every sequence's id, and each reads
            only the ``num_rows`` starting at ``seq_base``.
        embed_table (nl.NkiTensor): [V_s, H] @ HBM. This rank's contiguous slice of
            ``embed_tokens``, rows ``[vocab_base, vocab_base + V_s)`` of the global table.
        vocab_base (nl.NkiTensor): [1, 1] int32 @ HBM. Global id of this rank's row 0, i.e.
            ``(rank % W) * V_s``. A TENSOR -- see the module docstring.
        seq_base (nl.NkiTensor): [1, 1] int32 @ HBM. First row of ``token_ids`` this rank wants,
            A TENSOR, same reason.
        embed_replica_group (ReplicaGroup): the W ranks that together hold the whole vocab. The
            reduce is over exactly this group and nothing outside it holds any of the table.
        num_rows (int): T, rows to embed starting at ``seq_base``.
        output_dtype (nki.dtype): Output dtype. Defaults to ``embed_table``'s.

    Returns:
        nl.NkiTensor: [T, H] @ shared HBM, identical on every rank of the group and both programs.
        Feeds ``mtp_prologue``'s ``inputs_embeds`` directly.

    Notes:
        No masking of position 0 here. ``mtp_prologue`` applies the ``positions != 0`` mask itself,
        and doing it twice would be redundant rather than wrong.

        An id outside ``[0, V)`` is embedded as zeros rather than rejected: no rank claims it, so
        every contribution is a skip. That is the same answer a padded/dead draft slot wants.

    Pseudocode:
        ids   = token_ids[seq_base : seq_base + T]
        local = ids - vocab_base
        mine  = (0 <= local) & (local < V_s)
        out   = zeros[T, H]
        out[i] = embed_table[local[i]] if mine[i] else 0     # oob_mode.skip, no bytes moved
        out   = all_reduce_add(out, embed_replica_group)
    """

    V_s, H = embed_table.shape
    io_dtype = embed_table.dtype
    if output_dtype is None:
        output_dtype = io_dtype

    T = num_rows
    _validate_mtp_embed_gather(token_ids, embed_table, vocab_base, seq_base, T)

    local_idx = _resolve_local_rows(token_ids, vocab_base, seq_base, T, V_s)

    # memset first: oob_mode.skip leaves the destination untouched for a row this rank does not
    # own, so "zero contribution" IS the pre-existing zero rather than anything written.
    # Exactly [T, H]: the tile is the AllGather's source as it stands.
    rows_sbuf = nl.ndarray((T, H), dtype=io_dtype, buffer=nl.sbuf)
    nisa.memset(dst=rows_sbuf[0:T, 0:H], value=0)
    nisa.dma_copy(
        dst=rows_sbuf[0:T, 0:H],
        src=embed_table.ap(
            pattern=[[H, T], [1, H]],
            offset=0,
            vector_offset=local_idx[0:T, 0:1],
            indirect_dim=0,
        ),
        oob_mode=nisa.oob_mode.skip,
    )

    return _reduce_over_group(rows_sbuf, embed_replica_group, T, H, output_dtype)


def _resolve_local_rows(
    token_ids: nl.NkiTensor,
    vocab_base: nl.NkiTensor,
    seq_base: nl.NkiTensor,
    T: int,
    V_s: int,
) -> nl.NkiTensor:
    """
    Turn this rank's slice of ``token_ids`` into gather rows, with non-owned ids sent out of bounds.

    Args:
        token_ids (nl.NkiTensor): [T_all, 1] replicated global ids.
        vocab_base (nl.NkiTensor): [1, 1] int32 global id of this rank's row 0.
        seq_base (nl.NkiTensor): [1, 1] int32 first ``token_ids`` row this rank wants.
        T (int): rows to resolve.
        V_s (int): this rank's vocab slice, also the out-of-bounds sentinel.

    Returns:
        nl.NkiTensor: [P_MAX, 1] uint32 gather rows; ``V_s`` wherever the id is not ours.
    """

    # seq_base indexes token_ids, so it reaches the access pattern as a scalar offset rather than
    # arithmetic: the slice start is rank-variant but its LENGTH is not.
    seq_base_sbuf = nl.ndarray((1, 1), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.dma_copy(dst=seq_base_sbuf[0:1, 0:1], src=seq_base[0:1, 0:1])

    ids_i32 = nl.ndarray((P_MAX, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=ids_i32[0:T, 0:1],
        src=token_ids.ap(
            pattern=[[1, T], [1, 1]],
            offset=0,
            scalar_offset=seq_base_sbuf,
            indirect_dim=0,
        ),
    )

    base_i32 = nl.ndarray((P_MAX, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=base_i32[0:T, 0:1], src=vocab_base[0:1, 0:1].broadcast(0, T))

    # fp32 throughout: V < 2**24 so every id and every difference is exact, and the ownership test
    # needs a float result anyway to scale the index by it.
    local_f = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=local_f[0:T, 0:1], data1=ids_i32[0:T, 0:1], data2=base_i32[0:T, 0:1], op=nl.subtract)

    # mine = (local >= 0) * (local < V_s). The low end is NOT redundant: an id below this rank's
    # slice makes local negative, and an fp32 -> uint32 cast of a negative value may saturate to 0
    # rather than wrap, which would gather row 0 -- a real row, so the reduce would sum two rows
    # instead of selecting one. Relying on the wrap landing out of bounds bets on the cast.
    ge_lo = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    lt_hi = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=ge_lo[0:T, 0:1], data=local_f[0:T, 0:1], op0=nl.greater_equal, operand0=0.0)
    nisa.tensor_scalar(dst=lt_hi[0:T, 0:1], data=local_f[0:T, 0:1], op0=nl.less, operand0=float(V_s))
    mine = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=mine[0:T, 0:1], data1=ge_lo[0:T, 0:1], data2=lt_hi[0:T, 0:1], op=nl.multiply)

    # row = mine * local + (1 - mine) * V_s, i.e. the real row or the first out-of-bounds one.
    row_f = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(
        dst=row_f[0:T, 0:1],
        data=local_f[0:T, 0:1],
        op0=nl.subtract,
        operand0=float(V_s),
        op1=nl.multiply,
        operand1=mine[0:T, 0:1],
    )
    nisa.tensor_scalar(dst=row_f[0:T, 0:1], data=row_f[0:T, 0:1], op0=nl.add, operand0=float(V_s))

    rows_u32 = nl.ndarray((P_MAX, 1), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=rows_u32[0:T, 0:1], src=row_f[0:T, 0:1])
    return rows_u32


def _reduce_over_group(
    rows_sbuf: nl.NkiTensor,
    group: ncc.ReplicaGroup,
    T: int,
    H: int,
    output_dtype: nki.dtype,
) -> nl.NkiTensor:
    """
    Sums the per-rank zero-or-row contributions: gather them side by side in SBUF, then sum on chip.

    Exactly one contribution per row is non-zero, so the sum is exact in any dtype.

    Args:
        rows_sbuf (nl.NkiTensor): [T, H] this rank's contribution, zero where it owns nothing.
        group (ReplicaGroup): the W ranks holding the vocab.
        T (int): rows.
        H (int): hidden dimension.
        output_dtype (nki.dtype): dtype of the returned tensor.

    Returns:
        nl.NkiTensor: [T, H] @ shared HBM; both programs write the identical rows.
    """

    # ReplicaGroup exposes its rank lists only as its ``_value`` dataclass field.
    W = len(group._value[0])
    if rows_sbuf.dtype == output_dtype:
        src = rows_sbuf
    else:
        src = nl.ndarray((T, H), dtype=output_dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=src[0:T, 0:H], src=rows_sbuf[0:T, 0:H])
    # Named by shape: the backend pairs the two programs' shared tensors by name.
    out = nl.ndarray((T, H), dtype=output_dtype, buffer=nl.shared_hbm, name=unique_name(f"mtp_embed_rows{T}"))
    rows = W * T
    if rows <= P_MAX and T & (T - 1) == 0 and (H // P_MAX) * T <= _PSUM_BANK_FP32:
        # Rank w's rows land on partitions [w * T, (w + 1) * T).
        gathered = nl.ndarray((rows, H), dtype=output_dtype, buffer=nl.sbuf)
        ncc.all_gather(srcs=[src], dsts=[gathered], replica_group=group, collective_dim=0)
        _sum_contributions_pe(gathered, out, T, H)
        return out
    gathered = nl.ndarray((T, W * H), dtype=output_dtype, buffer=nl.sbuf)
    ncc.all_gather(srcs=[src], dsts=[gathered], replica_group=group, collective_dim=1)
    for w in range(1, W):
        nisa.tensor_tensor(
            dst=gathered[0:T, 0:H], data1=gathered[0:T, 0:H], data2=gathered[0:T, w * H : (w + 1) * H], op=nl.add
        )
    nisa.dma_copy(dst=out[0:T, 0:H], src=gathered[0:T, 0:H])
    return out


def _sum_contributions_pe(gathered: nl.NkiTensor, out: nl.NkiTensor, T: int, H: int) -> None:
    """
    ``out[t] = sum_k gathered[k]`` over the rows ``k`` with ``k % T == t``, through the PE onto 128 partitions.

    ``gathered`` is ``[W * T, H]``, every rank's contribution on its own partitions. Summed on the row's own
    lane, the ``W - 1`` adds were ``H``-element passes on one partition (~3.3 us each at ``H`` = 6144).
    Instead each contraction takes a stride-``H1`` column set against a 0/1 token selector, landing element
    ``p * H1 + j`` of row ``t`` (``H1 = H / 128``) on partition ``p``, as ``residual_stream``'s tile layout
    holds a row. A contraction of one non-zero bf16 term in fp32 is exact, so the rows are bit-identical
    to the adds'. ``T`` is a power of two.
    """
    h1 = H // P_MAX
    rows = gathered.shape[0]
    selector = nl.ndarray((rows, T), dtype=gathered.dtype, buffer=nl.sbuf)
    if T == 1:
        nisa.memset(dst=selector, value=1.0)
    else:
        # selector[k, t] = ((k - t) & (T - 1)) == 0.
        diff = nl.ndarray((rows, T), dtype=nl.int32, buffer=nl.sbuf)
        nisa.iota(diff, pattern=[[-1, T]], offset=T, channel_multiplier=1)
        nisa.tensor_scalar(dst=diff, data=diff, op0=nl.bitwise_and, operand0=T - 1)
        nisa.tensor_scalar(dst=selector, data=diff, op0=nl.equal, operand0=0)
    stride = gathered.strides[0]
    summed = nl.ndarray((P_MAX, h1 * T), dtype=nl.float32, buffer=nl.psum)
    for j in range(h1):
        nisa.nc_matmul(
            dst=summed[0:P_MAX, j * T : (j + 1) * T],
            stationary=gathered.ap(pattern=[[stride, rows], [h1, P_MAX]], offset=j),
            moving=selector[0:rows, 0:T],
        )
    # [p, j, t] in PSUM to [p, t, j], so each row leaves as 128 runs of H1 contiguous elements.
    tile = nl.ndarray((P_MAX, T, h1), dtype=out.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=tile, src=summed.ap(pattern=[[summed.strides[0], P_MAX], [1, T], [T, h1]], offset=0))
    nisa.dma_copy(dst=out.ap(pattern=[[h1, P_MAX], [H, T], [1, h1]], offset=0), src=tile)


def _validate_mtp_embed_gather(
    token_ids: nl.NkiTensor,
    embed_table: nl.NkiTensor,
    vocab_base: nl.NkiTensor,
    seq_base: nl.NkiTensor,
    T: int,
) -> None:
    """
    Rejects the launches and shapes this single-configuration kernel does not handle.

    Args:
        token_ids (nl.NkiTensor): [T_all, 1] replicated ids.
        embed_table (nl.NkiTensor): [V_s, H] this rank's vocab slice.
        vocab_base (nl.NkiTensor): [1, 1] int32 global id of row 0.
        seq_base (nl.NkiTensor): [1, 1] int32 first id row this rank wants.
        T (int): rows to embed.

    Returns:
        None
    """

    kernel_assert(
        nl.program_ndim() == 1 and nl.num_programs(axes=0) == 2,
        f"{_ERROR_PREFIX} runs as a one-dimensional LNC2 launch of two programs",
    )
    kernel_assert(
        nisa.get_nc_version() == nisa.nc_version.gen3,
        f"{_ERROR_PREFIX} only supports Trn2 (gen3) but got {nisa.get_nc_version()=}",
    )

    kernel_assert(
        len(embed_table.shape) == 2,
        f"{_ERROR_PREFIX} embed_table must be 2D [V_s, H], got {embed_table.shape}",
    )
    V_s, H = embed_table.shape
    kernel_assert(
        1 <= T <= MAX_TOKENS,
        f"{_ERROR_PREFIX} num_rows must be in [1, {MAX_TOKENS}], one row per partition, got {T}",
    )
    kernel_assert(
        len(token_ids.shape) == 2 and token_ids.shape[1] == 1,
        f"{_ERROR_PREFIX} token_ids must be [T_all, 1], got {token_ids.shape}",
    )
    kernel_assert(
        token_ids.shape[0] >= T,
        f"{_ERROR_PREFIX} token_ids has {token_ids.shape[0]} rows, fewer than num_rows={T}",
    )
    kernel_assert(
        token_ids.dtype in (nl.int32, nl.uint32),
        f"{_ERROR_PREFIX} token_ids must be int32/uint32 ids, got {token_ids.dtype}",
    )
    # The ownership test and the row arithmetic run through fp32, which carries integers exactly
    # only below 2**24. V_s is per-rank, so this bounds the GLOBAL vocab at W * 2**24.
    kernel_assert(
        V_s < (1 << 24),
        f"{_ERROR_PREFIX} V_s={V_s} must be < {1 << 24}: the row resolve is exact in fp32 only there",
    )
    kernel_assert(
        H % P_MAX == 0,
        f"{_ERROR_PREFIX} H must be a multiple of {P_MAX}, got H={H}",
    )
    # Unrolled: a tuple-unpacking loop target traces as a top-level entry but is rejected with
    # "expecting simple variable" once this kernel is INLINED into a composing one.
    kernel_assert(
        vocab_base.shape == (1, 1) and vocab_base.dtype == nl.int32,
        f"{_ERROR_PREFIX} vocab_base must be a (1, 1) int32 TENSOR -- a Python int would fold to "
        f"rank 0's value on every rank -- got shape {vocab_base.shape} dtype {vocab_base.dtype}",
    )
    kernel_assert(
        seq_base.shape == (1, 1) and seq_base.dtype == nl.int32,
        f"{_ERROR_PREFIX} seq_base must be a (1, 1) int32 TENSOR -- a Python int would fold to "
        f"rank 0's value on every rank -- got shape {seq_base.shape} dtype {seq_base.dtype}",
    )
