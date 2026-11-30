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

"""Row-wise sort of a 2-D tensor with a bitonic network on the Vector Engine, returning values and indices.
Also provides the host-side support check and a torch.sort-compatible PyTorch wrapper."""

from typing import TYPE_CHECKING, Any

import nki
import nki.isa as nisa
import nki.language as nl

from ...core.utils.kernel_assert import kernel_assert
from ...core.utils.kernel_helpers import get_lnc_shard
from ._bitonic_kv import (
    decode_index,
    decode_values,
    encode,
    kv_choice,
    nan_flags,
    payload_order,
    run_network,
)
from ._bitonic_lnc import program_info, shard, split_free
from ._bitonic_long import long_platform, sort_long_rows, sort_route
from ._bitonic_ops import (
    HALF_BITS,
    HALF_MASK,
    VECTOR,
    build_sign_masks,
    build_words,
    dma_gather,
    extract_index,
    gather_packed,
    gather_rows,
    neg_mask,
    run_steps,
    sign_columns,
    sortable_key_16,
    sortable_key_f32,
    sortable_key_i32,
)
from ._bitonic_plan import (
    GATHER_CHUNK,
    P_MAX,
    SortPlan,
    build_kv_schedule,
    build_schedule,
    plan_sort,
    platform_sbuf_limit,
)

if TYPE_CHECKING:
    import torch

_NL_DTYPES = {"float32": nl.float32, "bfloat16": nl.bfloat16, "float16": nl.float16, "int32": nl.int32}
# fp32 bit patterns (as int32) of the special values the values-only path writes; the compiler takes no inf / NaN
# immediates, so they live in a [128, 3] constant tile.
_SPECIAL_BITS = (0x7F800000, -0x00800000, 0x7FC00000)
_POS_INF, _NEG_INF, _QNAN = 0, 1, 2


@nki.jit
def bitonic_sort(
    x: nl.NkiTensor,
    descending: bool = False,
    stable: bool = False,
    values_only: bool = False,
    lengths: nl.NkiTensor | None = None,
) -> tuple[nl.NkiTensor, nl.NkiTensor] | nl.NkiTensor:
    """
    Sort every row of a 2-D tensor, returning what torch.sort(dim=-1) returns.

    Each row is padded to a power of two L. A row sits on one SBUF partition (up to 8192 elements, bounded by SBUF)
    or spans 2 to 128 partitions; the planner picks the layout with the lower estimated time, so long rows and
    few-row inputs spread out. Keys are sorted least significant digit first; each pass is a bitonic network of Vector Engine
    min/max over words that pack a key digit with the element's position, so every pass is stable and so is the
    result. Between passes and at the end, per-element data moves by in-partition gathers (one partition per row)
    or indirect DMA (rows over partitions). With values_only, float rows are sorted by one network over the values.
    Float rows over partitions that return indices (up to 2**18 elements, NeuronCore-v3 or later) can instead take
    one pass of a key + payload network, in which every element carries its fp32 key and an integer payload (its
    position and order flags); the planner picks it when its estimated time is lower.
    Float rows longer than one network sorts (2**19 elements), of up to 2**23 elements and without lengths, sort as
    blocks of 2**18 in SBUF merged through HBM (NeuronCore-v3 or later); their values are gathered from x by index.
    The kernel runs as one program (LNC=1) or as two (LNC=2): with several rows, each program sorts a contiguous
    range of rows; a single float row with indices of 2**15 elements or more, or any float row past 2**19, is
    sorted as blocks over both programs, merged through shared HBM. Any other single row is sorted by program 0. Supported range: see
    sort_supported.

    Dimensions:
        R: Number of rows.
        N: Row length (elements sorted per row).

    Args:
        x (nl.NkiTensor): [R, N], fp32, bf16, fp16 or int32 input in HBM.
        descending (bool): Sort largest first. NaN counts as larger than every number, so it comes last
            ascending and first descending.
        stable (bool): Keep the input order of equal keys. The result is always stable, which is also a
            valid unstable result.
        values_only (bool): Return only the sorted values. Float rows of up to 2**19 elements then need no key
            digits or gathers; NaNs come back as the default quiet NaN and zeros may change sign among themselves.
            Longer rows return x[indices] bitwise.
        lengths (nl.NkiTensor | None): [R], int32 in HBM, optional. Row r sorts only x[r, :lengths[r]]; its
            positions from lengths[r] on keep x's values and their own indices. Lengths are clamped to [0, N].
            Not supported for rows longer than 2**19.

    Returns:
        values (nl.NkiTensor): [R, N], x's dtype, the sorted rows; bitwise equal to x[r, indices[r]].
        indices (nl.NkiTensor): [R, N], int32, the input position of each sorted element. Not returned with
            values_only.

    Notes:
        - -0.0 and +0.0 compare equal; NaNs compare equal to each other, so stable keeps their order.
        - Values come from gathers of the input by the final indices, or with the key + payload network from the
          sorted keys with each element's sign bit (a batch that holds a NaN gathers instead, and at LNC=2 every
          batch gathers), so NaN payloads and the sign of zero are preserved (except with values_only).

    Pseudocode:
        for each batch of row tiles:
            load rows
            if the plan takes the key + payload network:
                key = row (NaN as +-inf, +inf past the length), payload = 2 * position + sign bit + order flag
                (key, payload) = bitonic_network(key, payload), ordered by key, then payload
                store x[index] or key with its sign bit, index = payload >> 1
                continue
            key = sortable_uint(row), all ones at positions >= N or >= lengths[r]
            payload = (row, position)
            for each digit of the key, low first:
                words = digit(key) << index_bits | position
                source = bitonic_min_max_network(words) & index_mask
                payload = payload[source]
                key = sortable_uint(payload.value)
            store payload.value, payload.index
    """
    dtype_name = _dtype_name(x.dtype)
    kernel_assert(len(x.shape) == 2, f"bitonic_sort expects a 2-D tensor [R, N], got shape {tuple(x.shape)}")
    n_prgs, prg_id = program_info("bitonic_sort")
    limit = nl.tile_size.sbuf_fmax_bytes
    long_rows = nisa.get_nc_version() >= nisa.nc_version.gen3
    reason, long_path = sort_route(tuple(x.shape), dtype_name, limit, values_only, long_rows, lengths is not None)
    kernel_assert(reason is None, f"bitonic_sort: {reason}")
    free = split_free(tuple(x.shape), dtype_name, n_prgs, values_only, lengths is not None)
    if long_path or free:
        values, indices = _outputs(x, values_only)
        sort_long_rows(x, dtype_name, values, indices, descending, programs=(n_prgs, prg_id), free=free)
        return values if values_only else (values, indices)
    if lengths is not None:
        kernel_assert(
            tuple(lengths.shape) == (x.shape[0],) and _dtype_name(lengths.dtype) == "int32",
            f"bitonic_sort: lengths must be an int32 tensor of shape ({x.shape[0]},), got {tuple(lengths.shape)} "
            f"{_dtype_name(lengths.dtype)}",
        )
    # A single short row at LNC=2 is sorted by program 0; program 1 has no rows.
    shard_rows, row0 = get_lnc_shard(x.shape[0])
    plan = plan_sort((shard_rows, x.shape[1]), dtype_name, limit, values_only, kv=kv_choice()) if shard_rows else None

    values, indices = _outputs(x, values_only)

    if plan is not None:
        _sort_tiles(
            shard(x, n_prgs, row0, shard_rows),
            shard(values, n_prgs, row0, shard_rows),
            shard(indices, n_prgs, row0, shard_rows),
            plan,
            descending,
            shard(lengths, n_prgs, row0, shard_rows),
            gather_always=n_prgs > 1,
        )
    if values_only:
        return values
    return values, indices


def _outputs(x: nl.NkiTensor, values_only: bool) -> tuple[nl.NkiTensor, nl.NkiTensor | None]:
    """The kernel's outputs in shared HBM: values, and int32 indices unless values_only."""
    values = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm, name="values")
    indices = None
    if not values_only:
        indices = nl.ndarray(x.shape, dtype=nl.int32, buffer=nl.shared_hbm, name="indices")
    return values, indices


def sort_supported(
    shape: tuple[int, ...],
    dtype: Any,
    descending: bool = False,
    stable: bool = False,
    platform: str = "trn2",
    values_only: bool = False,
    lengths: bool = False,
) -> tuple[bool, str]:
    """
    Host-side check of whether bitonic_sort accepts a call, without tracing the kernel.

    Args:
        shape (tuple[int, ...]): Input shape; must be [R, N].
        dtype (Any): Input dtype as a string, numpy, torch or NKI dtype.
        descending (bool): Sort direction (every direction is supported).
        stable (bool): Stability flag (every value is supported).
        platform (str): Target platform name, e.g. "trn2"; sets the SBUF budget.
        values_only (bool): Whether only the sorted values are requested.
        lengths (bool): Whether the call passes row lengths (rows longer than 2**19 take none).

    Returns:
        (bool, str): (True, "") when supported, else (False, reason).
    """
    reason, _ = sort_route(
        tuple(shape), _dtype_name(dtype), platform_sbuf_limit(platform), values_only, long_platform(platform), lengths
    )
    return (reason is None, reason or "")


def bitonic_sort_torch_op(
    x: "torch.Tensor",
    dim: int = -1,
    descending: bool = False,
    stable: bool = False,
) -> "torch.return_types.sort":
    """
    torch.sort-compatible wrapper: sorts ``x`` along ``dim`` with bitonic_sort on a Neuron device. The kernel runs
    as one program on one NeuronCore (LNC=1).

    Args:
        x (torch.Tensor): Input on an XLA device; any rank, fp32, bf16, fp16 or int32.
        dim (int): Dimension to sort.
        descending (bool): Sort largest first.
        stable (bool): Keep the input order of equal keys.

    Returns:
        torch.return_types.sort: (values, indices) with int64 indices, as torch.sort returns. A 0-d or empty
        input has nothing to sort and returns what torch.sort returns, without running the kernel.
    """
    import torch

    if x.dim() == 0 or x.numel() == 0:
        return torch.sort(x, dim=dim, descending=descending, stable=stable)
    moved = x.movedim(dim, -1)
    sorted_shape = moved.shape
    rows = moved.reshape(-1, sorted_shape[-1]).contiguous()
    ok, reason = sort_supported(tuple(rows.shape), rows.dtype, descending, stable)
    if not ok:
        raise ValueError(f"bitonic_sort_torch_op: {reason}")
    values, indices = bitonic_sort(rows, descending=descending, stable=stable)
    values = values.reshape(sorted_shape).movedim(-1, dim)
    indices = indices.to(torch.int64).reshape(sorted_shape).movedim(-1, dim)
    return torch.return_types.sort((values, indices))


def _sort_tiles(
    x: nl.NkiTensor,
    values: nl.NkiTensor | None,
    indices: nl.NkiTensor | None,
    plan: SortPlan,
    descending: bool,
    lengths: nl.NkiTensor | None,
    gather_always: bool = False,
) -> None:
    """Sort every tile of rows of the plan, batch by batch, into values and indices.

    ``gather_always``: key + payload batches gather their values by index unconditionally instead of in a loop
    that runs only when the batch holds a NaN. At LNC=2 both programs must run every dynamic loop the same number
    of times (NCC_IXGM002), and that loop's trip count depends on each program's own rows.

    x is an HBM tensor, or with one row per partition an SBUF tensor of one tile. values (HBM) may be None when
    only indices are wanted; indices (int32 or uint32) may be in SBUF under the same rule as x.
    """
    if plan.kv:
        kv_consts = _KvConsts(plan, descending, gather=values is not None)
        for first in range(0, plan.tiles, plan.tiles_per_batch):
            batch_tiles = min(plan.tiles_per_batch, plan.tiles - first)
            lens = None if lengths is None else _load_lengths(lengths, plan, first, batch_tiles)
            _sort_kv_batch(x, values, indices, kv_consts, plan, first, batch_tiles, descending, lens, gather_always)
        return
    consts = _RowConsts(plan) if plan.row_partitions == 1 else _SplitConsts(plan)
    for first in range(0, plan.tiles, plan.tiles_per_batch):
        batch_tiles = min(plan.tiles_per_batch, plan.tiles - first)
        lens = None if lengths is None else _load_lengths(lengths, plan, first, batch_tiles)
        if plan.row_partitions == 1:
            _sort_rows_batch(x, values, indices, consts, plan, first, batch_tiles, descending, lens)
        else:
            _sort_split_batch(x, values, indices, consts, plan, first, batch_tiles, descending, lens)


def _dtype_name(dtype: Any) -> str:
    """Bare dtype name ("float32") of a string, numpy, torch or NKI dtype."""
    if isinstance(dtype, type):
        return dtype.__name__
    return str(dtype).split(".")[-1]


def _elem_bytes(plan: SortPlan) -> int:
    return 2 if plan.key_bits == 16 else 4


def _raw_bits(dst: nl.NkiTensor, src: nl.NkiTensor, plan: SortPlan) -> None:
    """dst (uint32) = raw bits of the elements of ``src`` (input dtype); 16-bit patterns zero-extended."""
    nisa.tensor_copy(dst=dst, src=src.view(nl.uint32 if _elem_bytes(plan) == 4 else nl.uint16), engine=VECTOR)


def _key_of_bits(
    key: nl.NkiTensor,
    bits: nl.NkiTensor,
    plan: SortPlan,
    descending: bool,
    scratch_a: nl.NkiTensor,
    scratch_b: nl.NkiTensor | None,
    scratch_c: nl.NkiTensor | None,
    typed: nl.NkiTensor | None = None,
) -> None:
    """key = sortable key of elements given by their raw bits (uint32, as _raw_bits writes them).

    ``typed`` optionally gives the same elements in the input dtype; without it a 16-bit dtype reads its values
    from the bits, and fp16 then needs ``scratch_b`` to be a whole [128, W] uint32 buffer (it is viewed as uint16).
    """
    if plan.dtype == "float32":
        rows = typed if typed is not None else bits.view(nl.float32)
        sortable_key_f32(key, rows, scratch_a, scratch_b, descending)
        return
    if plan.dtype == "int32":
        sortable_key_i32(key, typed if typed is not None else bits.view(nl.int32), descending)
        return
    values = scratch_a.view(nl.float32)
    if typed is not None:
        nisa.tensor_copy(dst=values, src=typed, engine=nisa.scalar_engine)
    elif plan.dtype == "bfloat16":
        nisa.tensor_scalar(dst=scratch_a, data=bits, op0=nl.left_shift, operand0=HALF_BITS, engine=VECTOR)
    else:
        halves = scratch_b.view(nl.uint16)[:, 0 : bits.shape[1]]
        nisa.tensor_copy(dst=halves, src=bits, engine=VECTOR)
        nisa.tensor_copy(dst=values, src=halves.view(nl.float16), engine=VECTOR)
    sortable_key_16(key, bits, values, scratch_c, descending)


def _value_out(bits: nl.NkiTensor, plan: SortPlan, scratch: nl.NkiTensor, name: str) -> nl.NkiTensor:
    """The elements given by raw bits, as a tensor of the input dtype (scratch for 4-byte dtypes)."""
    in_dtype = _NL_DTYPES[plan.dtype]
    if _elem_bytes(plan) == 4:
        nisa.tensor_copy(dst=scratch, src=bits, engine=VECTOR)
        return scratch.view(in_dtype)
    halves = nl.ndarray(tuple(bits.shape), dtype=nl.uint16, buffer=nl.sbuf, name=name)
    nisa.tensor_copy(dst=halves, src=bits, engine=VECTOR)
    return halves.view(in_dtype)


def _special_tile() -> nl.NkiTensor:
    """[128, 3] fp32 tile of +inf, -inf and the default quiet NaN (columns _POS_INF, _NEG_INF, _QNAN)."""
    tile = nl.ndarray((P_MAX, len(_SPECIAL_BITS)), dtype=nl.float32, buffer=nl.sbuf, name="specials")
    for col, bits in enumerate(_SPECIAL_BITS):
        nisa.memset(dst=tile.view(nl.int32)[:, col : col + 1], value=bits, engine=VECTOR)
    return tile


def _broadcast(tile: nl.NkiTensor, col: int, shape: tuple[int, ...]) -> nl.NkiTensor:
    """View of one column of a [128, c] tile repeated over the free dims of ``shape``."""
    pattern = [[tile.get_pattern()[0][0], P_MAX]] + [[0, n] for n in shape[1:]]
    return tile.ap(pattern=pattern, offset=col)


def _load_lengths(lengths: nl.NkiTensor, plan: SortPlan, first_tile: int, batch_tiles: int) -> nl.NkiTensor:
    """[P, g] fp32 length of the row on each partition of each segment, clamped to [0, N]; 0 past the last row."""
    tag = f"{first_tile}"
    rows_per_tile = plan.rows_per_tile
    first_row = first_tile * rows_per_tile
    raw = nl.ndarray(
        (P_MAX, batch_tiles),
        dtype=nl.float32 if plan.row_partitions > 1 else nl.int32,
        buffer=nl.sbuf,
        name=f"lengths_{tag}",
    )
    if plan.row_partitions == 1:
        nisa.memset(dst=raw, value=0, engine=VECTOR)
        for seg in range(batch_tiles):
            row0 = first_row + seg * P_MAX
            rows = min(P_MAX, plan.num_rows - row0)
            nisa.dma_copy(dst=raw[0:rows, seg : seg + 1], src=lengths.ap(pattern=[[1, rows], [1, 1]], offset=row0))
    else:
        # DMA cannot spread one HBM element over several partitions, so every partition reads all of the batch's
        # lengths (a stride-0 partition read) and keeps its own row's with a one-hot product.
        log_parts = plan.row_partitions.bit_length() - 1
        width = batch_tiles * rows_per_tile
        rows = min(width, plan.num_rows - first_row)
        every = nl.ndarray((P_MAX, width), dtype=nl.int32, buffer=nl.sbuf, name=f"lengths_all_{tag}")
        if rows < width:
            nisa.memset(dst=every, value=0, engine=VECTOR)
        nisa.dma_copy(dst=every[:, 0:rows], src=lengths.ap(pattern=[[0, P_MAX], [1, rows]], offset=first_row))
        # one_hot[p, r] = 1 where r is the row of partition p within its tile (r == p // P_r).
        tile_row = nl.ndarray((P_MAX, rows_per_tile), dtype=nl.uint32, buffer=nl.sbuf, name=f"lengths_col_{tag}")
        nisa.iota(tile_row, pattern=[[1, rows_per_tile]], offset=0)
        own = nl.ndarray((P_MAX, 1), dtype=nl.uint32, buffer=nl.sbuf, name=f"lengths_own_{tag}")
        nisa.iota(own, pattern=[[0, 1]], offset=0, channel_multiplier=1)
        nisa.tensor_scalar(dst=own, data=own, op0=nl.right_shift, operand0=log_parts, engine=VECTOR)
        own_f = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf, name=f"lengths_own_f_{tag}")
        nisa.tensor_copy(dst=own_f, src=own, engine=VECTOR)
        one_hot = nl.ndarray((P_MAX, rows_per_tile), dtype=nl.float32, buffer=nl.sbuf, name=f"lengths_hot_{tag}")
        nisa.tensor_scalar(dst=one_hot, data=tile_row, op0=nl.equal, operand0=own_f, engine=VECTOR)
        hot = one_hot.ap(pattern=[[one_hot.get_pattern()[0][0], P_MAX], [0, batch_tiles], [1, rows_per_tile]], offset=0)
        picked = every.view(nl.float32).reshape((P_MAX, batch_tiles, rows_per_tile))
        nisa.tensor_tensor(
            dst=picked,
            data1=every.reshape((P_MAX, batch_tiles, rows_per_tile)),
            data2=hot,
            op=nl.multiply,
            engine=VECTOR,
        )
        nisa.tensor_reduce(dst=raw, op=nl.add, data=picked, axis=2)
    lens = nl.ndarray((P_MAX, batch_tiles), dtype=nl.float32, buffer=nl.sbuf, name=f"lengths_f_{tag}")
    nisa.tensor_scalar(
        dst=lens, data=raw, op0=nl.maximum, operand0=0.0, op1=nl.minimum, operand1=float(plan.row_len), engine=VECTOR
    )
    return lens


def _per_row(lens: nl.NkiTensor, width: int) -> nl.NkiTensor:
    """[P, g, width] view repeating each [P, g] entry over a segment."""
    batch_tiles = lens.shape[1]
    return lens.ap(pattern=[[lens.get_pattern()[0][0], P_MAX], [1, batch_tiles], [0, width]], offset=0)


def _past_length(dst: nl.NkiTensor, pos: nl.NkiTensor, lens: nl.NkiTensor) -> None:
    """dst (uint32 [P, g, n]) = 1 where the position (pos, [P, g, n]) is at or past its row's length."""
    nisa.tensor_tensor(dst=dst, data1=pos, data2=_per_row(lens, dst.shape[2]), op=nl.greater_equal, engine=VECTOR)


class _RowConsts:
    """Per-kernel constants of the one-row-per-partition layout."""

    def __init__(self, plan: SortPlan):
        self.iota = nl.ndarray((P_MAX, plan.padded_len), dtype=nl.uint32, buffer=nl.sbuf, name="iota")
        nisa.iota(self.iota, pattern=[[1, plan.padded_len]], offset=0)
        self.specials = _special_tile() if plan.values_only else None

    def positions(self, batch_tiles: int) -> nl.NkiTensor:
        """[P, g, L] view of the positions 0..L-1 of every segment."""
        padded_len = self.iota.shape[1]
        return self.iota.ap(
            pattern=[[self.iota.get_pattern()[0][0], P_MAX], [0, batch_tiles], [1, padded_len]], offset=0
        )


class _SplitConsts:
    """Per-kernel constants of the rows-over-partitions layout: positions, sign masks, gather staging, tables."""

    def __init__(self, plan: SortPlan):
        free, parts = plan.free_len, plan.row_partitions
        width = plan.tiles_per_batch * free
        log_parts = parts.bit_length() - 1
        log_len = plan.padded_len.bit_length() - 1
        # Position of every word in its row: (p mod P_r) * F + f.
        self.pos = nl.ndarray((P_MAX, width), dtype=nl.uint32, buffer=nl.sbuf, name="pos")
        nisa.iota(self.pos, pattern=[[0, plan.tiles_per_batch], [1, free]], offset=0, channel_multiplier=free)
        nisa.tensor_scalar(dst=self.pos, data=self.pos, op0=nl.bitwise_and, operand0=plan.padded_len - 1, engine=VECTOR)
        self.columns = sign_columns(plan.steps)
        self.masks = nl.ndarray((P_MAX, max(1, len(self.columns))), dtype=nl.uint32, buffer=nl.sbuf, name="signs")
        scratch = nl.ndarray((P_MAX, 2), dtype=nl.uint32, buffer=nl.sbuf, name="sign_scratch")
        build_sign_masks(self.masks, self.columns, scratch)
        # (p // P_r) * L: start of a partition's row within its tile's block of a table.
        self.row_base = nl.ndarray((P_MAX, 1), dtype=nl.uint32, buffer=nl.sbuf, name="row_base")
        nisa.iota(self.row_base, pattern=[[0, 1]], offset=0, channel_multiplier=1)
        nisa.tensor_scalar(
            dst=self.row_base,
            data=self.row_base,
            op0=nl.right_shift,
            operand0=log_parts,
            op1=nl.left_shift,
            operand1=log_len,
            engine=VECTOR,
        )
        self.staged = nl.ndarray((P_MAX, P_MAX), dtype=nl.uint32, buffer=nl.sbuf, name="gather_staged")
        self.transposed = nl.ndarray((P_MAX, P_MAX), dtype=nl.float32, buffer=nl.psum, name="gather_transposed")
        # HBM tables of (value bits, original index) per L-aligned row position, read by the gathers in turn.
        rows_total = plan.tiles * plan.rows_per_tile
        self.tables = [
            nl.ndarray(
                (rows_total * plan.padded_len, 2), dtype=nl.uint32, buffer=nl.private_hbm, name=f"sort_table_{i}"
            )
            for i in range(0 if plan.values_only else 2)
        ]
        self.block_ones = None
        self.specials = None
        if plan.values_only:
            self.specials = _special_tile()
            # Block-diagonal ones: a matmul against them sums the partitions of each row.
            cols = nl.ndarray((P_MAX, P_MAX), dtype=nl.uint32, buffer=nl.sbuf, name="block_cols")
            nisa.iota(cols, pattern=[[1, P_MAX]], offset=0)
            nisa.tensor_scalar(dst=cols, data=cols, op0=nl.right_shift, operand0=log_parts, engine=VECTOR)
            group = nl.ndarray((P_MAX, 1), dtype=nl.uint32, buffer=nl.sbuf, name="block_rows")
            nisa.iota(group, pattern=[[0, 1]], offset=0, channel_multiplier=1)
            nisa.tensor_scalar(dst=group, data=group, op0=nl.right_shift, operand0=log_parts, engine=VECTOR)
            group_f = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf, name="block_rows_f")
            nisa.tensor_copy(dst=group_f, src=group, engine=VECTOR)
            self.block_ones = nl.ndarray((P_MAX, P_MAX), dtype=nl.float32, buffer=nl.sbuf, name="block_ones")
            nisa.tensor_scalar(dst=self.block_ones, data=cols, op0=nl.equal, operand0=group_f, engine=VECTOR)


# ---------------------------------------------------------------------------------------------------------------
# One row per partition
# ---------------------------------------------------------------------------------------------------------------


def _load_rows(
    staging: nl.NkiTensor,
    base3: nl.NkiTensor,
    x: nl.NkiTensor,
    first_row: int,
    full_tiles: int,
    tail_rows: int,
    row_len: int,
) -> None:
    """staging[:, g, :row_len] = rows of tile g (tail rows of a partial tile; its other partitions zero-filled).

    ``base3`` is the uint32 [P, g, L] buffer under staging (memset needs the buffer's own element size). An SBUF
    x holds a single tile, row r on partition r; its bits are copied as they are.
    """
    if tail_rows > 0:
        nisa.memset(base3[:, full_tiles : full_tiles + 1, :], value=0, engine=VECTOR)
    if x.buffer == nl.sbuf:
        rows = full_tiles * P_MAX + tail_rows
        bits = nl.uint16 if _dtype_name(x.dtype) in ("bfloat16", "float16") else nl.uint32
        nisa.tensor_copy(dst=staging.view(bits)[0:rows, 0, :], src=x.view(bits)[0:rows, 0:row_len], engine=VECTOR)
        return
    if full_tiles > 0:
        nisa.dma_copy(
            dst=staging[:, 0:full_tiles, :],
            src=x.ap(
                pattern=[[row_len, P_MAX], [P_MAX * row_len, full_tiles], [1, row_len]], offset=first_row * row_len
            ),
        )
    if tail_rows > 0:
        nisa.dma_copy(
            dst=staging[0:tail_rows, full_tiles, :],
            src=x.ap(pattern=[[row_len, tail_rows], [1, row_len]], offset=(first_row + full_tiles * P_MAX) * row_len),
        )


def _store_rows(
    out: nl.NkiTensor, src: nl.NkiTensor, first_row: int, full_tiles: int, tail_rows: int, row_len: int
) -> None:
    """Rows of out from src[:, g, :row_len] (the tile layout of _load_rows); an SBUF out holds a single tile."""
    if out.buffer == nl.sbuf:
        rows = full_tiles * P_MAX + tail_rows
        nisa.tensor_copy(dst=out[0:rows, :], src=src[0:rows, 0, 0:row_len], engine=VECTOR)
        return
    if full_tiles > 0:
        nisa.dma_copy(
            dst=out.ap(
                pattern=[[row_len, P_MAX], [P_MAX * row_len, full_tiles], [1, row_len]], offset=first_row * row_len
            ),
            src=src[:, 0:full_tiles, 0:row_len],
        )
    if tail_rows > 0:
        nisa.dma_copy(
            dst=out.ap(pattern=[[row_len, tail_rows], [1, row_len]], offset=(first_row + full_tiles * P_MAX) * row_len),
            src=src[0:tail_rows, full_tiles, 0:row_len],
        )


def _sort_rows_batch(
    x: nl.NkiTensor,
    values: nl.NkiTensor | None,
    indices: nl.NkiTensor | None,
    consts: _RowConsts,
    plan: SortPlan,
    first_tile: int,
    batch_tiles: int,
    descending: bool,
    lens: nl.NkiTensor | None,
) -> None:
    """Sort the rows of ``batch_tiles`` consecutive 128-row tiles starting at ``first_tile``, one row per partition."""
    row_len, padded_len, index_bits = plan.row_len, plan.padded_len, plan.index_bits
    index_mask = padded_len - 1
    first_row = first_tile * P_MAX
    batch_rows = min(plan.num_rows - first_row, batch_tiles * P_MAX)
    full_tiles, tail_rows = divmod(batch_rows, P_MAX)
    words = batch_tiles * padded_len
    shape3 = (P_MAX, batch_tiles, padded_len)
    real = (slice(None), slice(None), slice(0, row_len))
    tag = f"{first_tile}"
    in_dtype = _NL_DTYPES[plan.dtype]

    net_a = nl.ndarray((P_MAX, words), dtype=nl.uint32, buffer=nl.sbuf, name=f"net_a_{tag}")
    net_b = nl.ndarray((P_MAX, words), dtype=nl.uint32, buffer=nl.sbuf, name=f"net_b_{tag}")
    key = nl.ndarray((P_MAX, words), dtype=nl.uint32, buffer=nl.sbuf, name=f"key_{tag}")
    index = nl.ndarray((P_MAX, words), dtype=nl.uint32, buffer=nl.sbuf, name=f"index_{tag}")
    a3, b3, key3, index3 = net_a.reshape(shape3), net_b.reshape(shape3), key.reshape(shape3), index.reshape(shape3)

    # Rows land in the index buffer (free until pass 1 ends), viewed in the input dtype.
    per_word = 4 // _elem_bytes(plan)
    staging = index.view(in_dtype).reshape((P_MAX, batch_tiles, padded_len * per_word))[:, :, 0:row_len]
    _load_rows(staging, index3, x, first_row, full_tiles, tail_rows, row_len)

    if plan.values_only:
        _values_only_rows(
            values, staging, consts, plan, a3, b3, key3, first_row, full_tiles, tail_rows, descending, lens
        )
        return

    source = None
    if values is not None:
        # The value gather reads a compute-written copy of the rows, never the DMA target.
        source = nl.ndarray((P_MAX, batch_tiles, row_len), dtype=in_dtype, buffer=nl.sbuf, name=f"source_{tag}")
        nisa.tensor_copy(dst=source, src=staging, engine=nisa.scalar_engine)
    if plan.key_bits == 16:
        # 16-bit patterns, zero-extended into a [P, g, L] scratch; staging (the index buffer) is then free.
        bits = nl.ndarray(shape3, dtype=nl.uint32, buffer=nl.sbuf, name=f"bits_{tag}")
        _raw_bits(bits[real], staging, plan)
        _key_of_bits(key3[real], bits[real], plan, descending, a3[real], None, b3[real], typed=staging)
    else:
        _key_of_bits(key3[real], index3[real], plan, descending, a3[real], b3[real], None, typed=staging)
    if row_len < padded_len:
        nisa.memset(dst=key3[:, :, row_len:padded_len].view(nl.int32), value=-1, engine=VECTOR)
    positions = consts.positions(batch_tiles)
    if lens is not None:
        # Positions past a row's length sort last, in index order, so they stay in place.
        _past_length(a3, positions, lens)
        neg_mask(a3, a3)
        nisa.tensor_tensor(dst=key3, data1=key3, data2=a3, op=nl.bitwise_or, engine=VECTOR)

    substages = build_schedule(padded_len, batch_tiles)
    vector = VECTOR
    build_words(a3, key3, positions, 0, plan.digits[0], index_bits, plan.word_bits, None, None)
    result, spare = run_steps(net_a, net_b, None, substages, None, {})
    if len(plan.digits) == 1:
        # One pass (16-bit keys): the position field of each final word is the final index.
        final_index = spare.reshape(shape3)
        extract_index(final_index, result.reshape(shape3), index_bits, plan.word_bits, None, None)
    else:
        # Original index of each pass-1 position, then the high digit of that element. Rows longer than one gather
        # window gather from a table of high digits packed two per word (element 2w low, 2w+1 high), which halves
        # the windows the gather walks; shorter rows gather the digits directly.
        low = plan.digits[0]
        half = padded_len // 2
        packed = padded_len > GATHER_CHUNK
        nisa.tensor_scalar(dst=index, data=result, op0=nl.bitwise_and, operand0=index_mask, engine=vector)
        spare3 = spare.reshape(shape3)
        if packed:
            key_pairs = key.reshape((P_MAX, batch_tiles, half, 2))
            digit_table = spare3[:, :, 0:half]
            nisa.tensor_scalar(
                dst=digit_table, data=key_pairs[:, :, :, 0], op0=nl.right_shift, operand0=low, engine=vector
            )
            nisa.tensor_scalar(
                dst=spare3[:, :, half:padded_len],
                data=key_pairs[:, :, :, 1],
                op0=nl.bitwise_and,
                operand0=HALF_MASK << HALF_BITS,
                engine=vector,
            )
            nisa.tensor_tensor(
                dst=digit_table, data1=digit_table, data2=spare3[:, :, half:padded_len], op=nl.bitwise_or, engine=vector
            )
            parity = spare3[:, :, half:padded_len].view(nl.uint16)
            gather_packed(key3, digit_table, index3, result.reshape(shape3), parity, padded_len)
            digits = key
        else:
            nisa.tensor_scalar(dst=key, data=key, op0=nl.right_shift, operand0=low, engine=vector)
            gather_rows(spare3, key3, index3, padded_len)
            digits = spare
        # Pass 2 words: high digit above the pass-1 position.
        build_words(
            result.reshape(shape3),
            digits.reshape(shape3),
            positions,
            0,
            plan.digits[1],
            index_bits,
            plan.word_bits,
            None,
            None,
        )
        final, other = run_steps(result, spare, None, substages, None, {})
        # Final index = pass-1 index at the pass-1 position stored in each final word.
        nisa.tensor_scalar(dst=final, data=final, op0=nl.bitwise_and, operand0=index_mask, engine=vector)
        if packed:
            index_pairs = index.reshape((P_MAX, batch_tiles, half, 2))
            index_table = key3[:, :, 0:half]
            nisa.tensor_scalar(
                dst=index_table, data=index_pairs[:, :, :, 1], op0=nl.left_shift, operand0=HALF_BITS, engine=vector
            )
            nisa.tensor_tensor(
                dst=index_table, data1=index_table, data2=index_pairs[:, :, :, 0], op=nl.bitwise_or, engine=vector
            )
            parity = key3[:, :, half:padded_len].view(nl.uint16)
            gather_packed(index3, index_table, final.reshape(shape3), other.reshape(shape3), parity, row_len)
            final_index = index3
        else:
            final_index = other.reshape(shape3)
            gather_rows(final_index, index3, final.reshape(shape3), row_len)
    if source is not None:
        # The key buffer is free again: it receives the sorted values.
        out_values = key.view(in_dtype).reshape((P_MAX, batch_tiles, padded_len * per_word))[:, :, 0:row_len]
        gather_rows(out_values, source, final_index, row_len)
        _store_rows(values, out_values, first_row, full_tiles, tail_rows, row_len)
    if indices is not None:
        _store_rows(indices, final_index.view(indices.dtype), first_row, full_tiles, tail_rows, row_len)


def _values_only_rows(
    values: nl.NkiTensor,
    staging: nl.NkiTensor,
    consts: _RowConsts,
    plan: SortPlan,
    a3: nl.NkiTensor,
    b3: nl.NkiTensor,
    scratch3: nl.NkiTensor,
    first_row: int,
    full_tiles: int,
    tail_rows: int,
    descending: bool,
    lens: nl.NkiTensor | None,
) -> None:
    """Float rows, values only: one network over the values (NaN as +-inf, restored by count afterwards)."""
    row_len, padded_len = plan.row_len, plan.padded_len
    batch_tiles = a3.shape[1]
    tag = f"{first_row}"
    real_span = (slice(None), slice(None), slice(0, row_len))
    v = a3.view(nl.float32)
    real = v[real_span]
    pos_f = scratch3.view(nl.float32)
    nisa.tensor_copy(dst=pos_f, src=consts.positions(batch_tiles), engine=VECTOR)
    nisa.tensor_copy(dst=real, src=staging, engine=nisa.scalar_engine)
    if lens is not None:
        # Positions past each row's length sort last. They are filled before NaNs are counted, so only NaNs within
        # the length count, and take back the input values at the end.
        _past_length(b3[real_span], pos_f[real_span], lens)
        _fill_past(real, b3[real_span], consts.specials, descending)
    nan_flags = b3.view(nl.float32)[real_span]
    nisa.tensor_tensor(dst=nan_flags, data1=real, data2=real, op=nl.not_equal, engine=VECTOR)
    counts = nl.ndarray((P_MAX, batch_tiles), dtype=nl.float32, buffer=nl.sbuf, name=f"nan_counts_{tag}")
    nisa.tensor_reduce(dst=counts, op=nl.add, data=nan_flags, axis=2)
    _replace_nans(real, consts.specials, descending)
    if row_len < padded_len:
        nisa.memset(dst=a3[:, :, row_len:padded_len].view(nl.int32), value=_SPECIAL_BITS[_POS_INF], engine=VECTOR)
    net_a = a3.reshape((P_MAX, batch_tiles * padded_len))
    net_b = b3.reshape((P_MAX, batch_tiles * padded_len))
    result, _ = run_steps(net_a, net_b, None, build_schedule(padded_len, batch_tiles), None, {})
    out = result.view(nl.float32).reshape((P_MAX, batch_tiles, padded_len))[real_span]
    if descending:
        nisa.tensor_scalar(dst=out, data=out, op0=nl.multiply, operand0=-1.0, engine=VECTOR)
    flags = (b3 if result is not net_b else a3)[real_span]
    _restore_nans(out, counts, pos_f[real_span], flags, consts.specials, row_len, descending, tag, lens)
    final = _cast_out(out, plan, f"cast_{tag}")
    if lens is not None:
        # Positions past each row's length take back the input values.
        _past_length(flags, pos_f[real_span], lens)
        nisa.tensor_copy_predicated(dst=final, src=staging, predicate=flags)
    _store_rows(values, final, first_row, full_tiles, tail_rows, row_len)


def _replace_nans(v: nl.NkiTensor, specials: nl.NkiTensor, descending: bool) -> None:
    """NaN -> +inf ascending; descending negates the values first and NaN -> -inf, so NaN sorts first.

    Vector Engine min/max ignore a NaN operand, so min(x, +inf) is x for numbers and +inf for NaN.
    """
    if descending:
        nisa.tensor_scalar(
            dst=v,
            data=v,
            op0=nl.multiply,
            operand0=-1.0,
            op1=nl.maximum,
            operand1=specials[:, _NEG_INF : _NEG_INF + 1],
            engine=VECTOR,
        )
    else:
        nisa.tensor_scalar(dst=v, data=v, op0=nl.minimum, operand0=specials[:, _POS_INF : _POS_INF + 1], engine=VECTOR)


def _fill_past(v: nl.NkiTensor, past: nl.NkiTensor, specials: nl.NkiTensor, descending: bool) -> None:
    """v (fp32) = the infinity that sorts last where ``past`` (uint32 0/1) is set: +inf ascending, and -inf
    descending, whose values are negated before the network."""
    col = _NEG_INF if descending else _POS_INF
    nisa.tensor_copy_predicated(dst=v, src=_broadcast(specials, col, tuple(v.shape)), predicate=past)


def _restore_nans(
    out: nl.NkiTensor,
    counts: nl.NkiTensor,
    pos_f: nl.NkiTensor,
    flags: nl.NkiTensor,
    specials: nl.NkiTensor,
    row_len: int,
    descending: bool,
    tag: str,
    lens: nl.NkiTensor | None = None,
) -> None:
    """Set the NaN positions of sorted rows: the last ``counts`` positions before the row's length ascending
    (N without lengths), the first ``counts`` descending. Ascending with lengths also sets every position past
    the length; the caller restores those.

    out, pos_f (positions as fp32): [P, g, n] fp32; flags: [P, g, n] uint32 scratch (predicates are integer);
    counts: [P, g] fp32 NaN count per row segment.
    """
    batch_tiles, width = out.shape[1], out.shape[2]
    threshold = nl.ndarray((P_MAX, batch_tiles), dtype=nl.float32, buffer=nl.sbuf, name=f"nan_threshold_{tag}")
    if descending:
        nisa.tensor_copy(dst=threshold, src=counts, engine=VECTOR)
    elif lens is None:
        nisa.tensor_scalar(
            dst=threshold,
            data=counts,
            op0=nl.multiply,
            operand0=-1.0,
            op1=nl.add,
            operand1=float(row_len),
            engine=VECTOR,
        )
    else:
        nisa.tensor_tensor(dst=threshold, data1=lens, data2=counts, op=nl.subtract, engine=VECTOR)
    thr = _per_row(threshold, width)
    nisa.tensor_tensor(dst=flags, data1=pos_f, data2=thr, op=nl.less if descending else nl.greater_equal, engine=VECTOR)
    nisa.tensor_copy_predicated(dst=out, src=_broadcast(specials, _QNAN, tuple(out.shape)), predicate=flags)


def _cast_out(out: nl.NkiTensor, plan: SortPlan, name: str) -> nl.NkiTensor:
    """fp32 sorted values in the input dtype."""
    out_dtype = _NL_DTYPES[plan.dtype]
    if out_dtype == nl.float32:
        return out
    cast = nl.ndarray(tuple(out.shape), dtype=out_dtype, buffer=nl.sbuf, name=name)
    nisa.tensor_copy(dst=cast, src=out, engine=VECTOR)
    return cast


# ---------------------------------------------------------------------------------------------------------------
# Rows over partitions
# ---------------------------------------------------------------------------------------------------------------


def _split_rows(plan: SortPlan, first_tile: int, batch_tiles: int):
    """(segment, first row, rows present) of every tile of a batch."""
    for seg in range(batch_tiles):
        row0 = (first_tile + seg) * plan.rows_per_tile
        yield seg, row0, min(plan.rows_per_tile, plan.num_rows - row0)


def _split_load(
    staging: nl.NkiTensor, base: nl.NkiTensor, x: nl.NkiTensor, plan: SortPlan, first_tile: int, batch_tiles: int
) -> None:
    """staging[p, g*F + f] = element (p mod P_r) * F + f of row (first_tile + g) * rows_per_tile + p // P_r.

    Positions >= N and rows past R are zero-filled through ``base``, the uint32 buffer under staging.
    """
    free, parts, row_len = plan.free_len, plan.row_partitions, plan.row_len
    full_parts, rem = divmod(row_len, free)
    complete = row_len == plan.padded_len
    rows_end = (first_tile + batch_tiles) * plan.rows_per_tile
    if not complete or rows_end > plan.num_rows:
        nisa.memset(dst=base, value=0, engine=VECTOR)
    for seg, row0, rows in _split_rows(plan, first_tile, batch_tiles):
        dst = staging[:, seg * free : (seg + 1) * free]
        if complete:
            nisa.dma_copy(
                dst=dst[0 : rows * parts, :], src=x.ap(pattern=[[free, rows * parts], [1, free]], offset=row0 * row_len)
            )
            continue
        for rr in range(rows):
            row_offset = (row0 + rr) * row_len
            p0 = rr * parts
            if full_parts > 0:
                nisa.dma_copy(
                    dst=dst[p0 : p0 + full_parts, :],
                    src=x.ap(pattern=[[free, full_parts], [1, free]], offset=row_offset),
                )
            if rem > 0:
                nisa.dma_copy(
                    dst=dst[p0 + full_parts : p0 + full_parts + 1, 0:rem],
                    src=x.ap(pattern=[[rem, 1], [1, rem]], offset=row_offset + full_parts * free),
                )


def _split_store(out: nl.NkiTensor, src: nl.NkiTensor, plan: SortPlan, first_tile: int, batch_tiles: int) -> None:
    """Rows of out from src (the layout of _split_load), positions < N only."""
    free, parts, row_len = plan.free_len, plan.row_partitions, plan.row_len
    full_parts, rem = divmod(row_len, free)
    complete = row_len == plan.padded_len
    for seg, row0, rows in _split_rows(plan, first_tile, batch_tiles):
        part = src[:, seg * free : (seg + 1) * free]
        if complete:
            nisa.dma_copy(
                dst=out.ap(pattern=[[free, rows * parts], [1, free]], offset=row0 * row_len),
                src=part[0 : rows * parts, :],
            )
            continue
        for rr in range(rows):
            row_offset = (row0 + rr) * row_len
            p0 = rr * parts
            if full_parts > 0:
                nisa.dma_copy(
                    dst=out.ap(pattern=[[free, full_parts], [1, free]], offset=row_offset),
                    src=part[p0 : p0 + full_parts, :],
                )
            if rem > 0:
                nisa.dma_copy(
                    dst=out.ap(pattern=[[rem, 1], [1, rem]], offset=row_offset + full_parts * free),
                    src=part[p0 + full_parts : p0 + full_parts + 1, 0:rem],
                )


def _split_past(dst: nl.NkiTensor, consts: _SplitConsts, plan: SortPlan, lens: nl.NkiTensor | None) -> bool:
    """dst (uint32 [P, g * F]) = 1 at positions at or past the row's length (N without lengths), else 0.

    Returns False without writing when no position is past (no lengths and N a power of two).
    """
    if lens is not None:
        shape3 = (P_MAX, lens.shape[1], plan.free_len)
        _past_length(dst.reshape(shape3), consts.pos.reshape(shape3), lens)
        return True
    if plan.row_len == plan.padded_len:
        return False
    nisa.tensor_scalar(dst=dst, data=consts.pos, op0=nl.greater_equal, operand0=float(plan.row_len), engine=VECTOR)
    return True


def _split_pad_keys(
    key: nl.NkiTensor, consts: _SplitConsts, plan: SortPlan, scratch: nl.NkiTensor, lens: nl.NkiTensor | None
) -> None:
    """key = all ones at positions >= N, or past the row's length (pads sort last and keep their positions in
    every pass)."""
    if _split_past(scratch, consts, plan, lens):
        neg_mask(scratch, scratch)
        nisa.tensor_tensor(dst=key, data1=key, data2=scratch, op=nl.bitwise_or, engine=VECTOR)


def _write_table(table: nl.NkiTensor, payload: nl.NkiTensor, plan: SortPlan, first_tile: int, batch_tiles: int) -> None:
    """(value bits, index) rows of a batch into an L-aligned HBM table: row r position q at r * L + q."""
    free = plan.free_len
    for seg in range(batch_tiles):
        offset = (first_tile + seg) * P_MAX * free * 2
        nisa.dma_copy(
            dst=table.ap(pattern=[[2 * free, P_MAX], [1, 2 * free]], offset=offset),
            src=payload[:, seg * 2 * free : (seg + 1) * 2 * free],
        )


def _gather_index(
    dst: nl.NkiTensor,
    index: nl.NkiTensor,
    consts: "_SplitConsts | _KvConsts",
    plan: SortPlan,
    first_tile: int,
    batch_tiles: int,
) -> None:
    """dst = table row of each element's source: tile block | (p // P_r) * L | source position."""
    free = plan.free_len
    pstride = consts.row_base.get_pattern()[0][0]
    base = consts.row_base.ap(pattern=[[pstride, P_MAX], [0, free]], offset=0)
    for seg in range(batch_tiles):
        cols = slice(seg * free, (seg + 1) * free)
        nisa.scalar_tensor_tensor(
            dst=dst[:, cols],
            data=index[:, cols],
            op0=nl.bitwise_or,
            operand0=(first_tile + seg) * P_MAX * free,
            op1=nl.bitwise_or,
            operand1=base,
        )


def _sort_split_batch(
    x: nl.NkiTensor,
    values: nl.NkiTensor | None,
    indices: nl.NkiTensor | None,
    consts: _SplitConsts,
    plan: SortPlan,
    first_tile: int,
    batch_tiles: int,
    descending: bool,
    lens: nl.NkiTensor | None,
) -> None:
    """Sort the rows of ``batch_tiles`` consecutive tiles starting at ``first_tile``, each row over P_r partitions."""
    free, index_bits = plan.free_len, plan.index_bits
    width = batch_tiles * free
    tag = f"{first_tile}"
    in_dtype = _NL_DTYPES[plan.dtype]

    net_a = nl.ndarray((P_MAX, width), dtype=nl.uint32, buffer=nl.sbuf, name=f"s_net_a_{tag}")
    net_b = nl.ndarray((P_MAX, width), dtype=nl.uint32, buffer=nl.sbuf, name=f"s_net_b_{tag}")
    partner = nl.ndarray((P_MAX, width), dtype=nl.uint32, buffer=nl.sbuf, name=f"s_partner_{tag}")
    key = nl.ndarray((P_MAX, width), dtype=nl.uint32, buffer=nl.sbuf, name=f"s_key_{tag}")
    index = nl.ndarray((P_MAX, width), dtype=nl.uint32, buffer=nl.sbuf, name=f"s_index_{tag}")
    staging = index.view(in_dtype)[:, 0:width]
    _split_load(staging, index, x, plan, first_tile, batch_tiles)

    if plan.values_only:
        _split_values_only(
            values, staging, consts, plan, net_a, net_b, partner, key, first_tile, batch_tiles, descending, lens
        )
        return

    # Payload of every element: (raw value bits, original index), interleaved.
    payload = nl.ndarray((P_MAX, 2 * width), dtype=nl.uint32, buffer=nl.sbuf, name=f"s_payload_{tag}")
    pay3 = payload.reshape((P_MAX, width, 2))
    pay_value, pay_index = pay3[:, :, 0], pay3[:, :, 1]
    _raw_bits(pay_value, staging, plan)
    nisa.tensor_copy(dst=pay_index, src=consts.pos, engine=nisa.scalar_engine)
    _key_of_bits(key, pay_value, plan, descending, net_a, net_b, partner)
    _split_pad_keys(key, consts, plan, net_a, lens)
    _write_table(consts.tables[0], payload, plan, first_tile, batch_tiles)

    shift = 0
    passes = len(plan.digits)
    for t, digit in enumerate(plan.digits):
        build_words(net_a, key, consts.pos, shift, digit, index_bits, plan.word_bits, net_b, partner)
        shift += digit
        result, spare = run_steps(net_a, net_b, partner, plan.steps, consts.masks, consts.columns)
        extract_index(index, result, index_bits, plan.word_bits, spare, partner)
        _gather_index(spare, index, consts, plan, first_tile, batch_tiles)
        dma_gather(payload, consts.tables[t % 2], spare, consts.staged, consts.transposed, 2)
        if t < passes - 1:
            _write_table(consts.tables[(t + 1) % 2], payload, plan, first_tile, batch_tiles)
            _key_of_bits(key, pay_value, plan, descending, net_a, net_b, partner)
            _split_pad_keys(key, consts, plan, net_a, lens)

    if values is not None:
        out_values = _value_out(pay_value, plan, net_a, f"s_out16_{tag}")
        _split_store(values, out_values, plan, first_tile, batch_tiles)
    if indices is not None:
        nisa.tensor_copy(dst=index, src=pay_index, engine=VECTOR)
        _split_store(indices, index.view(indices.dtype), plan, first_tile, batch_tiles)


def _split_values_only(
    values: nl.NkiTensor,
    staging: nl.NkiTensor,
    consts: _SplitConsts,
    plan: SortPlan,
    net_a: nl.NkiTensor,
    net_b: nl.NkiTensor,
    partner: nl.NkiTensor,
    scratch: nl.NkiTensor,
    first_tile: int,
    batch_tiles: int,
    descending: bool,
    lens: nl.NkiTensor | None,
) -> None:
    """Float rows over partitions, values only: one network over the values, NaNs restored by count."""
    free, row_len = plan.free_len, plan.row_len
    shape3 = (P_MAX, batch_tiles, free)
    tag = f"{first_tile}"
    v = net_a.view(nl.float32)
    nisa.tensor_copy(dst=v, src=staging, engine=nisa.scalar_engine)
    # Positions past the row (its length, or N) sort last. They are filled before NaNs are counted, so only NaNs
    # within the row count; with lengths they take back the input values at the end.
    if _split_past(net_b, consts, plan, lens):
        _fill_past(v, net_b, consts.specials, descending)
    flags = net_b.view(nl.float32)
    nisa.tensor_tensor(dst=flags, data1=v, data2=v, op=nl.not_equal, engine=VECTOR)
    part_counts = nl.ndarray((P_MAX, batch_tiles), dtype=nl.float32, buffer=nl.sbuf, name=f"s_nan_part_{tag}")
    nisa.tensor_reduce(dst=part_counts, op=nl.add, data=flags.reshape(shape3), axis=2)
    row_counts = nl.ndarray((P_MAX, batch_tiles), dtype=nl.float32, buffer=nl.psum, name=f"s_nan_ps_{tag}")
    nisa.nc_matmul(dst=row_counts, stationary=consts.block_ones, moving=part_counts)
    counts = nl.ndarray((P_MAX, batch_tiles), dtype=nl.float32, buffer=nl.sbuf, name=f"s_nan_rows_{tag}")
    nisa.tensor_copy(dst=counts, src=row_counts, engine=VECTOR)
    _replace_nans(v, consts.specials, descending)
    result, other = run_steps(net_a, net_b, partner, plan.steps, consts.masks, consts.columns)
    out = result.view(nl.float32)
    if descending:
        nisa.tensor_scalar(dst=out, data=out, op0=nl.multiply, operand0=-1.0, engine=VECTOR)
    pos_f = scratch.view(nl.float32)
    nisa.tensor_copy(dst=pos_f, src=consts.pos, engine=VECTOR)
    _restore_nans(
        out.reshape(shape3),
        counts,
        pos_f.reshape(shape3),
        other.reshape(shape3),
        consts.specials,
        row_len,
        descending,
        f"s_{tag}",
        lens,
    )
    final = _cast_out(out, plan, f"s_cast_{tag}")
    if lens is not None:
        _split_past(other, consts, plan, lens)
        nisa.tensor_copy_predicated(dst=final, src=staging, predicate=other)
    _split_store(values, final, plan, first_tile, batch_tiles)


# ---------------------------------------------------------------------------------------------------------------
# Key + payload network (rows over partitions, one pass, with indices)
# ---------------------------------------------------------------------------------------------------------------


def _view3(tile: nl.NkiTensor, segments: int, width: int) -> nl.NkiTensor:
    """[P, segments, width] view of the first segments * width words of a [128, W] tile."""
    return tile.ap(pattern=[[tile.get_pattern()[0][0], P_MAX], [width, segments], [1, width]], offset=0)


class _KvConsts:
    """Per-kernel constants of the key + payload network: payload base, sign masks, specials, fallback gather."""

    def __init__(self, plan: SortPlan, descending: bool, gather: bool):
        free, parts = plan.free_len, plan.row_partitions
        width = plan.tiles_per_batch * free
        log_parts = parts.bit_length() - 1
        log_len = plan.padded_len.bit_length() - 1
        # Payload base: 2 * position in the row, (p mod P_r) * F + f, plus the order flag preset descending.
        pos = nl.ndarray((P_MAX, width), dtype=nl.uint32, buffer=nl.sbuf, name="kv_pos")
        nisa.iota(pos, pattern=[[0, plan.tiles_per_batch], [1, free]], offset=0, channel_multiplier=free)
        nisa.tensor_scalar(dst=pos, data=pos, op0=nl.bitwise_and, operand0=plan.padded_len - 1, engine=VECTOR)
        self.order = payload_order(descending)
        self.base = nl.ndarray((P_MAX, width), dtype=nl.float32, buffer=nl.sbuf, name="kv_base")
        nisa.tensor_scalar(
            dst=self.base, data=pos, op0=nl.multiply, operand0=2.0, op1=nl.add, operand1=self.order, engine=VECTOR
        )
        self.columns = sign_columns(plan.steps)
        self.masks = nl.ndarray((P_MAX, max(1, len(self.columns))), dtype=nl.uint32, buffer=nl.sbuf, name="kv_signs")
        sign_scratch = nl.ndarray((P_MAX, 2), dtype=nl.uint32, buffer=nl.sbuf, name="kv_sign_scratch")
        build_sign_masks(self.masks, self.columns, sign_scratch)
        self.specials = _special_tile()
        self.ones = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf, name="kv_ones")
        nisa.memset(dst=self.ones, value=1.0, engine=VECTOR)
        self.table = None
        if gather:
            # NaN fallback: the input rows of every tile in an L-aligned HBM table (row r position q at r * L + q,
            # so a partition's words sit at (tile * 128 + p) * F), read back by indirect DMA.
            self.row_base = nl.ndarray((P_MAX, 1), dtype=nl.uint32, buffer=nl.sbuf, name="kv_row_base")
            nisa.iota(self.row_base, pattern=[[0, 1]], offset=0, channel_multiplier=1)
            nisa.tensor_scalar(
                dst=self.row_base,
                data=self.row_base,
                op0=nl.right_shift,
                operand0=log_parts,
                op1=nl.left_shift,
                operand1=log_len,
                engine=VECTOR,
            )
            self.table = nl.ndarray(
                (plan.tiles * P_MAX * free, 1), dtype=_NL_DTYPES[plan.dtype], buffer=nl.private_hbm, name="kv_table"
            )


def _kv_past(dst: nl.NkiTensor, consts: _KvConsts, plan: SortPlan, lens: nl.NkiTensor | None, tag: str) -> None:
    """dst (uint32 [P, g * F]) = 1 at positions at or past the row's length (N without lengths), else 0.

    The payload base holds 2 * position + the order constant, so position >= n is base >= 2 * n + that constant."""
    width = dst.shape[1]
    base = consts.base[:, 0:width]
    if lens is None:
        limit = 2.0 * plan.row_len + consts.order
        nisa.tensor_scalar(dst=dst, data=base, op0=nl.greater_equal, operand0=limit, engine=VECTOR)
        return
    segments = lens.shape[1]
    limit_rows = nl.ndarray((P_MAX, segments), dtype=nl.float32, buffer=nl.sbuf, name=f"kv_limit_{tag}")
    nisa.tensor_scalar(
        dst=limit_rows, data=lens, op0=nl.multiply, operand0=2.0, op1=nl.add, operand1=consts.order, engine=VECTOR
    )
    nisa.tensor_tensor(
        dst=_view3(dst, segments, plan.free_len),
        data1=_view3(consts.base, segments, plan.free_len),
        data2=_per_row(limit_rows, plan.free_len),
        op=nl.greater_equal,
        engine=VECTOR,
    )


def _kv_nan_register(flags: nl.NkiTensor, consts: _KvConsts, tag: str):
    """Register holding 1 when any of ``flags`` (fp32 0/1, [128, W]) is set, else 0."""
    part = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf, name=f"kv_nan_part_{tag}")
    nisa.tensor_reduce(dst=part, op=nl.maximum, data=flags, axis=1)
    total = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.psum, name=f"kv_nan_total_{tag}")
    nisa.nc_matmul(dst=total, stationary=part, moving=consts.ones)
    flag = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf, name=f"kv_nan_any_{tag}")
    nisa.tensor_scalar(dst=flag, data=total, op0=nl.minimum, operand0=1.0, engine=VECTOR)
    reg = nisa.register_alloc()
    nisa.register_load(reg, flag)
    return reg


def _kv_gather_values(
    out: nl.NkiTensor,
    staging: nl.NkiTensor,
    index: nl.NkiTensor,
    offsets: nl.NkiTensor,
    consts: _KvConsts,
    plan: SortPlan,
    first_tile: int,
    batch_tiles: int,
) -> None:
    """out = the input element at each sorted index: the batch's input rows go to the L-aligned table, then an
    indirect DMA reads them at tile | row | index (offsets, uint32 [P, g * F], is scratch). Runs inside a
    register-bounded loop, so its PSUM and staging tiles are its own (a dynamic loop takes no PSUM live-ins)."""
    free = plan.free_len
    table = consts.table
    tag = f"{first_tile}"
    for seg in range(batch_tiles):
        nisa.dma_copy(
            dst=table.ap(pattern=[[free, P_MAX], [1, free]], offset=(first_tile + seg) * P_MAX * free),
            src=staging[:, seg * free : (seg + 1) * free],
        )
    _gather_index(offsets, index, consts, plan, first_tile, batch_tiles)
    staged = nl.ndarray((P_MAX, P_MAX), dtype=nl.uint32, buffer=nl.sbuf, name=f"kv_gather_staged_{tag}")
    transposed = nl.ndarray((P_MAX, P_MAX), dtype=nl.float32, buffer=nl.psum, name=f"kv_gather_transposed_{tag}")
    dma_gather(out, table, offsets, staged, transposed, 1)


def _sort_kv_batch(
    x: nl.NkiTensor,
    values: nl.NkiTensor | None,
    indices: nl.NkiTensor | None,
    consts: _KvConsts,
    plan: SortPlan,
    first_tile: int,
    batch_tiles: int,
    descending: bool,
    lens: nl.NkiTensor | None,
    gather_always: bool = False,
) -> None:
    """Sort the rows of ``batch_tiles`` consecutive tiles from ``first_tile``, each row over P_r partitions, with one
    pass of the key + payload network."""
    free = plan.free_len
    width = batch_tiles * free
    tag = f"{first_tile}"
    in_dtype = _NL_DTYPES[plan.dtype]
    wide = _elem_bytes(plan) == 4
    keys = [nl.ndarray((P_MAX, width), dtype=nl.float32, buffer=nl.sbuf, name=f"kv_keys{i}_{tag}") for i in range(2)]
    payloads = [
        nl.ndarray((P_MAX, width), dtype=nl.float32, buffer=nl.sbuf, name=f"kv_payloads{i}_{tag}") for i in range(2)
    ]
    scratch = [
        nl.ndarray((P_MAX, width // 2), dtype=nl.float32, buffer=nl.sbuf, name=f"kv_exchange{i}_{tag}")
        for i in range(3)
    ]
    raw = nl.ndarray((P_MAX, width), dtype=nl.uint32 if wide else nl.uint16, buffer=nl.sbuf, name=f"kv_rows_{tag}")
    staging = raw.view(in_dtype)
    _split_load(staging, raw, x, plan, first_tile, batch_tiles)

    rows = staging
    if not wide:
        # 16-bit values convert to fp32 exactly.
        rows = keys[1]
        nisa.tensor_copy(dst=rows, src=staging, engine=VECTOR)
    nan_flags(payloads[0], rows)
    nan_any = None if values is None or gather_always else _kv_nan_register(payloads[0], consts, tag)
    past = None
    if lens is not None or plan.row_len < plan.padded_len:
        past = payloads[1].view(nl.uint32)
        _kv_past(past, consts, plan, lens, tag)
    encode(
        keys[0],
        payloads[0],
        rows,
        consts.base[:, 0:width],
        consts.specials,
        _POS_INF,
        _NEG_INF,
        descending,
        payloads[1].view(nl.uint32),
        past,
    )
    steps = build_kv_schedule(free, plan.row_partitions, batch_tiles)
    cur = run_network(keys, payloads, steps, consts.masks, consts.columns, scratch)
    other = 1 - cur
    payload_bits = payloads[other].view(nl.uint32)
    index = payloads[cur].view(nl.uint32)
    decode_index(index, payload_bits, payloads[cur], plan.index_bits)
    if values is not None:
        out = keys[cur] if wide else scratch[0].view(in_dtype)
        decode_values(out, keys[cur], payload_bits, descending)
        if lens is not None:
            # Positions past each row's length keep their input values.
            past = keys[other].view(nl.uint32)
            _kv_past(past, consts, plan, lens, f"{tag}_out")
            nisa.tensor_copy_predicated(dst=out, src=staging, predicate=past)
        offsets = keys[other].view(nl.uint32)

        def gather_values(_):
            _kv_gather_values(out, staging, index, offsets, consts, plan, first_tile, batch_tiles)

        # NaN payloads are not in the keys: a batch that holds a NaN gathers its values from x by index instead.
        if gather_always:
            gather_values(0)
        else:
            nl.fori_loop(0, nan_any, gather_values)
        _split_store(values, out, plan, first_tile, batch_tiles)
    if indices is not None:
        _split_store(indices, index.view(indices.dtype), plan, first_tile, batch_tiles)
