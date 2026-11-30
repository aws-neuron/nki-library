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

"""Float rows longer than one SBUF network: blocks sorted in SBUF, merged through HBM.

Every element carries an fp32 key and an fp32 integer payload, order flag * 2**23 + its position in the row, and
the row sorts by (key, payload) ascending. Ascending, the key is x + 0.0 (both zeros become +0.0, NaN becomes +inf
by min with +inf) and the flag marks NaN; descending, the key is 0.0 - x (NaN becomes -inf by max with -inf) and
the flag marks every number. Positions past the row hold NaN ascending and -inf descending, which encode as key
+inf with the flag set, so they sort last. So the (key, payload) order is the order torch.sort(stable=True) gives,
NaN largest. Payloads are integers below 2**24, so their differences are exact in fp32.

A row of N elements is padded to k blocks of C = 128 * F (k a power of two), each block on 128 partitions of F
words (element p * F + f at partition p, word f). Each block is sorted in SBUF by the key + payload network of
build_kv_schedule. Then log2(k) bitonic merge levels run: the merge of runs of S elements compares blocks at
distances S / 2C ... 1 (two blocks streamed from HBM into one SBUF buffer per exchange); the exchange at distance
1 also merges both of its blocks in SBUF with the last stage of the network (the cross-partition half-cleaners on
transposed words, then the in-partition ones). A run that must end descending is held with its keys and payloads negated, so every exchange
is ascending; the last level is ascending. Indices come from the payloads; values are gathered by index from a
padded copy of x written while the blocks load, so they are bitwise x[index].
"""

import nki.isa as nisa
import nki.language as nl

from ...core.utils.kernel_helpers import div_ceil, get_lnc_shard
from ._bitonic_kv import nan_flags, run_network
from ._bitonic_lnc import shard
from ._bitonic_ops import VECTOR, build_sign_masks, dma_gather, sign_columns
from ._bitonic_plan import (
    _PLATFORM_NC_VERSION,
    KV_DTYPES,
    KV_MAX_FREE,
    MAX_SPLIT_INDEX_BITS,
    P_MAX,
    AccessPattern,
    Substage,
    TransposedSubstages,
    _half_cleaner,
    build_kv_schedule,
    check_shape,
    next_pow2,
)

# Words per partition of a block (C = 128 * F elements).
LONG_BLOCK_FREE = KV_MAX_FREE
# Order flag of the payload; positions stay below it, so a padded row holds at most 2**23 elements.
_FLAG = float(1 << 23)
MAX_LONG_PADDED_LEN = 1 << 23
# Padded elements of all rows: 1 GiB of key and payload scratch (plus a gather table of the input dtype, 0.5 GiB
# for fp32, when values are returned), uint32 gather offsets, and a bounded program (every row and block is
# unrolled).
MAX_LONG_TOTAL = 1 << 27

_NL_DTYPES = {"float32": nl.float32, "bfloat16": nl.bfloat16, "float16": nl.float16}
# Bit patterns of the pad element as signed integers (no inf / NaN immediates): NaN ascending, -inf descending.
_PAD_BITS = {
    ("float32", False): 0x7FC00000,
    ("float32", True): -0x00800000,
    ("bfloat16", False): 0x7FC0,
    ("bfloat16", True): -0x0080,
    ("float16", False): 0x7E00,
    ("float16", True): -0x0400,
}
_POS_INF_BITS = 0x7F800000
_NEG_INF_BITS = -0x00800000


def long_platform(platform: str) -> bool:
    """Whether ``platform`` (a name such as "trn2", or a platform enum) has the long-row path: NeuronCore-v3 or
    later, as the key + payload network's transposes are bit exact only there."""
    family = str(getattr(platform, "value", platform)).split("_")[0]
    return _PLATFORM_NC_VERSION.get(family, "gen2") not in ("gen1", "gen2")


def long_layout(row_len: int, free: int = LONG_BLOCK_FREE) -> tuple[int, int]:
    """(block elements C, block count k) of a long row cut into blocks of 128 x free."""
    block = P_MAX * free
    return block, max(2, next_pow2(div_ceil(row_len, block)))


def long_reason(shape: tuple[int, ...], dtype: str) -> str | None:
    """Why the long-row path cannot sort ``shape``, or None."""
    if len(shape) != 2 or shape[0] < 1 or shape[1] < 1:
        return f"expected a 2-D tensor [rows, row_len], got shape {tuple(shape)}"
    if shape[1] <= 1 << MAX_SPLIT_INDEX_BITS:
        return f"row_len={shape[1]} fits one network; long rows are longer than {1 << MAX_SPLIT_INDEX_BITS}"
    if dtype not in KV_DTYPES:
        return f"rows longer than one network sort float keys only ({KV_DTYPES}), got {dtype}"
    block, blocks = long_layout(shape[1])
    if block * blocks > MAX_LONG_PADDED_LEN:
        return f"row_len={shape[1]} pads to {block * blocks}, above the {MAX_LONG_PADDED_LEN} limit of long rows"
    if shape[0] * block * blocks > MAX_LONG_TOTAL:
        return f"{shape[0]} long rows pad to {shape[0] * block * blocks} elements, above the {MAX_LONG_TOTAL} limit"
    return None


def sort_route(
    shape: tuple[int, ...], dtype: str, sbuf_limit: int, values_only: bool, long_rows: bool, lengths: bool
) -> tuple[str | None, bool]:
    """(why bitonic_sort or bitonic_argsort cannot sort ``shape``, or None; whether the call takes the long-row
    path). ``long_rows``: the platform has the long-row path; ``lengths``: the call passes row lengths."""
    reason = check_shape(shape, dtype, sbuf_limit, values_only)
    if reason is None:
        return None, False
    if not long_rows or len(shape) != 2 or shape[1] <= 1 << MAX_SPLIT_INDEX_BITS:
        return reason, False
    long = long_reason(shape, dtype)
    if long is not None:
        return f"{reason}; {long}", False
    if lengths:
        return f"rows longer than {1 << MAX_SPLIT_INDEX_BITS} take no lengths", False
    return None, True


def long_schedule(blocks: int) -> list[tuple]:
    """The block steps of a long row of ``blocks`` blocks, in order: ``("sort", blk, negate)`` sorts block ``blk``
    into a run, held negated (so it ends descending) when ``negate``; ``("exchange", low, high, negate_low,
    negate_high, merge)`` negates the flagged blocks, compare-exchanges the two blocks element by element
    ascending and, with ``merge``, merges each block in SBUF. After the last step the row is ascending."""
    steps: list[tuple] = [("sort", blk, blk % 2 == 1) for blk in range(blocks)]
    levels = blocks.bit_length() - 1
    for level in range(1, levels + 1):
        run = 1 << level
        half = run // 2
        for start in range(0, blocks, run):
            # The merged run ends descending (held negated) unless its index is even or this is the last level.
            out_negated = (start // run) % 2 == 1 and level < levels
            # First exchange: the first half holds its run positive, the second negated; both move to the
            # output's sign. The exchange at distance 1 leaves every block bitonic, so it merges the pair in SBUF.
            distance = half
            while distance >= 1:
                first = distance == half
                for low in range(start, start + run):
                    if not (low - start) & distance:
                        steps.append(
                            (
                                "exchange",
                                low,
                                low + distance,
                                first and out_negated,
                                first and not out_negated,
                                distance == 1,
                            )
                        )
                distance //= 2
    return steps


def _merge_schedule(free: int) -> tuple:
    """The last stage of build_kv_schedule(free, 128, 1): it merges a bitonic block into an ascending one."""
    log_parts = P_MAX.bit_length() - 1
    cross = tuple(_half_cleaner(1 << log_parts, 1 << d, free, 1) for d in range(log_parts - 1, -1, -1))
    steps = [TransposedSubstages(cross)]
    distance = free // 2
    while distance >= 1:
        steps.append(_half_cleaner(free * P_MAX, distance, free, 1))
        distance //= 2
    return tuple(steps)


class _LongRows:
    """SBUF buffers and HBM scratch of one long-row sort.

    ``free`` (0: LONG_BLOCK_FREE) sets the block width F, so a shorter row can be cut into blocks too; ``shared``
    puts the scratch in shared HBM, for a row whose blocks two programs sort."""

    def __init__(
        self, x: nl.NkiTensor, dtype_name: str, descending: bool, gather: bool, shared: bool = False, free: int = 0
    ):
        self.x = x
        self.rows, self.row_len = x.shape
        self.dtype = dtype_name
        self.descending = descending
        self.free = free or LONG_BLOCK_FREE
        self.block, self.blocks = long_layout(self.row_len, self.free)
        self.padded = self.block * self.blocks
        f = self.free
        two = 2 * f
        self.keys = [nl.ndarray((P_MAX, two), dtype=nl.float32, buffer=nl.sbuf, name=f"long_keys{i}") for i in range(2)]
        self.pays = [nl.ndarray((P_MAX, two), dtype=nl.float32, buffer=nl.sbuf, name=f"long_pays{i}") for i in range(2)]
        self.scratch = [nl.ndarray((P_MAX, f), dtype=nl.float32, buffer=nl.sbuf, name=f"long_x{i}") for i in range(3)]
        self.pos = nl.ndarray((P_MAX, f), dtype=nl.float32, buffer=nl.sbuf, name="long_pos")
        pos_bits = nl.ndarray((P_MAX, f), dtype=nl.uint32, buffer=nl.sbuf, name="long_pos_bits")
        nisa.iota(pos_bits, pattern=[[1, f]], offset=0, channel_multiplier=f)
        nisa.tensor_copy(dst=self.pos, src=pos_bits, engine=VECTOR)
        self.base = nl.ndarray((P_MAX, f), dtype=nl.float32, buffer=nl.sbuf, name="long_base")
        self.inf = nl.ndarray((P_MAX, 2), dtype=nl.float32, buffer=nl.sbuf, name="long_inf")
        inf_bits = self.inf.view(nl.int32)
        nisa.memset(dst=inf_bits[:, 0:1], value=_POS_INF_BITS, engine=VECTOR)
        nisa.memset(dst=inf_bits[:, 1:2], value=_NEG_INF_BITS, engine=VECTOR)
        self.full_steps = build_kv_schedule(f, P_MAX, 1)
        self.merge_steps = _merge_schedule(f)
        self.columns = sign_columns(self.full_steps)
        self.masks = nl.ndarray((P_MAX, max(1, len(self.columns))), dtype=nl.uint32, buffer=nl.sbuf, name="long_signs")
        sign_scratch = nl.ndarray((P_MAX, 2), dtype=nl.uint32, buffer=nl.sbuf, name="long_sign_scratch")
        build_sign_masks(self.masks, self.columns, sign_scratch)
        wide = self.dtype == "float32"
        self.raw = nl.ndarray((P_MAX, f), dtype=nl.uint32 if wide else nl.uint16, buffer=nl.sbuf, name="long_raw")
        self.raw_signed = self.raw.view(nl.int32 if wide else nl.int16)
        self.staging = self.raw.view(_NL_DTYPES[self.dtype])
        total = self.rows * self.padded
        # Shared scratch is 2-D: the core barrier takes access patterns of 2 to 5 dimensions.
        scratch_hbm = nl.shared_hbm if shared else nl.private_hbm
        scratch_shape = (P_MAX, total // P_MAX) if shared else (total,)
        self.k_hbm = nl.ndarray(scratch_shape, dtype=nl.float32, buffer=scratch_hbm, name="long_keys_hbm")
        self.q_hbm = nl.ndarray(scratch_shape, dtype=nl.float32, buffer=scratch_hbm, name="long_pays_hbm")
        # The padded rows (row r position q at r * padded + q), gathered from by index: padded is a power of two,
        # so the flat offset is an exact integer OR, and pad positions stay inside the table.
        self.table = None
        if gather:
            self.table = nl.ndarray((total, 1), dtype=_NL_DTYPES[self.dtype], buffer=scratch_hbm, name="long_table")
            self.staged = nl.ndarray((P_MAX, P_MAX), dtype=nl.uint32, buffer=nl.sbuf, name="long_gather_staged")
            self.transposed = nl.ndarray((P_MAX, P_MAX), dtype=nl.float32, buffer=nl.psum, name="long_gather_tr")
        # One block-sort exchange runs over [128, F]; a cross-block one over [128, 2F].
        self.cross = Substage(0, f, False, AccessPattern(((1, f),), 0), AccessPattern(((1, f),), f))

    # ------------------------------------------------------------------ HBM views of one block

    def _block(self, tensor: nl.NkiTensor, row: int, blk: int) -> nl.NkiTensor:
        return tensor.ap(pattern=[[self.free, P_MAX], [1, self.free]], offset=row * self.padded + blk * self.block)

    def _load(self, row: int, blk: int, half: int, buf: int) -> None:
        cols = slice(half * self.free, (half + 1) * self.free)
        nisa.dma_copy(dst=self.keys[buf][:, cols], src=self._block(self.k_hbm, row, blk))
        nisa.dma_copy(dst=self.pays[buf][:, cols], src=self._block(self.q_hbm, row, blk))

    def _store(self, row: int, blk: int, half: int, buf: int) -> None:
        cols = slice(half * self.free, (half + 1) * self.free)
        nisa.dma_copy(dst=self._block(self.k_hbm, row, blk), src=self.keys[buf][:, cols])
        nisa.dma_copy(dst=self._block(self.q_hbm, row, blk), src=self.pays[buf][:, cols])

    def _negate(self, buf: int, half: int) -> None:
        cols = slice(half * self.free, (half + 1) * self.free)
        for t in (self.keys[buf], self.pays[buf]):
            nisa.tensor_scalar(dst=t[:, cols], data=t[:, cols], op0=nl.multiply, operand0=-1.0, engine=VECTOR)

    def _valid(self, blk: int) -> int:
        return max(0, min(self.block, self.row_len - blk * self.block))

    # ------------------------------------------------------------------ phases

    def sort_block(self, row: int, blk: int, negate: bool) -> None:
        """Encode block ``blk`` of ``row`` and sort it ascending (descending in its true order when ``negate``)."""
        f = self.free
        valid = self._valid(blk)
        if valid < self.block:
            nisa.memset(dst=self.raw_signed, value=_PAD_BITS[(self.dtype, self.descending)], engine=VECTOR)
        full_parts, rem = divmod(valid, f)
        offset = row * self.row_len + blk * self.block
        if full_parts > 0:
            nisa.dma_copy(
                dst=self.staging[0:full_parts, :], src=self.x.ap(pattern=[[f, full_parts], [1, f]], offset=offset)
            )
        if rem > 0:
            nisa.dma_copy(
                dst=self.staging[full_parts : full_parts + 1, 0:rem],
                src=self.x.ap(pattern=[[rem, 1], [1, rem]], offset=offset + full_parts * f),
            )
        if self.table is not None:
            nisa.dma_copy(dst=self._block(self.table, row, blk), src=self.staging)
        keys, pays = self.keys[0][:, 0:f], self.pays[0][:, 0:f]
        rows = self.staging
        if self.dtype != "float32":
            rows = self.scratch[0]
            nisa.tensor_copy(dst=rows, src=self.staging, engine=VECTOR)
        flag = self.scratch[1]
        nan_flags(flag, rows)
        if self.descending:
            nisa.tensor_scalar(
                dst=keys,
                data=rows,
                op0=nl.subtract,
                operand0=0.0,
                reverse0=True,
                op1=nl.maximum,
                operand1=self.inf[:, 1:2],
                engine=VECTOR,
            )
            # Every number carries the flag descending, NaN does not.
            nisa.tensor_scalar(dst=flag, data=flag, op0=nl.subtract, operand0=1.0, reverse0=True, engine=VECTOR)
        else:
            nisa.tensor_scalar(
                dst=keys,
                data=rows,
                op0=nl.add,
                operand0=0.0,
                op1=nl.minimum,
                operand1=self.inf[:, 0:1],
                engine=VECTOR,
            )
        nisa.tensor_scalar(dst=self.base, data=self.pos, op0=nl.add, operand0=float(blk * self.block), engine=VECTOR)
        nisa.scalar_tensor_tensor(dst=pays, data=flag, op0=nl.multiply, operand0=_FLAG, op1=nl.add, operand1=self.base)
        if negate:
            self._negate(0, 0)
        cur = run_network(
            [self.keys[0][:, 0:f], self.keys[1][:, 0:f]],
            [self.pays[0][:, 0:f], self.pays[1][:, 0:f]],
            self.full_steps,
            self.masks,
            self.columns,
            self.scratch,
        )
        self._store(row, blk, 0, cur)

    def exchange_blocks(
        self, row: int, low: int, high: int, negate_low: bool, negate_high: bool, merge: bool = False
    ) -> None:
        """Ascending compare-exchange of block ``low`` with block ``high``, element by element; with ``merge``
        (the last exchange of a level, the blocks are then bitonic), merge both blocks into ascending ones before
        they go back to HBM."""
        f = self.free
        self._load(row, low, 0, 0)
        self._load(row, high, 1, 0)
        if negate_low:
            self._negate(0, 0)
        if negate_high:
            self._negate(0, 1)
        cur = run_network(self.keys, self.pays, (self.cross,), self.masks, self.columns, self.scratch)
        for half, blk in ((0, low), (1, high)):
            src = cur
            if merge:
                cols = slice(half * f, (half + 1) * f)
                pair = (cur, 1 - cur)
                out = run_network(
                    [self.keys[b][:, cols] for b in pair],
                    [self.pays[b][:, cols] for b in pair],
                    self.merge_steps,
                    self.masks,
                    self.columns,
                    self.scratch,
                )
                src = pair[out]
            self._store(row, blk, half, src)

    def write_out(self, row: int, blk: int, values: nl.NkiTensor | None, indices: nl.NkiTensor | None) -> None:
        """Indices (payload positions) and values (x gathered by index) of the valid positions of a block."""
        f = self.free
        valid = self._valid(blk)
        if valid == 0:
            return
        q = self.pays[0][:, 0:f]
        nisa.dma_copy(dst=q, src=self._block(self.q_hbm, row, blk))
        flag = self.scratch[0]
        nisa.tensor_scalar(
            dst=flag, data=q, op0=nl.greater_equal, operand0=_FLAG, op1=nl.multiply, operand1=_FLAG, engine=VECTOR
        )
        position = self.scratch[1]
        nisa.tensor_tensor(dst=position, data1=q, data2=flag, op=nl.subtract, engine=VECTOR)
        index = self.keys[0][:, 0:f].view(nl.int32)
        nisa.tensor_copy(dst=index, src=position, engine=VECTOR)
        full_parts, rem = divmod(valid, f)
        offset = row * self.row_len + blk * self.block
        targets = []
        if indices is not None:
            targets.append((indices, index))
        if self.table is not None:
            # Flat offset into the padded table: row * padded | position, exact for uint32.
            flat = self.keys[1][:, 0:f].view(nl.uint32)
            nisa.tensor_copy(dst=flat, src=position, engine=VECTOR)
            if row > 0:
                nisa.tensor_scalar(dst=flat, data=flat, op0=nl.bitwise_or, operand0=row * self.padded, engine=VECTOR)
            gathered = self.raw.view(_NL_DTYPES[self.dtype])
            dma_gather(gathered, self.table, flat, self.staged, self.transposed, 1)
            targets.append((values, gathered))
        for out, src in targets:
            if full_parts > 0:
                nisa.dma_copy(dst=out.ap(pattern=[[f, full_parts], [1, f]], offset=offset), src=src[0:full_parts, :])
            if rem > 0:
                nisa.dma_copy(
                    dst=out.ap(pattern=[[rem, 1], [1, rem]], offset=offset + full_parts * f),
                    src=src[full_parts : full_parts + 1, 0:rem],
                )


def sort_long_rows(
    x: nl.NkiTensor,
    dtype_name: str,
    values: nl.NkiTensor | None,
    indices: nl.NkiTensor | None,
    descending: bool,
    programs: tuple[int, int] = (1, 0),
    free: int = 0,
) -> None:
    """Sort every row of x (float, longer than one network) into values and indices (either may be None).

    ``programs`` = (count, id). With two programs, several rows divide between them, and a single row's phases
    of block steps and its block stores alternate between them, with core barriers in between. ``free``: block
    width F (0: LONG_BLOCK_FREE)."""
    n_prgs, prg_id = programs
    if n_prgs > 1 and x.shape[0] > 1:
        rows, row0 = get_lnc_shard(x.shape[0])
        x, values, indices = (shard(t, n_prgs, row0, rows) for t in (x, values, indices))
        n_prgs, prg_id = 1, 0
    s = _LongRows(x, dtype_name, descending, gather=values is not None, shared=n_prgs > 1, free=free)
    phases = _phases(long_schedule(s.blocks))
    for row in range(s.rows):
        for i, phase in enumerate(phases):
            for step in phase[prg_id::n_prgs]:
                if step[0] == "sort":
                    s.sort_block(row, step[1], negate=step[2])
                else:
                    _, low, high, negate_low, negate_high, merge = step
                    s.exchange_blocks(row, low, high, negate_low, negate_high, merge)
            if n_prgs > 1:
                _barrier(s, first=i == 0, last=i == len(phases) - 1)
        for blk in range(prg_id, s.blocks, n_prgs):
            s.write_out(row, blk, values, indices)


def _phases(steps: list[tuple]) -> list[list[tuple]]:
    """long_schedule's steps as phases of steps that touch disjoint blocks: the block sorts, then the exchanges of
    each merge level and distance, in order."""
    phases: list[list[tuple]] = []
    key = None
    for step in steps:
        k = "sort" if step[0] == "sort" else ("exchange", step[2] - step[1])
        if k != key:
            phases.append([])
            key = k
        phases[-1].append(step)
    return phases


def _barrier(s: _LongRows, first: bool, last: bool) -> None:
    """Both programs wait for the other's writes to the shared scratch that later steps read: the payloads after
    every phase (write_out reads them), the keys after every phase but the last, and the gather table, which only
    the block sorts write, after the first."""
    tensors = [s.q_hbm]
    if not last:
        tensors.append(s.k_hbm)
    if first and s.table is not None:
        tensors.append(s.table)
    for t in tensors:
        nisa.core_barrier(t, (0, 1))
