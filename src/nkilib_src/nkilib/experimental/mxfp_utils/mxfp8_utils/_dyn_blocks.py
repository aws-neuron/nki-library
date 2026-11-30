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

"""Runtime block scheduling for LNC2 blockwise kernels.

Dynamic ``nl.fori_loop`` bounds must be shard-independent because the loop
synchronizes the two cores.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, List, Optional

import nki.isa as nisa
import nki.language as nl

from ....core.utils.allocator import SbufManager
from ....core.utils.kernel_assert import kernel_assert
from ....core.utils.kernel_helpers import SBUF_QUADRANT_SIZE, div_ceil, get_ceil_aligned_size
from ._common_utils import set_in_dynamic_block_loop

# This module is LNC2-only: the token-axis split assumes exactly two cores.
LNC_CORES = 2

# Token rows per partition tile; block sizes and block halves are whole tiles.
_TILE_ROWS = nl.tile_size.pmax

# A trailing block holding R real rows runs the smallest of block_size / d >= R.
_TAIL_DIVISORS = (4, 2, 1)

# float32 holds every integer below 2**24 exactly: the bound for the long division,
# whose chained ops run on a float intermediate.
_FP32_EXACT_INT_LIMIT = 1 << 24


class BlockSharding(Enum):
    """Kernel sharding mode."""

    SHARD_ON_BLOCK = "shard_on_block"
    SHARD_ON_FREE = "shard_on_free"


def can_split_block(block_size: int) -> bool:
    """Whether a block halves into whole tiles, one half per core."""
    return (block_size // _TILE_ROWS) % LNC_CORES == 0


def tail_sizes_for(block_size: int) -> List[int]:
    """Row counts a shortened trailing block can run, ascending, ending at block_size.

    block_size / 4, / 2 and / 1, rounded up to whole tiles -- two tiles when the
    block halves across the cores, so a shortened block halves too.
    """
    granule = _TILE_ROWS * LNC_CORES if can_split_block(block_size) else _TILE_ROWS
    sizes = {
        min(block_size, get_ceil_aligned_size(div_ceil(block_size, divisor), granule)) for divisor in _TAIL_DIVISORS
    }
    return sorted(sizes)


@dataclass
class BlockSchedule:
    """How ``n_blocks`` blocks divide into a static prefix and a dynamic tail.

    Attributes:
        n_blocks: Total block slots (``N``).
        block_size: Tokens per block.
        n_static: Blocks run in the statically unrolled loop.
        split_static_tail: Halve the last static block across the cores.
        can_split_halves: Whether a SHARD_ON_BLOCK block halves into whole tiles
            across the cores. False makes both cores run an unpaired last block in full.
        tail_sizes: From :func:`tail_sizes_for`; empty when fully static.
        sharding: Kernel sharding mode.
    """

    n_blocks: int
    block_size: int
    n_static: int
    split_static_tail: bool
    can_split_halves: bool
    tail_sizes: List[int] = field(default_factory=list)
    sharding: BlockSharding = BlockSharding.SHARD_ON_BLOCK

    @property
    def n_dynamic(self) -> int:
        return self.n_blocks - self.n_static

    @property
    def static_whole(self) -> int:
        """Whole blocks the static loop walks: n_static less any half-split block."""
        return self.n_static - 1 if self.split_static_tail else self.n_static


@dataclass
class BlockRef:
    """One unit of work: a whole block, a token-half of one, or a shortened tail.

    Attributes:
        index: Which block -- a Python ``int``, or a (1, 1) SBUF int32 tensor when
            ``is_dynamic``. In the dynamic case the runner must address through it (a
            ``scalar_offset`` on a block-major view), never do arithmetic on it.
        rows: Tokens this call computes.
        block_size: The stride between blocks. Stays the full block size even when
            ``rows`` is smaller, so per-block stores keep addressing whole slots.
        tag: Name fragment unique to this emitted body, and to this core where the
            two cores share a block. Buffer names must include it: shared_hbm
            allocations alias across cores.
        row_base: Token offset of ``rows`` within the block.
        is_dynamic: Whether ``index`` is a runtime tensor.
        is_half: Whether this is a token-half of a block shared with the other core.
        next_index: The next block this core will own in the static loop, else None.
            Lets a runner prefetch. Always None in the dynamic region, whose body is
            traced once.
        discard_output: Whether the other core stores this block's output: this core
            runs it only to keep the cores' dynamic loops in step.
        static_ordinal: Position of this block in the unrolled static loop, else None
            for a loop body. Trace-time state (a weight cache, the first block's
            gradient initialization) must key on this rather than ``is_dynamic``: with
            a token offset the static blocks are runtime-indexed too.
    """

    index: Any
    rows: int
    block_size: int
    tag: str
    row_base: int = 0
    is_dynamic: bool = False
    is_half: bool = False
    next_index: Optional[int] = None
    static_ordinal: Optional[int] = None
    discard_output: bool = False


def resolve_blocks(
    n_blocks: int,
    block_size: int,
    num_static_block: Optional[int] = None,
    has_dynamic: bool = False,
    sharding: BlockSharding = BlockSharding.SHARD_ON_BLOCK,
) -> BlockSchedule:
    """Resolve the static/dynamic block split.

    Args:
        n_blocks: Total block slots (``N``).
        block_size: Tokens per block.
        num_static_block: Requested static prefix length. None auto-picks
            ``n_blocks - LNC_CORES``. Clamped to
            ``[min(LNC_CORES, n_blocks), n_blocks]`` so a short schedule never
            addresses a nonexistent block; its parity is free, since an odd prefix
            half-splits its last block.
        has_dynamic: False (no valid-token count) makes the whole range static.
        sharding: Kernel sharding mode.

    Under SHARD_ON_BLOCK, a block halves across the cores when it is an even number
    of tiles (:func:`can_split_block`, which also sets the tail sizes, so the two
    always agree). An odd static count then halves its last block, with or without
    a dynamic tail, so neither core runs a whole extra block.

    Returns:
        BlockSchedule: the resolved split.
    """
    can_split_halves = sharding == BlockSharding.SHARD_ON_BLOCK and can_split_block(block_size)

    if has_dynamic:
        kernel_assert(
            block_size > 0 and block_size % _TILE_ROWS == 0,
            f"block_size must be a positive multiple of {_TILE_ROWS}, got {block_size}",
        )
        min_static = min(LNC_CORES, n_blocks)
        requested_static = n_blocks - LNC_CORES if num_static_block is None else num_static_block
        n_static = max(min_static, min(requested_static, n_blocks))
    else:
        n_static = n_blocks

    return BlockSchedule(
        n_blocks=n_blocks,
        block_size=block_size,
        n_static=n_static,
        split_static_tail=can_split_halves and n_static % LNC_CORES != 0,
        can_split_halves=can_split_halves,
        # Both shardings use the same candidates, so the backward's shortened last
        # block reads exactly the checkpoint rows the forward's wrote.
        tail_sizes=tail_sizes_for(block_size) if has_dynamic else [],
        sharding=sharding,
    )


def first_block_for_offset(token_offset: int, block_size: int, n_buffer_blocks: int, n_window_blocks: int) -> int:
    """Host-side mirror of the kernel's first block for a token offset.

    The block holding ``token_offset``, clamped so the window, itself clamped to the
    ``n_buffer_blocks``-block buffer, stays inside it.
    """
    n_window_blocks = min(n_window_blocks, n_buffer_blocks)
    return min(max(token_offset, 0) // block_size, n_buffer_blocks - n_window_blocks)


def max_rows_below_offset(n_buffer_blocks: int, block_size: int, num_static_block: int, has_dynamic: bool) -> int:
    """Most rows a token-offset window runs below its offset, for any offset.

    ``resolve_base`` starts the window at the block holding the offset, under a block
    below it, unless that leaves the static prefix past the buffer end: then the base
    clamps to ``n_buffer_blocks - n_static``, up to the whole prefix below the offset.
    ``num_static_block`` and ``has_dynamic`` are the subkernel's, as in ``resolve_blocks``.
    """
    n_blocks = n_buffer_blocks if has_dynamic else min(num_static_block, n_buffer_blocks)
    n_static = resolve_blocks(n_blocks, block_size, num_static_block, has_dynamic=has_dynamic).n_static
    return min(n_buffer_blocks, max(1, n_static)) * block_size


class _BlockLoop:
    """Emits the static prefix and the runtime-length remainder.

    A class so the ``nl.fori_loop`` bodies are bound methods carrying the loop state
    rather than closures nested in the caller.
    """

    def __init__(
        self,
        schedule: BlockSchedule,
        num_valid_tokens: Optional[nl.NkiTensor],
        shard_id: int,
        sbm: SbufManager,
        runner,
    ):
        self.schedule = schedule
        self.num_valid_tokens = num_valid_tokens
        # Set by resolve_base() for a token offset: the runtime first block that
        # every block index is shifted by, and the offset's rows past it.
        self.base = None
        self.offset_past_base = None
        self.block_size = schedule.block_size
        self.half = schedule.block_size // LNC_CORES
        self.shard_id = shard_id
        self.sbm = sbm
        self.runner = runner
        self.shard_on_block = schedule.sharding == BlockSharding.SHARD_ON_BLOCK
        self.stride = LNC_CORES if self.shard_on_block else 1
        self.first_block = shard_id if self.shard_on_block else 0
        # SHARD_ON_BLOCK with halvable blocks splits the unpaired whole block and the
        # shortened last block across the cores instead of pairing them.
        self.split_last = self.shard_on_block and schedule.can_split_halves
        self.last_rows = 0
        self.last_tag = ""
        # Set by _plan().
        self.dyn_block_index = None
        self.n_full = None
        self.half_whole = None
        self.half_whole_block_index = None
        self.last_selectors = ()
        self.last_block_index = None

    def _tag(self, base: str) -> str:
        """Keep shard-on-free shared buffers on the same name."""
        return f"{base}{self.shard_id}" if self.shard_on_block else base

    def _scalar(self, name: str):
        return self.sbm.alloc_stack((1, 1), dtype=nl.int32, name=name, align=SBUF_QUADRANT_SIZE)

    def _divmod(self, value: nl.NkiTensor, divisor: int, max_quotient: int, name: str):
        """``value // divisor`` and ``value % divisor`` for ``0 <= value <= max_quotient * divisor``.

        A power-of-two divisor is an exact shift and mask. Otherwise this is binary
        long division by compare and subtract; its chained ops run on a float
        intermediate, so it requires ``max_quotient * divisor < 2**24``.
        """
        quotient = self._scalar(f"{name}_quotient")
        remainder = self._scalar(f"{name}_remainder")
        if divisor & (divisor - 1) == 0:
            nisa.tensor_scalar(dst=quotient, data=value, op0=nl.right_shift, operand0=divisor.bit_length() - 1)
            nisa.tensor_scalar(dst=remainder, data=value, op0=nl.bitwise_and, operand0=divisor - 1)
            return quotient, remainder
        kernel_assert(
            max(max_quotient, 1) * divisor < _FP32_EXACT_INT_LIMIT,
            f"{max_quotient} blocks of {divisor} rows exceed 2**24 rows, the exact range of the "
            f"dynamic block count for a block size that is not a power of two",
        )
        nisa.memset(quotient, value=0)
        nisa.tensor_scalar(dst=remainder, data=value, op0=nl.add, operand0=0)
        bit_value = self._scalar(f"{name}_bit")
        taken = self._scalar(f"{name}_taken")
        for bit in reversed(range(max(max_quotient, 1).bit_length())):
            chunk = divisor << bit
            nisa.tensor_scalar(
                dst=bit_value, data=remainder, op0=nl.greater_equal, operand0=chunk, op1=nl.multiply, operand1=1 << bit
            )
            nisa.tensor_scalar(dst=taken, data=bit_value, op0=nl.multiply, operand0=divisor)
            nisa.tensor_tensor(data1=remainder, data2=taken, op=nl.subtract, dst=remainder)
            nisa.tensor_tensor(data1=quotient, data2=bit_value, op=nl.add, dst=quotient)
        return quotient, remainder

    def _run(self, scope: str, ref: BlockRef) -> None:
        self.sbm.open_scope(name=scope)
        # Loads in a fori_loop body must fully write their buffers (see _load_block._zero_sbuf).
        # Key on static_ordinal: offset-shifted static blocks are runtime-indexed but unrolled.
        previous = set_in_dynamic_block_loop(ref.static_ordinal is None)
        self.runner.process_block(ref, self.runner.prep_inputs(ref))
        set_in_dynamic_block_loop(previous)
        self.sbm.close_scope()

    def resolve_base(self, token_offset: nl.NkiTensor, n_buffer_blocks: int) -> None:
        """First block of a window starting at ``token_offset``.

        The block holding the offset, clamped so the static prefix (the whole window
        without a dynamic tail) stays inside the ``n_buffer_blocks``-block buffer.
        ``max_rows_below_offset`` bounds how far below the offset that puts the window;
        keep the two in step.
        Also keeps the offset's rows past the base block's first row, which the dynamic
        count adds. Shard-independent, like every loop bound.
        """
        offset = self._scalar("dynblk_offset")
        nisa.dma_copy(dst=offset, src=token_offset.reshape((1, 1)))
        nisa.tensor_scalar(dst=offset, data=offset, op0=nl.maximum, operand0=0)
        if self.block_size & (self.block_size - 1):
            # Long division needs the offset within the buffer; a later offset still
            # yields the last window start below.
            nisa.tensor_scalar(dst=offset, data=offset, op0=nl.minimum, operand0=n_buffer_blocks * self.block_size)
        self.base, _ = self._divmod(offset, self.block_size, n_buffer_blocks, "dynblk_base")
        nisa.tensor_scalar(
            dst=self.base, data=self.base, op0=nl.minimum, operand0=n_buffer_blocks - self.schedule.n_static
        )
        base_row = self._scalar("dynblk_base_row")
        nisa.tensor_scalar(dst=base_row, data=self.base, op0=nl.multiply, operand0=self.block_size)
        self.offset_past_base = self._scalar("dynblk_offset_past_base")
        nisa.tensor_tensor(data1=offset, data2=base_row, op=nl.subtract, dst=self.offset_past_base)

    def _static_index(self, block_idx: int):
        """``block_idx`` itself, or ``base + block_idx`` as a runtime index."""
        if self.base is None:
            return block_idx
        index = self._scalar(f"dynblk_static{block_idx}_{self.shard_id}")
        nisa.tensor_scalar(dst=index, data=self.base, op0=nl.add, operand0=block_idx)
        return index

    def run_static_prefix(self) -> None:
        """Whole blocks this core owns, then its half of an odd leftover."""
        shifted = self.base is not None
        for block_idx in range(self.first_block, self.schedule.static_whole, self.stride):
            next_index = block_idx + self.stride
            self._run(
                f"Block {block_idx}",
                BlockRef(
                    index=self._static_index(block_idx),
                    rows=self.block_size,
                    block_size=self.block_size,
                    tag=f"{block_idx}",
                    is_dynamic=shifted,
                    next_index=next_index if next_index < self.schedule.static_whole and not shifted else None,
                    static_ordinal=block_idx,
                ),
            )

        if self.schedule.split_static_tail:
            tail_idx = self.schedule.n_static - 1
            self._run(
                f"BlockHalf {tail_idx}_{self.shard_id}",
                BlockRef(
                    index=self._static_index(tail_idx),
                    rows=self.half,
                    block_size=self.block_size,
                    tag=f"{tail_idx}h{self.shard_id}",
                    row_base=self.shard_id * self.half,
                    is_dynamic=shifted,
                    is_half=True,
                    static_ordinal=tail_idx,
                ),
            )

    def _plan(self):
        """Derive the trip counts from the valid token count ``V``.

        ``V`` past the static prefix fills ``n_whole`` whole blocks and leaves ``rem``
        rows, ``0 <= rem < block_size``, which run as one shortened last block of the
        smallest :func:`tail_sizes_for` size that holds them.

        SHARD_ON_BLOCK pairs whole blocks across the cores. With halvable blocks, an
        unpaired whole block and then the shortened block are each split across both
        cores. Otherwise only an unpaired last block is shortened, and both cores run it
        in full, keeping their loop trip counts equal (unequal ones hung on trn3); core 1
        drops its output (``BlockRef.discard_output``), which routed blocks would add
        twice. A paired one runs alongside a whole block, so its core is not the
        bottleneck either way. SHARD_ON_FREE runs every block on both cores: the whole
        blocks, then the shortened one.

        Sets ``self.n_full``, ``self.half_whole``, ``self.half_whole_block_index``,
        ``self.last_selectors`` and ``self.last_block_index`` -- all shard-independent (1, 1)
        int32 SBUF tensors.
        """
        block_size = self.block_size
        n_static = self.schedule.n_static

        valid = self._scalar("dynblk_valid")
        nisa.dma_copy(dst=valid, src=self.num_valid_tokens.reshape((1, 1)))
        if self.base is not None:
            # The count starts at the token offset; the blocks start at the base block.
            nisa.tensor_tensor(data1=valid, data2=self.offset_past_base, op=nl.add, dst=valid)

        # Valid tokens the dynamic region owns, i.e. past the static prefix.
        v_dyn_unbounded = self._scalar("dynblk_v_dyn_unbounded")
        nisa.tensor_scalar(
            dst=v_dyn_unbounded,
            data=valid,
            op0=nl.subtract,
            operand0=n_static * block_size,
            op1=nl.maximum,
            operand1=0,
        )
        v_dyn = self._scalar("dynblk_v_dyn")
        nisa.tensor_scalar(
            dst=v_dyn,
            data=v_dyn_unbounded,
            op0=nl.minimum,
            operand0=self.schedule.n_dynamic * block_size,
        )
        if self.base is not None:
            # The rows the buffer has past the static prefix, from the base block.
            room = self._scalar("dynblk_room")
            nisa.tensor_scalar(
                dst=room,
                data=self.base,
                op0=nl.multiply,
                operand0=-block_size,
                op1=nl.add,
                operand1=self.schedule.n_dynamic * block_size,
            )
            nisa.tensor_tensor(data1=v_dyn, data2=room, op=nl.minimum, dst=v_dyn)
        n_whole, rem = self._divmod(v_dyn, block_size, self.schedule.n_dynamic, "dynblk_split")

        # Whole blocks this core runs in the strided loop, and the real rows of the
        # shortened last block, gated by ``shorten`` where that block can be skipped.
        n_full = self._scalar("dynblk_full")
        shorten = None
        if self.split_last:
            # n_whole // LNC_CORES pairs and n_whole % LNC_CORES unpaired, by shift and mask.
            nisa.tensor_scalar(dst=n_full, data=n_whole, op0=nl.right_shift, operand0=LNC_CORES.bit_length() - 1)
            self.half_whole = self._scalar("dynblk_half_whole")
            nisa.tensor_scalar(dst=self.half_whole, data=n_whole, op0=nl.bitwise_and, operand0=LNC_CORES - 1)
            # With no unpaired whole block this is an in-bounds index no loop uses.
            nisa.tensor_scalar(dst=self.half_whole_block_index, data=n_whole, op0=nl.add, operand0=n_static - 1)
            self._shift_by_base(self.half_whole_block_index)
            last_idx = n_whole
            rows_needed = rem
        elif self.shard_on_block:
            # Occupied blocks, the shortened one included.
            has_rem = self._scalar("dynblk_has_rem")
            nisa.tensor_scalar(dst=has_rem, data=rem, op0=nl.greater, operand0=0)
            n_active = self._scalar("dynblk_active")
            nisa.tensor_tensor(data1=n_whole, data2=has_rem, op=nl.add, dst=n_active)
            nisa.tensor_scalar(dst=n_full, data=n_active, op0=nl.right_shift, operand0=LNC_CORES.bit_length() - 1)
            shorten = self._scalar("dynblk_shorten")
            nisa.tensor_scalar(dst=shorten, data=n_active, op0=nl.bitwise_and, operand0=LNC_CORES - 1)
            # Real tokens in that last block, in [1, block_size].
            preceding = self._scalar("dynblk_preceding")
            nisa.tensor_scalar(
                dst=preceding, data=n_active, op0=nl.subtract, operand0=1, op1=nl.multiply, operand1=block_size
            )
            rows_needed = self._scalar("dynblk_rows_needed")
            nisa.tensor_tensor(data1=v_dyn, data2=preceding, op=nl.subtract, dst=rows_needed)
            last_idx = self._scalar("dynblk_last_rel")
            nisa.tensor_scalar(dst=last_idx, data=n_active, op0=nl.subtract, operand0=1)
        else:
            nisa.tensor_scalar(dst=n_full, data=n_whole, op0=nl.add, operand0=0)
            last_idx = n_whole
            rows_needed = rem

        # Without a last block this is an in-bounds index no selector uses.
        nisa.tensor_scalar(dst=self.last_block_index, data=last_idx, op0=nl.add, operand0=n_static)
        self._shift_by_base(self.last_block_index)
        nisa.tensor_scalar(
            dst=self.last_block_index, data=self.last_block_index, op0=nl.minimum, operand0=self.schedule.n_blocks - 1
        )

        # Size k is selected iff rows_needed > bound[k] and rows_needed <= bound[k+1].
        # Since rows_needed > bound[k+1] implies rows_needed > bound[k], that difference
        # of two `greater` results is the 0/1 selector; rows_needed == 0 selects none.
        bounds = [0] + list(self.schedule.tail_sizes)
        greater = []
        for bound in bounds:
            flag = self._scalar(f"dynblk_gt{bound}")
            nisa.tensor_scalar(dst=flag, data=rows_needed, op0=nl.greater, operand0=bound)
            greater.append(flag)
        selectors = []
        for idx in range(len(self.schedule.tail_sizes)):
            sel = self._scalar(f"dynblk_sel{idx}")
            nisa.tensor_tensor(data1=greater[idx], data2=greater[idx + 1], op=nl.subtract, dst=sel)
            if shorten is not None:
                nisa.tensor_tensor(data1=sel, data2=shorten, op=nl.multiply, dst=sel)
            selectors.append(sel)
        self.n_full = n_full
        self.last_selectors = selectors

    def _shift_by_base(self, index: nl.NkiTensor) -> None:
        """Add the token offset's base block to a runtime block index, if there is one."""
        if self.base is not None:
            nisa.tensor_tensor(data1=index, data2=self.base, op=nl.add, dst=index)

    def _full_iteration(self, _i):
        self._run(
            f"DynBlock {self.shard_id}",
            BlockRef(
                index=self.dyn_block_index,
                rows=self.block_size,
                block_size=self.block_size,
                tag=self._tag("dyn"),
                is_dynamic=True,
            ),
        )
        nisa.tensor_scalar(dst=self.dyn_block_index, data=self.dyn_block_index, op0=nl.add, operand0=self.stride)

    def _half_whole_iteration(self, _i):
        """The unpaired last whole block, split across the cores."""
        self._run(
            f"DynBlockHalf {self.shard_id}",
            BlockRef(
                index=self.half_whole_block_index,
                rows=self.half,
                block_size=self.block_size,
                tag=self._tag("dynhalf"),
                row_base=self.shard_id * self.half,
                is_dynamic=True,
                is_half=True,
            ),
        )

    def _last_block_iteration(self, _i):
        """The shortened last block, at the size selected for this body."""
        self._run(
            f"DynBlockLast {self.last_tag}",
            BlockRef(
                index=self.last_block_index,
                rows=self.last_rows,
                block_size=self.block_size,
                tag=self.last_tag,
                row_base=self.shard_id * self.last_rows if self.split_last else 0,
                is_dynamic=True,
                is_half=self.split_last,
                # An unsplit last block on SHARD_ON_BLOCK is core 0's; core 1 runs it too.
                discard_output=self.shard_on_block and not self.split_last and self.shard_id != 0,
            ),
        )

    def run_dynamic(self) -> None:
        # Loop-carried values must outlive the setup scope.
        self.dyn_block_index = self._scalar("dynblk_idx")
        self.last_block_index = self._scalar("dynblk_last_idx")
        if self.split_last:
            self.half_whole_block_index = self._scalar("dynblk_half_whole_idx")
        self.sbm.open_scope(name="DynBlockSetup")
        self._plan()
        n_full_reg = nisa.register_alloc()
        nisa.register_load(n_full_reg, self.n_full)
        half_whole_reg = None
        if self.split_last:
            half_whole_reg = nisa.register_alloc()
            nisa.register_load(half_whole_reg, self.half_whole)
        last_regs = []
        for sel in self.last_selectors:
            reg = nisa.register_alloc()
            nisa.register_load(reg, sel)
            last_regs.append(reg)
        self.sbm.close_scope()

        nisa.memset(self.dyn_block_index, value=self.schedule.n_static + self.first_block)
        self._shift_by_base(self.dyn_block_index)
        nl.fori_loop(0, n_full_reg, self._full_iteration)
        # A fori_loop over a 0/1 bound is the run-once-or-skip construct: NKI has no
        # data-dependent branch.
        if self.split_last:
            nl.fori_loop(0, half_whole_reg, self._half_whole_iteration)

        # One body per candidate size, at most one selector ever 1.
        for size, reg in zip(self.schedule.tail_sizes, last_regs):
            self.last_rows = size // LNC_CORES if self.split_last else size
            self.last_tag = self._tag(f"dynlast{size}_")
            nl.fori_loop(0, reg, self._last_block_iteration)


def run_with_dyn_blocks(
    schedule: BlockSchedule,
    num_valid_tokens: Optional[nl.NkiTensor],
    shard_id: int,
    sbm: SbufManager,
    runner,
    token_offset: Optional[nl.NkiTensor] = None,
    n_buffer_blocks: Optional[int] = None,
) -> None:
    """Run every block that holds real tokens, across the two cores.

    Args:
        schedule: From :func:`resolve_blocks`.
        num_valid_tokens: int32 HBM tensor holding the number of leading rows that
            hold real tokens. Unused when ``schedule.n_dynamic == 0``.
        shard_id: This core's index.
        sbm: Active SBUF manager.
        runner: Supplies ``prep_inputs(ref)``, ``process_block(ref, inputs)`` and
            ``flush()``, which traces the work ``process_block`` deferred from static
            blocks (software pipelining); dynamic blocks defer nothing.
        token_offset: Optional (1,) int32 HBM tensor. Every block is then shifted at
            runtime to start at the block holding this row. Without a dynamic tail the
            schedule is a fully static window of ``schedule.n_blocks`` blocks. With one,
            ``num_valid_tokens`` counts the rows from this row, and the dynamic blocks
            follow the static prefix as far as those rows reach, within the buffer.
        n_buffer_blocks: Blocks in the buffer the blocks move in; required with
            ``token_offset``.
    """
    loop = _BlockLoop(schedule, num_valid_tokens, shard_id, sbm, runner)
    if token_offset is not None:
        kernel_assert(n_buffer_blocks is not None, "token_offset requires n_buffer_blocks")
        kernel_assert(
            schedule.n_dynamic == 0 or schedule.n_blocks == n_buffer_blocks,
            f"token_offset with a dynamic tail schedules the whole buffer: n_dynamic={schedule.n_dynamic} "
            f"needs n_blocks={schedule.n_blocks} == n_buffer_blocks={n_buffer_blocks}",
        )
        loop.resolve_base(token_offset, n_buffer_blocks)
    loop.run_static_prefix()
    # Before the dynamic loop: its body is traced once, so deferred work traced there would
    # run once per iteration, or never.
    runner.flush()
    if schedule.n_dynamic > 0:
        loop.run_dynamic()
