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

"""Helpers for running the MXFP8 MoE kernels over several experts packed back to back.

``blockwise_mm_fwd_mxfp8`` / ``blockwise_mm_bwd_mxfp8`` given a ``token_offset`` with one
start row per expert run their one-call subkernel once per expert, each over its own
window, through :func:`run_expert_windows`.
"""

from typing import Any, Callable, Optional

import nki.isa as nisa
import nki.language as nl

from ...core.utils.allocator import SbufManager, num_elts
from ...core.utils.kernel_assert import kernel_assert
from ...core.utils.kernel_helpers import div_ceil, get_lnc_shard, get_program_sharding_info
from ..mxfp_utils.mxfp8_utils._common_utils import create_and_set_active_sbm, get_active_sbm, with_active_sbm
from ..mxfp_utils.mxfp8_utils._dyn_blocks import max_rows_below_offset
from .config_helpers import ExecutionMode

# SBUF partitions per tile: the row tiles of the window copies and gradient views below.
_P_MAX = nl.tile_size.pmax


def validate_expert_windows(
    expert_affinities_masked: nl.NkiTensor,
    gate_up_proj_weight: nl.NkiTensor,
    down_proj_weight: nl.NkiTensor,
    token_offset: nl.NkiTensor,
    T: int,
    execution_mode: ExecutionMode,
    num_valid_tokens: Optional[nl.NkiTensor] = None,
    bias: bool = False,
    num_static_block: Optional[int] = None,
):
    """Check the per-expert inputs the one-call subkernel does not see whole, before any
    of them is used."""
    num_experts = token_offset.shape[0]
    kernel_assert(
        not bias,
        f"several experts' windows (token_offset of {num_experts} entries) run DENSE_MOE, which has no bias; "
        "got config.bias=True",
    )
    kernel_assert(
        num_static_block != None and num_static_block >= 1,
        f"token_offset needs config.num_static_block, the window length in blocks, >= 1; got {num_static_block}",
    )
    if num_valid_tokens != None:
        kernel_assert(
            tuple(num_valid_tokens.shape) == (num_experts,) and num_valid_tokens.dtype == nl.int32,
            f"num_valid_tokens must be [E={num_experts}] int32 with one token_offset entry per expert, "
            f"got {tuple(num_valid_tokens.shape)} {num_valid_tokens.dtype}",
        )
    kernel_assert(
        execution_mode == ExecutionMode.DENSE_MOE,
        f"several experts' windows (token_offset of {num_experts} entries) require DENSE_MOE, got {execution_mode}",
    )
    kernel_assert(
        token_offset.dtype == nl.int32 and len(token_offset.shape) == 1,
        f"token_offset must be [E] int32, got {tuple(token_offset.shape)} {token_offset.dtype}",
    )
    for name, tensor in (("gate_up_proj_weight", gate_up_proj_weight), ("down_proj_weight", down_proj_weight)):
        kernel_assert(
            tensor.shape[0] == num_experts,
            f"{name} must have one expert per token_offset entry ({num_experts}), got shape {tuple(tensor.shape)}",
        )
    kernel_assert(
        tuple(expert_affinities_masked.shape) == (num_experts, T, 1),
        f"expert_affinities_masked shape {tuple(expert_affinities_masked.shape)} must be "
        f"[E={num_experts}, T={T}, 1] with one token_offset entry per expert",
    )


def expert_entry(tensor: nl.NkiTensor, expert_idx: int) -> nl.NkiTensor:
    """Expert ``expert_idx`` of an [E, ...] tensor as a [1, ...] view, or None for None."""
    return None if tensor == None else tensor[expert_idx : expert_idx + 1]


def expert_view(tensor: nl.NkiTensor, expert_idx: int) -> nl.NkiTensor:
    """Expert ``expert_idx`` of an [E, ...] tensor the kernel reads by expert, or None for None."""
    return None if tensor == None else tensor[expert_idx]


def window_leading_rows(T: int, block_size: int, num_static_block: int, has_dynamic: bool) -> int:
    """Most rows an expert's call writes below its start row (``max_rows_below_offset``,
    next to the base clamp it follows)."""
    return max_rows_below_offset(T // block_size, block_size, num_static_block, has_dynamic)


class ExpertStack:
    """An [E, ...] output the experts' calls write in place: the caller's buffer, or one
    allocated at the first call. ``slot(e)`` hands expert e's call its part."""

    def __init__(self, name: str, num_experts: int, tensor: Optional[nl.NkiTensor] = None):
        self.name = name
        self.num_experts = num_experts
        self.tensor = tensor

    def slot(self, expert_idx: int, keeps_expert_axis: bool = False) -> "ExpertSlot":
        return ExpertSlot(self, expert_idx, keeps_expert_axis)


class ExpertSlot:
    """One expert's part of an ``ExpertStack``. A subkernel calls ``take(shape, dtype)``
    where it would allocate that output: a ``[1, ...]`` view with ``keeps_expert_axis``
    (weight gradients), else ``[...]`` (per-row outputs)."""

    def __init__(self, stack: ExpertStack, expert_idx: int, keeps_expert_axis: bool):
        self.stack = stack
        self.expert_idx = expert_idx
        self.keeps_expert_axis = keeps_expert_axis

    def take(self, shape: tuple, dtype: nl.DType) -> nl.NkiTensor:
        stack = self.stack
        expected = (stack.num_experts,) + (tuple(shape[1:]) if self.keeps_expert_axis else tuple(shape))
        if stack.tensor == None:
            stack.tensor = nl.ndarray(expected, dtype=dtype, buffer=nl.shared_hbm)
        kernel_assert(
            tuple(stack.tensor.shape) == expected and stack.tensor.dtype == dtype,
            f"{stack.name} must be {expected} {dtype} with {stack.num_experts} experts' windows, "
            f"got {tuple(stack.tensor.shape)} {stack.tensor.dtype}",
        )
        if self.keeps_expert_axis:
            return stack.tensor[self.expert_idx : self.expert_idx + 1]
        return stack.tensor[self.expert_idx]


@with_active_sbm
def run_expert_windows(
    one_call: Callable[..., Any],
    expert_kwargs: Callable[[int], dict],
    token_offset: nl.NkiTensor,
    shared: tuple = (),
    leading_rows: int = 0,
    after_each: Optional[Callable[[int, Any], None]] = None,
):
    """Run ``one_call(**expert_kwargs(e))`` for each expert e of ``token_offset``.

    Each call runs under its own buffer-name prefix, so the calls' tensor names stay
    unique. ``shared`` holds the [T, H] outputs every call writes its window's rows into.
    A window can start up to ``leading_rows`` rows below its expert's start row, where
    the call writes zeros over earlier experts' rows (``token_offset`` ascends): those
    rows are saved before the call and put back after. ``after_each(e, outputs)`` runs
    after expert e's call.
    """
    if get_active_sbm() == None:
        create_and_set_active_sbm()
    sbm = get_active_sbm()
    prefix = sbm.get_name_prefix()
    saved = []
    if leading_rows > 0:
        for tensor_idx in range(len(shared)):
            saved.append(
                sbm.alloc(
                    (leading_rows, shared[tensor_idx].shape[1]),
                    dtype=shared[tensor_idx].dtype,
                    buffer=nl.shared_hbm,
                    name=f"expert_window_saved{tensor_idx}",
                )
            )
    for expert_idx in range(token_offset.shape[0]):
        keep_below = expert_idx > 0 and len(saved) > 0
        if keep_below:
            for tensor_idx in range(len(shared)):
                _rows_below_start(shared[tensor_idx], saved[tensor_idx], token_offset, expert_idx, restore=False)
                nisa.core_barrier(saved[tensor_idx], (0, 1))
                # The barrier on ``saved`` orders only ``saved``: both cores must also finish
                # reading these rows of ``shared`` before either core's call overwrites them.
                nisa.core_barrier(shared[tensor_idx], (0, 1))
        sbm.set_name_prefix(f"{prefix}expert{expert_idx}_")
        outputs = one_call(**expert_kwargs(expert_idx))
        sbm.set_name_prefix(prefix)
        for tensor_idx in range(len(shared)):
            nisa.core_barrier(shared[tensor_idx], (0, 1))
            if keep_below:
                _rows_below_start(shared[tensor_idx], saved[tensor_idx], token_offset, expert_idx, restore=True)
                nisa.core_barrier(shared[tensor_idx], (0, 1))
        if after_each != None:
            after_each(expert_idx, outputs)


def _rows_below_start(
    tensor: nl.NkiTensor, saved: nl.NkiTensor, token_offset: nl.NkiTensor, expert_idx: int, restore: bool
):
    """Copy the ``W = saved.shape[0]`` rows of [T, H] ``tensor`` just below expert
    ``expert_idx``'s start row into ``saved``, or back with ``restore``. The rows go
    through indirect DMAs, so rows below 0 drop out; each core moves every other tile.

    shortcut: always W rows, though only a clamped window reaches W below its start (an
    unclamped one, under a block); compute the exact start if the copy shows in profiles.
    """
    _, num_shards, shard_id = get_program_sharding_info()
    T, H = tensor.shape
    W = saved.shape[0]
    num_tiles = div_ceil(W, _P_MAX)
    sbm = get_active_sbm()
    sbm.open_scope(name="expert_window_rows")
    # rows[p, j] = min(start row, T) - W + j * _P_MAX + p, in float32 (exact below 2**24),
    # which the tile-operand add needs.
    start_row = sbm.alloc_stack((_P_MAX, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=start_row, src=token_offset.ap(pattern=[[0, _P_MAX], [1, 1]], offset=expert_idx))
    first_row = sbm.alloc_stack((_P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=first_row, src=start_row)
    nisa.tensor_scalar(dst=first_row, data=first_row, op0=nl.minimum, operand0=float(T))
    nisa.tensor_scalar(dst=first_row, data=first_row, op0=nl.subtract, operand0=float(W))
    rows_f32 = sbm.alloc_stack((_P_MAX, num_tiles), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(dst=rows_f32, pattern=[[_P_MAX, num_tiles]], offset=0, channel_multiplier=1)
    nisa.tensor_scalar(dst=rows_f32, data=rows_f32, op0=nl.add, operand0=first_row)
    rows = sbm.alloc_stack((_P_MAX, num_tiles), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=rows, src=rows_f32)
    tile = sbm.alloc_stack((_P_MAX, H), dtype=tensor.dtype, buffer=nl.sbuf)
    for tile_idx in range(shard_id, num_tiles, num_shards):
        row_start = tile_idx * _P_MAX
        count = min(_P_MAX, W - row_start)
        indexed = tensor.ap(
            pattern=[[H, count], [1, H]],
            offset=0,
            vector_offset=rows[0:count, tile_idx : tile_idx + 1],
            indirect_dim=0,
        )
        if restore:
            nisa.dma_copy(dst=tile[0:count, 0:H], src=saved[row_start : row_start + count, 0:H])
            nisa.dma_copy(dst=indexed, src=tile[0:count, 0:H], oob_mode=nisa.oob_mode.skip)
        else:
            nisa.dma_copy(dst=tile[0:count, 0:H], src=indexed, oob_mode=nisa.oob_mode.skip)
            nisa.dma_copy(dst=saved[row_start : row_start + count, 0:H], src=tile[0:count, 0:H])
    sbm.close_scope()


@with_active_sbm
def zero_fill(tensor: nl.NkiTensor):
    """Zero an HBM tensor whose element count is a multiple of 128, each core its half."""
    if get_active_sbm() == None:
        create_and_set_active_sbm()
    count = num_elts(tensor.shape)
    cols, leftover = divmod(count, _P_MAX)
    kernel_assert(leftover == 0, f"{count} elements must be a multiple of {_P_MAX}")
    col_count, col_start = get_lnc_shard(cols)
    if col_count > 0:
        sbm = get_active_sbm()
        sbm.open_scope(name="zero_fill")
        zeros = sbm.alloc_stack((_P_MAX, col_count), dtype=tensor.dtype, buffer=nl.sbuf)
        nisa.memset(zeros, value=0)
        nisa.dma_copy(dst=tensor.reshape((_P_MAX, cols))[:, col_start : col_start + col_count], src=zeros)
        sbm.close_scope()
    nisa.core_barrier(tensor, (0, 1))


def keep_owned_rows(grad: nl.NkiTensor, token_offset: nl.NkiTensor, num_valid_tokens: nl.NkiTensor, expert_idx: int):
    """Zero, in place, the rows of expert ``expert_idx``'s [T, 1] gradient it does not own:
    it owns ``[token_offset[e], token_offset[e] + num_valid_tokens[e])``, or, without counts,
    the rows up to the next expert's start (the buffer end for the last). Ownership comes
    from the rows, not the affinities, so an owned row with a zero router score keeps its
    gradient. A predicated copy, so whatever else the call left (possibly NaN) never gets
    through. One DMA each way per core: T / 128 rows to a partition."""
    T = grad.shape[0]
    cols, leftover = divmod(T, _P_MAX)
    kernel_assert(leftover == 0, f"rows {T} must be a multiple of {_P_MAX}")
    col_count, col_start = get_lnc_shard(cols)
    nisa.core_barrier(grad, (0, 1))
    if col_count > 0:
        sbm = get_active_sbm()
        sbm.open_scope(name="keep_owned_rows")
        # rows[p, c] = p * cols + col_start + c, the row the [_P_MAX, cols] view puts there;
        # float32 is exact below 2**24.
        rows = sbm.alloc_stack((_P_MAX, col_count), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=rows, pattern=[[1, col_count]], offset=col_start, channel_multiplier=cols)
        start = _broadcast_entry(token_offset, expert_idx, sbm)
        if num_valid_tokens != None:
            end = _broadcast_entry(num_valid_tokens, expert_idx, sbm)
            nisa.tensor_tensor(data1=end, data2=start, op=nl.add, dst=end)
        elif expert_idx + 1 < token_offset.shape[0]:
            end = _broadcast_entry(token_offset, expert_idx + 1, sbm)
        else:
            end = sbm.alloc_stack((_P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(end, value=float(T))
        owned_f32 = sbm.alloc_stack((_P_MAX, col_count), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=owned_f32, data=rows, op0=nl.greater_equal, operand0=start)
        below_end = sbm.alloc_stack((_P_MAX, col_count), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=below_end, data=rows, op0=nl.less, operand0=end)
        nisa.tensor_tensor(data1=owned_f32, data2=below_end, op=nl.multiply, dst=owned_f32)
        owned = sbm.alloc_stack((_P_MAX, col_count), dtype=nl.uint8, buffer=nl.sbuf)
        nisa.tensor_copy(dst=owned, src=owned_f32)
        view = grad.reshape((_P_MAX, cols))[:, col_start : col_start + col_count]
        values = sbm.alloc_stack((_P_MAX, col_count), dtype=grad.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=values, src=view)
        kept = sbm.alloc_stack((_P_MAX, col_count), dtype=grad.dtype, buffer=nl.sbuf)
        nisa.memset(kept, value=0)
        nisa.tensor_copy_predicated(dst=kept, src=values, predicate=owned)
        nisa.dma_copy(dst=view, src=kept)
        sbm.close_scope()
    nisa.core_barrier(grad, (0, 1))


def _broadcast_entry(tensor: nl.NkiTensor, index: int, sbm: SbufManager) -> nl.NkiTensor:
    """Entry ``index`` of an [E] int32 HBM tensor on every partition, as float32 [_P_MAX, 1]."""
    entry = sbm.alloc_stack((_P_MAX, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=entry, src=tensor.ap(pattern=[[0, _P_MAX], [1, 1]], offset=index))
    entry_f32 = sbm.alloc_stack((_P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=entry_f32, src=entry)
    return entry_f32
