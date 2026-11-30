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

"""Packed one-expert BWMM backward, paired with experimental.moe.forward.bwmm_shard_on_I_packed.

Packed: the rows of one expert are stored contiguously from row 0, with a runtime count of valid
rows per block. Only the blocks that hold valid rows run, without token-position or
block-to-expert tables, and each row's gradient is written once. The step functions below are the
blockwise backward's, specialized to direct packed addressing; the gradient initialization,
blocking parameters and option types are reused from ``bwmm_bwd_dropless`` and
``moe_bwd_parameters``.
"""

from typing import Any

import nki
import nki.isa as nisa
import nki.language as nl
from nki.isa.constants import dge_mode

from ....core.utils.allocator import SbufManager, sizeinbytes
from ....core.utils.common_types import ActFnType
from ....core.utils.kernel_assert import kernel_assert
from ....core.utils.kernel_helpers import (
    NUM_HW_PSUM_BANKS,
    PSUM_BANK_SIZE,
    apply_activation,
    apply_activation_dx,
    div_ceil,
    get_program_sharding_info,
)
from ....core.utils.logging import get_logger
from ....core.utils.stream_shuffle_broadcast import stream_shuffle_broadcast
from ....core.utils.tiled_range import TiledRange
from ..forward.bwmm_shard_on_I_packed import packed_block_rows
from .bwmm_bwd_dropless import MAX_AVAILABLE_SBUF_SIZE
from .moe_bwd_parameters import ClampLimits, MOEBwdDroplessBlockingParams

# Default blocks per weight-gradient group. Each group reads and writes the expert's fp32
# weight-gradient accumulators once, instead of once per block.
PACKED_GROUP_BLOCKS = 8


class PackedBwdInputs(nl.NKIObject):
    """Tensors and options of one packed backward call."""

    hidden_states: Any
    expert_affinities_masked: Any
    gate_up_proj_weight: Any
    down_proj_weight: Any
    gate_up_proj_act_checkpoint_T: Any
    down_proj_act_checkpoint: Any
    output_hidden_states_grad: Any
    packed_valid_token_count: Any
    packed_active_block_count: Any
    packed_block_expert: Any
    packed_block_row_start: Any
    hidden_states_grad: Any
    expert_affinities_masked_grad: Any
    gate_up_proj_weight_grad: Any
    down_proj_weight_grad: Any
    block_size: int
    N: int
    activation_type: Any
    skip_gate_proj: bool
    compute_dtype: Any
    clamp_limits: Any
    blocking_params: Any
    group_blocks: int
    gate_up_proj_weight_grad_out: Any
    down_proj_weight_grad_out: Any
    gate_and_up_proj_bias_grad: Any
    down_proj_bias_grad: Any


@nki.jit
def blockwise_mm_bwd_packed(
    hidden_states: nl.NkiTensor,
    expert_affinities: nl.NkiTensor,
    gate_up_proj_weight: nl.NkiTensor,
    down_proj_weight: nl.NkiTensor,
    gate_up_proj_act_checkpoint_T: nl.NkiTensor,
    down_proj_act_checkpoint: nl.NkiTensor,
    output_hidden_states_grad: nl.NkiTensor,
    packed_valid_token_count: nl.NkiTensor,
    packed_active_block_count: nl.NkiTensor,
    block_size: int,
    activation_type: ActFnType = ActFnType.SiLU,
    skip_gate_proj: bool = False,
    compute_dtype: nki.dtype = nl.bfloat16,
    accumulation_dtype: nki.dtype = None,
    clamp_limits: ClampLimits = None,
    blocking_params: MOEBwdDroplessBlockingParams = None,
    hidden_states_grad_out: nl.NkiTensor = None,
    expert_affinities_grad_out: nl.NkiTensor = None,
    packed_block_expert: nl.NkiTensor = None,
    packed_block_row_start: nl.NkiTensor = None,
    packed_group_blocks: int = None,
    gate_up_proj_weight_grad_out: nl.NkiTensor = None,
    down_proj_weight_grad_out: nl.NkiTensor = None,
    bias_grad: bool = False,
    gate_and_up_proj_bias_grad_out: nl.NkiTensor = None,
    down_proj_bias_grad_out: nl.NkiTensor = None,
    *,
    name_prefix: str = "",
) -> tuple:
    """
    Backward of blockwise_mm_shard_on_I_packed over the packed rows of one or more experts.

    Dimensions:
        T: Packed row capacity
        H: Hidden dimension size
        B: Rows per block
        N: Number of blocks: T / B with one expert, else the length of the block tables
        E: Number of experts
        I_TP: Intermediate size / tensor-parallel degree

    Args:
        hidden_states (nl.NkiTensor): [T, H], Packed forward input rows.
        expert_affinities (nl.NkiTensor): [T, 1], Affinity per row, applied after the down projection,
            or None for an affinity of one on every row, as in the forward. Without affinities there
            is no affinity gradient: it is neither computed nor returned.
        gate_up_proj_weight (nl.NkiTensor): [E, H, 2, I_TP], Gate and up projection weights.
        down_proj_weight (nl.NkiTensor): [E, I_TP, H], Down projection weights.
        gate_up_proj_act_checkpoint_T (nl.NkiTensor): [N, 2, I_TP, B], Forward gate/up checkpoint.
        down_proj_act_checkpoint (nl.NkiTensor): [N, B, H], Forward down projection before the affinity,
            read only for the affinity gradient: None (or unread) without affinities.
        output_hidden_states_grad (nl.NkiTensor): [T, H], Gradient of the forward output.
        packed_valid_token_count (nl.NkiTensor): [N, 1] int32, Valid rows of each block.
        packed_active_block_count (nl.NkiTensor): [1, 1] int32, Number of leading blocks with valid
            rows. Only these blocks run.
        block_size (int): B, a multiple of 256.
        activation_type (ActFnType): SiLU or Swish with a gate projection, or SquaredReLU without one.
        skip_gate_proj (bool): Skip the gate projection (SquaredReLU only).
        compute_dtype: Matmul input dtype.
        accumulation_dtype: float32 accumulates the weight gradients across blocks in fp32; each
            group of blocks also stores them in their own dtype, so the expert's last group
            leaves the result. The row gradients are written once in their own dtype.
        clamp_limits (ClampLimits, optional): Activation clamp limits.
        blocking_params (MOEBwdDroplessBlockingParams, optional): Tiling of the backward steps.
        hidden_states_grad_out (nl.NkiTensor, optional): Caller-owned [T, H] hidden-state gradient.
        expert_affinities_grad_out (nl.NkiTensor, optional): Caller-owned [T, 1] affinity gradient;
            not allowed without affinities.
        packed_block_expert, packed_block_row_start (nl.NkiTensor, optional): [N, 1] int32,
            Expert and first row of each block, as in the forward; required when E > 1. The
            tables are read on device and not checked there; the active blocks must
            satisfy: blocks in expert order and, within an expert, in row order, each
            expert's blocks consecutive (sorted, contiguous packed_block_expert, which the
            per-expert weight-gradient groups rely on); 0 <= expert < E; and
            row_start + B <= T. T >= B is checked at trace time.
        packed_group_blocks (int, optional): Blocks per weight-gradient group (a power of two);
            each group of an expert accumulates the weight gradients once.
        gate_up_proj_weight_grad_out (nl.NkiTensor, optional): Caller-owned [E, H, 2, I_TP]
            gate/up weight gradient in the weight dtype, or in fp32 with fp32 accumulation (the
            fp32 accumulator is then the result, with no rounding to the weight dtype).
        down_proj_weight_grad_out (nl.NkiTensor, optional): Caller-owned [E, I_TP, H] down weight
            gradient in the weight dtype, or in fp32 with fp32 accumulation. With all four outputs caller-owned (the three other than
            the affinity gradient without affinities) the kernel allocates no HBM result, so the
            compiler cannot place the kernel's internal HBM scratch (such as the fp32
            weight-gradient accumulators) over one.
        bias_grad (bool): Also compute the gradients of the forward's gate/up and down projection
            biases (the forward's checkpoint already holds the biases, so their values are not
            needed). Requires a gate projection.
        gate_and_up_proj_bias_grad_out (nl.NkiTensor, optional): Caller-owned [E, 2, I_TP] fp32
            gate/up bias gradient.
        down_proj_bias_grad_out (nl.NkiTensor, optional): Caller-owned [E, H] fp32 down bias gradient.
        name_prefix (str): Prefix for every internal buffer name. Give each call a distinct prefix
            to call the kernel more than once in one trace. Without a prefix the names are as
            before: buffers that had no name stay unnamed, so the compiled kernel is unchanged.

    Returns:
        (hidden_states_grad, expert_affinities_grad, gate_up_proj_weight_grad, down_proj_weight_grad),
        with expert_affinities_grad None without affinities; with bias_grad, followed by
        (gate_and_up_proj_bias_grad, down_proj_bias_grad) in fp32.
        Rows of the last active block past its valid count are zero; rows past that block are
        not written.
    """
    T, H = hidden_states.shape
    B = block_size
    E, I_TP, _ = down_proj_weight.shape
    kernel_assert(B in (256, 512, 1024), f"Packed backward requires block_size 256, 512 or 1024, got {B}")
    kernel_assert(I_TP % 2 == 0, f"I_TP must be divisible by 2, got {I_TP}")
    # The row inputs are DMA'd straight into compute-dtype tiles, and a dtype-converting DMA there
    # hangs the device (DMA timeout, as with fp32 weights before their staging copy), so they must
    # already be in the compute dtype.
    for name, tensor in (
        ("hidden_states", hidden_states),
        ("output_hidden_states_grad", output_hidden_states_grad),
        ("gate_up_proj_act_checkpoint_T", gate_up_proj_act_checkpoint_T),
        ("down_proj_act_checkpoint", down_proj_act_checkpoint),
    ):
        kernel_assert(
            tensor == None or tensor.dtype == compute_dtype,
            f"Packed backward requires {name} in compute_dtype {compute_dtype} (a converting DMA hangs), "
            f"got {tensor.dtype if tensor != None else None}",
        )
    has_block_tables = packed_block_row_start != None
    kernel_assert(
        has_block_tables == (packed_block_expert != None),
        "packed_block_expert and packed_block_row_start must be given together",
    )
    if has_block_tables:
        N = packed_valid_token_count.shape[0]
        for table in (packed_block_expert, packed_block_row_start):
            kernel_assert(
                table.shape == (N, 1) and table.dtype == nl.int32, f"Packed block tables must be [{N}, 1] int32"
            )
        # Every block reads and writes B rows from its first row, so T must hold one block.
        kernel_assert(T >= B, f"Packed capacity T={T} must hold at least one block of {B} rows")
    else:
        kernel_assert(E == 1, f"Packed backward without block tables requires E=1, got E={E}")
        kernel_assert(T % B == 0, f"Packed capacity T={T} must be divisible by block_size={B}")
        N = T // B
    kernel_assert(
        packed_valid_token_count.shape == (N, 1) and packed_active_block_count.shape == (1, 1),
        f"Packed per-block token counts must have shape {(N, 1)} and active-block count must have shape [1, 1]",
    )
    kernel_assert(
        packed_valid_token_count.dtype == nl.int32 and packed_active_block_count.dtype == nl.int32,
        "Packed token and block counts must use int32",
    )
    if expert_affinities != None:
        kernel_assert(expert_affinities.shape == (T, 1), "Packed affinities must have shape [T, 1]")
    kernel_assert(
        (skip_gate_proj and activation_type == ActFnType.SquaredReLU)
        or (not skip_gate_proj and activation_type in (ActFnType.SiLU, ActFnType.Swish)),
        "Packed backward supports SquaredReLU without a gate projection, or gated SiLU or Swish",
    )
    kernel_assert(not (bias_grad and skip_gate_proj), "Packed backward bias gradients require a gate projection")
    kernel_assert(
        gate_up_proj_act_checkpoint_T.shape == (N, 2, I_TP, B),
        "Packed gate/up checkpoint must have shape [capacity_blocks, 2, I_TP, B]",
    )
    kernel_assert(
        down_proj_act_checkpoint != None or expert_affinities == None,
        "Packed backward with affinities requires down_proj_act_checkpoint",
    )
    kernel_assert(
        down_proj_act_checkpoint == None or expert_affinities != None,
        "down_proj_act_checkpoint requires expert_affinities",
    )
    if down_proj_act_checkpoint != None:
        kernel_assert(
            down_proj_act_checkpoint.shape == (N, B, H),
            "Packed down-projection checkpoint must have shape [capacity_blocks, B, H]",
        )
    kernel_assert(output_hidden_states_grad.shape == (T, H), "Packed output gradient must have shape [T, H]")
    _, num_shards, shard_id = get_program_sharding_info()
    # The cores exchange the per-block gradients through core barriers, so LNC=1 is
    # rejected here rather than failing at the first barrier.
    kernel_assert(num_shards == 2, f"Packed backward requires LNC=2, got {num_shards} shard(s)")
    kernel_assert(H % num_shards == 0 and (H // num_shards) % 32 == 0, f"H={H} must split into 32-aligned shards")
    # As in the forward; larger H is not tested.
    kernel_assert(H <= 8192, f"Packed backward requires H <= 8192, got H={H}")
    kernel_assert((I_TP // num_shards) % 32 == 0, f"I_TP={I_TP} must split into 32-aligned shards")

    fp32 = nl.float32
    if hidden_states_grad_out != None:
        kernel_assert(hidden_states_grad_out.shape == (T, H), "hidden_states_grad_out must have shape [T, H]")
        hidden_states_grad = hidden_states_grad_out
    else:
        hidden_states_grad = nl.ndarray(
            hidden_states.shape,
            dtype=hidden_states.dtype,
            buffer=nl.shared_hbm,
            **_prefixed_name(name_prefix, "packed_bwd_hidden_grad"),
        )
    if expert_affinities == None:
        kernel_assert(expert_affinities_grad_out == None, "expert_affinities_grad_out requires expert_affinities")
        expert_affinities_grad = None
    elif expert_affinities_grad_out != None:
        kernel_assert(expert_affinities_grad_out.shape == (T, 1), "expert_affinities_grad_out must have shape [T, 1]")
        expert_affinities_grad = expert_affinities_grad_out
    else:
        expert_affinities_grad = nl.ndarray(
            expert_affinities.shape,
            dtype=expert_affinities.dtype,
            buffer=nl.shared_hbm,
            **_prefixed_name(name_prefix, "packed_bwd_affinities_grad"),
        )
    gate_up_proj_weight_grad = _caller_or_new(
        gate_up_proj_weight_grad_out,
        gate_up_proj_weight.shape,
        _weight_grad_dtype(gate_up_proj_weight_grad_out, gate_up_proj_weight.dtype, accumulation_dtype),
        "gate_up_proj_weight_grad_out",
        _prefixed_name(name_prefix, "packed_bwd_gate_up_weight_grad"),
    )
    down_proj_weight_grad = _caller_or_new(
        down_proj_weight_grad_out,
        down_proj_weight.shape,
        _weight_grad_dtype(down_proj_weight_grad_out, down_proj_weight.dtype, accumulation_dtype),
        "down_proj_weight_grad_out",
        _prefixed_name(name_prefix, "packed_bwd_down_weight_grad"),
    )
    # The weight gradients accumulate over the blocks; with fp32 accumulation each goes through an
    # fp32 scratch, and the groups also store it in the output dtype.
    gate_up_weight_grad_needs_scratch = accumulation_dtype == fp32 and gate_up_proj_weight_grad.dtype != fp32
    down_weight_grad_needs_scratch = accumulation_dtype == fp32 and down_proj_weight_grad.dtype != fp32
    if gate_up_weight_grad_needs_scratch:
        gate_up_proj_weight_grad_kbuf = nl.ndarray(
            gate_up_proj_weight.shape,
            dtype=fp32,
            buffer=nl.shared_hbm,
            **_prefixed_name(name_prefix, "packed_bwd_gate_up_weight_grad_fp32"),
        )
    else:
        gate_up_proj_weight_grad_kbuf = gate_up_proj_weight_grad
    if down_weight_grad_needs_scratch:
        down_proj_weight_grad_kbuf = nl.ndarray(
            down_proj_weight.shape,
            dtype=fp32,
            buffer=nl.shared_hbm,
            **_prefixed_name(name_prefix, "packed_bwd_down_weight_grad_fp32"),
        )
    else:
        down_proj_weight_grad_kbuf = down_proj_weight_grad
    gate_and_up_proj_bias_grad, down_proj_bias_grad = None, None
    if bias_grad:
        # The groups of an expert accumulate the bias gradients in place, in fp32.
        gate_and_up_proj_bias_grad = _caller_or_new(
            gate_and_up_proj_bias_grad_out,
            (E, 2, I_TP),
            fp32,
            "gate_and_up_proj_bias_grad_out",
            _prefixed_name(name_prefix, "packed_bwd_gate_and_up_bias_grad"),
        )
        down_proj_bias_grad = _caller_or_new(
            down_proj_bias_grad_out,
            (E, H),
            fp32,
            "down_proj_bias_grad_out",
            _prefixed_name(name_prefix, "packed_bwd_down_bias_grad"),
        )
    else:
        kernel_assert(
            gate_and_up_proj_bias_grad_out == None and down_proj_bias_grad_out == None,
            "Bias gradient outputs require bias_grad=True",
        )

    params = PackedBwdInputs(
        hidden_states=hidden_states,
        expert_affinities_masked=expert_affinities,
        gate_up_proj_weight=gate_up_proj_weight,
        down_proj_weight=down_proj_weight,
        gate_up_proj_act_checkpoint_T=gate_up_proj_act_checkpoint_T,
        down_proj_act_checkpoint=down_proj_act_checkpoint,
        output_hidden_states_grad=output_hidden_states_grad,
        packed_valid_token_count=packed_valid_token_count,
        packed_active_block_count=packed_active_block_count,
        packed_block_expert=packed_block_expert,
        packed_block_row_start=packed_block_row_start,
        hidden_states_grad=hidden_states_grad,
        expert_affinities_masked_grad=expert_affinities_grad,
        gate_up_proj_weight_grad=gate_up_proj_weight_grad_kbuf,
        down_proj_weight_grad=down_proj_weight_grad_kbuf,
        block_size=B,
        N=N,
        activation_type=activation_type,
        skip_gate_proj=skip_gate_proj,
        compute_dtype=compute_dtype,
        clamp_limits=clamp_limits if clamp_limits != None else ClampLimits(),
        blocking_params=blocking_params if blocking_params != None else MOEBwdDroplessBlockingParams(),
        group_blocks=packed_group_blocks if packed_group_blocks != None else PACKED_GROUP_BLOCKS,
        # Weight gradients accumulated in an fp32 scratch are also stored in their own dtype by
        # every group (the expert's last group's store is the result), so no downcast pass runs.
        gate_up_proj_weight_grad_out=gate_up_proj_weight_grad if gate_up_weight_grad_needs_scratch else None,
        down_proj_weight_grad_out=down_proj_weight_grad if down_weight_grad_needs_scratch else None,
        gate_and_up_proj_bias_grad=gate_and_up_proj_bias_grad,
        down_proj_bias_grad=down_proj_bias_grad,
    )

    sbm = SbufManager(0, MAX_AVAILABLE_SBUF_SIZE, logger=get_logger("SBM"))
    if name_prefix:
        sbm.set_name_prefix(name_prefix)
    # Each row gradient is written by its block, and each expert's first group of blocks
    # writes its weight gradients (an expert without blocks zeros them), so nothing is
    # initialized up front. Each core writes only its H shard of the weight gradients.
    _blockwise_mm_bwd_one_expert_packed(params, num_shards, shard_id, sbm)

    # Barrier the shards so a consumer in the same NEFF sees both.
    if num_shards > 1:
        nisa.core_barrier(gate_up_proj_weight_grad, (0, 1))
        nisa.core_barrier(down_proj_weight_grad, (0, 1))
        if bias_grad:
            nisa.core_barrier(gate_and_up_proj_bias_grad, (0, 1))
            nisa.core_barrier(down_proj_bias_grad, (0, 1))
    if bias_grad:
        return (
            hidden_states_grad,
            expert_affinities_grad,
            gate_up_proj_weight_grad,
            down_proj_weight_grad,
            gate_and_up_proj_bias_grad,
            down_proj_bias_grad,
        )
    return hidden_states_grad, expert_affinities_grad, gate_up_proj_weight_grad, down_proj_weight_grad


def _prefixed_name(name_prefix, name):
    """``name=`` keyword for a buffer that is unnamed without a prefix.

    Naming a shared-HBM buffer can change its HBM placement on some compilers, so a buffer that
    the unprefixed kernel leaves unnamed is named only when ``name_prefix`` is set.
    """
    return {"name": f"{name_prefix}{name}"} if name_prefix else {}


def _weight_grad_dtype(tensor, weight_dtype, accumulation_dtype):
    """Weight-gradient dtype: fp32 for an fp32 caller-owned output with fp32 accumulation, else the weight dtype."""
    if tensor != None and tensor.dtype == nl.float32 and accumulation_dtype == nl.float32:
        return nl.float32
    return weight_dtype


def _caller_or_new(tensor, shape, dtype, name, name_kwargs):
    """``tensor`` after checking its shape and dtype, or a new shared-HBM tensor (``name_kwargs``) when it is None."""
    if tensor == None:
        return nl.ndarray(shape, dtype=dtype, buffer=nl.shared_hbm, **name_kwargs)
    kernel_assert(
        tensor.shape == shape and tensor.dtype == dtype,
        f"{name} must be {dtype} of shape {shape}, got {tensor.dtype} of shape {tensor.shape}",
    )
    return tensor


def _direct_transpose_2d(dst, dst_row_stride, dst_offset, src, src_row_stride, src_offset, n_rows, m_cols):
    """Transpose ``src[n_rows, m_cols]`` into ``dst[m_cols, n_rows]`` on the DMA engine.

    Two spellings of the identical movement, chosen so 2-byte dtypes can use
    hardware DGE (descriptors built in dedicated hardware instead of occupying
    GpSimd) while everything else keeps the previously-shipped form.

    ``validate_hwdge_transpose`` requires ``src.shape[0]`` in {1,2,4,8,16},
    ``(shape[0] * shape[-2]) % 16 == 0``, ``shape[-1] <= 128`` and a 2-byte dtype.
    The natural ``[n_rows, 1, 1, m_cols]`` view has ``shape[0] = n_rows`` (a tile
    size, typically 128/512), so it is rejected. Folding the two degenerate middle
    dims into a single leading 1 gives ``(1, n_rows, m_cols)``: ``shape[0] == 1``
    passes, ``(1 * n_rows) % 16 == 0`` holds for aligned tiles, and
    ``shape[-1] = m_cols``. The element map and the flattened dst layout are
    unchanged, so this is a pure respelling.

    The wider-dtype branch keeps the original 4-d form deliberately: those cannot
    use hwdge regardless, and the 3-d respelling does not lower for them (the
    compiler fails BIR verification with exit code 70 on the float32 configs).
    Remainder tiles that break the alignment rules also take the original path.
    """
    hwdge_ok = sizeinbytes(src.dtype) == 2 and n_rows % 16 == 0 and m_cols <= 128
    if hwdge_ok:
        nisa.dma_transpose(
            dst=dst.ap(
                pattern=[[dst_row_stride, m_cols], [1, n_rows], [1, 1]],
                offset=dst_offset,
            ),
            src=src.ap(
                pattern=[[1, 1], [src_row_stride, n_rows], [1, m_cols]],
                offset=src_offset,
            ),
            axes=(2, 1, 0),
            dge_mode=dge_mode.hwdge,
        )
    else:
        nisa.dma_transpose(
            dst=dst.ap(
                pattern=[[dst_row_stride, m_cols], [1, 1], [1, 1], [1, n_rows]],
                offset=dst_offset,
            ),
            src=src.ap(
                pattern=[[src_row_stride, n_rows], [1, 1], [1, 1], [1, m_cols]],
                offset=src_offset,
            ),
        )


def _expert_ap(tensor, pattern, offset, block_expert):
    """Access pattern into expert ``block_expert`` ([1, 1] SBUF) of an [E, ...] tensor, else expert 0."""
    if block_expert != None:
        return tensor.ap(pattern=pattern, offset=offset, scalar_offset=block_expert, indirect_dim=0)
    return tensor.ap(pattern=pattern, offset=offset)


def _block_rows(tensor, pattern, row_offset, blk, col_offset=0):
    """Rows of one block of a [T, D] row tensor; ``row_offset`` is relative to the block start.

    ``blk`` is ``(group_start, block_offset, row_start, block_size)``: block
    ``group_start + block_offset``, whose first row is the [1, 1] SBUF ``row_start`` when the
    call has block tables, else ``(group_start + block_offset) * block_size``.
    """
    group_start, block_offset, row_start, block_size = blk
    if row_start != None:
        return packed_block_rows(tensor, pattern, row_offset, group_start, row_start, block_size, col_offset=col_offset)
    return packed_block_rows(
        tensor, pattern, block_offset * block_size + row_offset, group_start, None, block_size, col_offset=col_offset
    )


def _block_indexed(tensor, pattern, offset, blk):
    """Access pattern into the slice of block ``blk`` of an [N, ...] block-indexed tensor."""
    group_start, block_offset, _, _ = blk
    block_elements = 1
    for dim in tensor.shape[1:]:
        block_elements = block_elements * dim
    return tensor.ap(
        pattern=pattern, offset=block_offset * block_elements + offset, scalar_offset=group_start, indirect_dim=0
    )


def _zero_invalid_packed_rows(data, row_mask, sbm):
    """Overwrite invalid rows with zero without propagating NaNs."""
    sbm.open_scope(name="Packed row zeroing")
    predicate = sbm.alloc_stack(data.shape, dtype=nl.uint8, align=32)
    nisa.memset(predicate, value=1)
    nisa.tensor_tensor(
        dst=predicate,
        data1=predicate,
        data2=row_mask.broadcast(1, data.shape[1]),
        op=nl.bitwise_xor,
    )
    zeros = sbm.alloc_stack(data.shape, dtype=data.dtype, align=32)
    nisa.memset(zeros, value=0)
    nisa.tensor_copy_predicated(
        dst=data,
        src=zeros,
        predicate=predicate,
    )
    sbm.close_scope()


def _compute_down_projection_output_grad(
    output_hidden_states_grad,
    expert_affinities_masked,
    expert_affinities_masked_grad,
    down_proj_act_checkpoint,
    blk,
    down_proj_output_grad_hbm,
    scratch_row_offset,
    dtype,
    num_shards,
    shard_id,
    sbm,
    BLOCK_H=2,
    manage_scope=True,
    BUFFER_DEGREE=4,
    packed_token_masks=None,
):
    """
    Compute down projection output gradient and expert affinity gradient.

    Computes the gradient of the down projection output by multiplying the upstream
    gradient with expert affinities. Also computes the expert affinity gradient by
    reducing the element-wise product of upstream gradient and checkpointed activations.

    Sharding: Each core processes half the B tiles, reads full H, no send/recv needed.

    Args:
        output_hidden_states_grad (nl.ndarray): [T, H], Upstream gradient from output.
        expert_affinities_masked (nl.ndarray): [T, 1], Expert affinities, or None for an affinity
            of one on every row: the result is the upstream gradient, and there is no affinity
            gradient.
        expert_affinities_masked_grad (nl.ndarray): [T, 1], Output expert affinity gradient, or None
            without affinities.
        down_proj_act_checkpoint (nl.ndarray): [N, B, H], Checkpointed down projection activations,
            or None without affinities.
        blk (tuple): The block, as in ``_block_rows``.
        down_proj_output_grad_hbm (nl.ndarray): [rows, H], Group scratch for the result.
        scratch_row_offset (int): This block's first row in the scratch.
        dtype: Computation data type.
        num_shards (int): Number of LNC shards.
        shard_id (int): Current shard ID.
        sbm (SbufManager): SBUF memory manager.
        BLOCK_H (int): Number of H tiles per block (default: 2).

    Returns:
        None: Rows [scratch_row_offset, scratch_row_offset + B) of the scratch are written.

    Notes:
        - down_proj_output_grad = output_hidden_states_grad * expert_affinity
        - expert_affinity_grad = sum(output_hidden_states_grad * down_proj_checkpoint, axis=H)
    """
    TILE_SIZE = nl.tile_size.gemm_stationary_fmax
    B_DIM = blk[3]
    H_DIM = output_hidden_states_grad.shape[1]
    block_idx = blk[0]

    B_TILE_SIZE = TILE_SIZE
    NUM_B_TILES = div_ceil(B_DIM, B_TILE_SIZE)

    if NUM_B_TILES >= num_shards:
        NUM_B_TILE_SHARD = NUM_B_TILES // num_shards
        NUM_B_TILE_SHARD_OFFSET = NUM_B_TILE_SHARD * shard_id
    else:
        # Not enough B tiles to shard — both shards process all tiles (duplicate work, correct result)
        NUM_B_TILE_SHARD = NUM_B_TILES
        NUM_B_TILE_SHARD_OFFSET = 0
    H_TILE_SIZE = TILE_SIZE
    H_BLOCK_SIZE = min(BLOCK_H * H_TILE_SIZE, H_DIM)
    NUM_H_BLOCKS = div_ceil(H_DIM, H_BLOCK_SIZE)

    if manage_scope:
        sbm.open_scope(name="Down Projection Output Grad")

    has_affinities = expert_affinities_masked != None
    expert_affinity_tile = []
    expert_affinityfp32_tile = []
    ea_grad_accum = []
    ea_grad_reduced = []

    if has_affinities:
        for n_buffer in range(BUFFER_DEGREE):
            expert_affinity_tile.append(
                sbm.alloc_stack((B_TILE_SIZE, 1), dtype=expert_affinities_masked.dtype, align=32)
            )
            expert_affinityfp32_tile.append(sbm.alloc_stack((B_TILE_SIZE, 1), dtype=nl.float32, align=32))
            ea_grad_accum.append(sbm.alloc_stack((B_TILE_SIZE, 1), dtype=nl.float32, align=32))
            ea_grad_reduced.append(sbm.alloc_stack((B_TILE_SIZE, 1), dtype=dtype, align=32))

    sbm.open_scope(name="Down Projection Output Grad Buffer", interleave_degree=BUFFER_DEGREE)

    for b_tile_idx in range(NUM_B_TILE_SHARD):
        ea_buffer_idx = b_tile_idx % BUFFER_DEGREE
        global_tile_idx = NUM_B_TILE_SHARD_OFFSET + b_tile_idx

        global_b_offset = global_tile_idx * B_TILE_SIZE

        if has_affinities:
            nisa.memset(ea_grad_accum[ea_buffer_idx], value=0.0)
            # Load expert affinity once per B tile
            nisa.dma_copy(
                dst=expert_affinity_tile[ea_buffer_idx],
                src=_block_rows(expert_affinities_masked, [[1, B_TILE_SIZE], [1, 1]], global_b_offset, blk),
            )
            _zero_invalid_packed_rows(
                expert_affinity_tile[ea_buffer_idx],
                packed_token_masks[global_tile_idx],
                sbm,
            )
            nisa.tensor_copy(expert_affinityfp32_tile[ea_buffer_idx], expert_affinity_tile[ea_buffer_idx])

        for h_block_idx in range(NUM_H_BLOCKS):
            h_offset = h_block_idx * H_BLOCK_SIZE
            valid_h = min(H_BLOCK_SIZE, H_DIM - h_offset)

            block_hidden_grad_tile = sbm.alloc_stack(
                (B_TILE_SIZE, valid_h),
                dtype=dtype,
                name=f"block_hidden_grad_tile_{block_idx}_{global_tile_idx}_{h_block_idx}",
                align=32,
            )
            nisa.dma_copy(
                dst=block_hidden_grad_tile,
                src=_block_rows(
                    output_hidden_states_grad,
                    [[H_DIM, B_TILE_SIZE], [1, valid_h]],
                    global_b_offset,
                    blk,
                    col_offset=h_offset,
                ),
            )
            _zero_invalid_packed_rows(
                block_hidden_grad_tile,
                packed_token_masks[global_tile_idx],
                sbm,
            )
            if not has_affinities:
                # An affinity of one: the down projection output grad is the upstream grad.
                nisa.dma_copy(
                    dst=down_proj_output_grad_hbm[
                        nl.ds(scratch_row_offset + global_b_offset, B_TILE_SIZE), nl.ds(h_offset, valid_h)
                    ],
                    src=block_hidden_grad_tile,
                    dge_mode=dge_mode.hwdge,
                )
                sbm.increment_section()
            else:
                block_down_proj_ckpt_tile = sbm.alloc_stack(
                    (B_TILE_SIZE, valid_h),
                    dtype=dtype,
                    name=f"block_down_proj_ckpt_tile_{block_idx}_{global_tile_idx}_{h_block_idx}",
                    align=32,
                )
                block_multiply_tile = sbm.alloc_stack(
                    (B_TILE_SIZE, valid_h),
                    dtype=dtype,
                    name=f"block_multiply_tile_{block_idx}_{global_tile_idx}_{h_block_idx}",
                    align=32,
                )
                down_proj_output_grad_tile = sbm.alloc_stack(
                    (B_TILE_SIZE, valid_h),
                    dtype=dtype,
                    name=f"down_proj_output_grad_tile_{block_idx}_{global_tile_idx}_{h_block_idx}",
                    align=32,
                )
                ea_grad_local = sbm.alloc_stack(
                    (B_TILE_SIZE, 1),
                    dtype=nl.float32,
                    name=f"ea_grad_local_{block_idx}_{global_tile_idx}_{h_block_idx}",
                    align=32,
                )
                nisa.dma_copy(
                    dst=block_down_proj_ckpt_tile,
                    src=_block_indexed(
                        down_proj_act_checkpoint,
                        [[H_DIM, B_TILE_SIZE], [1, valid_h]],
                        global_b_offset * H_DIM + h_offset,
                        blk,
                    ),
                    dge_mode=dge_mode.hwdge,
                )
                _zero_invalid_packed_rows(
                    block_down_proj_ckpt_tile,
                    packed_token_masks[global_tile_idx],
                    sbm,
                )

                nisa.tensor_tensor(
                    dst=block_multiply_tile,
                    data1=block_hidden_grad_tile,
                    data2=block_down_proj_ckpt_tile,
                    op=nl.multiply,
                )

                # Reduce across H for EA grad
                nisa.tensor_reduce(dst=ea_grad_local, op=nl.add, data=block_multiply_tile, axis=1, negate=False)
                nisa.tensor_tensor(
                    dst=ea_grad_accum[ea_buffer_idx],
                    op=nl.add,
                    data1=ea_grad_accum[ea_buffer_idx],
                    data2=ea_grad_local,
                )

                # Compute down_proj output grad
                nisa.tensor_scalar(
                    dst=down_proj_output_grad_tile,
                    data=block_hidden_grad_tile,
                    op0=nl.multiply,
                    operand0=expert_affinityfp32_tile[ea_buffer_idx],
                )

                # Store to HBM
                nisa.dma_copy(
                    dst=down_proj_output_grad_hbm[
                        nl.ds(scratch_row_offset + global_b_offset, B_TILE_SIZE), nl.ds(h_offset, valid_h)
                    ],
                    src=down_proj_output_grad_tile,
                    dge_mode=dge_mode.hwdge,
                )
                sbm.increment_section()

        if has_affinities:
            # Store EA grad (no send/recv needed - we computed full H)
            nisa.tensor_copy(
                dst=ea_grad_reduced[ea_buffer_idx], src=ea_grad_accum[ea_buffer_idx], engine=nisa.scalar_engine
            )
            nisa.dma_copy(
                dst=_block_rows(expert_affinities_masked_grad, [[1, B_TILE_SIZE], [1, 1]], global_b_offset, blk),
                src=ea_grad_reduced[ea_buffer_idx],
            )

    sbm.close_scope()
    if manage_scope:
        sbm.close_scope()

    nisa.core_barrier(down_proj_output_grad_hbm, (0, 1))


def _load_gate_up_projection_checkpoint(
    gate_up_proj_act_checkpoint_T,
    block_gate_or_up_projection,
    NUM_B_TILES,
    B_TILE_SIZE,
    B_DIM,
    blk,
    I_TP_DIM,
    gate_or_up,
    i_tp_global_offset,
    b_block_idx,
    B_BLOCK_SIZE,
    valid_i_block,
    checkpoint_load_temp=None,
    checkpoint_transpose_psum=None,
):
    """
    Load and transpose gate or up projection checkpoint from HBM to SBUF.

    Loads the checkpointed gate or up activation for the current block and transposes
    it from [B, I] layout to [I, B] layout for subsequent matmul operations.

    Args:
        gate_up_proj_act_checkpoint_T (nl.ndarray): [N, 2, I_TP, B], Checkpointed activations.
        block_gate_or_up_projection (nl.ndarray): [B_TILE, NUM_B_TILES, I_TP_BLOCK], Output buffer.
        NUM_B_TILES (int): Number of batch tiles.
        B_TILE_SIZE (int): Batch tile size.
        B_DIM (int): Total batch dimension.
        blk (tuple): The block, as in ``_block_rows``.
        I_TP_DIM (int): Total intermediate dimension.
        gate_or_up (int): 0 for gate, 1 for up projection.
        i_tp_global_offset (int): Global offset in I dimension.
        b_block_idx (int): Current batch block index.
        B_BLOCK_SIZE (int): Batch block size.
        valid_i_block (int): Valid I dimension size for this block.

    Returns:
        None: Data is loaded into block_gate_or_up_projection in-place.
    """

    for b_tile_idx in range(NUM_B_TILES):
        checkpoint_offset = (
            (gate_or_up * I_TP_DIM * B_DIM)
            + (i_tp_global_offset * B_DIM)
            + (b_block_idx * B_BLOCK_SIZE + b_tile_idx * B_TILE_SIZE)
        )
        for i_inner_start in range(0, valid_i_block, nl.tile_size.gemm_stationary_fmax):
            valid_i_inner = min(
                nl.tile_size.gemm_stationary_fmax,
                valid_i_block - i_inner_start,
            )
            checkpoint_src = _block_indexed(
                gate_up_proj_act_checkpoint_T,
                [[B_DIM, valid_i_inner], [1, 1], [1, 1], [1, B_TILE_SIZE]],
                checkpoint_offset + i_inner_start * B_DIM,
                blk,
            )
            nisa.dma_copy(
                dst=checkpoint_load_temp[0:valid_i_inner, 0:B_TILE_SIZE],
                src=checkpoint_src,
                dge_mode=dge_mode.hwdge,
            )
            nisa.nc_transpose(
                dst=checkpoint_transpose_psum[0:B_TILE_SIZE, 0:valid_i_inner],
                data=checkpoint_load_temp[0:valid_i_inner, 0:B_TILE_SIZE],
            )
            nisa.tensor_copy(
                dst=block_gate_or_up_projection[
                    0:B_TILE_SIZE,
                    b_tile_idx,
                    nl.ds(i_inner_start, valid_i_inner),
                ],
                src=checkpoint_transpose_psum[0:B_TILE_SIZE, 0:valid_i_inner],
            )


def _compute_gate_up_projection_output_grad(
    down_proj_output_grad_hbm,
    down_projection_weight,
    gate_up_proj_act_checkpoint_T,
    gate_up_proj_output_grad_hbm,
    gate_up_multipy_output_hbm,
    scratch_row_offset,
    shard_id,
    num_shards,
    blk,
    compute_dtype,
    activation_type,
    sbm,
    clamp_limits: ClampLimits = ClampLimits(),
    skip_gate_proj: bool = False,
    grad_accum_dtype=None,
    BLOCK_H=2,
    BLOCK_B=2,
    BLOCK_I_TP=2,
    manage_scope=True,
    BUFFER_DEGREE=3,
    packed_token_masks=None,
    block_expert=None,
):
    """
    Compute gate and up projection output gradients with I-dimension sharding.

    Performs backward pass through the activation function and computes gradients
    for gate and up projections. Shards on I dimension to avoid send/recv after matmul.

    Args:
        down_proj_output_grad_hbm (nl.ndarray): [rows, H], Group scratch of the down projection
            output gradient.
        down_projection_weight (nl.ndarray): [E, I_TP, H], Down projection weights.
        gate_up_proj_act_checkpoint_T (nl.ndarray): [N, 2, I_TP, B], Checkpointed activations.
        gate_up_proj_output_grad_hbm (nl.ndarray): [rows, 2, I_TP], Group scratch for the result.
        gate_up_multipy_output_hbm (nl.ndarray): [rows, I_TP], Group scratch for gate * up.
        scratch_row_offset (int): This block's first row in the scratches.
        shard_id (int): Current shard ID.
        num_shards (int): Number of LNC shards.
        blk (tuple): The block, as in ``_block_rows``.
        compute_dtype: Computation data type.
        sbm (SbufManager): SBUF memory manager.
        clamp_limits (ClampLimits): Gradient clamping limits.
        BLOCK_H (int): H dimension blocking factor.
        BLOCK_B (int): B dimension blocking factor.
        BLOCK_I_TP (int): I dimension blocking factor.

    Returns:
        None: This block's rows of both scratches are written.
    """
    TILE_SIZE = nl.tile_size.gemm_stationary_fmax
    PSUM_SIZE = nl.tile_size.gemm_moving_fmax
    GATE_UP_WEIGHT_COUNT = 2

    block_idx = blk[0]
    B_DIM = blk[3]
    _, I_TP_DIM, H_DIM = down_projection_weight.shape

    # Shard on Free dimension — each shard processes I_TP_DIM/num_shards
    H_DIM_SHARDED = H_DIM
    H_SHARD_OFFSET = 0
    I_TP_DIM_SHARDED = I_TP_DIM // num_shards
    I_TP_SHARD_OFFSET = I_TP_DIM_SHARDED * shard_id

    B_TILE_SIZE = min(TILE_SIZE, B_DIM)
    H_TILE_SIZE = min(TILE_SIZE, H_DIM_SHARDED)
    I_TP_TILE_SIZE = min(PSUM_SIZE, I_TP_DIM_SHARDED)

    H_BLOCK_SIZE = min(BLOCK_H * H_TILE_SIZE, H_DIM_SHARDED)
    I_TP_BLOCK_SIZE = min(BLOCK_I_TP * I_TP_TILE_SIZE, I_TP_DIM_SHARDED)
    B_BLOCK_SIZE = min(BLOCK_B * B_TILE_SIZE, B_DIM)

    NUM_H_TILES = div_ceil(H_BLOCK_SIZE, H_TILE_SIZE)
    NUM_I_TP_TILES = div_ceil(I_TP_BLOCK_SIZE, I_TP_TILE_SIZE)
    NUM_B_TILES = div_ceil(B_BLOCK_SIZE, B_TILE_SIZE)

    NUM_I_TP_BLOCKS = div_ceil(I_TP_DIM_SHARDED, I_TP_BLOCK_SIZE)
    NUM_H_BLOCKS = div_ceil(H_DIM_SHARDED, H_BLOCK_SIZE)
    NUM_B_BLOCKS = div_ceil(B_DIM, B_BLOCK_SIZE)
    NUM_I_TP_INNER_TILES = div_ceil(I_TP_TILE_SIZE, TILE_SIZE)

    if manage_scope:
        sbm.open_scope(name=f"Gate Up Output Grad")

    # Adaptive accumulator precision: SwiGLU-bwd internal tiles follow the grad-output
    # HBM dtype. bf16 caller (nkilib default) -> bf16 (== baseline, fits SBUF); fp32
    # caller (fp32 grad buffers) -> fp32 (full-precision SwiGLU bwd).
    if grad_accum_dtype is None:
        grad_accum_dtype = compute_dtype

    up_activation_grad = sbm.alloc_stack(
        (B_TILE_SIZE, NUM_B_TILES, I_TP_BLOCK_SIZE),
        dtype=compute_dtype,  # grad output of up — stays bf16 (cast on final multiply)
        name=f"up_act_grad_{block_idx}",
        align=32,
    )

    # Compute silu_dx(gate_activation) — fp32 (SwiGLU bwd internal compute)
    silu_dx_gate = sbm.alloc_stack(
        (B_TILE_SIZE, NUM_B_TILES, I_TP_BLOCK_SIZE),
        dtype=grad_accum_dtype,
        name=f"silu_dx_gate_{block_idx}",
        align=32,
    )
    silu_gate_grad = sbm.alloc_stack(
        (B_TILE_SIZE, NUM_B_TILES, I_TP_BLOCK_SIZE),
        dtype=grad_accum_dtype,
        name=f"silu_gate_grad_{block_idx}",
        align=32,
    )

    # Gradient of gate_activation: d_gate = d_silu_gate * silu_dx(gate)
    gate_activation_grad = sbm.alloc_stack(
        (B_TILE_SIZE, NUM_B_TILES, I_TP_BLOCK_SIZE),
        dtype=compute_dtype,  # grad output of gate — stays bf16 (cast on final multiply)
        name=f"gate_act_grad_{block_idx}",
        align=32,
    )

    # Allocate clamping buffers for non-linear activation gradient clamping
    if clamp_limits.non_linear_clamp_upper_limit != None or clamp_limits.non_linear_clamp_lower_limit != None:
        clamp_mask1 = sbm.alloc_stack((B_TILE_SIZE, NUM_B_TILES, I_TP_BLOCK_SIZE), dtype=compute_dtype, align=32)
        clamp_mask2 = sbm.alloc_stack((B_TILE_SIZE, NUM_B_TILES, I_TP_BLOCK_SIZE), dtype=compute_dtype, align=32)
        clamp_mask = sbm.alloc_stack((B_TILE_SIZE, NUM_B_TILES, I_TP_BLOCK_SIZE), dtype=compute_dtype, align=32)

    # Allocate clamping buffers for linear activation gradient clamping
    if clamp_limits.linear_clamp_upper_limit != None or clamp_limits.linear_clamp_lower_limit != None:
        linear_clamp_mask1 = sbm.alloc_stack((B_TILE_SIZE, NUM_B_TILES, I_TP_BLOCK_SIZE), dtype=compute_dtype, align=32)
        linear_clamp_mask2 = sbm.alloc_stack((B_TILE_SIZE, NUM_B_TILES, I_TP_BLOCK_SIZE), dtype=compute_dtype, align=32)
        linear_clamp_mask = sbm.alloc_stack((B_TILE_SIZE, NUM_B_TILES, I_TP_BLOCK_SIZE), dtype=compute_dtype, align=32)

    gate_silu_activation = sbm.alloc_stack(
        (B_TILE_SIZE, NUM_B_TILES, I_TP_BLOCK_SIZE),
        dtype=grad_accum_dtype,  # silu(gate) fwd recompute — follows grad-out dtype
        name=f"gate_silu_act_{block_idx}",
        align=32,
    )

    block_gate_up_mult = sbm.alloc_stack(
        (B_TILE_SIZE, NUM_B_TILES, I_TP_BLOCK_SIZE),
        dtype=compute_dtype,  # swiglu fwd value, stored to bf16 HBM — keep bf16
        name=f"gate_up_mult_{block_idx}",
        align=32,
    )

    partial_block_gate_up_mult_grad = []
    transpose_psum_idx = 0
    matmul_psum_idx = 0
    gate_activation = []
    up_activation = []

    down_proj_weight_temp = []
    # Weights in another dtype than the matmuls' load as is and are cast on an engine: a DMA
    # that converts the dtype does not run on hardware.
    down_proj_weight_stage = []
    for n_buffer in range(BUFFER_DEGREE):
        down_proj_weight_temp.append(
            sbm.alloc_stack(
                (TILE_SIZE, H_BLOCK_SIZE),
                dtype=compute_dtype,
                align=32,
            )
        )
        if down_projection_weight.dtype != compute_dtype:
            down_proj_weight_stage.append(
                sbm.alloc_stack((TILE_SIZE, H_BLOCK_SIZE), dtype=down_projection_weight.dtype, align=32)
            )
        partial_block_gate_up_mult_grad.append(
            sbm.alloc_stack(
                (B_TILE_SIZE, NUM_B_TILES, I_TP_BLOCK_SIZE),
                dtype=grad_accum_dtype,  # grad input of swiglu block — follows grad-out dtype
                align=32,
            )
        )
        gate_activation.append(
            sbm.alloc_stack((B_TILE_SIZE, NUM_B_TILES, I_TP_BLOCK_SIZE), dtype=compute_dtype, align=32)
        )
        up_activation.append(
            sbm.alloc_stack((B_TILE_SIZE, NUM_B_TILES, I_TP_BLOCK_SIZE), dtype=compute_dtype, align=32)
        )

    checkpoint_transpose_psum = None
    checkpoint_load_temp = sbm.alloc_stack(
        (TILE_SIZE, B_TILE_SIZE),
        dtype=compute_dtype,
        name=f"checkpoint_load_temp_{block_idx}",
        align=32,
    )
    checkpoint_transpose_psum = nl.ndarray(
        (B_TILE_SIZE, TILE_SIZE),
        dtype=compute_dtype,
        buffer=nl.psum,
        address=(0, 0),
    )

    sbm.open_scope(interleave_degree=BUFFER_DEGREE, name=f"Gate Up Output Grad {block_idx}")

    for i_tp_block_idx in range(NUM_I_TP_BLOCKS):
        # Global I offset includes shard offset
        i_tp_global_offset = I_TP_SHARD_OFFSET + i_tp_block_idx * I_TP_BLOCK_SIZE
        valid_i_block = min(I_TP_BLOCK_SIZE, I_TP_DIM_SHARDED - i_tp_block_idx * I_TP_BLOCK_SIZE)

        for b_block_idx in range(NUM_B_BLOCKS):
            gup_buffer_idx = (i_tp_block_idx * NUM_B_BLOCKS + b_block_idx) % BUFFER_DEGREE
            # Perform Gup Forward and Save Intermediate States
            if skip_gate_proj:
                _load_gate_up_projection_checkpoint(
                    gate_up_proj_act_checkpoint_T,
                    up_activation[gup_buffer_idx],
                    NUM_B_TILES,
                    B_TILE_SIZE,
                    B_DIM,
                    blk,
                    I_TP_DIM,
                    1,
                    i_tp_global_offset,
                    b_block_idx,
                    B_BLOCK_SIZE,
                    valid_i_block,
                    checkpoint_load_temp=checkpoint_load_temp,
                    checkpoint_transpose_psum=checkpoint_transpose_psum,
                )
                for b_tile_idx in range(NUM_B_TILES):
                    global_b_tile_idx = b_block_idx * NUM_B_TILES + b_tile_idx
                    _zero_invalid_packed_rows(
                        up_activation[gup_buffer_idx][:, b_tile_idx, 0:valid_i_block],
                        packed_token_masks[global_b_tile_idx],
                        sbm,
                    )
                apply_activation(
                    dst=block_gate_up_mult[:, :, 0:valid_i_block],
                    data=up_activation[gup_buffer_idx][:, :, 0:valid_i_block],
                    act_fn=activation_type,
                )
            else:
                for gate_or_up in range(GATE_UP_WEIGHT_COUNT):
                    if gate_or_up == 0:
                        _load_gate_up_projection_checkpoint(
                            gate_up_proj_act_checkpoint_T,
                            gate_activation[gup_buffer_idx],
                            NUM_B_TILES,
                            B_TILE_SIZE,
                            B_DIM,
                            blk,
                            I_TP_DIM,
                            gate_or_up,
                            i_tp_global_offset,
                            b_block_idx,
                            B_BLOCK_SIZE,
                            valid_i_block,
                            checkpoint_load_temp=checkpoint_load_temp,
                            checkpoint_transpose_psum=checkpoint_transpose_psum,
                        )
                        for b_tile_idx in range(NUM_B_TILES):
                            global_b_tile_idx = b_block_idx * NUM_B_TILES + b_tile_idx
                            _zero_invalid_packed_rows(
                                gate_activation[gup_buffer_idx][:, b_tile_idx, 0:valid_i_block],
                                packed_token_masks[global_b_tile_idx],
                                sbm,
                            )
                        apply_activation(
                            dst=gate_silu_activation[:, :, 0:valid_i_block],
                            data=gate_activation[gup_buffer_idx][:, :, 0:valid_i_block],
                            act_fn=activation_type,
                        )
                    else:
                        _load_gate_up_projection_checkpoint(
                            gate_up_proj_act_checkpoint_T,
                            up_activation[gup_buffer_idx],
                            NUM_B_TILES,
                            B_TILE_SIZE,
                            B_DIM,
                            blk,
                            I_TP_DIM,
                            gate_or_up,
                            i_tp_global_offset,
                            b_block_idx,
                            B_BLOCK_SIZE,
                            valid_i_block,
                            checkpoint_load_temp=checkpoint_load_temp,
                            checkpoint_transpose_psum=checkpoint_transpose_psum,
                        )
                        for b_tile_idx in range(NUM_B_TILES):
                            global_b_tile_idx = b_block_idx * NUM_B_TILES + b_tile_idx
                            _zero_invalid_packed_rows(
                                up_activation[gup_buffer_idx][:, b_tile_idx, 0:valid_i_block],
                                packed_token_masks[global_b_tile_idx],
                                sbm,
                            )
                        nisa.tensor_tensor(
                            dst=block_gate_up_mult[:, :, 0:valid_i_block],
                            op=nl.multiply,
                            data1=gate_silu_activation[:, :, 0:valid_i_block],
                            data2=up_activation[gup_buffer_idx][:, :, 0:valid_i_block],
                        )

            # Store block_gate_up_mult to gate_up_multipy_output_hbm
            for b_tile_idx in range(NUM_B_TILES):
                b_offset = scratch_row_offset + b_block_idx * B_BLOCK_SIZE + b_tile_idx * B_TILE_SIZE
                nisa.dma_copy(
                    dst=gate_up_multipy_output_hbm.ap(
                        pattern=[[I_TP_DIM, B_TILE_SIZE], [1, valid_i_block]],
                        offset=b_offset * I_TP_DIM + i_tp_global_offset,
                    ),
                    src=block_gate_up_mult[:, b_tile_idx, 0:valid_i_block],
                    dge_mode=dge_mode.hwdge,
                )

            result_buffer_idx = (i_tp_block_idx * NUM_B_BLOCKS + b_block_idx) % BUFFER_DEGREE

            for h_block_idx in range(NUM_H_BLOCKS):
                h_block_start = h_block_idx * H_BLOCK_SIZE
                valid_h_block = min(H_BLOCK_SIZE, H_DIM_SHARDED - h_block_start)
                # Global H offset for DMA addressing into full [E, I_TP, H] tensors
                h_block_start_global = H_SHARD_OFFSET + h_block_start

                down_projection_weight_transposed = sbm.alloc_stack(
                    (H_TILE_SIZE, NUM_H_TILES, I_TP_BLOCK_SIZE), dtype=compute_dtype, buffer=nl.sbuf, align=32
                )
                down_proj_output_grad_transposed = sbm.alloc_stack(
                    (H_TILE_SIZE, NUM_H_TILES, B_BLOCK_SIZE),
                    dtype=compute_dtype,
                    buffer=nl.sbuf,
                    align=32,  # DMA transpose requires 32-byte alignment
                )

                # Load and Transpose DP Weights using HWDGE dma_copy + nc_transpose
                for i_tile_idx in range(NUM_I_TP_TILES):
                    i_tile_start = i_tile_idx * I_TP_TILE_SIZE
                    if i_tile_start >= valid_i_block:
                        break
                    valid_i_tile = min(I_TP_TILE_SIZE, valid_i_block - i_tile_start)

                    for i_inner_idx in range(NUM_I_TP_INNER_TILES):
                        i_inner_start = i_inner_idx * TILE_SIZE
                        if i_inner_start >= valid_i_tile:
                            break
                        # Use global I offset for weight loading
                        i_tp_offset = i_tp_global_offset + i_tile_start + i_inner_start
                        valid_i_inner = min(TILE_SIZE, valid_i_tile - i_inner_start)
                        buffer_idx = i_inner_idx % BUFFER_DEGREE
                        down_proj_weight_src = _expert_ap(
                            down_projection_weight,
                            [[H_DIM, valid_i_inner], [1, valid_h_block]],
                            i_tp_offset * H_DIM + h_block_start_global,
                            block_expert,
                        )
                        if down_projection_weight.dtype == compute_dtype:
                            nisa.dma_copy(
                                dst=down_proj_weight_temp[buffer_idx][0:valid_i_inner, 0:valid_h_block],
                                src=down_proj_weight_src,
                                dge_mode=dge_mode.hwdge,
                            )
                        else:
                            nisa.dma_copy(
                                dst=down_proj_weight_stage[buffer_idx][0:valid_i_inner, 0:valid_h_block],
                                src=down_proj_weight_src,
                                dge_mode=dge_mode.hwdge,
                            )
                            nisa.tensor_copy(
                                dst=down_proj_weight_temp[buffer_idx][0:valid_i_inner, 0:valid_h_block],
                                src=down_proj_weight_stage[buffer_idx][0:valid_i_inner, 0:valid_h_block],
                            )
                        for h_tile_idx in range(NUM_H_TILES):
                            h_tile_start = h_tile_idx * H_TILE_SIZE
                            if h_tile_start >= valid_h_block:
                                break
                            valid_h_tile = min(H_TILE_SIZE, valid_h_block - h_tile_start)
                            transpose_psum_idx += 1
                            transpose_psum_idx = transpose_psum_idx % NUM_HW_PSUM_BANKS

                            down_proj_weight_transposed_psum = nl.ndarray(
                                (H_TILE_SIZE, TILE_SIZE),
                                dtype=compute_dtype,
                                buffer=nl.psum,
                                address=(0, transpose_psum_idx * PSUM_BANK_SIZE),
                            )
                            nisa.nc_transpose(
                                dst=down_proj_weight_transposed_psum[0:valid_h_tile, 0:valid_i_inner],
                                data=down_proj_weight_temp[buffer_idx][
                                    0:valid_i_inner, nl.ds(h_tile_start, valid_h_tile)
                                ],
                            )
                            i_dst_offset = i_tile_start + i_inner_start
                            nisa.tensor_copy(
                                dst=down_projection_weight_transposed[
                                    0:valid_h_tile, h_tile_idx, nl.ds(i_dst_offset, valid_i_inner)
                                ],
                                src=down_proj_weight_transposed_psum[0:valid_h_tile, 0:valid_i_inner],
                            )

                # Load and Transpose down_proj_output_grad
                # Affinity H: load from block-local down_proj_output_grad_hbm[B, H]
                for h_tile_idx in range(NUM_H_TILES):
                    h_tile_start = h_tile_idx * H_TILE_SIZE
                    if h_tile_start >= valid_h_block:
                        break
                    valid_h_tile = min(H_TILE_SIZE, valid_h_block - h_tile_start)
                    _direct_transpose_2d(
                        dst=down_proj_output_grad_transposed,
                        dst_row_stride=NUM_H_TILES * B_BLOCK_SIZE,
                        dst_offset=(h_tile_idx * B_BLOCK_SIZE),
                        src=down_proj_output_grad_hbm,
                        src_row_stride=H_DIM,
                        src_offset=(scratch_row_offset + b_block_idx * B_BLOCK_SIZE) * H_DIM
                        + h_block_start_global
                        + h_tile_start,
                        n_rows=B_BLOCK_SIZE,
                        m_cols=valid_h_tile,
                    )

                # Matmul [B, H] @ [H, I] - now using full H (no sharding)
                for b_tile_idx in range(NUM_B_TILES):
                    b_tile_start = b_tile_idx * B_TILE_SIZE

                    for i_tile_idx in range(NUM_I_TP_TILES):
                        i_tile_start = i_tile_idx * I_TP_TILE_SIZE
                        if i_tile_start >= valid_i_block:
                            break
                        valid_i_tile = min(I_TP_TILE_SIZE, valid_i_block - i_tile_start)

                        # Psum address after transpose buffers (use separate bank range)
                        matmul_psum_idx += 1
                        matmul_psum_idx = matmul_psum_idx % NUM_HW_PSUM_BANKS
                        result_psum = nl.ndarray(
                            (B_TILE_SIZE, I_TP_TILE_SIZE),
                            dtype=nl.float32,
                            buffer=nl.psum,
                            address=(0, matmul_psum_idx * PSUM_BANK_SIZE),
                        )
                        for h_tile_idx in range(NUM_H_TILES):
                            h_tile_start_inner = h_tile_idx * H_TILE_SIZE
                            if h_tile_start_inner >= valid_h_block:
                                break
                            valid_h_tile = min(H_TILE_SIZE, valid_h_block - h_tile_start_inner)
                            nisa.nc_matmul(
                                dst=result_psum[:, 0:valid_i_tile],
                                stationary=down_proj_output_grad_transposed[
                                    0:valid_h_tile, h_tile_idx, nl.ds(b_tile_start, B_TILE_SIZE)
                                ],
                                moving=down_projection_weight_transposed[
                                    0:valid_h_tile, h_tile_idx, nl.ds(i_tile_start, valid_i_tile)
                                ],
                            )

                        if h_block_idx == 0:
                            nisa.tensor_copy(
                                src=result_psum[:, 0:valid_i_tile],
                                dst=partial_block_gate_up_mult_grad[result_buffer_idx][
                                    :, b_tile_idx, nl.ds(i_tile_start, valid_i_tile)
                                ],
                            )
                        else:
                            nisa.tensor_tensor(
                                data1=result_psum[:, 0:valid_i_tile],
                                data2=partial_block_gate_up_mult_grad[result_buffer_idx][
                                    :, b_tile_idx, nl.ds(i_tile_start, valid_i_tile)
                                ],
                                dst=partial_block_gate_up_mult_grad[result_buffer_idx][
                                    :, b_tile_idx, nl.ds(i_tile_start, valid_i_tile)
                                ],
                                op=nl.add,
                            )

                sbm.increment_section()

            # Activation backward over the whole block.
            act_bwd_b = slice(0, NUM_B_TILES)
            down_proj_input_grad = partial_block_gate_up_mult_grad[result_buffer_idx]

            if skip_gate_proj:
                apply_activation_dx(
                    dst=up_activation_grad[:, act_bwd_b, 0:valid_i_block],
                    data=up_activation[gup_buffer_idx][:, act_bwd_b, 0:valid_i_block],
                    act_fn=activation_type,
                )
                nisa.tensor_tensor(
                    dst=up_activation_grad[:, act_bwd_b, 0:valid_i_block],
                    op=nl.multiply,
                    data1=up_activation_grad[:, act_bwd_b, 0:valid_i_block],
                    data2=down_proj_input_grad[:, act_bwd_b, 0:valid_i_block],
                )
            else:
                nisa.tensor_tensor(
                    dst=up_activation_grad[:, act_bwd_b, 0:valid_i_block],
                    op=nl.multiply,
                    data1=down_proj_input_grad[:, act_bwd_b, 0:valid_i_block],
                    data2=gate_silu_activation[:, act_bwd_b, 0:valid_i_block],
                )

            # Apply gradient clamping for linear activation (up) backward pass
            if clamp_limits.linear_clamp_upper_limit != None or clamp_limits.linear_clamp_lower_limit != None:
                nisa.memset(linear_clamp_mask1[:, act_bwd_b, :], value=1.0)
                nisa.memset(linear_clamp_mask2[:, act_bwd_b, :], value=1.0)

                if clamp_limits.linear_clamp_upper_limit != None:
                    nisa.tensor_scalar(
                        dst=linear_clamp_mask1[:, act_bwd_b, 0:valid_i_block],
                        data=up_activation[gup_buffer_idx][:, act_bwd_b, 0:valid_i_block],
                        op0=nl.less,
                        operand0=clamp_limits.linear_clamp_upper_limit,
                    )

                if clamp_limits.linear_clamp_lower_limit != None:
                    nisa.tensor_scalar(
                        dst=linear_clamp_mask2[:, act_bwd_b, 0:valid_i_block],
                        data=up_activation[gup_buffer_idx][:, act_bwd_b, 0:valid_i_block],
                        op0=nl.greater,
                        operand0=clamp_limits.linear_clamp_lower_limit,
                    )

                nisa.tensor_tensor(
                    dst=linear_clamp_mask[:, act_bwd_b, 0:valid_i_block],
                    data1=linear_clamp_mask1[:, act_bwd_b, 0:valid_i_block],
                    data2=linear_clamp_mask2[:, act_bwd_b, 0:valid_i_block],
                    op=nl.logical_and,
                )

                nisa.tensor_tensor(
                    dst=up_activation_grad[:, act_bwd_b, 0:valid_i_block],
                    op=nl.multiply,
                    data1=up_activation_grad[:, act_bwd_b, 0:valid_i_block],
                    data2=linear_clamp_mask[:, act_bwd_b, 0:valid_i_block],
                )

            nisa.tensor_tensor(
                dst=silu_gate_grad[:, act_bwd_b, 0:valid_i_block],
                op=nl.multiply,
                data1=down_proj_input_grad[:, act_bwd_b, 0:valid_i_block],
                data2=up_activation[gup_buffer_idx][:, act_bwd_b, 0:valid_i_block],
            )

            apply_activation_dx(
                dst=silu_dx_gate[:, act_bwd_b, 0:valid_i_block],
                data=gate_activation[gup_buffer_idx][:, act_bwd_b, 0:valid_i_block],
                act_fn=activation_type,
            )

            nisa.tensor_tensor(
                dst=gate_activation_grad[:, act_bwd_b, 0:valid_i_block],
                op=nl.multiply,
                data1=silu_gate_grad[:, act_bwd_b, 0:valid_i_block],
                data2=silu_dx_gate[:, act_bwd_b, 0:valid_i_block],
            )

            # Apply gradient clamping for non-linear activation backward pass
            if clamp_limits.non_linear_clamp_upper_limit != None or clamp_limits.non_linear_clamp_lower_limit != None:
                nisa.memset(clamp_mask1[:, act_bwd_b, :], value=1.0)
                nisa.memset(clamp_mask2[:, act_bwd_b, :], value=1.0)

                if clamp_limits.non_linear_clamp_upper_limit != None:
                    nisa.tensor_scalar(
                        dst=clamp_mask1[:, act_bwd_b, 0:valid_i_block],
                        data=gate_activation[gup_buffer_idx][:, act_bwd_b, 0:valid_i_block],
                        op0=nl.less,
                        operand0=clamp_limits.non_linear_clamp_upper_limit,
                    )

                if clamp_limits.non_linear_clamp_lower_limit != None:
                    nisa.tensor_scalar(
                        dst=clamp_mask2[:, act_bwd_b, 0:valid_i_block],
                        data=gate_activation[gup_buffer_idx][:, act_bwd_b, 0:valid_i_block],
                        op0=nl.greater,
                        operand0=clamp_limits.non_linear_clamp_lower_limit,
                    )

                nisa.tensor_tensor(
                    dst=clamp_mask[:, act_bwd_b, 0:valid_i_block],
                    data1=clamp_mask1[:, act_bwd_b, 0:valid_i_block],
                    data2=clamp_mask2[:, act_bwd_b, 0:valid_i_block],
                    op=nl.logical_and,
                )

                nisa.tensor_tensor(
                    dst=gate_activation_grad[:, act_bwd_b, 0:valid_i_block],
                    op=nl.multiply,
                    data1=gate_activation_grad[:, act_bwd_b, 0:valid_i_block],
                    data2=clamp_mask[:, act_bwd_b, 0:valid_i_block],
                )

            # Write gate/up gradients to HBM — each core stores its B tile range
            store_b_start = 0
            store_b_end = NUM_B_TILES
            for b_tile_idx in range(store_b_start, store_b_end):
                b_offset = scratch_row_offset + b_block_idx * B_BLOCK_SIZE + b_tile_idx * B_TILE_SIZE
                if not skip_gate_proj:
                    nisa.dma_copy(
                        dst=gate_up_proj_output_grad_hbm.ap(
                            pattern=[[GATE_UP_WEIGHT_COUNT * I_TP_DIM, B_TILE_SIZE], [1, valid_i_block]],
                            offset=b_offset * GATE_UP_WEIGHT_COUNT * I_TP_DIM + 0 * I_TP_DIM + i_tp_global_offset,
                        ),
                        src=gate_activation_grad[:, b_tile_idx, 0:valid_i_block],
                        dge_mode=dge_mode.hwdge,
                    )
                nisa.dma_copy(
                    dst=gate_up_proj_output_grad_hbm.ap(
                        pattern=[[GATE_UP_WEIGHT_COUNT * I_TP_DIM, B_TILE_SIZE], [1, valid_i_block]],
                        offset=b_offset * GATE_UP_WEIGHT_COUNT * I_TP_DIM + 1 * I_TP_DIM + i_tp_global_offset,
                    ),
                    src=up_activation_grad[:, b_tile_idx, 0:valid_i_block],
                    dge_mode=dge_mode.hwdge,
                )

    sbm.close_scope()

    if manage_scope:
        sbm.close_scope()
    nisa.core_barrier(gate_up_proj_output_grad_hbm, (0, 1))
    nisa.core_barrier(gate_up_multipy_output_hbm, (0, 1))


def _compute_down_projection_weight_grad(
    gate_up_multipy_output_hbm,
    down_proj_output_grad_hbm,
    down_projection_weight_grad,
    shard_id,
    num_shards,
    compute_dtype,
    block_idx,
    sbm,
    BLOCK_H=1,
    BLOCK_B=2,
    BLOCK_I_TP=2,
    manage_scope=True,
    BUFFER_DEGREE=3,
    block_expert=None,
    num_rows=None,
    overwrite=False,
    weight_grad_out=None,
    store_accumulator=True,
    block_rows=None,
):
    """
    Compute down projection weight gradient with H-dimension sharding.

    Performs matmul of gate_up_multiply_output^T @ down_proj_output_grad to compute
    the weight gradient. Each shard processes H/num_shards of the hidden dimension.

    Args:
        gate_up_multipy_output_hbm (nl.ndarray): [rows, I_TP], Gate * up product (group scratch).
        down_proj_output_grad_hbm (nl.ndarray): [rows, H], Down projection output gradient.
        down_projection_weight_grad (nl.ndarray): [E, I_TP, H], Output weight gradient.
        shard_id (int): Current shard ID.
        num_shards (int): Number of LNC shards.
        compute_dtype: Computation data type.
        block_idx (int): Current block index.
        sbm (SbufManager): SBUF memory manager.
        BLOCK_H (int): H dimension blocking factor.
        BLOCK_B (int): B dimension blocking factor.
        BLOCK_I_TP (int): I dimension blocking factor.
        num_rows (int): Leading scratch rows to contract (all of them when None).
        overwrite (bool): Store the result instead of adding it to the weight gradient.
        weight_grad_out (nl.ndarray): [E, I_TP, H], Also store the result in this tensor's dtype.
        store_accumulator (bool): Store the result in ``down_projection_weight_grad``.
        block_rows (int): Rows per packed block (all contracted rows when None).

    Returns:
        None: Weight gradient is accumulated in-place.

    Notes:
        - weight_grad[expert, :, H_shard] += gate_up_mult^T @ down_proj_grad
        - Each shard writes to its H/num_shards portion.
        - The fp32 additions follow the one-block-at-a-time order: each block's rows are summed
          on their own (one PSUM chain per ``BLOCK_B`` row tiles, the chains of a block added in
          order), and every block's sum is added to the running accumulator in block order. Without
          ``overwrite`` the running accumulator starts from the stored weight gradient, so the
          result is bitwise the same for any grouping of the blocks.
    """
    TILE_SIZE = nl.tile_size.gemm_stationary_fmax
    PSUM_SIZE = nl.tile_size.gemm_moving_fmax
    B_DIM = gate_up_multipy_output_hbm.shape[0] if num_rows == None else num_rows
    BLOCK_ROWS = B_DIM if block_rows == None else block_rows
    E, I_TP_DIM, H_DIM = down_projection_weight_grad.shape
    # Convert to Python int to ensure compile-time constants

    H_DIM_SHARDED = H_DIM // num_shards
    H_SHARD_OFFSET = H_DIM_SHARDED * shard_id

    B_TILE_SIZE = min(TILE_SIZE, BLOCK_ROWS)
    H_TILE_SIZE = min(PSUM_SIZE, H_DIM_SHARDED)
    I_TP_TILE_SIZE = TILE_SIZE

    H_BLOCK_SIZE = min(BLOCK_H * H_TILE_SIZE, H_DIM_SHARDED)
    I_TP_BLOCK_SIZE = min(BLOCK_I_TP * I_TP_TILE_SIZE, I_TP_DIM)
    B_BLOCK_SIZE = min(BLOCK_B * B_TILE_SIZE, BLOCK_ROWS)
    kernel_assert(
        BLOCK_ROWS % B_BLOCK_SIZE == 0 and B_DIM % BLOCK_ROWS == 0,
        f"Down weight grad: {B_BLOCK_SIZE}-row chains must tile the {BLOCK_ROWS}-row blocks of {B_DIM} rows",
    )
    # PSUM chains per block: each block's chains are summed on their own before the running add.
    CHAINS_PER_BLOCK = BLOCK_ROWS // B_BLOCK_SIZE

    NUM_H_TILES = div_ceil(H_BLOCK_SIZE, H_TILE_SIZE)
    NUM_I_TP_TILES = div_ceil(I_TP_BLOCK_SIZE, I_TP_TILE_SIZE)
    NUM_B_TILES = div_ceil(B_BLOCK_SIZE, B_TILE_SIZE)

    NUM_I_TP_BLOCKS = div_ceil(I_TP_DIM, I_TP_BLOCK_SIZE)
    NUM_H_BLOCKS = div_ceil(H_DIM_SHARDED, H_BLOCK_SIZE)
    NUM_B_BLOCKS = div_ceil(B_DIM, B_BLOCK_SIZE)

    matmul_psum_idx = 0
    if manage_scope:
        sbm.open_scope(name=f"Down Projection Weight Grad")

    result_tiles = []
    block_sum_tiles = []
    out_tiles = []

    for n_buffer in range(BUFFER_DEGREE):
        # Weight-grad accumulators follow grad-output HBM dtype (adaptive): bf16 -> baseline
        # (fits SBUF); fp32 caller -> fp32 full-precision cross-expert accum.
        result_tiles.append(
            sbm.alloc_stack(
                (I_TP_TILE_SIZE, NUM_I_TP_TILES, H_BLOCK_SIZE),
                dtype=down_projection_weight_grad.dtype,
                align=32,
            )
        )
        if weight_grad_out != None:
            out_tiles.append(
                sbm.alloc_stack(
                    (I_TP_TILE_SIZE, NUM_I_TP_TILES, H_BLOCK_SIZE),
                    dtype=weight_grad_out.dtype,
                    align=32,
                )
            )
        if CHAINS_PER_BLOCK > 1:
            block_sum_tiles.append(
                sbm.alloc_stack(
                    (I_TP_TILE_SIZE, NUM_I_TP_TILES, H_BLOCK_SIZE),
                    dtype=down_projection_weight_grad.dtype,
                    align=32,
                )
            )

    sbm.open_scope(name=f"Down Projection Weight Grad Double buffer", interleave_degree=BUFFER_DEGREE)

    for h_block_idx in range(NUM_H_BLOCKS):
        h_block_start = h_block_idx * H_BLOCK_SIZE
        valid_h_block = min(H_BLOCK_SIZE, H_DIM_SHARDED - h_block_start)

        for i_block_idx in range(NUM_I_TP_BLOCKS):
            i_block_start = i_block_idx * I_TP_BLOCK_SIZE
            valid_i_block = min(I_TP_BLOCK_SIZE, I_TP_DIM - i_block_start)

            result_tile_idx = (h_block_idx * NUM_I_TP_BLOCKS + i_block_idx) % BUFFER_DEGREE
            acc = result_tiles[result_tile_idx]
            num_full_i_tp_tiles = valid_i_block // I_TP_TILE_SIZE
            partial_i_tile = valid_i_block % I_TP_TILE_SIZE
            weight_grad_ap = None
            if num_full_i_tp_tiles > 0:
                weight_grad_ap = _expert_ap(
                    down_projection_weight_grad,
                    [
                        [H_DIM, I_TP_TILE_SIZE],
                        [H_DIM * I_TP_TILE_SIZE, num_full_i_tp_tiles],
                        [1, valid_h_block],
                    ],
                    i_block_start * H_DIM + H_SHARD_OFFSET + h_block_start,
                    block_expert,
                )
            partial_weight_grad_ap = None
            if partial_i_tile > 0:
                partial_i_offset = i_block_start + num_full_i_tp_tiles * I_TP_TILE_SIZE
                partial_weight_grad_ap = _expert_ap(
                    down_projection_weight_grad,
                    [[H_DIM, partial_i_tile], [1, 1], [1, valid_h_block]],
                    partial_i_offset * H_DIM + H_SHARD_OFFSET + h_block_start,
                    block_expert,
                )
            # Accumulate: the running sum starts from the stored weight gradient, and every block
            # is added to it in order.
            if not overwrite:
                if num_full_i_tp_tiles > 0:
                    nisa.dma_copy(
                        dst=acc[:, 0:num_full_i_tp_tiles, 0:valid_h_block],
                        src=weight_grad_ap,
                        dge_mode=dge_mode.hwdge,
                    )
                if partial_i_tile > 0:
                    nisa.dma_copy(
                        dst=acc[0:partial_i_tile, num_full_i_tp_tiles, 0:valid_h_block],
                        src=partial_weight_grad_ap,
                        dge_mode=dge_mode.hwdge,
                    )

            for b_block_idx in range(NUM_B_BLOCKS):
                chain_idx = b_block_idx % CHAINS_PER_BLOCK
                # The first block of an overwriting call starts the running sum.
                into_acc = CHAINS_PER_BLOCK == 1 or (overwrite and b_block_idx < CHAINS_PER_BLOCK)
                # A chain is copied when it starts a sum: the running sum of an overwriting call,
                # or a block's own sum; every other chain is added.
                starts_sum = (overwrite and b_block_idx == 0) if into_acc else chain_idx == 0
                lhs_tiles = sbm.alloc_stack(
                    (B_TILE_SIZE, NUM_B_TILES, I_TP_BLOCK_SIZE),
                    dtype=compute_dtype,
                    name=f"down_wgrad_lhs_blk{block_idx}_h{h_block_idx}_i{i_block_idx}_b{b_block_idx}",
                    align=32,
                )
                rhs_tiles = sbm.alloc_stack(
                    (B_TILE_SIZE, NUM_B_TILES, H_BLOCK_SIZE),
                    dtype=compute_dtype,
                    name=f"down_wgrad_rhs_blk{block_idx}_h{h_block_idx}_i{i_block_idx}_b{b_block_idx}",
                    align=32,
                )

                for b_tile_idx in range(NUM_B_TILES):
                    b_offset = b_block_idx * B_BLOCK_SIZE + b_tile_idx * B_TILE_SIZE
                    i_offset = i_block_start
                    h_offset = H_SHARD_OFFSET + h_block_start

                    nisa.dma_copy(
                        dst=lhs_tiles[:, b_tile_idx, 0:valid_i_block],
                        src=gate_up_multipy_output_hbm.ap(
                            pattern=[[I_TP_DIM, B_TILE_SIZE], [1, valid_i_block]],
                            offset=b_offset * I_TP_DIM + i_offset,
                        ),
                    )

                    nisa.dma_copy(
                        dst=rhs_tiles[:, b_tile_idx, 0:valid_h_block],
                        src=down_proj_output_grad_hbm.ap(
                            pattern=[[H_DIM, B_TILE_SIZE], [1, valid_h_block]],
                            offset=b_offset * H_DIM + h_offset,
                        ),
                    )
                for h_tile_idx in range(NUM_H_TILES):
                    h_tile_start = h_tile_idx * H_TILE_SIZE
                    if h_tile_start >= valid_h_block:
                        break
                    valid_h_tile = min(H_TILE_SIZE, valid_h_block - h_tile_start)

                    for i_tile_idx in range(NUM_I_TP_TILES):
                        i_tile_start = i_tile_idx * I_TP_TILE_SIZE
                        if i_tile_start >= valid_i_block:
                            break

                        matmul_psum_idx += 1
                        matmul_psum_idx = matmul_psum_idx % NUM_HW_PSUM_BANKS

                        valid_i_tile = min(I_TP_TILE_SIZE, valid_i_block - i_tile_start)
                        result_psum = nl.ndarray(
                            (I_TP_TILE_SIZE, H_TILE_SIZE),
                            buffer=nl.psum,
                            dtype=nl.float32,
                            address=(0, matmul_psum_idx * PSUM_BANK_SIZE),
                        )
                        for b_tile_idx in range(NUM_B_TILES):
                            nisa.nc_matmul(
                                dst=result_psum[0:valid_i_tile, 0:valid_h_tile],
                                stationary=lhs_tiles[:, b_tile_idx, nl.ds(i_tile_start, valid_i_tile)],
                                moving=rhs_tiles[:, b_tile_idx, nl.ds(h_tile_start, valid_h_tile)],
                            )

                        acc_region = acc[0:valid_i_tile, i_tile_idx, nl.ds(h_tile_start, valid_h_tile)]
                        dst_region = acc_region
                        if not into_acc:
                            dst_region = block_sum_tiles[result_tile_idx][
                                0:valid_i_tile, i_tile_idx, nl.ds(h_tile_start, valid_h_tile)
                            ]
                        if starts_sum:
                            nisa.tensor_copy(
                                src=result_psum[0:valid_i_tile, 0:valid_h_tile],
                                dst=dst_region,
                                engine=nisa.scalar_engine,
                            )
                        else:
                            nisa.tensor_tensor(
                                data1=result_psum[0:valid_i_tile, 0:valid_h_tile],
                                data2=dst_region,
                                dst=dst_region,
                                op=nl.add,
                            )
                        if not into_acc and chain_idx == CHAINS_PER_BLOCK - 1:
                            nisa.tensor_tensor(data1=acc_region, data2=dst_region, dst=acc_region, op=nl.add)

                sbm.increment_section()

            # Store the running sum - all full I_TP tiles in a single DMA, then the partial one
            if num_full_i_tp_tiles > 0:
                if store_accumulator:
                    nisa.dma_copy(
                        dst=weight_grad_ap,
                        src=acc[:, 0:num_full_i_tp_tiles, 0:valid_h_block],
                        dge_mode=dge_mode.hwdge,
                    )
                if weight_grad_out != None:
                    nisa.tensor_copy(
                        dst=out_tiles[result_tile_idx][:, 0:num_full_i_tp_tiles, 0:valid_h_block],
                        src=acc[:, 0:num_full_i_tp_tiles, 0:valid_h_block],
                    )
                    nisa.dma_copy(
                        dst=_expert_ap(
                            weight_grad_out,
                            [
                                [H_DIM, I_TP_TILE_SIZE],
                                [H_DIM * I_TP_TILE_SIZE, num_full_i_tp_tiles],
                                [1, valid_h_block],
                            ],
                            i_block_start * H_DIM + H_SHARD_OFFSET + h_block_start,
                            block_expert,
                        ),
                        src=out_tiles[result_tile_idx][:, 0:num_full_i_tp_tiles, 0:valid_h_block],
                        dge_mode=dge_mode.hwdge,
                    )

            if partial_i_tile > 0:
                last_tile_idx = num_full_i_tp_tiles
                if store_accumulator:
                    nisa.dma_copy(
                        dst=partial_weight_grad_ap,
                        src=acc[0:partial_i_tile, last_tile_idx, 0:valid_h_block],
                        dge_mode=dge_mode.hwdge,
                    )
                if weight_grad_out != None:
                    nisa.tensor_copy(
                        dst=out_tiles[result_tile_idx][0:partial_i_tile, last_tile_idx, 0:valid_h_block],
                        src=acc[0:partial_i_tile, last_tile_idx, 0:valid_h_block],
                    )
                    nisa.dma_copy(
                        dst=_expert_ap(
                            weight_grad_out,
                            [[H_DIM, partial_i_tile], [1, 1], [1, valid_h_block]],
                            partial_i_offset * H_DIM + H_SHARD_OFFSET + h_block_start,
                            block_expert,
                        ),
                        src=out_tiles[result_tile_idx][0:partial_i_tile, last_tile_idx, 0:valid_h_block],
                        dge_mode=dge_mode.hwdge,
                    )

    sbm.close_scope()
    if manage_scope:
        sbm.close_scope()


def _compute_hidden_states_grad(
    gate_up_proj_output_grad_hbm,
    scratch_row_offset,
    gate_up_proj_weight,
    hidden_states_grad,
    shard_id,
    num_shards,
    compute_dtype,
    blk,
    sbm,
    BLOCK_H=1,
    BLOCK_B=2,
    BLOCK_I_TP=2,
    manage_scope=True,
    BUFFER_DEGREE=3,
    skip_gate_proj=False,
    block_expert=None,
):
    """
    Compute hidden states gradient with H-dimension sharding.

    Performs matmul of gate_up_proj_output_grad @ gate_up_proj_weight to compute
    the hidden states gradient. Each shard processes H/num_shards of the hidden dimension.

    Args:
        gate_up_proj_output_grad_hbm (nl.ndarray): [rows, 2, I_TP], Group scratch of the gate/up
            projection gradients.
        scratch_row_offset (int): This block's first row in the scratch.
        gate_up_proj_weight (nl.ndarray): [E, H, 2, I_TP], Gate/up projection weights.
        hidden_states_grad (nl.ndarray): [T, H], Output hidden states gradient.
        shard_id (int): Current shard ID.
        num_shards (int): Number of LNC shards.
        compute_dtype: Computation data type.
        blk (tuple): The block, as in ``_block_rows``.
        sbm (SbufManager): SBUF memory manager.
        BLOCK_H (int): H dimension blocking factor.
        BLOCK_B (int): B dimension blocking factor.
        BLOCK_I_TP (int): I dimension blocking factor.

    Returns:
        None: Hidden states gradient is written in place.

    Notes:
        - hidden_grad[:, H_shard] = sum(gate_up_grad @ gate_up_weight, axis=gate_or_up)
        - Writes this block's rows of the hidden-state gradient directly.
    """

    TILE_SIZE = nl.tile_size.gemm_stationary_fmax
    PSUM_SIZE = nl.tile_size.gemm_moving_fmax
    _, GATE_UP_WEIGHT_COUNT, I_TP_DIM = gate_up_proj_output_grad_hbm.shape
    block_idx = blk[0]
    B_DIM = blk[3]
    _, H_DIM = hidden_states_grad.shape
    H_DIM_SHARDED = H_DIM // num_shards
    H_SHARD_OFFSET = H_DIM_SHARDED * shard_id

    B_TILE_SIZE = min(TILE_SIZE, B_DIM)
    H_TILE_SIZE = min(PSUM_SIZE, H_DIM_SHARDED)
    I_TP_TILE_SIZE = min(TILE_SIZE, I_TP_DIM)

    H_BLOCK_SIZE = min(BLOCK_H * H_TILE_SIZE, H_DIM_SHARDED)
    I_TP_BLOCK_SIZE = min(BLOCK_I_TP * I_TP_TILE_SIZE, I_TP_DIM)
    B_BLOCK_SIZE = min(BLOCK_B * B_TILE_SIZE, B_DIM)

    NUM_H_TILES = div_ceil(H_BLOCK_SIZE, H_TILE_SIZE)
    NUM_I_TP_TILES = div_ceil(I_TP_BLOCK_SIZE, I_TP_TILE_SIZE)
    NUM_B_TILES = div_ceil(B_BLOCK_SIZE, B_TILE_SIZE)

    NUM_I_TP_BLOCKS = div_ceil(I_TP_DIM, I_TP_BLOCK_SIZE)
    NUM_H_BLOCKS = div_ceil(H_DIM_SHARDED, H_BLOCK_SIZE)
    NUM_B_BLOCKS = div_ceil(B_DIM, B_BLOCK_SIZE)

    NUM_H_INNER_TILES = div_ceil(H_TILE_SIZE, TILE_SIZE)
    if manage_scope:
        sbm.open_scope(name=f"Hidden States Grad")

    matmul_psum_idx = 0
    transpose_psum_idx = 0
    result_tiles = []
    rhs_temp = []
    # Weights in another dtype than the matmuls' load as is and are cast on an engine: a DMA
    # that converts the dtype does not run on hardware.
    rhs_stage = []
    for n_buffer in range(BUFFER_DEGREE):
        rhs_temp.append(
            sbm.alloc_stack(
                (TILE_SIZE, NUM_H_INNER_TILES, I_TP_BLOCK_SIZE),
                dtype=compute_dtype,
                align=32,
            )
        )
        if gate_up_proj_weight.dtype != compute_dtype:
            rhs_stage.append(
                sbm.alloc_stack(
                    (TILE_SIZE, NUM_H_INNER_TILES, I_TP_BLOCK_SIZE), dtype=gate_up_proj_weight.dtype, align=32
                )
            )
        # Cross-expert RMW accumulator follows the grad-output HBM dtype (adaptive):
        # bf16 caller -> bf16 (== baseline, fits SBUF); fp32 caller -> fp32
        # so the RMW load+add stays dtype-matched with HBM.
        result_tiles.append(
            sbm.alloc_stack(
                (B_TILE_SIZE, NUM_B_TILES, H_BLOCK_SIZE),
                dtype=hidden_states_grad.dtype,
                align=32,
            )
        )

    sbm.open_scope(interleave_degree=BUFFER_DEGREE, name=f"hidden_grad Buffer")

    for b_block_idx in range(NUM_B_BLOCKS):
        for h_block_idx in range(NUM_H_BLOCKS):
            # Compute valid H size for this block
            h_block_start = h_block_idx * H_BLOCK_SIZE
            valid_h_block = min(H_BLOCK_SIZE, H_DIM_SHARDED - h_block_start)

            result_buffer_idx = (b_block_idx * NUM_H_BLOCKS + h_block_idx) % BUFFER_DEGREE

            for gate_or_up in range(GATE_UP_WEIGHT_COUNT):
                for i_block_idx in range(NUM_I_TP_BLOCKS):
                    # Compute valid I size for this block
                    i_block_start = i_block_idx * I_TP_BLOCK_SIZE
                    valid_i_block = min(I_TP_BLOCK_SIZE, I_TP_DIM - i_block_start)

                    lhs_tiles = sbm.alloc_stack(
                        (I_TP_TILE_SIZE, NUM_I_TP_TILES, B_BLOCK_SIZE),
                        dtype=compute_dtype,
                        align=32,
                        name=f"hidden_grad_lhs_blk{block_idx}_b{b_block_idx}_h{h_block_idx}_g{gate_or_up}_i{i_block_idx}",
                    )
                    rhs_tiles = sbm.alloc_stack(
                        (I_TP_TILE_SIZE, NUM_I_TP_TILES, H_BLOCK_SIZE),
                        dtype=compute_dtype,
                        name=f"hidden_grad_rhs_blk{block_idx}_b{b_block_idx}_h{h_block_idx}_g{gate_or_up}_i{i_block_idx}",
                        align=32,
                    )

                    # Load lhs_tiles from gate_up_proj_output_grad_hbm [B, 2, I_TP] with dma_transpose.
                    # When skip_gate_proj=True and gate_or_up==0, the gate slot is uninitialized
                    # (forward only writes the up slot). Memset lhs_tiles to zero and skip the DMA.
                    if skip_gate_proj and gate_or_up == 0:
                        nisa.memset(lhs_tiles[:, :, :], value=0.0)
                    for i_tile_idx in range(NUM_I_TP_TILES):
                        if skip_gate_proj and gate_or_up == 0:
                            break  # already zeroed above; don't DMA garbage from gate slot
                        i_tile_start = i_tile_idx * I_TP_TILE_SIZE
                        if i_tile_start >= valid_i_block:
                            break
                        valid_i_tile = min(I_TP_TILE_SIZE, valid_i_block - i_tile_start)
                        i_offset = i_block_start + i_tile_start
                        _direct_transpose_2d(
                            dst=lhs_tiles,
                            dst_row_stride=NUM_I_TP_TILES * B_BLOCK_SIZE,
                            dst_offset=i_tile_idx * B_BLOCK_SIZE,
                            src=gate_up_proj_output_grad_hbm,
                            src_row_stride=GATE_UP_WEIGHT_COUNT * I_TP_DIM,
                            src_offset=(scratch_row_offset + b_block_idx * B_BLOCK_SIZE)
                            * GATE_UP_WEIGHT_COUNT
                            * I_TP_DIM
                            + gate_or_up * I_TP_DIM
                            + i_offset,
                            n_rows=B_BLOCK_SIZE,
                            m_cols=valid_i_tile,
                        )

                    # Load rhs_tiles from gate_up_proj_weight [E, H, 2, I_TP] with bulk DMA + transpose
                    for h_tile in TiledRange(valid_h_block, H_TILE_SIZE):
                        rhs_temp_buffer_idx = h_tile.index % BUFFER_DEGREE
                        num_full_h_inner_tiles = h_tile.size // TILE_SIZE
                        partial_h_inner = h_tile.size % TILE_SIZE
                        h_abs_offset = h_block_start + h_tile.start_offset

                        # Bulk DMA: load all full TILE_SIZE inner tiles in a single instruction
                        if num_full_h_inner_tiles > 0:
                            weight_src = _expert_ap(
                                gate_up_proj_weight,
                                [
                                    [GATE_UP_WEIGHT_COUNT * I_TP_DIM, TILE_SIZE],
                                    [GATE_UP_WEIGHT_COUNT * I_TP_DIM * TILE_SIZE, num_full_h_inner_tiles],
                                    [1, valid_i_block],
                                ],
                                (H_SHARD_OFFSET + h_abs_offset) * GATE_UP_WEIGHT_COUNT * I_TP_DIM
                                + gate_or_up * I_TP_DIM
                                + i_block_start,
                                block_expert,
                            )
                            if gate_up_proj_weight.dtype == compute_dtype:
                                nisa.dma_copy(
                                    dst=rhs_temp[rhs_temp_buffer_idx][:, 0:num_full_h_inner_tiles, 0:valid_i_block],
                                    src=weight_src,
                                    dge_mode=dge_mode.hwdge,
                                )
                            else:
                                nisa.dma_copy(
                                    dst=rhs_stage[rhs_temp_buffer_idx][:, 0:num_full_h_inner_tiles, 0:valid_i_block],
                                    src=weight_src,
                                    dge_mode=dge_mode.hwdge,
                                )
                                nisa.tensor_copy(
                                    dst=rhs_temp[rhs_temp_buffer_idx][:, 0:num_full_h_inner_tiles, 0:valid_i_block],
                                    src=rhs_stage[rhs_temp_buffer_idx][:, 0:num_full_h_inner_tiles, 0:valid_i_block],
                                )

                        # Handle partial last inner tile
                        if partial_h_inner > 0:
                            partial_h_offset = H_SHARD_OFFSET + h_abs_offset + num_full_h_inner_tiles * TILE_SIZE
                            partial_weight_src = _expert_ap(
                                gate_up_proj_weight,
                                [
                                    [GATE_UP_WEIGHT_COUNT * I_TP_DIM, partial_h_inner],
                                    [1, 1],
                                    [1, valid_i_block],
                                ],
                                partial_h_offset * GATE_UP_WEIGHT_COUNT * I_TP_DIM
                                + gate_or_up * I_TP_DIM
                                + i_block_start,
                                block_expert,
                            )
                            if gate_up_proj_weight.dtype == compute_dtype:
                                nisa.dma_copy(
                                    dst=rhs_temp[rhs_temp_buffer_idx][
                                        0:partial_h_inner, num_full_h_inner_tiles, 0:valid_i_block
                                    ],
                                    src=partial_weight_src,
                                    dge_mode=dge_mode.hwdge,
                                )
                            else:
                                nisa.dma_copy(
                                    dst=rhs_stage[rhs_temp_buffer_idx][
                                        0:partial_h_inner, num_full_h_inner_tiles, 0:valid_i_block
                                    ],
                                    src=partial_weight_src,
                                    dge_mode=dge_mode.hwdge,
                                )
                                nisa.tensor_copy(
                                    dst=rhs_temp[rhs_temp_buffer_idx][
                                        0:partial_h_inner, num_full_h_inner_tiles, 0:valid_i_block
                                    ],
                                    src=rhs_stage[rhs_temp_buffer_idx][
                                        0:partial_h_inner, num_full_h_inner_tiles, 0:valid_i_block
                                    ],
                                )

                        # Transpose each inner tile from rhs_temp into rhs_tiles
                        for h_inner in TiledRange(h_tile, TILE_SIZE):
                            for i_tile_idx in range(NUM_I_TP_TILES):
                                i_tile_start = i_tile_idx * I_TP_TILE_SIZE
                                if i_tile_start >= valid_i_block:
                                    break
                                valid_i_tile = min(I_TP_TILE_SIZE, valid_i_block - i_tile_start)
                                transpose_psum_idx += 1
                                transpose_psum_idx = transpose_psum_idx % NUM_HW_PSUM_BANKS
                                rhs_transposed_psum = nl.ndarray(
                                    (I_TP_TILE_SIZE, TILE_SIZE),
                                    dtype=compute_dtype,
                                    buffer=nl.psum,
                                    address=(0, transpose_psum_idx * PSUM_BANK_SIZE),
                                )
                                nisa.nc_transpose(
                                    dst=rhs_transposed_psum[0:valid_i_tile, 0 : h_inner.size],
                                    data=rhs_temp[rhs_temp_buffer_idx][
                                        0 : h_inner.size, h_inner.index, nl.ds(i_tile_start, valid_i_tile)
                                    ],
                                )
                                nisa.tensor_copy(
                                    dst=rhs_tiles[
                                        0:valid_i_tile, i_tile_idx, nl.ds(h_inner.start_offset, h_inner.size)
                                    ],
                                    src=rhs_transposed_psum[0:valid_i_tile, 0 : h_inner.size],
                                    engine=nisa.scalar_engine,
                                )

                    # Matmul: [B, I_TP] @ [I_TP, H] -> [B, H]
                    for b_tile_idx in range(NUM_B_TILES):
                        b_tile_start = b_tile_idx * B_TILE_SIZE
                        for h_tile_idx in range(NUM_H_TILES):
                            h_tile_start = h_tile_idx * H_TILE_SIZE
                            if h_tile_start >= valid_h_block:
                                break
                            valid_h_tile = min(H_TILE_SIZE, valid_h_block - h_tile_start)
                            matmul_psum_idx += 1
                            matmul_psum_idx = matmul_psum_idx % NUM_HW_PSUM_BANKS
                            result_psum = nl.ndarray(
                                (B_TILE_SIZE, H_TILE_SIZE),
                                buffer=nl.psum,
                                dtype=nl.float32,
                                address=(0, matmul_psum_idx * PSUM_BANK_SIZE),
                            )
                            for i_tile_idx in range(NUM_I_TP_TILES):
                                i_tile_start = i_tile_idx * I_TP_TILE_SIZE
                                if i_tile_start >= valid_i_block:
                                    break
                                valid_i_tile = min(I_TP_TILE_SIZE, valid_i_block - i_tile_start)
                                nisa.nc_matmul(
                                    dst=result_psum[:, 0:valid_h_tile],
                                    stationary=lhs_tiles[0:valid_i_tile, i_tile_idx, nl.ds(b_tile_start, B_TILE_SIZE)],
                                    moving=rhs_tiles[0:valid_i_tile, i_tile_idx, nl.ds(h_tile_start, valid_h_tile)],
                                )
                            if i_block_idx == 0 and (gate_or_up == 0 or (skip_gate_proj and gate_or_up == 1)):
                                nisa.tensor_copy(
                                    dst=result_tiles[result_buffer_idx][
                                        :, b_tile_idx, nl.ds(h_tile_start, valid_h_tile)
                                    ],
                                    src=result_psum[:, 0:valid_h_tile],
                                )
                            else:
                                nisa.tensor_tensor(
                                    dst=result_tiles[result_buffer_idx][
                                        :, b_tile_idx, nl.ds(h_tile_start, valid_h_tile)
                                    ],
                                    op=nl.add,
                                    data1=result_tiles[result_buffer_idx][
                                        :, b_tile_idx, nl.ds(h_tile_start, valid_h_tile)
                                    ],
                                    data2=result_psum[:, 0:valid_h_tile],
                                )

                    sbm.increment_section()

            # Write hidden states grad
            for b_tile_idx in range(NUM_B_TILES):
                global_tile_idx = b_block_idx * NUM_B_TILES + b_tile_idx
                h_offset = h_block_idx * H_BLOCK_SIZE

                nisa.dma_copy(
                    dst=_block_rows(
                        hidden_states_grad,
                        [[H_DIM, B_TILE_SIZE], [1, valid_h_block]],
                        global_tile_idx * B_TILE_SIZE,
                        blk,
                        col_offset=H_SHARD_OFFSET + h_offset,
                    ),
                    src=result_tiles[result_buffer_idx][:, b_tile_idx, 0:valid_h_block],
                )

    sbm.close_scope()
    if manage_scope:
        sbm.close_scope()
    # Dynamic packed blocks reuse SBUF addresses; drain hidden-gradient DMAs before the next iteration.
    if num_shards == 1:
        nisa.core_barrier(hidden_states_grad, (0))
    else:
        nisa.core_barrier(hidden_states_grad, (0, 1))


def _compute_gate_up_projection_weight_grad(
    gate_up_proj_output_grad_hbm,
    hidden_states,
    gate_up_proj_weight_grad,
    shard_id,
    num_shards,
    compute_dtype,
    group_blocks,
    sbm,
    BLOCK_H=1,
    BLOCK_B=2,
    BLOCK_I_TP=1,
    manage_scope=True,
    BUFFER_DEGREE=3,
    skip_gate_proj=False,
    packed_token_masks=None,
    block_expert=None,
    overwrite=False,
    weight_grad_out=None,
    store_accumulator=True,
):
    """
    Compute gate and up projection weight gradient with H-dimension sharding.

    Performs matmul of hidden_states^T @ gate_up_proj_output_grad to compute
    the weight gradient. Each shard processes H/num_shards of the hidden dimension.

    Args:
        gate_up_proj_output_grad_hbm (nl.ndarray): [rows, 2, I_TP], Gate/up projection gradients
            (group scratch); its leading ``len(group_blocks) * B`` rows are contracted.
        hidden_states (nl.ndarray): [T, H], Input hidden states.
        gate_up_proj_weight_grad (nl.ndarray): [E, H, 2, I_TP], Output weight gradient.
        shard_id (int): Current shard ID.
        num_shards (int): Number of LNC shards.
        compute_dtype: Computation data type.
        group_blocks (list): The group's blocks in scratch order, as in ``_block_rows``.
        sbm (SbufManager): SBUF memory manager.
        BLOCK_H (int): H dimension blocking factor.
        BLOCK_B (int): B dimension blocking factor.
        BLOCK_I_TP (int): I dimension blocking factor.
        packed_token_masks (list): Row masks of every 128-row tile of the group.
        overwrite (bool): Store the result instead of adding it to the weight gradient.
        weight_grad_out (nl.ndarray): [E, H, 2, I_TP], Also store the result in this tensor's dtype.
        store_accumulator (bool): Store the result in ``gate_up_proj_weight_grad``.

    Returns:
        None: Weight gradient is accumulated in-place.

    Notes:
        - weight_grad[expert, H_shard, gate_or_up, :] += hidden_states^T @ gate_up_grad
        - Each shard writes to its H/num_shards portion.
        - The fp32 additions follow the one-block-at-a-time order, as in the down projection
          weight gradient: without ``overwrite`` the running sum starts from the stored weight
          gradient and each block's sum is added to it in block order.
    """
    TILE_SIZE = nl.tile_size.gemm_stationary_fmax
    PSUM_SIZE = nl.tile_size.gemm_moving_fmax
    _, GATE_UP_WEIGHT_COUNT, I_TP_DIM = gate_up_proj_output_grad_hbm.shape
    block_idx = group_blocks[0][0]
    PACKED_BLOCK_SIZE = group_blocks[0][3]
    B_DIM = len(group_blocks) * PACKED_BLOCK_SIZE
    _, H_DIM = hidden_states.shape
    H_DIM_SHARDED = H_DIM // num_shards
    H_SHARD_OFFSET = H_DIM_SHARDED * shard_id

    B_TILE_SIZE = min(TILE_SIZE, PACKED_BLOCK_SIZE)
    H_TILE_SIZE = min(TILE_SIZE, H_DIM_SHARDED)
    I_TP_TILE_SIZE = min(PSUM_SIZE, I_TP_DIM)

    H_BLOCK_SIZE = min(BLOCK_H * H_TILE_SIZE, H_DIM_SHARDED)
    I_TP_BLOCK_SIZE = min(BLOCK_I_TP * I_TP_TILE_SIZE, I_TP_DIM)
    B_BLOCK_SIZE = min(BLOCK_B * B_TILE_SIZE, PACKED_BLOCK_SIZE)
    kernel_assert(
        PACKED_BLOCK_SIZE % B_BLOCK_SIZE == 0,
        f"Gate/up weight grad: {B_BLOCK_SIZE}-row chains must tile the {PACKED_BLOCK_SIZE}-row blocks",
    )
    # PSUM chains per block: each block's chains are summed on their own before the running add.
    CHAINS_PER_BLOCK = PACKED_BLOCK_SIZE // B_BLOCK_SIZE

    NUM_H_TILES = div_ceil(H_BLOCK_SIZE, H_TILE_SIZE)
    NUM_I_TP_TILES = div_ceil(I_TP_BLOCK_SIZE, I_TP_TILE_SIZE)
    NUM_B_TILES = div_ceil(B_BLOCK_SIZE, B_TILE_SIZE)

    NUM_I_TP_BLOCKS = div_ceil(I_TP_DIM, I_TP_BLOCK_SIZE)
    NUM_H_BLOCKS = div_ceil(H_DIM_SHARDED, H_BLOCK_SIZE)
    NUM_B_BLOCKS = div_ceil(B_DIM, B_BLOCK_SIZE)

    if manage_scope:
        sbm.open_scope(name=f"Gate Up Weight Grad")

    weight_grad_accum = []
    block_sum_tiles = []
    matmul_psum_idx = 0

    for n_buffer in range(BUFFER_DEGREE):
        # Weight-grad accumulators follow grad-output HBM dtype (adaptive): bf16 -> baseline
        # (fits SBUF); fp32 caller -> fp32 full-precision cross-expert accum.
        weight_grad_accum.append(
            sbm.alloc_stack((H_TILE_SIZE, NUM_H_TILES, I_TP_BLOCK_SIZE), dtype=gate_up_proj_weight_grad.dtype, align=32)
        )
        if CHAINS_PER_BLOCK > 1:
            block_sum_tiles.append(
                sbm.alloc_stack(
                    (H_TILE_SIZE, NUM_H_TILES, I_TP_BLOCK_SIZE), dtype=gate_up_proj_weight_grad.dtype, align=32
                )
            )
    out_tiles = []
    if weight_grad_out != None:
        for n_buffer in range(BUFFER_DEGREE):
            out_tiles.append(
                sbm.alloc_stack((H_TILE_SIZE, NUM_H_TILES, I_TP_BLOCK_SIZE), dtype=weight_grad_out.dtype, align=32)
            )

    def _store_out(src, pattern, offset, dst_tile):
        """Cast ``src`` into ``dst_tile`` and store it at ``pattern``/``offset`` of the output."""
        nisa.tensor_copy(dst=dst_tile, src=src)
        nisa.dma_copy(
            dst=_expert_ap(weight_grad_out, pattern, offset, block_expert), src=dst_tile, dge_mode=dge_mode.hwdge
        )

    sbm.open_scope(name=f"Gate Up Weight Grad Double Buffer", interleave_degree=BUFFER_DEGREE)
    # Process one (h_tile, i_tile) at a time to minimize memory
    for h_block_idx in range(NUM_H_BLOCKS):
        h_block_start = h_block_idx * H_BLOCK_SIZE
        valid_h_block = min(H_BLOCK_SIZE, H_DIM_SHARDED - h_block_start)

        for gate_or_up in range(GATE_UP_WEIGHT_COUNT):
            for i_block_idx in range(NUM_I_TP_BLOCKS):
                i_block_start = i_block_idx * I_TP_BLOCK_SIZE
                valid_i_block = min(I_TP_BLOCK_SIZE, I_TP_DIM - i_block_start)

                # Small accumulator: allocate OUTSIDE inner scope so it survives close_scope()

                result_buffer_idx = (
                    h_block_idx * GATE_UP_WEIGHT_COUNT + gate_or_up * NUM_I_TP_BLOCKS + i_block_idx
                ) % BUFFER_DEGREE
                acc = weight_grad_accum[result_buffer_idx]
                num_full_h_tiles = valid_h_block // H_TILE_SIZE
                partial_h_tile = valid_h_block % H_TILE_SIZE
                full_pattern = [
                    [GATE_UP_WEIGHT_COUNT * I_TP_DIM, H_TILE_SIZE],
                    [GATE_UP_WEIGHT_COUNT * I_TP_DIM * H_TILE_SIZE, num_full_h_tiles],
                    [1, valid_i_block],
                ]
                full_offset = (H_SHARD_OFFSET + h_block_start) * GATE_UP_WEIGHT_COUNT * I_TP_DIM
                full_offset = full_offset + gate_or_up * I_TP_DIM + i_block_start
                partial_pattern = [[GATE_UP_WEIGHT_COUNT * I_TP_DIM, partial_h_tile], [1, 1], [1, valid_i_block]]
                partial_offset = (
                    (H_SHARD_OFFSET + h_block_start + num_full_h_tiles * H_TILE_SIZE) * GATE_UP_WEIGHT_COUNT * I_TP_DIM
                    + gate_or_up * I_TP_DIM
                    + i_block_start
                )
                # Accumulate: the running sum starts from the stored weight gradient, and every
                # block is added to it in order.
                if not overwrite:
                    if num_full_h_tiles > 0:
                        nisa.dma_copy(
                            dst=acc[:, 0:num_full_h_tiles, 0:valid_i_block],
                            src=_expert_ap(gate_up_proj_weight_grad, full_pattern, full_offset, block_expert),
                            dge_mode=dge_mode.hwdge,
                        )
                    if partial_h_tile > 0:
                        nisa.dma_copy(
                            dst=acc[0:partial_h_tile, num_full_h_tiles, 0:valid_i_block],
                            src=_expert_ap(gate_up_proj_weight_grad, partial_pattern, partial_offset, block_expert),
                            dge_mode=dge_mode.hwdge,
                        )
                for b_block_idx in range(NUM_B_BLOCKS):
                    chain_idx = b_block_idx % CHAINS_PER_BLOCK
                    # The first block of an overwriting call starts the running sum.
                    into_acc = CHAINS_PER_BLOCK == 1 or (overwrite and b_block_idx < CHAINS_PER_BLOCK)
                    # A chain is copied when it starts a sum: the running sum of an overwriting
                    # call, or a block's own sum; every other chain is added.
                    starts_sum = (overwrite and b_block_idx == 0) if into_acc else chain_idx == 0
                    gate_up_proj_output_grad = sbm.alloc_stack(
                        (B_TILE_SIZE, NUM_B_TILES, valid_i_block),
                        dtype=compute_dtype,
                        name=f"gup_wgrad_ograd_blk{block_idx}_h{h_block_idx}_g{gate_or_up}_i{i_block_idx}_b{b_block_idx}",
                        align=32,
                    )
                    block_hidden_states = sbm.alloc_stack(
                        (B_TILE_SIZE, NUM_B_TILES, valid_h_block),
                        dtype=compute_dtype,
                        name=f"gup_wgrad_hidden_blk{block_idx}_h{h_block_idx}_g{gate_or_up}_i{i_block_idx}_b{b_block_idx}",
                        align=32,
                    )

                    # When skip_gate_proj=True and gate_or_up==0, the gate slot of
                    # gate_up_proj_output_grad_hbm is uninitialized. Zero out the SBUF
                    # buffer instead of loading garbage.
                    if skip_gate_proj and gate_or_up == 0:
                        nisa.memset(gate_up_proj_output_grad[:, :, 0:valid_i_block], value=0.0)

                    for b_tile_idx in range(NUM_B_TILES):
                        global_tile_idx = b_block_idx * NUM_B_TILES + b_tile_idx
                        b_offset = b_block_idx * B_BLOCK_SIZE + b_tile_idx * B_TILE_SIZE
                        # Skip the gate-slot DMA when skip_gate_proj=True (buffer already
                        # zeroed via memset above); always load block_hidden_states.
                        if not (skip_gate_proj and gate_or_up == 0):
                            nisa.dma_copy(
                                dst=gate_up_proj_output_grad[:, b_tile_idx, 0:valid_i_block],
                                src=gate_up_proj_output_grad_hbm.ap(
                                    pattern=[
                                        [GATE_UP_WEIGHT_COUNT * I_TP_DIM, B_TILE_SIZE],
                                        [1, 1],
                                        [1, valid_i_block],
                                    ],
                                    offset=b_offset * GATE_UP_WEIGHT_COUNT * I_TP_DIM
                                    + gate_or_up * I_TP_DIM
                                    + i_block_start,
                                ),
                            )

                        group_row = global_tile_idx * B_TILE_SIZE
                        nisa.dma_copy(
                            dst=block_hidden_states[:, b_tile_idx, 0:valid_h_block],
                            src=_block_rows(
                                hidden_states,
                                [[H_DIM, B_TILE_SIZE], [1, valid_h_block]],
                                group_row % PACKED_BLOCK_SIZE,
                                group_blocks[group_row // PACKED_BLOCK_SIZE],
                                col_offset=H_SHARD_OFFSET + h_block_start,
                            ),
                        )
                        _zero_invalid_packed_rows(
                            block_hidden_states[:, b_tile_idx, 0:valid_h_block],
                            packed_token_masks[global_tile_idx],
                            sbm,
                        )

                    for i_tile_idx in range(NUM_I_TP_TILES):
                        i_tile_start = i_tile_idx * I_TP_TILE_SIZE
                        if i_tile_start >= valid_i_block:
                            break
                        valid_i_tile = min(I_TP_TILE_SIZE, valid_i_block - i_tile_start)

                        for h_tile_idx in range(NUM_H_TILES):
                            h_tile_start = h_tile_idx * H_TILE_SIZE
                            if h_tile_start >= valid_h_block:
                                break
                            valid_h_tile = min(H_TILE_SIZE, valid_h_block - h_tile_start)
                            matmul_psum_idx += 1
                            matmul_psum_idx = matmul_psum_idx % NUM_HW_PSUM_BANKS

                            result_psum = nl.ndarray(
                                (H_TILE_SIZE, I_TP_TILE_SIZE),
                                buffer=nl.psum,
                                dtype=nl.float32,
                                address=(0, matmul_psum_idx * PSUM_BANK_SIZE),
                            )
                            for b_tile_idx in range(NUM_B_TILES):
                                nisa.nc_matmul(
                                    dst=result_psum[0:valid_h_tile, 0:valid_i_tile],
                                    stationary=block_hidden_states[:, b_tile_idx, nl.ds(h_tile_start, valid_h_tile)],
                                    moving=gate_up_proj_output_grad[:, b_tile_idx, nl.ds(i_tile_start, valid_i_tile)],
                                )

                            acc_region = acc[0:valid_h_tile, h_tile_idx, nl.ds(i_tile_start, valid_i_tile)]
                            dst_region = acc_region
                            if not into_acc:
                                dst_region = block_sum_tiles[result_buffer_idx][
                                    0:valid_h_tile, h_tile_idx, nl.ds(i_tile_start, valid_i_tile)
                                ]
                            if starts_sum:
                                nisa.tensor_copy(
                                    dst=dst_region,
                                    src=result_psum[0:valid_h_tile, 0:valid_i_tile],
                                    engine=nisa.scalar_engine,
                                )
                            else:
                                nisa.tensor_tensor(
                                    dst=dst_region,
                                    op=nl.add,
                                    data1=dst_region,
                                    data2=result_psum[0:valid_h_tile, 0:valid_i_tile],
                                )
                            if not into_acc and chain_idx == CHAINS_PER_BLOCK - 1:
                                nisa.tensor_tensor(dst=acc_region, op=nl.add, data1=acc_region, data2=dst_region)

                    sbm.increment_section()

                # Store the running sum - all full H tiles in a single DMA, then the partial one
                if num_full_h_tiles > 0:
                    if store_accumulator:
                        nisa.dma_copy(
                            dst=_expert_ap(gate_up_proj_weight_grad, full_pattern, full_offset, block_expert),
                            src=acc[:, 0:num_full_h_tiles, 0:valid_i_block],
                            dge_mode=dge_mode.hwdge,
                        )
                    if weight_grad_out != None:
                        _store_out(
                            acc[:, 0:num_full_h_tiles, 0:valid_i_block],
                            full_pattern,
                            full_offset,
                            out_tiles[result_buffer_idx][:, 0:num_full_h_tiles, 0:valid_i_block],
                        )

                if partial_h_tile > 0:
                    last_tile_idx = num_full_h_tiles
                    if store_accumulator:
                        nisa.dma_copy(
                            dst=_expert_ap(gate_up_proj_weight_grad, partial_pattern, partial_offset, block_expert),
                            src=acc[0:partial_h_tile, last_tile_idx, 0:valid_i_block],
                            dge_mode=dge_mode.hwdge,
                        )
                    if weight_grad_out != None:
                        _store_out(
                            acc[0:partial_h_tile, last_tile_idx, 0:valid_i_block],
                            partial_pattern,
                            partial_offset,
                            out_tiles[result_buffer_idx][0:partial_h_tile, last_tile_idx, 0:valid_i_block],
                        )

    sbm.close_scope()
    if manage_scope:
        sbm.close_scope()


def _create_packed_token_masks(valid_token_count, num_b_tiles, sbm):
    """Build validity masks for one direct-addressed packed block."""
    masks = []
    tile_size = nl.tile_size.gemm_stationary_fmax
    valid_count_broadcast = sbm.alloc_stack((tile_size, 1), dtype=nl.int32, align=32)
    stream_shuffle_broadcast(valid_token_count, valid_count_broadcast)
    for tile_idx in range(num_b_tiles):
        row_ids = sbm.alloc_stack((tile_size, 1), dtype=nl.int32, align=32)
        nisa.iota(dst=row_ids, pattern=[[0, 1]], offset=tile_idx * tile_size, channel_multiplier=1)
        mask = sbm.alloc_stack((tile_size, 1), dtype=nl.uint8, align=32)
        nisa.tensor_tensor(dst=mask, data1=row_ids, data2=valid_count_broadcast, op=nl.less)
        masks.append(mask)
    return masks


def _load_block_table_entry(table, block_idx, sbm, offset=0):
    """The int32 entry of block ``block_idx + offset`` of an [N, 1] table, into SBUF."""
    entry = sbm.alloc_stack((1, 1), dtype=nl.int32, align=32)
    nisa.dma_copy(
        dst=entry,
        src=table.ap(
            pattern=[[1, 1], [1, 1]],
            offset=offset,
            scalar_offset=block_idx,
            indirect_dim=0,
        ),
    )
    return entry


def _packed_group_widths(group_blocks):
    """Cascade widths: ``group_blocks`` (a power of two), then each smaller power of two."""
    kernel_assert(
        group_blocks >= 1 and (group_blocks & (group_blocks - 1)) == 0,
        f"packed_group_blocks must be a power of two, got {group_blocks}",
    )
    widths = []
    width = group_blocks
    while width >= 1:
        widths.append(width)
        width = width // 2
    return widths


def _allocate_packed_group_scratch(params, name_prefix):
    """Shared-HBM hand-off buffers of one group of ``params.group_blocks`` blocks.

    Block ``u`` of a group owns rows ``[u * B, (u + 1) * B)``: the cores exchange the
    down-projection output grad (dY), the gate/up output grad (dZ) and gate * up (A) through
    them, and the weight gradients contract every row of the group at once. They are
    allocated once, outside the dynamic loops, under fixed names, since shared buffers are
    matched across the cores by name.
    """
    rows = params.group_blocks * params.block_size
    H = params.hidden_states.shape[1]
    I_TP = params.down_proj_weight.shape[1]
    dtype = params.compute_dtype
    return (
        nl.ndarray(
            (rows, H), dtype=dtype, buffer=nl.shared_hbm, name=f"{name_prefix}packed_group_down_proj_output_grad"
        ),
        nl.ndarray(
            (rows, 2, I_TP),
            dtype=dtype,
            buffer=nl.shared_hbm,
            name=f"{name_prefix}packed_group_gate_up_proj_output_grad",
        ),
        nl.ndarray(
            (rows, I_TP), dtype=dtype, buffer=nl.shared_hbm, name=f"{name_prefix}packed_group_gate_up_multiply_output"
        ),
    )


def _zero_expert_weight_grads(gate_up_proj_weight_grad, down_proj_weight_grad, expert, num_shards, shard_id, sbm):
    """Zero this core's H shard of one expert's weight gradients (expert 0 when ``expert`` is None)."""
    TILE_SIZE = nl.tile_size.gemm_stationary_fmax
    _, H, GATE_OR_UP_WEIGHT_COUNT, I_TP = gate_up_proj_weight_grad.shape
    H_PER_SHARD = H // num_shards
    H_SHARD_OFFSET = H_PER_SHARD * shard_id
    sbm.open_scope(name="Packed weight gradient zero fill")
    zeros = sbm.alloc_stack((TILE_SIZE, GATE_OR_UP_WEIGHT_COUNT, I_TP), dtype=gate_up_proj_weight_grad.dtype, align=32)
    nisa.memset(zeros, value=0.0)
    for h_tile_idx in range(div_ceil(H_PER_SHARD, TILE_SIZE)):
        num_p = min(TILE_SIZE, H_PER_SHARD - h_tile_idx * TILE_SIZE)
        nisa.dma_copy(
            dst=_expert_ap(
                gate_up_proj_weight_grad,
                [[GATE_OR_UP_WEIGHT_COUNT * I_TP, num_p], [I_TP, GATE_OR_UP_WEIGHT_COUNT], [1, I_TP]],
                (H_SHARD_OFFSET + h_tile_idx * TILE_SIZE) * GATE_OR_UP_WEIGHT_COUNT * I_TP,
                expert,
            ),
            src=zeros[0:num_p, 0:GATE_OR_UP_WEIGHT_COUNT, 0:I_TP],
        )
    zeros = sbm.alloc_stack((TILE_SIZE, H_PER_SHARD), dtype=down_proj_weight_grad.dtype, align=32)
    nisa.memset(zeros, value=0.0)
    for i_tile_idx in range(div_ceil(I_TP, TILE_SIZE)):
        valid_i = min(TILE_SIZE, I_TP - TILE_SIZE * i_tile_idx)
        nisa.dma_copy(
            dst=_expert_ap(
                down_proj_weight_grad,
                [[H, valid_i], [1, H_PER_SHARD]],
                i_tile_idx * TILE_SIZE * H + H_SHARD_OFFSET,
                expert,
            ),
            src=zeros[0:valid_i, 0:H_PER_SHARD],
        )
    sbm.close_scope()


def _bias_grad_slices(params, num_shards, shard_id):
    """(tensor, row stride, first column, columns) of this core's bias-gradient slices.

    The down bias gradient [E, H] splits on H and the gate/up bias gradient [E, 2, I_TP] on I_TP,
    as the weight gradients split their work across the cores.
    """
    _, _, I_TP = params.gate_and_up_proj_bias_grad.shape
    H = params.down_proj_bias_grad.shape[1]
    H_SHARD, I_SHARD = H // num_shards, I_TP // num_shards
    slices = [(params.down_proj_bias_grad, H, H_SHARD * shard_id, H_SHARD)]
    for gate_or_up in range(2):
        slices.append((params.gate_and_up_proj_bias_grad, 2 * I_TP, gate_or_up * I_TP + I_SHARD * shard_id, I_SHARD))
    return slices


def _compute_bias_grads(params, scratch, num_shards, shard_id, sbm, num_rows, block_expert, overwrite):
    """Add the group's column sums of dY (down bias) and dZ (gate/up bias) to the bias gradients.

    The rows past each block's valid count are zero in both scratches, so every row of the group
    contracts. The scratches share their gradient's column layout ([rows, H] and [rows, 2, I_TP]).
    Each sum is a matmul with a column of ones; ``overwrite`` (the expert's first group) stores it
    without reading the gradient.
    """
    TILE_SIZE = nl.tile_size.gemm_stationary_fmax
    CHUNK = nl.tile_size.gemm_moving_fmax
    down_proj_output_grad_hbm, gate_up_proj_output_grad_hbm, _ = scratch
    sources = (down_proj_output_grad_hbm, gate_up_proj_output_grad_hbm, gate_up_proj_output_grad_hbm)
    sbm.open_scope(name="Packed bias gradients")
    ones = sbm.alloc_stack((TILE_SIZE, 1), dtype=params.compute_dtype, align=32)
    nisa.memset(ones, value=1.0)
    rows_tile = sbm.alloc_stack((TILE_SIZE, CHUNK), dtype=params.compute_dtype, align=32)
    acc = sbm.alloc_stack((1, CHUNK), dtype=nl.float32, align=32)
    psum_idx = 0
    for (grad, stride, first, columns), src in zip(_bias_grad_slices(params, num_shards, shard_id), sources):
        for chunk_start in range(0, columns, CHUNK):
            n = min(CHUNK, columns - chunk_start)
            psum_idx = (psum_idx + 1) % NUM_HW_PSUM_BANKS
            column_sum = nl.ndarray(
                (1, CHUNK), dtype=nl.float32, buffer=nl.psum, address=(0, psum_idx * PSUM_BANK_SIZE)
            )
            for row_start in range(0, num_rows, TILE_SIZE):
                nisa.dma_copy(
                    dst=rows_tile[0:TILE_SIZE, 0:n],
                    src=src.ap(pattern=[[stride, TILE_SIZE], [1, n]], offset=row_start * stride + first + chunk_start),
                )
                nisa.nc_matmul(
                    dst=column_sum[0:1, 0:n], stationary=ones[0:TILE_SIZE, 0:1], moving=rows_tile[0:TILE_SIZE, 0:n]
                )
            grad_ap = _expert_ap(grad, [[stride, 1], [1, n]], first + chunk_start, block_expert)
            if overwrite:
                nisa.tensor_copy(dst=acc[0:1, 0:n], src=column_sum[0:1, 0:n])
            else:
                nisa.dma_copy(dst=acc[0:1, 0:n], src=grad_ap)
                nisa.tensor_tensor(dst=acc[0:1, 0:n], data1=acc[0:1, 0:n], data2=column_sum[0:1, 0:n], op=nl.add)
            nisa.dma_copy(dst=grad_ap, src=acc[0:1, 0:n])
    sbm.close_scope()


def _zero_expert_bias_grads(params, expert, num_shards, shard_id, sbm):
    """Zero this core's slices of one expert's bias gradients (expert 0 when ``expert`` is None)."""
    CHUNK = nl.tile_size.gemm_moving_fmax
    sbm.open_scope(name="Packed bias gradient zero fill")
    zeros = sbm.alloc_stack((1, CHUNK), dtype=nl.float32, align=32)
    nisa.memset(zeros, value=0.0)
    for grad, grad_stride, first, columns in _bias_grad_slices(params, num_shards, shard_id):
        for chunk_start in range(0, columns, CHUNK):
            n = min(CHUNK, columns - chunk_start)
            nisa.dma_copy(
                dst=_expert_ap(grad, [[grad_stride, 1], [1, n]], first + chunk_start, expert), src=zeros[0:1, 0:n]
            )
    sbm.close_scope()


def _compute_packed_backward_group(
    params, num_shards, shard_id, sbm, group_start, width, overwrite, scratch, last=False
):
    """Every gradient of ``width`` consecutive blocks of one expert, from block ``group_start``.

    Per block, in table order, the down-projection output grad, the gate/up output grad and
    the hidden-state grad run as in a one-block body, on the block's rows of the group scratch,
    with the same per-block barriers: the hidden-state and affinity rows a block writes past its
    valid count (the next expert's first rows) are written before any later block's. Then both
    weight gradients contract all ``width * B`` rows in one pass and do one read-modify-write of
    the expert's accumulators, or, with ``overwrite`` (the expert's first group), store them
    without reading. The read-modify-write loads the accumulators first and adds each block's
    sum to them in block order, so the fp32 result is bitwise that of one block at a time. Block ``u`` is addressed as the runtime ``group_start`` plus the
    compile-time ``u``. Every group also stores the weight gradients in their output dtype (when it
    is not the accumulator's); with ``last`` (the group is always the expert's last) it stores only
    those. With bias gradients, the group's column sums of dY and dZ are added to them with one
    read-modify-write. Each column sum is one PSUM chain over all the group's rows, so unlike the
    weight gradients the fp32 bias gradients depend on how the blocks are grouped (in the last bits).
    """
    block_size = params.block_size
    num_b_tiles = div_ceil(block_size, nl.tile_size.gemm_stationary_fmax)
    bp = params.blocking_params
    down_proj_output_grad_hbm, gate_up_proj_output_grad_hbm, gate_up_multiply_output_hbm = scratch
    has_block_tables = params.packed_block_row_start != None
    tag = f"pg{width}{'o' if overwrite else 'a'}{'l' if last else ''}"

    sbm.open_scope(name=f"Packed group {tag}")
    base_prefix = sbm.get_name_prefix()
    block_expert = None
    if has_block_tables:
        # A group never spans an expert boundary, so its first block's expert is every block's.
        block_expert = _load_block_table_entry(params.packed_block_expert, group_start, sbm)
    group_blocks = []
    group_token_masks = []
    for block_offset in range(width):
        # Named tiles embed the block index, which is the same register for every block of
        # the group; the prefix keeps the names unique within the kernel.
        sbm.set_name_prefix(f"{base_prefix}{tag}b{block_offset}_")
        valid_token_count = _load_block_table_entry(
            params.packed_valid_token_count, group_start, sbm, offset=block_offset
        )
        block_row_start = None
        if has_block_tables:
            block_row_start = _load_block_table_entry(
                params.packed_block_row_start, group_start, sbm, offset=block_offset
            )
        blk = (group_start, block_offset, block_row_start, block_size)
        token_masks = _create_packed_token_masks(valid_token_count, num_b_tiles, sbm)
        group_blocks.append(blk)
        group_token_masks.extend(token_masks)
        scratch_row_offset = block_offset * block_size

        _compute_down_projection_output_grad(
            params.output_hidden_states_grad,
            params.expert_affinities_masked,
            params.expert_affinities_masked_grad,
            params.down_proj_act_checkpoint,
            blk,
            down_proj_output_grad_hbm,
            scratch_row_offset,
            params.compute_dtype,
            num_shards,
            shard_id,
            sbm,
            BLOCK_H=bp.down_proj_output_grad.block_h,
            packed_token_masks=token_masks,
            BUFFER_DEGREE=bp.down_proj_output_grad.buffer_degree,
        )
        _compute_gate_up_projection_output_grad(
            down_proj_output_grad_hbm=down_proj_output_grad_hbm,
            down_projection_weight=params.down_proj_weight,
            gate_up_proj_act_checkpoint_T=params.gate_up_proj_act_checkpoint_T,
            gate_up_proj_output_grad_hbm=gate_up_proj_output_grad_hbm,
            gate_up_multipy_output_hbm=gate_up_multiply_output_hbm,
            scratch_row_offset=scratch_row_offset,
            shard_id=shard_id,
            num_shards=num_shards,
            blk=blk,
            compute_dtype=params.compute_dtype,
            grad_accum_dtype=params.hidden_states_grad.dtype,
            activation_type=params.activation_type,
            skip_gate_proj=params.skip_gate_proj,
            sbm=sbm,
            clamp_limits=params.clamp_limits,
            BLOCK_H=bp.gate_up_output_grad.block_h,
            BLOCK_B=bp.gate_up_output_grad.block_b,
            BLOCK_I_TP=bp.gate_up_output_grad.block_i,
            BUFFER_DEGREE=bp.gate_up_output_grad.buffer_degree,
            packed_token_masks=token_masks,
            block_expert=block_expert,
        )
        _compute_hidden_states_grad(
            gate_up_proj_output_grad_hbm,
            scratch_row_offset,
            params.gate_up_proj_weight,
            params.hidden_states_grad,
            shard_id,
            num_shards,
            params.compute_dtype,
            blk,
            sbm=sbm,
            BLOCK_H=bp.hidden_grad.block_h,
            BLOCK_B=bp.hidden_grad.block_b,
            BLOCK_I_TP=bp.hidden_grad.block_i,
            BUFFER_DEGREE=bp.hidden_grad.buffer_degree,
            skip_gate_proj=params.skip_gate_proj,
            block_expert=block_expert,
        )
        # With block tables, a later block can overwrite this block's rows past its valid
        # count (the next expert's first rows), so drain this block's affinity-gradient rows.
        if has_block_tables and params.expert_affinities_masked_grad != None:
            nisa.core_barrier(params.expert_affinities_masked_grad, (0, 1) if num_shards > 1 else (0))

    sbm.set_name_prefix(f"{base_prefix}{tag}w_")
    if not overwrite:
        # The weight-gradient steps start from the accumulators the previous group of the
        # expert stored; drain those stores before loading them.
        cores = (0, 1) if num_shards > 1 else (0)
        nisa.core_barrier(params.gate_up_proj_weight_grad, cores)
        nisa.core_barrier(params.down_proj_weight_grad, cores)
        if params.down_proj_bias_grad != None:
            nisa.core_barrier(params.gate_and_up_proj_bias_grad, cores)
            nisa.core_barrier(params.down_proj_bias_grad, cores)
    _compute_gate_up_projection_weight_grad(
        gate_up_proj_output_grad_hbm,
        params.hidden_states,
        params.gate_up_proj_weight_grad,
        shard_id,
        num_shards,
        params.compute_dtype,
        group_blocks,
        sbm=sbm,
        BLOCK_H=bp.gate_up_weight_grad.block_h,
        BLOCK_B=bp.gate_up_weight_grad.block_b,
        BLOCK_I_TP=bp.gate_up_weight_grad.block_i,
        BUFFER_DEGREE=bp.gate_up_weight_grad.get_buffer_degree(params.gate_up_proj_weight_grad.dtype),
        skip_gate_proj=params.skip_gate_proj,
        packed_token_masks=group_token_masks,
        block_expert=block_expert,
        overwrite=overwrite,
        weight_grad_out=params.gate_up_proj_weight_grad_out,
        store_accumulator=not (last and params.gate_up_proj_weight_grad_out != None),
    )
    _compute_down_projection_weight_grad(
        gate_up_multiply_output_hbm,
        down_proj_output_grad_hbm,
        params.down_proj_weight_grad,
        shard_id,
        num_shards,
        params.compute_dtype,
        group_start,
        sbm=sbm,
        BLOCK_H=bp.down_weight_grad.get_block_h(params.down_proj_weight_grad.dtype),
        BLOCK_B=bp.down_weight_grad.block_b,
        BLOCK_I_TP=bp.down_weight_grad.block_i,
        BUFFER_DEGREE=bp.down_weight_grad.get_buffer_degree(params.down_proj_weight_grad.dtype),
        block_expert=block_expert,
        num_rows=width * block_size,
        overwrite=overwrite,
        block_rows=block_size,
        weight_grad_out=params.down_proj_weight_grad_out,
        store_accumulator=not (last and params.down_proj_weight_grad_out != None),
    )
    if params.down_proj_bias_grad != None:
        _compute_bias_grads(params, scratch, num_shards, shard_id, sbm, width * block_size, block_expert, overwrite)
    sbm.set_name_prefix(base_prefix)

    # The weight-gradient steps read the peer core's rows of the group scratch, and the next
    # group overwrites them. Synchronize the cores before the next group.
    if num_shards > 1:
        nisa.core_barrier(down_proj_output_grad_hbm, (0, 1))
        nisa.core_barrier(gate_up_proj_output_grad_hbm, (0, 1))
        nisa.core_barrier(gate_up_multiply_output_hbm, (0, 1))
    sbm.close_scope()


# Columns of the per-expert loop-bound table: block start, zero-fill trip count, the end of the
# first full group and of all full groups, then per smaller cascade width: the end of its
# first-group (overwrite) loop, and the start and end of its accumulate loop.
_BOUND_START, _BOUND_ZERO, _BOUND_FIRST_FULL_END, _BOUND_FULL_END, _BOUND_EXPERT = 0, 1, 2, 3, 4
_BOUND_LEVELS = 5


def _compute_expert_loop_bounds(counts, starts, num_experts, widths, sbm):
    """Loop bounds of every expert, from its block count and first block ([1, E] int32 SBUF).

    With n blocks, a top width W and F = n // W full groups, the expert runs its full groups,
    then at most one group of each smaller width w whose bit is set in n, in block order. Its
    first group overwrites the weight-gradient accumulators and every later one accumulates:
    the first full group when F > 0, else the group of the highest set bit of n. An expert
    without blocks zeros its accumulators instead. Returns a [1, K, E] int32 SBUF tile, K =
    5 + 3 * (len(widths) - 1), columns as described by the _BOUND_* indices.
    """
    num_levels = len(widths) - 1
    num_cols = _BOUND_LEVELS + 3 * num_levels
    bounds = sbm.alloc_stack((1, num_cols, num_experts), dtype=nl.int32, align=32)
    tmp = sbm.alloc_stack((1, num_experts), dtype=nl.int32, align=32)
    bit = sbm.alloc_stack((1, num_experts), dtype=nl.int32, align=32)
    first = sbm.alloc_stack((1, num_experts), dtype=nl.int32, align=32)

    def col(k):
        return bounds[0:1, k, 0:num_experts]

    top = widths[0]
    top_shift = top.bit_length() - 1
    nisa.tensor_copy(dst=col(_BOUND_START), src=starts)
    nisa.iota(dst=col(_BOUND_EXPERT), pattern=[[1, num_experts]], offset=0, channel_multiplier=0)
    # zero = 1 - min(n, 1)
    nisa.tensor_scalar(dst=tmp, data=counts, op0=nl.minimum, operand0=1, op1=nl.multiply, operand1=-1)
    nisa.tensor_scalar(dst=col(_BOUND_ZERO), data=tmp, op0=nl.add, operand0=1)
    # first full end = start + W * min(F, 1); full end = start + W * F
    # Bitwise and arithmetic ops do not combine in one instruction.
    nisa.tensor_scalar(dst=tmp, data=counts, op0=nl.right_shift, operand0=top_shift)
    nisa.tensor_scalar(dst=tmp, data=tmp, op0=nl.minimum, operand0=1, op1=nl.multiply, operand1=top)
    nisa.tensor_tensor(dst=col(_BOUND_FIRST_FULL_END), data1=tmp, data2=starts, op=nl.add)
    nisa.tensor_scalar(dst=tmp, data=counts, op0=nl.right_shift, operand0=top_shift)
    nisa.tensor_scalar(dst=tmp, data=tmp, op0=nl.multiply, operand0=top)
    nisa.tensor_tensor(dst=col(_BOUND_FULL_END), data1=tmp, data2=starts, op=nl.add)
    for level in range(num_levels):
        width = widths[level + 1]
        shift = width.bit_length() - 1
        ov_end = _BOUND_LEVELS + 3 * level
        acc_start, acc_end = ov_end + 1, ov_end + 2
        # bit = (n >> log2 w) & 1; first = 1 - min(n >> log2 2w, 1)
        nisa.tensor_scalar(dst=bit, data=counts, op0=nl.right_shift, operand0=shift)
        nisa.tensor_scalar(dst=bit, data=bit, op0=nl.bitwise_and, operand0=1)
        nisa.tensor_scalar(dst=first, data=counts, op0=nl.right_shift, operand0=shift + 1)
        nisa.tensor_scalar(dst=first, data=first, op0=nl.minimum, operand0=1, op1=nl.multiply, operand1=-1)
        nisa.tensor_scalar(dst=first, data=first, op0=nl.add, operand0=1)
        # Overwrite loop end: start + w * bit * first.
        nisa.tensor_tensor(dst=tmp, data1=bit, data2=first, op=nl.multiply)
        nisa.tensor_scalar(dst=tmp, data=tmp, op0=nl.multiply, operand0=width)
        nisa.tensor_tensor(dst=col(ov_end), data1=tmp, data2=starts, op=nl.add)
        # Accumulate loop: from start + (n rounded down to 2w), for w * bit * (1 - first) blocks.
        nisa.tensor_scalar(dst=tmp, data=counts, op0=nl.right_shift, operand0=shift + 1)
        nisa.tensor_scalar(dst=tmp, data=tmp, op0=nl.multiply, operand0=2 * width)
        nisa.tensor_tensor(dst=col(acc_start), data1=tmp, data2=starts, op=nl.add)
        nisa.tensor_scalar(dst=first, data=first, op0=nl.multiply, operand0=-1, op1=nl.add, operand1=1)
        nisa.tensor_tensor(dst=tmp, data1=bit, data2=first, op=nl.multiply)
        nisa.tensor_scalar(dst=tmp, data=tmp, op0=nl.multiply, operand0=width)
        nisa.tensor_tensor(dst=col(acc_end), data1=tmp, data2=col(acc_start), op=nl.add)
    return bounds


def _dynamic_loop(start, end, body, step=1):
    nl.fori_loop(start, end, body, step=step)


def _run_expert_groups(params, num_shards, shard_id, sbm, bound, with_expert, scratch):
    """The loops of one expert; ``bound(k)`` is its [1, 1] int32 SBUF loop bound of column k.

    ``with_expert`` addresses the weight gradients of expert ``bound(_BOUND_EXPERT)``, else
    of expert 0.

    Every bound derives from the block tables and the active block count, which both cores
    read identically, so the cores take identical trip counts and meet at every barrier.
    """
    widths = _packed_group_widths(params.group_blocks)

    def reg(col):
        r = nisa.register_alloc()
        nisa.register_load(r, bound(col))
        return r

    start = reg(_BOUND_START)
    expert = bound(_BOUND_EXPERT) if with_expert else None

    # An expert without blocks zeros the tensors its weight gradients are read from: the
    # outputs when the groups store them directly, else the accumulators.
    zero_gate_up = params.gate_up_proj_weight_grad_out
    if zero_gate_up == None:
        zero_gate_up = params.gate_up_proj_weight_grad
    zero_down = params.down_proj_weight_grad_out
    if zero_down == None:
        zero_down = params.down_proj_weight_grad

    def _zero_body(_):
        _zero_expert_weight_grads(zero_gate_up, zero_down, expert, num_shards, shard_id, sbm)
        if params.down_proj_bias_grad != None:
            _zero_expert_bias_grads(params, expert, num_shards, shard_id, sbm)
        # Drain the zero stores before the loop back edge: later loops reuse the zero tiles'
        # SBUF addresses.
        cores = (0, 1) if num_shards > 1 else (0)
        nisa.core_barrier(zero_gate_up, cores)
        nisa.core_barrier(zero_down, cores)
        if params.down_proj_bias_grad != None:
            nisa.core_barrier(params.gate_and_up_proj_bias_grad, cores)
            nisa.core_barrier(params.down_proj_bias_grad, cores)

    def _group_body(width, overwrite, last=False):
        def body(group_start):
            _compute_packed_backward_group(
                params, num_shards, shard_id, sbm, group_start, width, overwrite, scratch, last=last
            )

        return body

    _dynamic_loop(0, reg(_BOUND_ZERO), _zero_body)
    first_full_end = reg(_BOUND_FIRST_FULL_END)
    _dynamic_loop(start, first_full_end, _group_body(widths[0], True), step=widths[0])
    _dynamic_loop(first_full_end, reg(_BOUND_FULL_END), _group_body(widths[0], False), step=widths[0])
    for level in range(len(widths) - 1):
        width = widths[level + 1]
        ov_end = _BOUND_LEVELS + 3 * level
        # The one-block level runs last when it runs.
        last = level == len(widths) - 2
        _dynamic_loop(start, reg(ov_end), _group_body(width, True, last=last), step=width)
        _dynamic_loop(reg(ov_end + 1), reg(ov_end + 2), _group_body(width, False, last=last), step=width)


def _blockwise_mm_bwd_one_expert_packed(params, num_shards, shard_id, sbm):
    """Run the backward over the active blocks, expert by expert, in groups of blocks.

    The blocks of an expert are consecutive in table order (with tables, as the forward
    builds them; without tables there is one expert). Its blocks run in groups that never span
    an expert boundary: full groups of ``params.group_blocks`` blocks, then at most one group of
    each smaller power of two. Experts run in table order, so the rows a block writes past its
    valid count are rewritten by the next expert's blocks afterwards.
    """
    widths = _packed_group_widths(params.group_blocks)
    E = params.down_proj_weight.shape[0]
    N = params.N
    scratch = _allocate_packed_group_scratch(params, sbm.get_name_prefix())
    sbm.open_scope(name="Packed control")
    active = sbm.alloc_stack((1, 1), dtype=nl.int32, align=32)
    nisa.dma_copy(dst=active, src=params.packed_active_block_count)
    nisa.tensor_scalar(dst=active, data=active, op0=nl.minimum, operand0=N, op1=nl.maximum, operand1=0)
    starts = sbm.alloc_stack((1, E), dtype=nl.int32, align=32)
    if params.packed_block_row_start == None:
        bounds = _compute_expert_loop_bounds(active, _zeros_int32(starts), 1, widths, sbm)
        _run_expert_groups(params, num_shards, shard_id, sbm, lambda col: bounds[0:1, col, 0:1], False, scratch)
        sbm.close_scope()
        return

    # Blocks per expert: active blocks of the expert table with that expert.
    fp32 = nl.float32
    table = sbm.alloc_stack((1, N), dtype=nl.int32, align=32)
    nisa.dma_copy(dst=table, src=params.packed_block_expert.ap(pattern=[[N, 1], [1, N]], offset=0))
    table_f = sbm.alloc_stack((1, N), dtype=fp32, align=32)
    nisa.tensor_copy(dst=table_f, src=table)
    block_ids = sbm.alloc_stack((1, N), dtype=nl.int32, align=32)
    nisa.iota(dst=block_ids, pattern=[[1, N]], offset=0, channel_multiplier=0)
    block_ids_f = sbm.alloc_stack((1, N), dtype=fp32, align=32)
    nisa.tensor_copy(dst=block_ids_f, src=block_ids)
    active_f = sbm.alloc_stack((1, 1), dtype=fp32, align=32)
    nisa.tensor_copy(dst=active_f, src=active)
    is_active = sbm.alloc_stack((1, N), dtype=fp32, align=32)
    nisa.tensor_scalar(dst=is_active, data=block_ids_f, op0=nl.less, operand0=active_f)
    counts_f = sbm.alloc_stack((1, E), dtype=fp32, align=32)
    starts_f = sbm.alloc_stack((1, E), dtype=fp32, align=32)
    is_expert = sbm.alloc_stack((1, N), dtype=fp32, align=32)
    for expert in range(E):
        nisa.tensor_scalar(dst=is_expert, data=table_f, op0=nl.equal, operand0=float(expert))
        nisa.tensor_tensor(dst=is_expert, data1=is_expert, data2=is_active, op=nl.multiply)
        nisa.tensor_reduce(dst=counts_f[0:1, expert : expert + 1], op=nl.add, data=is_expert, axis=1)
    nisa.memset(starts_f, value=0.0)
    for expert in range(1, E):
        nisa.tensor_tensor(
            dst=starts_f[0:1, expert : expert + 1],
            data1=starts_f[0:1, expert - 1 : expert],
            data2=counts_f[0:1, expert - 1 : expert],
            op=nl.add,
        )
    counts = sbm.alloc_stack((1, E), dtype=nl.int32, align=32)
    nisa.tensor_copy(dst=counts, src=counts_f)
    nisa.tensor_copy(dst=starts, src=starts_f)
    bounds = _compute_expert_loop_bounds(counts, starts, E, widths, sbm)
    num_cols = bounds.shape[1]

    # The expert loop reads its row of bounds through a per-core [E, K] HBM table.
    bounds_hbm = nl.ndarray(
        (num_shards * E, num_cols),
        dtype=nl.int32,
        buffer=nl.shared_hbm,
        name=f"{sbm.get_name_prefix()}packed_expert_loop_bounds",
    )
    nisa.dma_copy(
        dst=bounds_hbm.ap(pattern=[[num_cols * E, 1], [1, num_cols], [num_cols, E]], offset=shard_id * E * num_cols),
        src=bounds,
    )
    # The expert loop reads the table with indirect DMAs; finish the store first.
    nisa.core_barrier(bounds_hbm, (0, 1) if num_shards > 1 else (0))

    def _expert_body(expert):
        sbm.open_scope(name="Packed expert")
        bound_row = sbm.alloc_stack((1, num_cols), dtype=nl.int32, align=32)
        nisa.dma_copy(
            dst=bound_row,
            src=bounds_hbm.ap(
                pattern=[[num_cols, 1], [1, num_cols]],
                offset=shard_id * E * num_cols,
                scalar_offset=expert,
                indirect_dim=0,
            ),
        )
        _run_expert_groups(params, num_shards, shard_id, sbm, lambda col: bound_row[0:1, col : col + 1], True, scratch)
        sbm.close_scope()

    _dynamic_loop(0, E, _expert_body)
    sbm.close_scope()


def _zeros_int32(tile):
    nisa.memset(tile, value=0)
    return tile
