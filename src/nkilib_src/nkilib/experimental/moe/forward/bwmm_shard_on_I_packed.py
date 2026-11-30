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

"""Packed shard-on-I BWMM forward.

Packed: the rows of each expert are stored contiguously, with a runtime count of valid
rows per block. With one expert the rows start at row 0 of ``hidden_states``. With
several, the rows of the experts follow each other in expert order, and per-block tables
give each block's expert and first row. Only the blocks that hold valid rows run, without
token-position tables. The projections and the down-projection reduction are the
shard-on-I kernel's (``core.moe.moe_cte.bwmm_shard_on_I``); this module adds the packed
loop, the contiguous loads and stores, and checkpoint stores indexed by the runtime block.
"""

from typing import Optional

import nki
import nki.isa as nisa
import nki.language as nl

from ....core.moe.moe_cte.bwmm_shard_on_I import (
    FUSE_GATE_WEIGHT_SIZE,
    DimensionSizes,
    OutputTensors,
    check_blockwise_mm_shard_I_kernel_compatibility,
    compute_down_proj_shard_on_intermediate,
    compute_gate_and_up_projections_shard_on_intermediate,
    create_block_hidden_states,
    transpose_hidden_states_allocated,
)
from ....core.moe.moe_cte.moe_cte_utils import (
    PSUM_SIZE,
    TILE_SIZE,
    ActivationQuantMode,
    Configs,
    InputTensors,
    SkipMode,
)
from ....core.utils.common_types import ActFnType, ExpertAffinityScaleMode
from ....core.utils.kernel_assert import kernel_assert
from ....core.utils.kernel_helpers import div_ceil, get_nl_act_fn_from_type
from ....core.utils.stream_shuffle_broadcast import stream_shuffle_broadcast


@nki.jit
def blockwise_mm_shard_on_I_packed(
    hidden_states,
    expert_affinities,
    gate_up_proj_weight,
    down_proj_weight,
    packed_valid_token_count,
    packed_active_block_count,
    block_size: int,
    activation_function: ActFnType = ActFnType.SiLU,
    skip_gate_proj: bool = False,
    compute_dtype=nl.bfloat16,
    accumulation_dtype=None,
    checkpoint_activation: bool = False,
    output_out: Optional[nl.NkiTensor] = None,
    gate_up_activations_T_out: Optional[nl.NkiTensor] = None,
    down_activations_out: Optional[nl.NkiTensor] = None,
    packed_block_expert: Optional[nl.NkiTensor] = None,
    packed_block_row_start: Optional[nl.NkiTensor] = None,
    gate_and_up_proj_bias: Optional[nl.NkiTensor] = None,
    down_proj_bias: Optional[nl.NkiTensor] = None,
    gate_clamp_upper_limit: Optional[float] = None,
    gate_clamp_lower_limit: Optional[float] = None,
    up_clamp_lower_limit: Optional[float] = None,
    up_clamp_upper_limit: Optional[float] = None,
):
    """
    Shard-on-I blockwise MoE forward over the packed rows of one or more experts.

    Dimensions:
        T: Packed row capacity
        H: Hidden dimension size
        B: Rows per block
        N: Number of blocks: T / B with one expert, else the length of the block tables
        E: Number of experts
        I_TP: Intermediate size / tensor-parallel degree

    Args:
        hidden_states (nl.NkiTensor): [T, H], Packed rows of the expert on HBM. Rows past
            the valid count of a block are ignored.
        expert_affinities (nl.NkiTensor): [T, 1], Affinity per row, applied after the down
            projection, or None for an affinity of one on every row: the down projection is
            the output as is, with no affinity load or multiply, and there is no down
            checkpoint (the backward reads it only for the affinity gradient).
        gate_up_proj_weight (nl.NkiTensor): [E, H, 2, I_TP], Gate and up projection weights.
        down_proj_weight (nl.NkiTensor): [E, I_TP, H], Down projection weights.
        packed_valid_token_count (nl.NkiTensor): [N, 1] int32, Valid rows of each block.
        packed_active_block_count (nl.NkiTensor): [1, 1] int32, Number of leading blocks
            with valid rows. Only these blocks run.
        block_size (int): B.
        activation_function (ActFnType): SiLU or Swish (x * sigmoid(1.702 * x)) with a gate
            projection, or SquaredReLU without one.
        skip_gate_proj (bool): Skip the gate projection (SquaredReLU only).
        compute_dtype: Matmul input dtype.
        accumulation_dtype: Dtype of the cross-core down-projection reduction; defaults to
            the hidden-state dtype.
        checkpoint_activation (bool): Also return the gate/up projections and, with
            affinities, the down projection before the affinity, for the backward.
        output_out, gate_up_activations_T_out, down_activations_out (nl.NkiTensor, optional):
            Caller-owned buffers for the output [T, H] and the checkpoints [N, 2, I_TP, B]
            and [N, B, H] (with affinities only). Blocks that do not run are left unchanged.
        packed_block_expert, packed_block_row_start (nl.NkiTensor, optional): [N, 1] int32,
            Expert and first row of each block, required when E > 1. Blocks run in table
            order and each writes all B output rows from its first row, so the rows of an
            expert's last block past its valid count fall on the next expert's first rows,
            which the next expert's blocks then overwrite. The tables are read on device
            and not checked there; the active blocks must satisfy: blocks in expert order
            and, within an expert, in row order, each expert's blocks consecutive
            (sorted, contiguous packed_block_expert); 0 <= expert < E; and
            row_start + B <= T (keep B rows of capacity past the last valid row).
            T >= B is checked at trace time.
        gate_and_up_proj_bias (nl.NkiTensor, optional): [E, 2, I_TP], Gate and up projection
            bias, in compute_dtype. Give it together with down_proj_bias.
        down_proj_bias (nl.NkiTensor, optional): [E, H], Down projection bias, added before
            the affinity.
        gate_clamp_upper_limit, gate_clamp_lower_limit, up_clamp_lower_limit,
            up_clamp_upper_limit (float, optional): Clamp the gate and up projections, after
            the bias and before the activation. The gate/up checkpoint holds the clamped values.

    Returns:
        output, or (output, gate_up_activations_T, down_activations) with
        checkpoint_activation, where down_activations is None without affinities. Rows
        past the valid count of the last block are zero.

    Notes:
        - Without block tables, E must be 1 and T a multiple of B.
        - No quantization.
        - With biases or clamps, the gate/up checkpoint of rows past a block's valid count holds
          the (clamped) bias; the output and the down checkpoint of those rows are zero.
    """
    T, H = hidden_states.shape
    B = block_size
    E, _I_TP, _ = down_proj_weight.shape
    kernel_assert(
        gate_up_proj_weight.shape == (E, H, 2, _I_TP),
        f"gate_up_proj_weight must have shape {(E, H, 2, _I_TP)}, got {gate_up_proj_weight.shape}",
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
        kernel_assert(E == 1, f"Packed forward without block tables requires E=1, got E={E}")
        kernel_assert(T % B == 0, f"Packed capacity T={T} must be divisible by block_size={B}")
        N = T // B
    kernel_assert(packed_valid_token_count.shape == (N, 1), f"packed_valid_token_count must have shape {(N, 1)}")
    kernel_assert(packed_active_block_count.shape == (1, 1), "packed_active_block_count must have shape [1, 1]")
    kernel_assert(
        packed_valid_token_count.dtype == nl.int32 and packed_active_block_count.dtype == nl.int32,
        "packed token and block counts must use int32",
    )
    if expert_affinities != None:
        kernel_assert(
            expert_affinities.shape == (T, 1),
            f"Packed affinities must have shape {(T, 1)}, got {expert_affinities.shape}",
        )
    kernel_assert(
        (skip_gate_proj and activation_function == ActFnType.SquaredReLU)
        or (not skip_gate_proj and activation_function in (ActFnType.SiLU, ActFnType.Swish)),
        "Packed forward supports SquaredReLU without a gate projection, or gated SiLU or Swish",
    )
    linear_bias = gate_and_up_proj_bias != None
    kernel_assert(
        linear_bias == (down_proj_bias != None),
        "gate_and_up_proj_bias and down_proj_bias must be given together",
    )
    if linear_bias:
        kernel_assert(
            gate_and_up_proj_bias.shape == (E, 2, _I_TP),
            f"gate_and_up_proj_bias must have shape {(E, 2, _I_TP)}, got {gate_and_up_proj_bias.shape}",
        )
        kernel_assert(
            down_proj_bias.shape == (E, H), f"down_proj_bias must have shape {(E, H)}, got {down_proj_bias.shape}"
        )
        kernel_assert(
            gate_and_up_proj_bias.dtype == compute_dtype,
            f"gate_and_up_proj_bias must be in compute_dtype {compute_dtype}, got {gate_and_up_proj_bias.dtype}",
        )
    SHARD_ID = nl.program_id(axis=0)
    dims = DimensionSizes(T=T, H=H, B=B, E=E, N=N, I_TP=_I_TP)
    dims.derive_all_dims()
    if output_out != None:
        kernel_assert(
            output_out.shape == hidden_states.shape and output_out.dtype == hidden_states.dtype,
            "output_out must match hidden_states shape and dtype",
        )
    if gate_up_activations_T_out != None:
        kernel_assert(checkpoint_activation, "gate_up_activations_T_out requires checkpoint_activation=True")
        kernel_assert(
            gate_up_activations_T_out.shape == (N, 2, _I_TP, B)
            and gate_up_activations_T_out.dtype == gate_up_proj_weight.dtype,
            "gate_up_activations_T_out has an invalid shape or dtype",
        )
    if down_activations_out != None:
        kernel_assert(checkpoint_activation, "down_activations_out requires checkpoint_activation=True")
        kernel_assert(expert_affinities != None, "down_activations_out requires expert_affinities")
        kernel_assert(
            down_activations_out.shape == (N, B, H) and down_activations_out.dtype == down_proj_weight.dtype,
            "down_activations_out has an invalid shape or dtype",
        )

    inps = InputTensors(
        hidden_states=hidden_states,
        gate_up_proj_weight=gate_up_proj_weight,
        gate_and_up_proj_bias=gate_and_up_proj_bias,
        down_proj_bias=down_proj_bias,
        down_proj_weight=down_proj_weight,
        gate_up_proj_scale=nl.ndarray((dims.E, 2, dims.I_TP), dtype=nl.float32, buffer=nl.shared_hbm),
        down_proj_scale=nl.ndarray((dims.E, 1, dims.H), dtype=nl.float32, buffer=nl.shared_hbm),
        gate_up_hidden_scale=nl.ndarray((dims.E, 2, 1), dtype=nl.float32, buffer=nl.shared_hbm),
        down_hidden_scale=nl.ndarray((dims.E, 1), dtype=nl.float32, buffer=nl.shared_hbm),
        token_position_to_id=None,
        block_to_expert=None,
        expert_affinities_masked=expert_affinities,
    )
    configs = Configs(
        skip_dma=SkipMode(False, False),
        compute_dtype=compute_dtype,
        scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
        weight_dtype=gate_up_proj_weight.dtype,
        io_dtype=hidden_states.dtype,
        is_tensor_update_accumulating=False,
        use_dynamic_while=False,
        linear_bias=linear_bias,
        activation_function=activation_function,
        is_quant=False,
        fuse_gate_and_up_load=(dims.H * dims.I_TP_sharded <= FUSE_GATE_WEIGHT_SIZE) and not skip_gate_proj,
        gate_clamp_upper_limit=gate_clamp_upper_limit,
        gate_clamp_lower_limit=gate_clamp_lower_limit,
        up_clamp_lower_limit=up_clamp_lower_limit,
        up_clamp_upper_limit=up_clamp_upper_limit,
        checkpoint_activation=checkpoint_activation,
        expert_affinity_multiply_on_I=False,
        skip_gate_proj=skip_gate_proj,
        quant_activation_mode=ActivationQuantMode.NONE,
        quant_is_per_tensor=False,
        is_block_quant=False,
        accumulation_dtype=accumulation_dtype if accumulation_dtype is not None else hidden_states.dtype,
    )
    check_blockwise_mm_shard_I_kernel_compatibility(dims, configs)

    output = (
        output_out
        if output_out != None
        else nl.ndarray(hidden_states.shape, dtype=hidden_states.dtype, buffer=nl.shared_hbm)
    )
    gate_up_activations_T, down_activations = None, None
    if checkpoint_activation:
        gate_up_activations_T = (
            gate_up_activations_T_out
            if gate_up_activations_T_out != None
            else nl.ndarray((N, 2, _I_TP, B), dtype=gate_up_proj_weight.dtype, buffer=nl.shared_hbm)
        )
        if expert_affinities != None:
            down_activations = (
                down_activations_out
                if down_activations_out != None
                else nl.ndarray((N, B, H), dtype=down_proj_weight.dtype, buffer=nl.shared_hbm)
            )
    outs = OutputTensors(
        gate_up_activations_T=gate_up_activations_T,
        down_activations=down_activations,
        output=output,
    )

    active_block_count_reg = _load_packed_active_block_count(packed_active_block_count, dims.N)
    _run_packed_forward_loop(
        active_block_count_reg,
        packed_valid_token_count,
        packed_block_expert,
        packed_block_row_start,
        dims,
        inps,
        outs,
        configs,
        SHARD_ID,
    )

    if checkpoint_activation:
        return output, gate_up_activations_T, down_activations
    return output


def _load_block_table_entry(table, loop_block_idx):
    """One block's int32 entry of an [N, 1] table, into SBUF."""
    entry = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=entry,
        src=table.ap(
            pattern=[[1, 1], [1, 1]],
            offset=0,
            scalar_offset=loop_block_idx,
            indirect_dim=0,
        ),
    )
    return entry


def _compute_one_packed_forward_iteration(
    loop_block_idx,
    packed_block_valid_token_count,
    packed_block_expert,
    packed_block_row_start,
    dims,
    inps,
    outs,
    configs,
    shard_id,
):
    valid_token_count = _load_block_table_entry(packed_block_valid_token_count, loop_block_idx)
    block_expert, block_row_start = None, None
    if packed_block_row_start != None:
        block_expert = _load_block_table_entry(packed_block_expert, loop_block_idx)
        block_row_start = _load_block_table_entry(packed_block_row_start, loop_block_idx)

    compute_one_packed_block(
        loop_block_idx,
        valid_token_count,
        dims,
        inps,
        outs,
        configs,
        shard_id,
        block_expert=block_expert,
        block_row_start=block_row_start,
    )
    # Barrier every output: a consumer in the same NEFF (e.g. the backward after an
    # activation-checkpoint recompute) can otherwise read the peer core's rows early.
    if dims.NUM_SHARDS == 1:
        cores = 0
    elif dims.NUM_SHARDS == 2:
        cores = (0, 1)
    else:
        kernel_assert(False, "unsupported NUM_SHARDS")
    for out in (outs.output, outs.gate_up_activations_T, outs.down_activations):
        if out != None:
            nisa.core_barrier(out, cores)


def _run_packed_forward_loop(
    active_block_count,
    packed_block_valid_token_count,
    packed_block_expert,
    packed_block_row_start,
    dims,
    inps,
    outs,
    configs,
    shard_id,
):
    def _packed_block_body(loop_block_idx):
        _compute_one_packed_forward_iteration(
            loop_block_idx,
            packed_block_valid_token_count,
            packed_block_expert,
            packed_block_row_start,
            dims,
            inps,
            outs,
            configs,
            shard_id,
        )

    nl.fori_loop(0, active_block_count, _packed_block_body)


def _load_packed_active_block_count(packed_active_block_count, max_active_blocks):
    active_block_count_reg = nisa.register_alloc()
    active_block_count_sbuf = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=active_block_count_sbuf, src=packed_active_block_count)
    nisa.tensor_scalar(
        dst=active_block_count_sbuf,
        data=active_block_count_sbuf,
        op0=nl.minimum,
        operand0=max_active_blocks,
        op1=nl.maximum,
        operand1=0,
    )
    nisa.register_load(active_block_count_reg, active_block_count_sbuf)
    return active_block_count_reg


def create_packed_token_masks(
    valid_token_count,
    num_b_tiles,
):
    """Build one validity mask per 128-row tile for a packed runtime block."""
    masks = []
    valid_count_broadcast = nl.ndarray((TILE_SIZE, 1), dtype=nl.int32, buffer=nl.sbuf)
    stream_shuffle_broadcast(valid_token_count, valid_count_broadcast)
    for b_tile_idx in range(num_b_tiles):
        row_ids = nl.ndarray((TILE_SIZE, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.iota(dst=row_ids, pattern=[[0, 1]], offset=b_tile_idx * TILE_SIZE, channel_multiplier=1)
        mask = nl.ndarray((TILE_SIZE, 1), dtype=nl.uint8, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=mask, data1=row_ids, data2=valid_count_broadcast, op=nl.less)
        masks.append(mask)
    return masks


def zero_invalid_packed_rows(data, row_mask):
    """Overwrite invalid rows with zero without propagating NaNs.

    One predicated copy of the constant zero where the row mask is false.
    """
    nisa.tensor_copy_predicated(
        dst=data,
        src=0.0,
        predicate=row_mask.broadcast(1, data.shape[1]),
        reverse_pred=True,
    )


def packed_block_rows(tensor, pattern, row_offset, packed_block_idx, block_row_start, block_size, col_offset=0):
    """Access pattern over the rows of one packed block of a [T, D] tensor.

    The block starts at row ``block_row_start`` when given, else at row
    ``packed_block_idx * block_size``. ``row_offset`` is relative to the block start.
    """
    num_rows, row_size = tensor.shape
    offset = row_offset * row_size + col_offset
    if block_row_start != None:
        return tensor.ap(pattern=pattern, offset=offset, scalar_offset=block_row_start, indirect_dim=0)
    return tensor.reshape((num_rows // block_size, block_size, row_size)).ap(
        pattern=pattern, offset=offset, scalar_offset=packed_block_idx, indirect_dim=0
    )


def load_packed_hidden_states(
    hidden_states,
    block_hidden_states,
    packed_block_idx,
    block_size,
    token_masks,
    block_row_start=None,
):
    """Load one contiguous packed block and zero its rows past the valid count."""
    _, hidden_size = hidden_states.shape
    for b_tile_idx in range(len(block_hidden_states)):
        nisa.dma_copy(
            dst=block_hidden_states[b_tile_idx],
            src=packed_block_rows(
                hidden_states,
                [[hidden_size, TILE_SIZE], [1, hidden_size]],
                b_tile_idx * TILE_SIZE,
                packed_block_idx,
                block_row_start,
                block_size,
            ),
        )
        zero_invalid_packed_rows(
            block_hidden_states[b_tile_idx],
            token_masks[b_tile_idx],
        )


def load_packed_expert_affinities(
    expert_affinities,
    packed_block_idx,
    block_size,
    token_masks,
    block_row_start=None,
):
    """Load the one local affinity per packed row with no vector indirection."""
    affinity_tiles = []
    for b_tile_idx in range(len(token_masks)):
        affinity = nl.ndarray((TILE_SIZE, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=affinity,
            src=packed_block_rows(
                expert_affinities,
                [[1, TILE_SIZE], [1, 1]],
                b_tile_idx * TILE_SIZE,
                packed_block_idx,
                block_row_start,
                block_size,
            ),
        )
        zero_invalid_packed_rows(affinity, token_masks[b_tile_idx])
        affinity_tiles.append(affinity)
    return affinity_tiles


def store_packed_block_output(
    output,
    block_new,
    packed_block_idx,
    dims,
    shard_id,
    block_row_start=None,
):
    """Store this LNC shard's contiguous packed output rows directly.

    ``output`` is the [T, H] output, or the block-indexed [N, B, H] checkpoint, which is
    always addressed by ``packed_block_idx``.
    """
    if len(output.shape) == 3:
        output = output.reshape((dims.N * dims.B, dims.H))
        block_row_start = None
    shard_tile_offset = dims.NUM_B_TILES_SHARDED * shard_id
    for local_tile_idx in range(dims.NUM_B_TILES_SHARDED):
        global_tile_idx = shard_tile_offset + local_tile_idx
        nisa.dma_copy(
            dst=packed_block_rows(
                output,
                [[dims.H, TILE_SIZE], [1, dims.H]],
                global_tile_idx * TILE_SIZE,
                packed_block_idx,
                block_row_start,
                dims.B,
            ),
            src=block_new[local_tile_idx],
        )


def store_packed_gate_up_checkpoint(
    gate_up_activations_T, gate_and_up_proj_states, packed_block_idx, dims, cfg, shard_id
):
    """Store this shard's gate/up projections of one packed block to the [N, 2, I_TP, B] checkpoint."""
    _, _, activation_I_TP, activation_B = gate_up_activations_T.shape
    packed_checkpoint = gate_up_activations_T.reshape((dims.N, 2 * activation_I_TP * activation_B))
    for gate_or_up in range(2):
        # skip_gate_proj leaves the gate slot unwritten, as in the shard-on-I forward.
        if cfg.skip_gate_proj and gate_or_up == 0:
            continue
        for psum_tile_idx in range(div_ceil(dims.B, PSUM_SIZE)):
            for i_tile_idx in range(dims.GUP_N_TILES):
                tile = gate_and_up_proj_states[gate_or_up][psum_tile_idx][i_tile_idx]
                free_size = tile.shape[-1]
                num_i_tile = min(TILE_SIZE, dims.I_TP_sharded - TILE_SIZE * i_tile_idx)
                offset = (
                    gate_or_up * (activation_I_TP * activation_B)
                    + (dims.I_TP_sharded * shard_id + i_tile_idx * TILE_SIZE) * activation_B
                    + psum_tile_idx * free_size
                )
                nisa.dma_copy(
                    dst=packed_checkpoint.ap(
                        pattern=[[activation_B, num_i_tile], [1, free_size]],
                        offset=offset,
                        scalar_offset=packed_block_idx,
                        indirect_dim=0,
                    ),
                    src=tile[0:num_i_tile, 0:free_size],
                )


def compute_packed_intermediate_states(gate_and_up_proj_states, dims, cfg):
    """Gated SiLU or Swish with act(gate) in fp32 before the multiply by up, or SquaredReLU of up."""
    intermediate_states = []
    for i_tile_idx in range(dims.GUP_N_TILES):
        num_tile = min(TILE_SIZE, dims.I_TP_sharded - TILE_SIZE * i_tile_idx)
        intermediate = nl.ndarray((TILE_SIZE, dims.B), dtype=cfg.compute_dtype, buffer=nl.sbuf)
        if not cfg.skip_gate_proj:
            gate_activation = nl.ndarray((TILE_SIZE, dims.B), dtype=nl.float32, buffer=nl.sbuf)
        for psum_tile_idx in range(div_ceil(dims.B, PSUM_SIZE)):
            up = gate_and_up_proj_states[1][psum_tile_idx][i_tile_idx]
            free_size = up.shape[-1]
            columns = slice(psum_tile_idx * PSUM_SIZE, psum_tile_idx * PSUM_SIZE + free_size)
            if cfg.skip_gate_proj:
                nisa.activation(
                    op=nl.relu, data=up[0:num_tile, 0:free_size], scale=1.0, dst=intermediate[0:num_tile, columns]
                )
                nisa.activation(
                    op=nl.square, data=intermediate[0:num_tile, columns], dst=intermediate[0:num_tile, columns]
                )
            else:
                gate = gate_and_up_proj_states[0][psum_tile_idx][i_tile_idx]
                nisa.activation(
                    op=get_nl_act_fn_from_type(cfg.activation_function),
                    data=gate[0:num_tile, 0:free_size],
                    scale=1.0,
                    dst=gate_activation[0:num_tile, columns],
                )
                nisa.tensor_tensor(
                    dst=intermediate[0:num_tile, columns],
                    data1=gate_activation[0:num_tile, columns],
                    op=nl.multiply,
                    data2=up[0:num_tile, 0:free_size],
                )
        intermediate_states.append(intermediate)
    return intermediate_states


def compute_one_packed_block(
    packed_block_idx, valid_token_count, dims, inps, outs, cfg, shard_id, block_expert=None, block_row_start=None
):
    """Compute one direct-addressed packed block.

    ``block_expert`` and ``block_row_start`` are the block's [1, 1] table entries, or None
    for one expert, whose block ``packed_block_idx`` starts at row ``B * packed_block_idx``.
    """
    token_masks = create_packed_token_masks(valid_token_count, dims.NUM_B_TILES)
    block_hidden_states = create_block_hidden_states(dims.H, dims.NUM_B_TILES, cfg.compute_dtype)
    load_packed_hidden_states(
        inps.hidden_states, block_hidden_states, packed_block_idx, dims.B, token_masks, block_row_start
    )
    block_hidden_states_T = transpose_hidden_states_allocated(block_hidden_states, dims.H, dims.B, cfg.compute_dtype)

    if block_expert == None:
        block_expert = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.memset(block_expert, value=0)
    gate_and_up_proj_states = compute_gate_and_up_projections_shard_on_intermediate(
        inps, block_expert, block_hidden_states_T, shard_id, dims, cfg
    )
    if outs.gate_up_activations_T != None:
        store_packed_gate_up_checkpoint(
            outs.gate_up_activations_T, gate_and_up_proj_states, packed_block_idx, dims, cfg, shard_id
        )
    intermediate_states = compute_packed_intermediate_states(gate_and_up_proj_states, dims, cfg)

    # Reduced across the cores, before the affinity: this shard's B tiles.
    block_new = compute_down_proj_shard_on_intermediate(
        intermediate_states, inps, dims, cfg, block_expert, None, None, shard_id, allocate=True
    )
    shard_tile_offset = dims.NUM_B_TILES_SHARDED * shard_id
    # Biases, or clamps that exclude zero, make the rows past the valid count nonzero; zero them.
    if (
        cfg.linear_bias
        or cfg.gate_clamp_upper_limit != None
        or cfg.gate_clamp_lower_limit != None
        or cfg.up_clamp_lower_limit != None
        or cfg.up_clamp_upper_limit != None
    ):
        for local_tile_idx in range(dims.NUM_B_TILES_SHARDED):
            zero_invalid_packed_rows(block_new[local_tile_idx], token_masks[shard_tile_offset + local_tile_idx])
    if outs.down_activations != None:
        store_packed_block_output(outs.down_activations, block_new, packed_block_idx, dims, shard_id)

    # Without affinities every row has affinity one. The invalid rows are zero either way:
    # their hidden states were zeroed, and any bias rows were zeroed above.
    if inps.expert_affinities_masked != None:
        expert_affinity = load_packed_expert_affinities(
            inps.expert_affinities_masked, packed_block_idx, dims.B, token_masks, block_row_start
        )
        for local_tile_idx in range(dims.NUM_B_TILES_SHARDED):
            nisa.tensor_scalar(
                dst=block_new[local_tile_idx][0:TILE_SIZE, 0 : dims.H],
                data=block_new[local_tile_idx][0:TILE_SIZE, 0 : dims.H],
                operand0=expert_affinity[shard_tile_offset + local_tile_idx][0:TILE_SIZE, 0],
                op0=nl.multiply,
            )
    store_packed_block_output(outs.output, block_new, packed_block_idx, dims, shard_id, block_row_start)
