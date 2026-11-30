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
"""PyTorch reference implementation for blockwise_mm_bwd_packed kernel."""

import nki.language as nl
import torch

from ....core.utils.common_types import ActFnType
from ..forward.bwmm_shard_on_I_packed_torch import (
    _gather_block_rows,
    _packed_block_row_indices,
    _per_expert_affinities,
    _scatter_block_rows,
)
from .blockwise_mm_backward_torch import blockwise_mm_bwd_torch_ref
from .moe_bwd_parameters import AffinityOption, ClampLimits, ShardOption, SkipMode


def blockwise_mm_bwd_packed_torch_ref(
    hidden_states: torch.Tensor,
    expert_affinities: torch.Tensor,
    gate_up_proj_weight: torch.Tensor,
    down_proj_weight: torch.Tensor,
    gate_up_proj_act_checkpoint_T: torch.Tensor,
    down_proj_act_checkpoint: torch.Tensor,
    output_hidden_states_grad: torch.Tensor,
    packed_valid_token_count: torch.Tensor,
    packed_active_block_count: torch.Tensor,
    block_size: int,
    activation_type: ActFnType = ActFnType.SiLU,
    skip_gate_proj: bool = False,
    compute_dtype=nl.bfloat16,
    accumulation_dtype=None,
    clamp_limits: ClampLimits = None,
    blocking_params=None,
    hidden_states_grad_out=None,
    expert_affinities_grad_out=None,
    packed_block_expert=None,
    packed_block_row_start=None,
    packed_group_blocks: int = None,
    gate_up_proj_weight_grad_out=None,
    down_proj_weight_grad_out=None,
    bias_grad: bool = False,
    gate_and_up_proj_bias_grad_out=None,
    down_proj_bias_grad_out=None,
    *,
    name_prefix: str = "",
) -> dict:
    """Torch reference for blockwise_mm_bwd_packed. ``name_prefix`` affects only the kernel.

    Runs the blockwise backward reference over the active blocks of the packed rows, with the
    rows and checkpoint columns past each block's valid count set to zero.
    """
    # Parameters consumed only by NKI kernel scheduling/allocation logic
    _ = blocking_params, hidden_states_grad_out, expert_affinities_grad_out, packed_group_blocks
    _ = gate_up_proj_weight_grad_out, down_proj_weight_grad_out
    _ = gate_and_up_proj_bias_grad_out, down_proj_bias_grad_out
    if clamp_limits is None:
        clamp_limits = ClampLimits()

    capacity, hidden = hidden_states.shape
    active_block_count = int(packed_active_block_count.reshape(-1)[0])
    # Row r of block b is valid when r < packed_valid_token_count[b].
    valid_block_rows = torch.arange(block_size) < packed_valid_token_count.reshape(-1, 1)
    valid_rows = valid_block_rows.reshape(-1)
    block_to_expert = torch.zeros(active_block_count, dtype=torch.int64)
    rows = None
    if packed_block_expert is not None:
        # Block g runs expert[g] on rows [row_start[g], row_start[g] + B): expand each active block
        # into its own rows, and write the row gradients back in block order below.
        rows = _packed_block_row_indices(packed_block_row_start, active_block_count, block_size)
        hidden_states = _gather_block_rows(hidden_states, rows)
        expert_affinities = _gather_block_rows(expert_affinities, rows)
        output_hidden_states_grad = _gather_block_rows(output_hidden_states_grad, rows)
        block_to_expert = packed_block_expert.reshape(-1)[:active_block_count].to(torch.int64)
        valid_block_rows = valid_block_rows[:active_block_count]
        valid_rows = valid_block_rows.reshape(-1)

    hidden_states = hidden_states.clone()
    expert_affinities = expert_affinities.clone()
    gate_up_proj_act_checkpoint_T = gate_up_proj_act_checkpoint_T.clone()
    down_proj_act_checkpoint = down_proj_act_checkpoint.clone()
    output_hidden_states_grad = output_hidden_states_grad.clone()
    hidden_states[~valid_rows] = 0
    expert_affinities[~valid_rows] = 0
    down_proj_act_checkpoint[: valid_block_rows.shape[0]].reshape(-1, hidden)[~valid_rows] = 0
    output_hidden_states_grad[~valid_rows] = 0
    if rows is not None:
        # The core reference reads affinities as [rows * E, 1], one column per expert.
        expert_affinities = _per_expert_affinities(expert_affinities, block_to_expert, gate_up_proj_weight.shape[0])
    gate_up_proj_act_checkpoint_T[: valid_block_rows.shape[0]].masked_fill_(~valid_block_rows[:, None, None, :], 0)

    result = blockwise_mm_bwd_torch_ref(
        hidden_states=hidden_states,
        expert_affinities_masked=expert_affinities,
        gate_up_proj_weight=gate_up_proj_weight,
        down_proj_weight=down_proj_weight,
        gate_up_proj_act_checkpoint_T=gate_up_proj_act_checkpoint_T[:active_block_count],
        down_proj_act_checkpoint=down_proj_act_checkpoint[:active_block_count],
        token_position_to_id=torch.arange(active_block_count * block_size, dtype=torch.int64),
        block_to_expert=block_to_expert,
        output_hidden_states_grad=output_hidden_states_grad,
        block_size=block_size,
        skip_dma=SkipMode(True, False),
        compute_dtype=compute_dtype,
        is_tensor_update_accumulating=False,
        shard_option=ShardOption.SHARD_ON_FREE,
        affinity_option=AffinityOption.AFFINITY_ON_H,
        clamp_limits=clamp_limits,
        activation_type=activation_type,
        accumulation_dtype=accumulation_dtype,
        skip_gate_proj=skip_gate_proj,
        bias=bias_grad,
    )
    if rows is None:
        return result
    expert_per_row = block_to_expert.repeat_interleave(block_size)
    affinities_grad = result["expert_affinities_masked_grad"].reshape(-1, gate_up_proj_weight.shape[0])
    result["expert_affinities_masked_grad"] = affinities_grad.gather(1, expert_per_row[:, None])
    for name in ("hidden_states_grad", "expert_affinities_masked_grad"):
        result[name] = _scatter_block_rows(result[name][: rows.numel()], rows, capacity, block_size)
    return result
