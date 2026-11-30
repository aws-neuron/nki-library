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
"""PyTorch reference implementation for blockwise_mm_shard_on_I_packed kernel."""

import nki.language as nl
import torch

from ....core.moe.moe_cte.bwmm_func import BWMMFunc
from ....core.moe.moe_cte.moe_cte_torch import _moe_cte_torch_ref_impl
from ....core.moe.moe_cte.moe_cte_utils import SkipMode
from ....core.utils.common_types import ActFnType, ExpertAffinityScaleMode


def blockwise_mm_shard_on_I_packed_torch_ref(
    hidden_states: torch.Tensor,
    expert_affinities: torch.Tensor,
    gate_up_proj_weight: torch.Tensor,
    down_proj_weight: torch.Tensor,
    packed_valid_token_count: torch.Tensor,
    packed_active_block_count: torch.Tensor,
    block_size: int,
    activation_function: ActFnType = ActFnType.SiLU,
    skip_gate_proj: bool = False,
    compute_dtype=nl.bfloat16,
    accumulation_dtype=None,
    checkpoint_activation: bool = False,
    output_out=None,
    gate_up_activations_T_out=None,
    down_activations_out=None,
    packed_block_expert=None,
    packed_block_row_start=None,
    gate_and_up_proj_bias=None,
    down_proj_bias=None,
    gate_clamp_upper_limit=None,
    gate_clamp_lower_limit=None,
    up_clamp_lower_limit=None,
    up_clamp_upper_limit=None,
) -> dict:
    """Torch reference for blockwise_mm_shard_on_I_packed.

    Runs the core shard-on-I reference over the active blocks of the packed rows and returns
    capacity-sized outputs. Rows past each block's valid count and checkpoint blocks past the
    active count are zero, except the gate/up checkpoint of invalid rows, which holds the (clamped) bias.
    """
    # Parameters consumed only by NKI kernel scheduling/allocation logic
    _ = compute_dtype, accumulation_dtype, output_out, gate_up_activations_T_out, down_activations_out

    capacity, hidden = hidden_states.shape
    intermediate = down_proj_weight.shape[1]
    active_block_count = int(packed_active_block_count.reshape(-1)[0])
    mlp_kwargs = dict(
        gate_and_up_proj_bias=None if gate_and_up_proj_bias is None else gate_and_up_proj_bias.to(torch.bfloat16),
        down_proj_bias=None if down_proj_bias is None else down_proj_bias.to(torch.bfloat16),
        gate_clamp_upper_limit=gate_clamp_upper_limit,
        gate_clamp_lower_limit=gate_clamp_lower_limit,
        up_clamp_upper_limit=up_clamp_upper_limit,
        up_clamp_lower_limit=up_clamp_lower_limit,
    )
    if packed_block_expert is not None:
        return _multi_expert_torch_ref(
            hidden_states,
            expert_affinities,
            gate_up_proj_weight,
            down_proj_weight,
            packed_valid_token_count,
            active_block_count,
            block_size,
            activation_function,
            skip_gate_proj,
            checkpoint_activation,
            packed_block_expert,
            packed_block_row_start,
            mlp_kwargs,
        )
    # Row r of block b is valid when r < packed_valid_token_count[b].
    valid_rows = (torch.arange(block_size) < packed_valid_token_count.reshape(-1, 1)).reshape(-1)

    hidden_states = hidden_states.clone()
    expert_affinities = expert_affinities.clone()
    hidden_states[~valid_rows] = 0
    expert_affinities[~valid_rows] = 0

    result = _moe_cte_torch_ref_impl(
        hidden_states=hidden_states.to(torch.bfloat16),
        expert_affinities_masked=expert_affinities.to(torch.bfloat16),
        gate_up_proj_weight=gate_up_proj_weight.to(torch.bfloat16),
        down_proj_weight=down_proj_weight.to(torch.bfloat16),
        token_position_to_id=torch.arange(active_block_count * block_size, dtype=torch.int64),
        block_to_expert=torch.zeros((active_block_count, 1), dtype=torch.int64),
        block_size=block_size,
        bwmm_func=BWMMFunc.SHARD_ON_INTERMEDIATE,
        skip_dma=SkipMode(True, False),
        activation_function=activation_function,
        is_tensor_update_accumulating=False,
        expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
        checkpoint_activation=True,
        expert_affinity_multiply_on_I=False,
        skip_gate_proj=skip_gate_proj,
        **mlp_kwargs,
    )
    # A bias makes the invalid rows nonzero; the kernel zeroes them.
    result["output"][: valid_rows.numel()][~valid_rows] = 0
    result["down_activations"].reshape(-1, hidden)[~valid_rows[: active_block_count * block_size]] = 0
    if not checkpoint_activation:
        return {"output": result["output"]}

    capacity_blocks = capacity // block_size
    gate_up_activations_T = torch.zeros(
        (capacity_blocks, 2, intermediate, block_size), dtype=result["gate_up_activations_T"].dtype
    )
    down_activations = torch.zeros((capacity_blocks, block_size, hidden), dtype=result["down_activations"].dtype)
    gate_up_activations_T[:active_block_count] = _biased_clamped_gate_up(
        result["gate_up_activations_T"], torch.zeros(active_block_count, dtype=torch.int64), mlp_kwargs
    )
    down_activations[:active_block_count] = result["down_activations"]
    return {
        "output": result["output"],
        "gate_up_activations_T": gate_up_activations_T,
        "down_activations": down_activations,
    }


def _biased_clamped_gate_up(gate_up_activations_T, block_to_expert, mlp_kwargs):
    """The kernel's gate/up checkpoint: the core reference stores it before the bias and clamps."""
    bias = mlp_kwargs["gate_and_up_proj_bias"]
    if bias is not None:
        gate_up_activations_T = gate_up_activations_T + bias.float()[block_to_expert].unsqueeze(-1)
    gate_up_activations_T = gate_up_activations_T.clone()
    for slot, lower, upper in (
        (0, mlp_kwargs["gate_clamp_lower_limit"], mlp_kwargs["gate_clamp_upper_limit"]),
        (1, mlp_kwargs["up_clamp_lower_limit"], mlp_kwargs["up_clamp_upper_limit"]),
    ):
        if lower is not None or upper is not None:
            gate_up_activations_T[:, slot] = torch.clamp(gate_up_activations_T[:, slot], min=lower, max=upper)
    return gate_up_activations_T


def _packed_block_row_indices(
    packed_block_row_start: torch.Tensor, active_block_count: int, block_size: int
) -> torch.Tensor:
    """[active_block_count * B] row indices: block g covers rows [row_start[g], row_start[g] + B)."""
    starts = packed_block_row_start.reshape(-1)[:active_block_count].to(torch.int64)
    return (starts[:, None] + torch.arange(block_size)).reshape(-1)


def _gather_block_rows(tensor: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Rows of tensor at rows; rows past the end are zero."""
    out = torch.zeros((rows.numel(),) + tuple(tensor.shape[1:]), dtype=tensor.dtype)
    inside = rows < tensor.shape[0]
    out[inside] = tensor[rows[inside]]
    return out


def _per_expert_affinities(affinities: torch.Tensor, block_to_expert: torch.Tensor, num_experts: int) -> torch.Tensor:
    """[R, 1] row affinities as the core references' [R * E, 1] layout: row r's value in its block's expert column."""
    rows = affinities.shape[0]
    expert_per_row = block_to_expert.repeat_interleave(rows // max(1, block_to_expert.numel()))
    out = torch.zeros((rows, num_experts), dtype=affinities.dtype)
    out[torch.arange(rows), expert_per_row] = affinities[:, 0]
    return out.reshape(-1, 1)


def _scatter_block_rows(
    per_block_rows: torch.Tensor, rows: torch.Tensor, capacity: int, block_size: int
) -> torch.Tensor:
    """Write each block's rows in block order, as the kernels do; later blocks overwrite."""
    out = torch.zeros((capacity,) + tuple(per_block_rows.shape[1:]), dtype=per_block_rows.dtype)
    for start in range(0, rows.numel(), block_size):
        block_rows = rows[start : start + block_size]
        inside = block_rows < capacity
        out[block_rows[inside]] = per_block_rows[start : start + block_size][inside]
    return out


def _multi_expert_torch_ref(
    hidden_states,
    expert_affinities,
    gate_up_proj_weight,
    down_proj_weight,
    packed_valid_token_count,
    active_block_count,
    block_size,
    activation_function,
    skip_gate_proj,
    checkpoint_activation,
    packed_block_expert,
    packed_block_row_start,
    mlp_kwargs,
) -> dict:
    """Reference with block tables: block g runs expert[g] on rows [row_start[g], row_start[g] + B)."""
    capacity, hidden = hidden_states.shape
    intermediate = down_proj_weight.shape[1]
    rows = _packed_block_row_indices(packed_block_row_start, active_block_count, block_size)
    valid = (torch.arange(block_size) < packed_valid_token_count.reshape(-1, 1)[:active_block_count]).reshape(-1)
    block_hidden = _gather_block_rows(hidden_states, rows)
    block_affinities = _gather_block_rows(expert_affinities, rows)
    block_hidden[~valid] = 0
    block_affinities[~valid] = 0
    block_to_expert = packed_block_expert.reshape(-1)[:active_block_count].to(torch.int64)

    result = _moe_cte_torch_ref_impl(
        hidden_states=block_hidden.to(torch.bfloat16),
        expert_affinities_masked=_per_expert_affinities(
            block_affinities, block_to_expert, gate_up_proj_weight.shape[0]
        ).to(torch.bfloat16),
        gate_up_proj_weight=gate_up_proj_weight.to(torch.bfloat16),
        down_proj_weight=down_proj_weight.to(torch.bfloat16),
        token_position_to_id=torch.arange(active_block_count * block_size, dtype=torch.int64),
        block_to_expert=block_to_expert.reshape(-1, 1),
        block_size=block_size,
        bwmm_func=BWMMFunc.SHARD_ON_INTERMEDIATE,
        skip_dma=SkipMode(True, False),
        activation_function=activation_function,
        is_tensor_update_accumulating=False,
        expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
        checkpoint_activation=True,
        expert_affinity_multiply_on_I=False,
        skip_gate_proj=skip_gate_proj,
        **mlp_kwargs,
    )
    # A bias makes the invalid rows nonzero; the kernel zeroes them before storing.
    block_output = result["output"][: rows.numel()].clone()
    block_output[~valid] = 0
    result["down_activations"].reshape(-1, hidden)[~valid] = 0
    output = _scatter_block_rows(block_output, rows, capacity, block_size)
    if not checkpoint_activation:
        return {"output": output}

    num_blocks = packed_valid_token_count.reshape(-1).shape[0]
    gate_up_activations_T = torch.zeros(
        (num_blocks, 2, intermediate, block_size), dtype=result["gate_up_activations_T"].dtype
    )
    down_activations = torch.zeros((num_blocks, block_size, hidden), dtype=result["down_activations"].dtype)
    gate_up_activations_T[:active_block_count] = _biased_clamped_gate_up(
        result["gate_up_activations_T"], block_to_expert, mlp_kwargs
    )
    down_activations[:active_block_count] = result["down_activations"]
    return {
        "output": output,
        "gate_up_activations_T": gate_up_activations_T,
        "down_activations": down_activations,
    }
