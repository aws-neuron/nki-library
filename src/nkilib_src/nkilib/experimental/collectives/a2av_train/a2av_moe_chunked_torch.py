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
"""Torch references for ``a2av_moe_chunked_fwd`` and ``a2av_moe_chunked_bwd``.

A Python loop over the rounds of the routing tables. Each round dispatches its rows with the
``permute_a2av`` reference, runs the packed one-expert BWMM references per local expert, and
combines with the ``unpermute_a2av`` reference. Only the sent rows of a round are passed to the
dispatch and combine references, so their full-routing checks apply round by round.
"""

import numpy as np
import torch
from nki.collectives import ReplicaGroup

from ....core.utils.common_types import ActFnType
from ...moe.bwd.bwmm_bwd_packed_torch import blockwise_mm_bwd_packed_torch_ref
from ...moe.bwd.moe_bwd_parameters import ClampLimits
from ...moe.forward.bwmm_shard_on_I_packed_torch import blockwise_mm_shard_on_I_packed_torch_ref
from ..collectives_torch import _to_torch
from .permute_a2av_torch import permute_a2av_torch_ref
from .unpermute_a2av_torch import unpermute_a2av_torch_ref


def _expert_blocks(count: int, block_size: int) -> tuple[int, torch.Tensor, torch.Tensor]:
    """Packed capacity, per-block valid rows and active blocks of one expert's ``count`` rows."""
    capacity = max(1, -(-count // block_size)) * block_size
    starts = torch.arange(capacity // block_size, dtype=torch.int32) * block_size
    valid = (count - starts).clamp(min=0, max=block_size).reshape(-1, 1)
    active = torch.tensor([[-(-count // block_size)]], dtype=torch.int32)
    return capacity, valid, active


def _padded(rows: np.ndarray, capacity: int) -> torch.Tensor:
    """``rows`` as fp32 torch, zero-padded to ``capacity`` rows."""
    out = torch.zeros((capacity, rows.shape[1]), dtype=torch.float32)
    out[: rows.shape[0]] = _to_torch(rows).float()
    return out


def _round_rows(round_source_indices, round_send_lengths, r):
    send_len = int(round_send_lengths[r])
    return round_source_indices[r, :send_len].astype(np.intp), send_len


def _dispatch(rows_in, send_len, round_send_counts, r, recv_capacity, replica_group):
    """Dispatch the ``send_len`` already-ordered rows of round ``r``."""
    return permute_a2av_torch_ref(
        rows_in, np.arange(send_len, dtype=np.int32), round_send_counts[r], recv_capacity, replica_group
    )


def _combine(rows, send_len, round_send_rank_counts, round_recv_rank_counts, r, regroup, nle, replica_group):
    """Combine expert-major ``rows`` back into the ``send_len`` rows of round ``r``."""
    return unpermute_a2av_torch_ref(
        rows,
        np.arange(send_len, dtype=np.int32),
        round_send_rank_counts[r],
        round_recv_rank_counts[r],
        replica_group,
        regroup_indices=regroup if nle > 1 else None,
        num_local_experts=nle,
    )["result"]


def _clamps(gate_upper, gate_lower, up_lower, up_upper) -> dict:
    """The packed references' clamp kwargs."""
    return {
        "gate_clamp_upper_limit": gate_upper,
        "gate_clamp_lower_limit": gate_lower,
        "up_clamp_lower_limit": up_lower,
        "up_clamp_upper_limit": up_upper,
    }


def _expert_math(e, activation_function, gate_and_up_proj_bias, down_proj_bias, clamps):
    """Packed-reference kwargs for local expert ``e``: activation, its biases and the clamps."""
    kwargs = {"activation_function": activation_function, **clamps}
    if gate_and_up_proj_bias is not None:
        kwargs["gate_and_up_proj_bias"] = _to_torch(gate_and_up_proj_bias[e : e + 1]).float()
        kwargs["down_proj_bias"] = _to_torch(down_proj_bias[e : e + 1]).float()
    return kwargs


def _clamp_limits(clamps) -> ClampLimits | None:
    """The backward's limits: the gate clamp is the non-linear one, the up clamp the linear one."""
    if all(limit is None for limit in clamps.values()):
        return None
    return ClampLimits(
        non_linear_clamp_upper_limit=clamps["gate_clamp_upper_limit"],
        non_linear_clamp_lower_limit=clamps["gate_clamp_lower_limit"],
        linear_clamp_lower_limit=clamps["up_clamp_lower_limit"],
        linear_clamp_upper_limit=clamps["up_clamp_upper_limit"],
    )


def a2av_moe_chunked_fwd_torch_ref(
    routed_input: np.ndarray,
    gate_up_proj_weight: np.ndarray,
    down_proj_weight: np.ndarray,
    num_rounds: np.ndarray,
    round_send_counts: np.ndarray,
    round_source_indices: np.ndarray,
    round_send_lengths: np.ndarray,
    round_send_rank_counts: np.ndarray,
    round_recv_rank_counts: np.ndarray,
    round_combine_rows: np.ndarray,
    round_block_expert: np.ndarray,
    round_block_row_start: np.ndarray,
    round_block_valid_rows: np.ndarray,
    round_active_blocks: np.ndarray,
    replica_group: ReplicaGroup,
    recv_capacity: int,
    block_size: int = 512,
    output_out: np.ndarray = None,
    *,
    activation_function: ActFnType = ActFnType.SiLU,
    gate_and_up_proj_bias: np.ndarray = None,
    down_proj_bias: np.ndarray = None,
    gate_clamp_upper_limit: float = None,
    gate_clamp_lower_limit: float = None,
    up_clamp_lower_limit: float = None,
    up_clamp_upper_limit: float = None,
    name_prefix: str = "",
) -> dict:
    """Reference for ``a2av_moe_chunked_fwd``: a Python loop over the rounds.

    The block tables and ``round_combine_rows`` only describe the kernel's memory layout; this
    reference derives the per-expert rows from the dispatch reference's receive counts instead.
    Each round issues three collectives: dispatch (two) and combine.
    """
    _ = round_combine_rows, round_block_expert, round_block_row_start, round_block_valid_rows, round_active_blocks
    _ = output_out, name_prefix
    clamps = _clamps(gate_clamp_upper_limit, gate_clamp_lower_limit, up_clamp_lower_limit, up_clamp_upper_limit)
    nle = round_send_counts.shape[2]
    output = np.zeros_like(routed_input)
    for r in range(int(num_rounds.reshape(-1)[0])):
        rows, send_len = _round_rows(round_source_indices, round_send_lengths, r)
        dispatched = _dispatch(routed_input[rows], send_len, round_send_counts, r, recv_capacity, replica_group)
        recv = dispatched["recv_data"]
        expert_out = np.zeros_like(recv)
        start = 0
        for e, count in enumerate(dispatched["recv_counts"].astype(np.int64).sum(axis=0)):
            count = int(count)
            if count:
                capacity, valid, active = _expert_blocks(count, block_size)
                result = blockwise_mm_shard_on_I_packed_torch_ref(
                    hidden_states=_padded(recv[start : start + count], capacity),
                    expert_affinities=torch.ones((capacity, 1)),
                    gate_up_proj_weight=_to_torch(gate_up_proj_weight[e : e + 1]).float(),
                    down_proj_weight=_to_torch(down_proj_weight[e : e + 1]).float(),
                    packed_valid_token_count=valid,
                    packed_active_block_count=active,
                    block_size=block_size,
                    **_expert_math(e, activation_function, gate_and_up_proj_bias, down_proj_bias, clamps),
                )
                expert_out[start : start + count] = result["output"][:count].float().numpy().astype(recv.dtype)
            start += count
        output[rows] = _combine(
            expert_out,
            send_len,
            round_send_rank_counts,
            round_recv_rank_counts,
            r,
            dispatched["regroup_indices"],
            nle,
            replica_group,
        )
    return {"output": output}


def a2av_moe_chunked_bwd_torch_ref(
    routed_input: np.ndarray,
    grad_combined: np.ndarray,
    gate_up_proj_weight: np.ndarray,
    down_proj_weight: np.ndarray,
    num_rounds: np.ndarray,
    round_send_counts: np.ndarray,
    round_source_indices: np.ndarray,
    round_send_lengths: np.ndarray,
    round_send_rank_counts: np.ndarray,
    round_recv_rank_counts: np.ndarray,
    round_combine_rows: np.ndarray,
    round_block_expert: np.ndarray,
    round_block_row_start: np.ndarray,
    round_block_valid_rows: np.ndarray,
    round_active_blocks: np.ndarray,
    replica_group: ReplicaGroup,
    recv_capacity: int,
    block_size: int = 512,
    grad_routed_out: np.ndarray = None,
    gate_up_proj_weight_grad_out: np.ndarray = None,
    down_proj_weight_grad_out: np.ndarray = None,
    output_out: np.ndarray = None,
    *,
    activation_function: ActFnType = ActFnType.SiLU,
    gate_and_up_proj_bias: np.ndarray = None,
    down_proj_bias: np.ndarray = None,
    gate_clamp_upper_limit: float = None,
    gate_clamp_lower_limit: float = None,
    up_clamp_lower_limit: float = None,
    up_clamp_upper_limit: float = None,
    bias_grad: bool = False,
    gate_and_up_proj_bias_grad_out: np.ndarray = None,
    down_proj_bias_grad_out: np.ndarray = None,
    name_prefix: str = "",
) -> dict:
    """Reference for ``a2av_moe_chunked_bwd``: a Python loop over the rounds.

    The weight gradients accumulate in fp32 over the rounds and local experts, as in the kernel.
    Each round issues three collectives: one dispatch of ``[x | dy]`` (two) and one combine of
    ``[dx | y]``.
    """
    _ = round_combine_rows, round_block_expert, round_block_row_start, round_block_valid_rows, round_active_blocks
    _ = name_prefix
    _ = grad_routed_out, gate_up_proj_weight_grad_out, down_proj_weight_grad_out, output_out
    _ = gate_and_up_proj_bias_grad_out, down_proj_bias_grad_out
    clamps = _clamps(gate_clamp_upper_limit, gate_clamp_lower_limit, up_clamp_lower_limit, up_clamp_upper_limit)
    nle = round_send_counts.shape[2]
    grad_routed = np.zeros_like(routed_input)
    output = np.zeros_like(routed_input)
    gate_up_grad = np.zeros(gate_up_proj_weight.shape, dtype=np.float32)
    down_grad = np.zeros(down_proj_weight.shape, dtype=np.float32)
    gate_up_bias_grad = np.zeros((gate_up_proj_weight.shape[0], 2, gate_up_proj_weight.shape[3]), dtype=np.float32)
    down_bias_grad = np.zeros((gate_up_proj_weight.shape[0], routed_input.shape[1]), dtype=np.float32)
    for r in range(int(num_rounds.reshape(-1)[0])):
        rows, send_len = _round_rows(round_source_indices, round_send_lengths, r)
        # The dispatch moves rows, so x and dy travel together as one [rows, 2H] dispatch.
        hidden = routed_input.shape[1]
        x_and_dy = np.concatenate([routed_input[rows], grad_combined[rows]], axis=1)
        x_disp = _dispatch(x_and_dy, send_len, round_send_counts, r, recv_capacity, replica_group)
        x_recv, dy_recv = x_disp["recv_data"][:, :hidden], x_disp["recv_data"][:, hidden:]
        dx_recv = np.zeros_like(x_recv)
        y_recv = np.zeros_like(x_recv)
        start = 0
        for e, count in enumerate(x_disp["recv_counts"].astype(np.int64).sum(axis=0)):
            count = int(count)
            if count:
                capacity, valid, active = _expert_blocks(count, block_size)
                seg_x = _padded(x_recv[start : start + count], capacity)
                weights = {
                    "gate_up_proj_weight": _to_torch(gate_up_proj_weight[e : e + 1]).float(),
                    "down_proj_weight": _to_torch(down_proj_weight[e : e + 1]).float(),
                }
                ones = torch.ones((capacity, 1))
                checkpoints = blockwise_mm_shard_on_I_packed_torch_ref(
                    hidden_states=seg_x,
                    expert_affinities=ones,
                    packed_valid_token_count=valid,
                    packed_active_block_count=active,
                    block_size=block_size,
                    checkpoint_activation=True,
                    **_expert_math(e, activation_function, gate_and_up_proj_bias, down_proj_bias, clamps),
                    **weights,
                )
                grads = blockwise_mm_bwd_packed_torch_ref(
                    hidden_states=seg_x,
                    expert_affinities=ones,
                    # The kernel's per-round gate/up checkpoint is bf16 (the weights' dtype); an
                    # fp32 one would flip clamp masks next to the edges.
                    gate_up_proj_act_checkpoint_T=checkpoints["gate_up_activations_T"].bfloat16().float(),
                    down_proj_act_checkpoint=checkpoints["down_activations"].float(),
                    output_hidden_states_grad=_padded(dy_recv[start : start + count], capacity),
                    packed_valid_token_count=valid,
                    packed_active_block_count=active,
                    block_size=block_size,
                    activation_type=activation_function,
                    accumulation_dtype=torch.float32,
                    clamp_limits=_clamp_limits(clamps),
                    bias_grad=bias_grad,
                    **weights,
                )
                dx_recv[start : start + count] = (
                    grads["hidden_states_grad"][:count].float().numpy().astype(dx_recv.dtype)
                )
                y_recv[start : start + count] = checkpoints["output"][:count].float().numpy().astype(y_recv.dtype)
                gate_up_grad[e] += grads["gate_up_proj_weight_grad"][0].float().numpy()
                down_grad[e] += grads["down_proj_weight_grad"][0].float().numpy()
                if bias_grad:
                    gate_up_bias_grad[e] += grads["gate_and_up_proj_bias_grad"][0].float().numpy()
                    down_bias_grad[e] += grads["down_proj_bias_grad"][0].float().numpy()
            start += count
        # The combine moves rows too, so dx and y travel together as one [rows, 2H] combine.
        dx_and_y = _combine(
            np.concatenate([dx_recv, y_recv], axis=1),
            send_len,
            round_send_rank_counts,
            round_recv_rank_counts,
            r,
            x_disp["regroup_indices"],
            nle,
            replica_group,
        )
        grad_routed[rows], output[rows] = dx_and_y[:, :hidden], dx_and_y[:, hidden:]
    result = {
        "grad_routed": grad_routed,
        "gate_up_proj_weight_grad": gate_up_grad,
        "down_proj_weight_grad": down_grad,
        "output": output,
    }
    if bias_grad:
        result["gate_and_up_proj_bias_grad"] = gate_up_bias_grad
        result["down_proj_bias_grad"] = down_bias_grad
    return result
