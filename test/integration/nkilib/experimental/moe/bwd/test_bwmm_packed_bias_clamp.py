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

"""Packed BWMM forward and backward with GPT-OSS experts.

The expert is (swish(clamp(x @ W_gate + b_gate)) * clamp(x @ W_up + b_up)) @ W_down + b_down,
times the affinity, with swish(g) = g * sigmoid(1.702 * g). The backward also returns the bias
gradients. The clamp gradient follows the checkpoint: one strictly inside the limits, else zero.
"""

import inspect

import nki.language as nl
import numpy as np
import pytest
import torch
from nkilib.core.utils.common_types import ActFnType
from nkilib.experimental.moe.bwd.bwmm_bwd_packed import blockwise_mm_bwd_packed
from nkilib.experimental.moe.bwd.moe_bwd_parameters import ClampLimits
from nkilib.experimental.moe.forward.bwmm_shard_on_I_packed import (
    blockwise_mm_shard_on_I_packed,
)

from test.integration.nkilib.experimental.moe.bwd.test_bwmm_packed_multi_expert import (
    _BF16,
    _HIDDEN,
    _INTERMEDIATE,
    _TRN3_ONLY,
    _bf16,
    _comparator,
    _layout,
    _one_expert_layout,
)
from test.utils.common_dataclasses import CompilerArgs, Platforms
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

# GPT-OSS: the gate clamps above 7, the up projection to [-7, 7] plus the 1 folded into its bias.
_LIMITS = {
    "gate_clamp_upper_limit": 7.0,
    "gate_clamp_lower_limit": None,
    "up_clamp_lower_limit": -6.0,
    "up_clamp_upper_limit": 8.0,
}
_NO_LIMITS = dict.fromkeys(_LIMITS)
# (rows per expert, block tables, affinities, clamps, block size). The biases put about one in
# ten gate and up values past each limit.
_CASES = (
    pytest.param((300, 0, 457), True, True, True, 256, id="e3_empty_expert", marks=pytest.mark.fast),
    pytest.param((300,), False, False, True, 256, id="e1_no_tables_no_affinities"),
    pytest.param((600, 427), True, True, False, 512, id="e2_no_clamps_b512"),
    # Expert 0 runs 9 blocks: a group of 8, then one that adds to the bias gradients.
    pytest.param((2100, 300), True, True, True, 256, id="e2_accumulating_group"),
)


def _limits(clamp):
    return _LIMITS if clamp else _NO_LIMITS


def _swish(x):
    return x * torch.sigmoid(1.702 * x)


def _gate_up_checkpoint(x, gate_up_w, gate_up_b, clamp):
    """Biased, clamped and bf16-rounded gate and up projections, as in the kernel checkpoint."""
    gate = x @ gate_up_w[:, 0, :] + gate_up_b[0]
    up = x @ gate_up_w[:, 1, :] + gate_up_b[1]
    if clamp:
        gate = torch.clamp(gate, _LIMITS["gate_clamp_lower_limit"], _LIMITS["gate_clamp_upper_limit"])
        up = torch.clamp(up, _LIMITS["up_clamp_lower_limit"], _LIMITS["up_clamp_upper_limit"])
    return _bf16(gate), _bf16(up)


def _inside(values, lower, upper):
    """Where a clamp passes the gradient: strictly inside its limits."""
    inside = torch.ones_like(values, dtype=torch.bool)
    if lower is not None:
        inside &= values > lower
    if upper is not None:
        inside &= values < upper
    return inside


def _blocks(packed_valid_token_count, packed_active_block_count, packed_block_expert, packed_block_row_start):
    for block in range(int(packed_active_block_count[0, 0])):
        start = int(packed_block_row_start[block, 0])
        yield block, int(packed_block_expert[block, 0]), slice(start, start + int(packed_valid_token_count[block, 0]))


def _forward_ref(
    hidden_states,
    expert_affinities,
    gate_up_proj_weight,
    down_proj_weight,
    gate_and_up_proj_bias,
    down_proj_bias,
    packed_valid_token_count,
    packed_active_block_count,
    packed_block_expert,
    packed_block_row_start,
    block_size,
    clamp,
    use_block_tables,
    affinities,
):
    """Reference output [T, H] and table-indexed checkpoints."""
    del use_block_tables
    if not affinities:
        expert_affinities = torch.ones((hidden_states.shape[0], 1), dtype=torch.float32)
    capacity = hidden_states.shape[0]
    num_blocks = packed_valid_token_count.shape[0]
    output = torch.zeros((capacity, _HIDDEN), dtype=torch.float32)
    gate_up_ckpt = torch.zeros((num_blocks, 2, _INTERMEDIATE, block_size), dtype=torch.float32)
    down_ckpt = torch.zeros((num_blocks, block_size, _HIDDEN), dtype=torch.float32)
    tables = (packed_valid_token_count, packed_active_block_count, packed_block_expert, packed_block_row_start)
    for block, expert, rows in _blocks(*tables):
        valid = rows.stop - rows.start
        gate, up = _gate_up_checkpoint(
            hidden_states[rows].float(),
            gate_up_proj_weight[expert].float(),
            gate_and_up_proj_bias[expert].float(),
            clamp,
        )
        down = _bf16(_bf16(_swish(gate) * up) @ down_proj_weight[expert].float() + down_proj_bias[expert].float())
        output[rows] = down * expert_affinities[rows].float()
        gate_up_ckpt[block, 0, :, :valid] = gate.T
        gate_up_ckpt[block, 1, :, :valid] = up.T
        down_ckpt[block, :valid] = down
    outputs = {"output": output, "gate_up_activations_T": gate_up_ckpt}
    # Without affinities there is no down checkpoint.
    if affinities:
        outputs["down_activations"] = down_ckpt
    return outputs


def _forward_kernel(
    hidden_states,
    expert_affinities,
    gate_up_proj_weight,
    down_proj_weight,
    gate_and_up_proj_bias,
    down_proj_bias,
    packed_valid_token_count,
    packed_active_block_count,
    packed_block_expert,
    packed_block_row_start,
    block_size,
    clamp,
    use_block_tables,
    affinities,
):
    output, gate_up_activations_T, down_activations = blockwise_mm_shard_on_I_packed(
        hidden_states=hidden_states,
        expert_affinities=expert_affinities if affinities else None,
        gate_up_proj_weight=gate_up_proj_weight,
        down_proj_weight=down_proj_weight,
        packed_valid_token_count=packed_valid_token_count,
        packed_active_block_count=packed_active_block_count,
        block_size=block_size,
        activation_function=ActFnType.Swish,
        skip_gate_proj=False,
        compute_dtype=nl.bfloat16,
        accumulation_dtype=nl.float32,
        checkpoint_activation=True,
        packed_block_expert=packed_block_expert if use_block_tables else None,
        packed_block_row_start=packed_block_row_start if use_block_tables else None,
        gate_and_up_proj_bias=gate_and_up_proj_bias,
        down_proj_bias=down_proj_bias,
        **_limits(clamp),
    )
    if not affinities:
        return output, gate_up_activations_T
    return output, gate_up_activations_T, down_activations


def _backward_ref(
    hidden_states,
    expert_affinities,
    gate_up_proj_weight,
    down_proj_weight,
    gate_and_up_proj_bias,
    down_proj_bias,
    gate_up_proj_act_checkpoint_T,
    down_proj_act_checkpoint,
    output_hidden_states_grad,
    packed_valid_token_count,
    packed_active_block_count,
    packed_block_expert,
    packed_block_row_start,
    block_size,
    clamp,
    use_block_tables,
    affinities,
):
    """Autograd over the valid rows, with the gate and up values and clamp masks of the checkpoint."""
    del down_proj_act_checkpoint, block_size, use_block_tables
    limits = _limits(clamp)
    capacity = hidden_states.shape[0]
    leaves = [
        t.float().clone().requires_grad_(True)
        for t in (gate_up_proj_weight, down_proj_weight, gate_and_up_proj_bias, down_proj_bias)
    ]
    gate_up_w, down_w, gate_up_b, down_b = leaves
    hidden_grad = torch.zeros((capacity, _HIDDEN), dtype=torch.float32)
    affinity_grad = torch.zeros((capacity, 1), dtype=torch.float32)
    tables = (packed_valid_token_count, packed_active_block_count, packed_block_expert, packed_block_row_start)
    for block, expert, rows in _blocks(*tables):
        valid = rows.stop - rows.start
        x = hidden_states[rows].float().clone().requires_grad_(True)
        gate_ckpt = gate_up_proj_act_checkpoint_T[block, 0, :, :valid].float().T
        up_ckpt = gate_up_proj_act_checkpoint_T[block, 1, :, :valid].float().T
        gate_mask = _inside(gate_ckpt, limits["gate_clamp_lower_limit"], limits["gate_clamp_upper_limit"])
        up_mask = _inside(up_ckpt, limits["up_clamp_lower_limit"], limits["up_clamp_upper_limit"])
        # The checkpoint's value, with the masked gradient of the unclamped projection.
        gate_lin = x @ gate_up_w[expert, :, 0, :] + gate_up_b[expert, 0]
        up_lin = x @ gate_up_w[expert, :, 1, :] + gate_up_b[expert, 1]
        gate = gate_ckpt + gate_mask * (gate_lin - gate_lin.detach())
        up = up_ckpt + up_mask * (up_lin - up_lin.detach())
        down = (_swish(gate) * up) @ down_w[expert] + down_b[expert]
        affinity = expert_affinities[rows].float().clone() if affinities else torch.ones((valid, 1))
        affinity.requires_grad_(True)
        (down * affinity).backward(output_hidden_states_grad[rows].float())
        hidden_grad[rows] = x.grad
        assert affinity.grad is not None
        affinity_grad[rows] = affinity.grad
    grads = {"hidden_states_grad": hidden_grad}
    if affinities:
        grads["expert_affinities_masked_grad"] = affinity_grad
    grads.update(
        gate_up_proj_weight_grad=gate_up_w.grad,
        down_proj_weight_grad=down_w.grad,
        gate_and_up_proj_bias_grad=gate_up_b.grad,
        down_proj_bias_grad=down_b.grad,
    )
    return grads


def _backward_kernel(
    hidden_states,
    expert_affinities,
    gate_up_proj_weight,
    down_proj_weight,
    gate_and_up_proj_bias,
    down_proj_bias,
    gate_up_proj_act_checkpoint_T,
    down_proj_act_checkpoint,
    output_hidden_states_grad,
    packed_valid_token_count,
    packed_active_block_count,
    packed_block_expert,
    packed_block_row_start,
    block_size,
    clamp,
    use_block_tables,
    affinities,
):
    # The backward needs no bias values: the checkpoints hold the biased projections.
    del gate_and_up_proj_bias, down_proj_bias
    limits = _limits(clamp)
    grads = blockwise_mm_bwd_packed(
        hidden_states=hidden_states,
        expert_affinities=expert_affinities if affinities else None,
        gate_up_proj_weight=gate_up_proj_weight,
        down_proj_weight=down_proj_weight,
        gate_up_proj_act_checkpoint_T=gate_up_proj_act_checkpoint_T,
        down_proj_act_checkpoint=down_proj_act_checkpoint if affinities else None,
        output_hidden_states_grad=output_hidden_states_grad,
        packed_valid_token_count=packed_valid_token_count,
        packed_active_block_count=packed_active_block_count,
        block_size=block_size,
        activation_type=ActFnType.Swish,
        skip_gate_proj=False,
        compute_dtype=nl.bfloat16,
        accumulation_dtype=nl.float32,
        packed_block_expert=packed_block_expert if use_block_tables else None,
        packed_block_row_start=packed_block_row_start if use_block_tables else None,
        clamp_limits=ClampLimits(
            non_linear_clamp_lower_limit=limits["gate_clamp_lower_limit"],
            non_linear_clamp_upper_limit=limits["gate_clamp_upper_limit"],
            linear_clamp_lower_limit=limits["up_clamp_lower_limit"],
            linear_clamp_upper_limit=limits["up_clamp_upper_limit"],
        ),
        bias_grad=True,
    )
    if not affinities:
        # Without affinities there is no affinity gradient.
        return grads[:1] + grads[2:]
    return grads


def _inputs(counts, use_block_tables, affinities, clamp, block_size, backward):
    layout = _layout(counts, block_size) if use_block_tables else _one_expert_layout(counts[0], block_size)
    capacity, num_experts = layout["capacity"], len(counts)
    rng = np.random.default_rng(44)
    hidden_states = rng.uniform(-0.25, 0.25, (capacity, _HIDDEN)).astype(_BF16)
    # Rows past the last valid row must not reach any result.
    hidden_states[layout["total"] :] = np.nan
    # Without affinities the kernel gets None; the array keeps the input set fixed.
    expert_affinities = rng.uniform(0.0, 1.0, (capacity, 1)).astype(_BF16)
    expert_affinities[layout["total"] :] = np.nan
    gate_and_up_proj_bias = np.stack(
        [rng.uniform(-9.0, 9.0, (num_experts, _INTERMEDIATE)), rng.uniform(-8.0, 10.0, (num_experts, _INTERMEDIATE))],
        axis=1,
    )
    inputs = {
        "hidden_states": hidden_states,
        "expert_affinities": expert_affinities,
        "gate_up_proj_weight": rng.uniform(-0.2, 0.2, (num_experts, _HIDDEN, 2, _INTERMEDIATE)).astype(_BF16),
        "down_proj_weight": rng.uniform(-0.05, 0.05, (num_experts, _INTERMEDIATE, _HIDDEN)).astype(_BF16),
        "gate_and_up_proj_bias": gate_and_up_proj_bias.astype(_BF16),
        "down_proj_bias": rng.uniform(-1.0, 1.0, (num_experts, _HIDDEN)).astype(_BF16),
        "packed_valid_token_count": layout["packed_valid_token_count"],
        "packed_active_block_count": layout["packed_active_block_count"],
        "packed_block_expert": layout["packed_block_expert"],
        "packed_block_row_start": layout["packed_block_row_start"],
        "block_size": block_size,
        "clamp": clamp,
        "use_block_tables": use_block_tables,
        "affinities": affinities,
    }
    if not backward:
        return layout, inputs
    checkpoints = torch_ref_wrapper(_forward_ref)(**inputs)
    output_grad = rng.uniform(-0.25, 0.25, (capacity, _HIDDEN)).astype(_BF16)
    output_grad[layout["total"] :] = np.nan
    down_ckpt = checkpoints.get("down_activations", np.zeros((layout["num_blocks"], block_size, _HIDDEN)))
    inputs["gate_up_proj_act_checkpoint_T"] = np.asarray(checkpoints["gate_up_activations_T"]).astype(_BF16)
    inputs["down_proj_act_checkpoint"] = np.asarray(down_ckpt).astype(_BF16)
    inputs["output_hidden_states_grad"] = output_grad
    # Keep the argument order of the kernel entry.
    return layout, {name: inputs[name] for name in inspect.signature(_backward_kernel).parameters}


def _run(test_manager, platform_target, counts, use_block_tables, affinities, clamp, block_size, backward):
    layout, inputs = _inputs(counts, use_block_tables, affinities, clamp, block_size, backward)
    capacity, num_blocks, num_experts = layout["capacity"], layout["num_blocks"], len(counts)

    def outputs(kernel_input):
        del kernel_input
        if not backward:
            tensors = {
                "output": np.zeros((capacity, _HIDDEN), dtype=_BF16),
                "gate_up_activations_T": np.zeros((num_blocks, 2, _INTERMEDIATE, block_size), dtype=_BF16),
            }
            if affinities:
                tensors["down_activations"] = np.zeros((num_blocks, block_size, _HIDDEN), dtype=_BF16)
            return tensors
        tensors = {"hidden_states_grad": np.zeros((capacity, _HIDDEN), dtype=_BF16)}
        if affinities:
            tensors["expert_affinities_masked_grad"] = np.zeros((capacity, 1), dtype=_BF16)
        tensors.update(
            gate_up_proj_weight_grad=np.zeros((num_experts, _HIDDEN, 2, _INTERMEDIATE), dtype=_BF16),
            down_proj_weight_grad=np.zeros((num_experts, _INTERMEDIATE, _HIDDEN), dtype=_BF16),
            gate_and_up_proj_bias_grad=np.zeros((num_experts, 2, _INTERMEDIATE), dtype=np.float32),
            down_proj_bias_grad=np.zeros((num_experts, _HIDDEN), dtype=np.float32),
        )
        return tensors

    framework = UnitTestFramework(
        test_manager=test_manager,
        kernel_entry=_backward_kernel if backward else _forward_kernel,
        torch_ref=torch_ref_wrapper(_backward_ref if backward else _forward_ref),
        kernel_input_generator=lambda test_config: inputs,
        output_tensor_descriptor=outputs,
    )
    framework.run_test(
        test_config=None,
        compiler_args=CompilerArgs(logical_nc_config=2, platform_target=platform_target),
        custom_comparator=_comparator(layout, skip_gate_proj=False),
    )


@pytest_test_metadata(name="Packed BWMM with biases and clamps")
@pytest_marks(["moe", "blockwise_mm", "packed", "lnc2"])
@_TRN3_ONLY
class TestPackedBwmmBiasClamp:
    """GPT-OSS experts: projection biases, gate and up clamps, Swish and the bias gradients."""

    @pytest.mark.parametrize("counts, use_block_tables, affinities, clamp, block_size", _CASES)
    def test_bwmm_packed_bias_clamp_forward(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        counts,
        use_block_tables: bool,
        affinities: bool,
        clamp: bool,
        block_size: int,
    ):
        _run(test_manager, platform_target, counts, use_block_tables, affinities, clamp, block_size, backward=False)

    @pytest.mark.parametrize("counts, use_block_tables, affinities, clamp, block_size", _CASES)
    def test_bwmm_packed_bias_clamp_backward(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        counts,
        use_block_tables: bool,
        affinities: bool,
        clamp: bool,
        block_size: int,
    ):
        _run(test_manager, platform_target, counts, use_block_tables, affinities, clamp, block_size, backward=True)
