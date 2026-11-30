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

"""Numerical tests for the packed BWMM forward and backward with several experts.

The experts' rows follow each other in expert order, so expert starts are generally not
block aligned, and per-block tables give each block's expert and first row.
"""

import re

import ml_dtypes
import nki.language as nl
import numpy as np
import pytest
import torch
from nkilib.core.utils.common_types import ActFnType
from nkilib.experimental.moe.bwd.bwmm_bwd_packed import blockwise_mm_bwd_packed
from nkilib.experimental.moe.forward.bwmm_shard_on_I_packed import (
    blockwise_mm_shard_on_I_packed,
)

from test.utils.common_dataclasses import (
    CompilerArgs,
    CustomValidator,
    CustomValidatorWithOutputTensorData,
    Platforms,
)
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

_BF16 = ml_dtypes.bfloat16
_BLOCK_SIZE = 256
_HIDDEN = 512
_INTERMEDIATE = 256
# Rows per expert. Starts are cumulative, so most are not block aligned; zero-row experts
# and exact multiples of the block size are included.
_EXPERT_ROW_COUNTS = (
    pytest.param((300, 213), id="e2_unaligned"),
    pytest.param((0, 257), id="e2_first_empty", marks=pytest.mark.fast),
    pytest.param((256, 256), id="e2_aligned"),
    pytest.param((1, 255, 300), id="e3"),
    pytest.param((100, 0, 513, 37, 256), id="e5"),
    pytest.param((64, 64, 64, 64, 64, 64, 64, 64), id="e8_small"),
    pytest.param((129, 3, 0, 300, 77, 256, 1, 511), id="e8_mixed"),
)
# (rows per expert, block size) at the larger block sizes: partial blocks of 1, 127, 128, 129
# and 511 rows, an empty expert and an empty last expert.
# The backward at B=1024 does not compile with neuronx-cc 2.0.404344 (NCC_ISCH715).
_LARGE_BLOCK_ROW_COUNTS = (
    pytest.param((1, 1151, 0, 128), 512, id="e4_b512"),
    pytest.param((129, 511, 1536, 0), 512, id="e4_b512_last_empty"),
)
_FORWARD_ONLY_ROW_COUNTS = (pytest.param((2049, 0, 1023), 1024, id="e3_b1024"),)
_EXPERT_MLPS = (
    pytest.param(ActFnType.SquaredReLU, True, id="squared_relu"),
    pytest.param(ActFnType.SiLU, False, id="gated_silu"),
)
# (rows per expert, block tables, block size) with no affinities (an affinity of one on every
# row): with tables over unaligned experts, and one expert without tables, as with one local
# expert. The B=512 cases scale the B=256 rows so each still spans partial and full blocks.
_UNIT_AFFINITY_CASES = (
    pytest.param((300, 213), True, 256, id="e2_unaligned", marks=pytest.mark.fast),
    pytest.param((100, 0, 513, 37, 256), True, 256, id="e5"),
    pytest.param((300,), False, 256, id="e1_partial"),
    pytest.param((512,), False, 256, id="e1_full"),
    pytest.param((600, 427), True, 512, id="e2_unaligned_b512"),
    pytest.param((100, 0, 1025, 37, 512), True, 512, id="e5_b512"),
    pytest.param((1, 1151, 0), True, 512, id="e3_b512"),
    pytest.param((600,), False, 512, id="e1_partial_b512"),
    pytest.param((1024,), False, 512, id="e1_full_b512"),
)
_TRN3_ONLY = pytest.mark.platforms(exclude=list(set(Platforms) - {Platforms.TRN3, Platforms.TRN3_A0}))
# Cases some neuronx-cc versions fail to schedule (NCC_ISCH714 / NCC_ISCH715, accumulation
# group interleaving) carry this mark: only that compiler error makes them xfail; any other
# failure, including a numerical mismatch, fails the test.
COMPILER_SCHEDULE_FAILURE_MARK = "compiler_schedule_failure"
_COMPILER_SCHEDULE_ERROR = re.compile(r"NCC_ISCH71[45]")


_PARAMETER_SET = type(pytest.param(None))


def _narrow_fast(cases, **params):
    """Return ``cases`` with the fast mark of each row kept only for the given parameter values."""
    return [
        pytest.param(
            *case.values,
            id=case.id,
            marks=[pytest.mark.fast(cases=[params]) if mark.name == "fast" else mark for mark in case.marks],
        )
        if isinstance(case, _PARAMETER_SET)
        else case
        for case in cases
    ]


def run_allowing_compiler_schedule_failure(request, run) -> None:
    """Call ``run``; with the mark, turn only an NCC_ISCH714/715 compiler error into an xfail."""
    marker = request.node.get_closest_marker(COMPILER_SCHEDULE_FAILURE_MARK)
    if marker is None:
        run()
        return
    try:
        run()
    except Exception as error:
        chain, seen = [], set()
        while error is not None and id(error) not in seen:
            seen.add(id(error))
            chain.append(f"{type(error).__name__}: {error}")
            error = error.__cause__ or error.__context__
        match = _COMPILER_SCHEDULE_ERROR.search("\n".join(chain))
        if match is None:
            raise
        pytest.xfail(f"{marker.kwargs.get('reason', 'neuronx-cc scheduling failure')} ({match.group(0)})")


def _layout(counts, block_size=_BLOCK_SIZE):
    """Capacity, number of table blocks and the per-block tables of a packed layout."""
    num_experts = len(counts)
    total = int(sum(counts))
    # One block of slack past the last valid row: a block writes all B rows from its start.
    capacity = -(-(total + block_size) // 128) * 128
    num_blocks = capacity // block_size + num_experts
    expert_table = np.zeros((num_blocks, 1), dtype=np.int32)
    row_start_table = np.zeros((num_blocks, 1), dtype=np.int32)
    valid_table = np.zeros((num_blocks, 1), dtype=np.int32)
    block = 0
    start = 0
    for expert, count in enumerate(counts):
        for offset in range(0, count, block_size):
            expert_table[block, 0] = expert
            row_start_table[block, 0] = start + offset
            valid_table[block, 0] = min(block_size, count - offset)
            block += 1
        start += count
    return {
        "block_size": block_size,
        "capacity": capacity,
        "total": total,
        "num_blocks": num_blocks,
        "active_blocks": block,
        "packed_block_expert": expert_table,
        "packed_block_row_start": row_start_table,
        "packed_valid_token_count": valid_table,
        "packed_active_block_count": np.array([[block]], dtype=np.int32),
    }


def _one_expert_layout(count, block_size=_BLOCK_SIZE):
    """Layout of one expert without block tables: block g holds rows [g * B, g * B + B)."""
    capacity = max(-(-count // block_size), 1) * block_size
    num_blocks = capacity // block_size
    starts = np.arange(num_blocks, dtype=np.int32) * block_size
    valid = np.clip(count - starts, 0, block_size).astype(np.int32)
    active = -(-count // block_size)
    return {
        "block_size": block_size,
        "capacity": capacity,
        "total": count,
        "num_blocks": num_blocks,
        "active_blocks": active,
        "packed_block_expert": np.zeros((num_blocks, 1), dtype=np.int32),
        "packed_block_row_start": starts.reshape(num_blocks, 1),
        "packed_valid_token_count": valid.reshape(num_blocks, 1),
        "packed_active_block_count": np.array([[active]], dtype=np.int32),
    }


def _row_experts(counts, capacity):
    """Expert of each row, -1 past the last valid row."""
    experts = np.full(capacity, -1, dtype=np.int64)
    start = 0
    for expert, count in enumerate(counts):
        experts[start : start + count] = expert
        start += count
    return experts


def _bf16(x):
    return x.to(torch.bfloat16).to(torch.float32)


def _expert_mlp(x, gate_up_w, down_w, activation_type, skip_gate_proj):
    """Per-row expert MLP in fp32 on bf16-rounded operands; returns (gate, up, down)."""
    gate = _bf16(x @ gate_up_w[:, 0, :])
    up = _bf16(x @ gate_up_w[:, 1, :])
    if skip_gate_proj:
        inter = torch.relu(up) ** 2
    else:
        inter = torch.nn.functional.silu(gate) * up
    down = _bf16(_bf16(inter) @ down_w)
    return gate, up, down


def _forward_ref(
    hidden_states,
    expert_affinities,
    gate_up_proj_weight,
    down_proj_weight,
    packed_valid_token_count,
    packed_active_block_count,
    packed_block_expert,
    packed_block_row_start,
    activation_type,
    skip_gate_proj,
    block_size,
):
    """Reference output [T, H] and table-indexed checkpoints."""
    capacity = hidden_states.shape[0]
    num_blocks = packed_valid_token_count.shape[0]
    x = hidden_states.float()
    output = torch.zeros((capacity, _HIDDEN), dtype=torch.float32)
    gate_up_ckpt = torch.zeros((num_blocks, 2, _INTERMEDIATE, block_size), dtype=torch.float32)
    down_ckpt = torch.zeros((num_blocks, block_size, _HIDDEN), dtype=torch.float32)
    for block in range(int(packed_active_block_count[0, 0])):
        expert = int(packed_block_expert[block, 0])
        start = int(packed_block_row_start[block, 0])
        valid = int(packed_valid_token_count[block, 0])
        rows = slice(start, start + valid)
        gate, up, down = _expert_mlp(
            x[rows],
            gate_up_proj_weight[expert].float(),
            down_proj_weight[expert].float(),
            activation_type,
            skip_gate_proj,
        )
        output[rows] = down * expert_affinities[rows].float()
        if not skip_gate_proj:
            gate_up_ckpt[block, 0, :, :valid] = gate.T
        gate_up_ckpt[block, 1, :, :valid] = up.T
        down_ckpt[block, :valid] = down
    return {"output": output, "gate_up_activations_T": gate_up_ckpt, "down_activations": down_ckpt}


def _forward_kernel(
    hidden_states,
    expert_affinities,
    gate_up_proj_weight,
    down_proj_weight,
    packed_valid_token_count,
    packed_active_block_count,
    packed_block_expert,
    packed_block_row_start,
    activation_type,
    skip_gate_proj,
    block_size,
):
    return blockwise_mm_shard_on_I_packed(
        hidden_states=hidden_states,
        expert_affinities=expert_affinities,
        gate_up_proj_weight=gate_up_proj_weight,
        down_proj_weight=down_proj_weight,
        packed_valid_token_count=packed_valid_token_count,
        packed_active_block_count=packed_active_block_count,
        block_size=block_size,
        activation_function=activation_type,
        skip_gate_proj=skip_gate_proj,
        compute_dtype=nl.bfloat16,
        accumulation_dtype=nl.float32,
        checkpoint_activation=True,
        packed_block_expert=packed_block_expert,
        packed_block_row_start=packed_block_row_start,
    )


def _backward_ref(
    hidden_states,
    expert_affinities,
    gate_up_proj_weight,
    down_proj_weight,
    gate_up_proj_act_checkpoint_T,
    down_proj_act_checkpoint,
    output_hidden_states_grad,
    packed_valid_token_count,
    packed_active_block_count,
    packed_block_expert,
    packed_block_row_start,
    activation_type,
    skip_gate_proj,
    block_size,
):
    """Autograd reference over the valid rows, expert by expert."""
    del gate_up_proj_act_checkpoint_T, down_proj_act_checkpoint, block_size
    capacity = hidden_states.shape[0]
    num_experts = gate_up_proj_weight.shape[0]
    hidden_grad = torch.zeros((capacity, _HIDDEN), dtype=torch.float32)
    affinity_grad = torch.zeros((capacity, 1), dtype=torch.float32)
    gate_up_grad = torch.zeros(gate_up_proj_weight.shape, dtype=torch.float32)
    down_grad = torch.zeros(down_proj_weight.shape, dtype=torch.float32)
    for block in range(int(packed_active_block_count[0, 0])):
        expert = int(packed_block_expert[block, 0])
        start = int(packed_block_row_start[block, 0])
        valid = int(packed_valid_token_count[block, 0])
        rows = slice(start, start + valid)
        x = hidden_states[rows].float().clone().requires_grad_(True)
        aff = expert_affinities[rows].float().clone().requires_grad_(True)
        gate_up_w = gate_up_proj_weight[expert].float().clone().requires_grad_(True)
        down_w = down_proj_weight[expert].float().clone().requires_grad_(True)
        gate = x @ gate_up_w[:, 0, :]
        up = x @ gate_up_w[:, 1, :]
        inter = torch.relu(up) ** 2 if skip_gate_proj else torch.nn.functional.silu(gate) * up
        out = (inter @ down_w) * aff
        out.backward(output_hidden_states_grad[rows].float())
        hidden_grad[rows] = x.grad
        affinity_grad[rows] = aff.grad
        gate_up_grad[expert] += gate_up_w.grad
        down_grad[expert] += down_w.grad
    del num_experts
    return {
        "hidden_states_grad": hidden_grad,
        "expert_affinities_masked_grad": affinity_grad,
        "gate_up_proj_weight_grad": gate_up_grad,
        "down_proj_weight_grad": down_grad,
    }


def _backward_kernel(
    hidden_states,
    expert_affinities,
    gate_up_proj_weight,
    down_proj_weight,
    gate_up_proj_act_checkpoint_T,
    down_proj_act_checkpoint,
    output_hidden_states_grad,
    packed_valid_token_count,
    packed_active_block_count,
    packed_block_expert,
    packed_block_row_start,
    activation_type,
    skip_gate_proj,
    block_size,
):
    return blockwise_mm_bwd_packed(
        hidden_states=hidden_states,
        expert_affinities=expert_affinities,
        gate_up_proj_weight=gate_up_proj_weight,
        down_proj_weight=down_proj_weight,
        gate_up_proj_act_checkpoint_T=gate_up_proj_act_checkpoint_T,
        down_proj_act_checkpoint=down_proj_act_checkpoint,
        output_hidden_states_grad=output_hidden_states_grad,
        packed_valid_token_count=packed_valid_token_count,
        packed_active_block_count=packed_active_block_count,
        block_size=block_size,
        activation_type=activation_type,
        skip_gate_proj=skip_gate_proj,
        compute_dtype=nl.bfloat16,
        accumulation_dtype=nl.float32,
        packed_block_expert=packed_block_expert,
        packed_block_row_start=packed_block_row_start,
    )


def _unit_affinity_forward_ref(
    hidden_states,
    gate_up_proj_weight,
    down_proj_weight,
    packed_valid_token_count,
    packed_active_block_count,
    packed_block_expert,
    packed_block_row_start,
    activation_type,
    skip_gate_proj,
    block_size,
    use_block_tables,
):
    del use_block_tables
    # Without affinities there is no down checkpoint.
    outputs = _forward_ref(
        hidden_states,
        torch.ones((hidden_states.shape[0], 1), dtype=torch.float32),
        gate_up_proj_weight,
        down_proj_weight,
        packed_valid_token_count,
        packed_active_block_count,
        packed_block_expert,
        packed_block_row_start,
        activation_type,
        skip_gate_proj,
        block_size,
    )
    del outputs["down_activations"]
    return outputs


def _unit_affinity_forward_kernel(
    hidden_states,
    gate_up_proj_weight,
    down_proj_weight,
    packed_valid_token_count,
    packed_active_block_count,
    packed_block_expert,
    packed_block_row_start,
    activation_type,
    skip_gate_proj,
    block_size,
    use_block_tables,
):
    output, gate_up_activations_T, down_activations = blockwise_mm_shard_on_I_packed(
        hidden_states=hidden_states,
        expert_affinities=None,
        gate_up_proj_weight=gate_up_proj_weight,
        down_proj_weight=down_proj_weight,
        packed_valid_token_count=packed_valid_token_count,
        packed_active_block_count=packed_active_block_count,
        block_size=block_size,
        activation_function=activation_type,
        skip_gate_proj=skip_gate_proj,
        compute_dtype=nl.bfloat16,
        accumulation_dtype=nl.float32,
        checkpoint_activation=True,
        packed_block_expert=packed_block_expert if use_block_tables else None,
        packed_block_row_start=packed_block_row_start if use_block_tables else None,
    )
    assert down_activations is None, "no down checkpoint without affinities"
    return output, gate_up_activations_T


def _unit_affinity_backward_ref(
    hidden_states,
    gate_up_proj_weight,
    down_proj_weight,
    gate_up_proj_act_checkpoint_T,
    down_proj_act_checkpoint,
    output_hidden_states_grad,
    packed_valid_token_count,
    packed_active_block_count,
    packed_block_expert,
    packed_block_row_start,
    activation_type,
    skip_gate_proj,
    block_size,
    use_block_tables,
):
    del use_block_tables
    grads = _backward_ref(
        hidden_states,
        torch.ones((hidden_states.shape[0], 1), dtype=torch.float32),
        gate_up_proj_weight,
        down_proj_weight,
        gate_up_proj_act_checkpoint_T,
        down_proj_act_checkpoint,
        output_hidden_states_grad,
        packed_valid_token_count,
        packed_active_block_count,
        packed_block_expert,
        packed_block_row_start,
        activation_type,
        skip_gate_proj,
        block_size,
    )
    del grads["expert_affinities_masked_grad"]
    return grads


def _unit_affinity_backward_kernel(
    hidden_states,
    gate_up_proj_weight,
    down_proj_weight,
    gate_up_proj_act_checkpoint_T,
    down_proj_act_checkpoint,
    output_hidden_states_grad,
    packed_valid_token_count,
    packed_active_block_count,
    packed_block_expert,
    packed_block_row_start,
    activation_type,
    skip_gate_proj,
    block_size,
    use_block_tables,
):
    # Without affinities the kernel takes no down checkpoint and returns no affinity gradient.
    del down_proj_act_checkpoint
    hidden_states_grad, _, gate_up_proj_weight_grad, down_proj_weight_grad = blockwise_mm_bwd_packed(
        hidden_states=hidden_states,
        expert_affinities=None,
        gate_up_proj_weight=gate_up_proj_weight,
        down_proj_weight=down_proj_weight,
        gate_up_proj_act_checkpoint_T=gate_up_proj_act_checkpoint_T,
        down_proj_act_checkpoint=None,
        output_hidden_states_grad=output_hidden_states_grad,
        packed_valid_token_count=packed_valid_token_count,
        packed_active_block_count=packed_active_block_count,
        block_size=block_size,
        activation_type=activation_type,
        skip_gate_proj=skip_gate_proj,
        compute_dtype=nl.bfloat16,
        accumulation_dtype=nl.float32,
        packed_block_expert=packed_block_expert if use_block_tables else None,
        packed_block_row_start=packed_block_row_start if use_block_tables else None,
    )
    return hidden_states_grad, gate_up_proj_weight_grad, down_proj_weight_grad


class _MaskedTensorValidator(CustomValidator):
    """Compare the elements selected by a boolean mask."""

    def __init__(self, logfile=None, *, expected, mask, rtol, atol):
        super().__init__(logfile)
        self.expected = expected
        self.mask = mask
        self.rtol = rtol
        self.atol = atol

    def validate(self, inference_output: np.ndarray) -> bool:
        actual = np.frombuffer(inference_output.tobytes(), dtype=self.expected.dtype).reshape(self.expected.shape)
        actual_selected = actual[self.mask].astype(np.float32)
        expected_selected = self.expected[self.mask].astype(np.float32)
        passed = np.allclose(actual_selected, expected_selected, rtol=self.rtol, atol=self.atol, equal_nan=False)
        if not passed:
            max_error = float(np.max(np.abs(actual_selected - expected_selected)))
            self._print_with_log(f"packed multi-expert BWMM mismatch; max_abs_error={max_error}")
        return passed


def _masked_validator(*, expected, mask, rtol=4e-2, atol=2e-3) -> type[CustomValidator]:
    class MaskedTensorValidator(_MaskedTensorValidator):
        def __init__(self, logfile=None):
            super().__init__(logfile, expected=expected, mask=mask, rtol=rtol, atol=atol)

    return MaskedTensorValidator


def _masks(layout, skip_gate_proj):
    """Masks of the defined elements of each output: the valid rows of the active blocks."""
    capacity, block_size = layout["capacity"], layout["block_size"]
    rows = np.zeros((capacity, 1), dtype=bool)
    gate_up = np.zeros((layout["num_blocks"], 2, _INTERMEDIATE, block_size), dtype=bool)
    down = np.zeros((layout["num_blocks"], block_size, _HIDDEN), dtype=bool)
    for block in range(int(layout["packed_active_block_count"][0, 0])):
        valid = int(layout["packed_valid_token_count"][block, 0])
        start = int(layout["packed_block_row_start"][block, 0])
        rows[start : start + valid] = True
        gate_up[block, 0 if not skip_gate_proj else 1 :, :, :valid] = True
        down[block, :valid] = True
    return {
        "output": np.broadcast_to(rows, (capacity, _HIDDEN)),
        "hidden_states_grad": np.broadcast_to(rows, (capacity, _HIDDEN)),
        "expert_affinities_masked_grad": rows,
        "gate_up_activations_T": gate_up,
        "down_activations": down,
    }


def _comparator(layout, skip_gate_proj):
    masks = _masks(layout, skip_gate_proj)

    def comparator(golden, output_tensors):
        validators = {}
        for name, output_tensor in output_tensors.items():
            expected = np.asarray(golden[name]).astype(output_tensor.dtype)
            mask = masks.get(name, np.ones(expected.shape, dtype=bool))
            # Absolute tolerance relative to the tensor's scale, so small-valued outputs such
            # as the hidden-state gradient are not compared loosely.
            scale = float(np.max(np.abs(expected[mask].astype(np.float32)), initial=0.0))
            atol = max(1e-2 * scale, 1e-6)
            validators[name] = CustomValidatorWithOutputTensorData(
                validator=_masked_validator(expected=expected, mask=mask, rtol=2e-2, atol=atol),
                output_ndarray=output_tensor,
            )
        return validators

    return comparator


def _forward_inputs(counts, activation_type, skip_gate_proj, layout=None, block_size=_BLOCK_SIZE):
    if layout is None:
        layout = _layout(counts, block_size)
    capacity = layout["capacity"]
    num_experts = len(counts)
    rng = np.random.default_rng(42)
    hidden_states = rng.uniform(-0.25, 0.25, (capacity, _HIDDEN)).astype(_BF16)
    expert_affinities = rng.uniform(0.0, 1.0, (capacity, 1)).astype(_BF16)
    # Rows past the last valid row must not reach any result.
    hidden_states[layout["total"] :] = np.nan
    expert_affinities[layout["total"] :] = np.nan
    inputs = {
        "hidden_states": hidden_states,
        "expert_affinities": expert_affinities,
        "gate_up_proj_weight": rng.uniform(-0.05, 0.05, (num_experts, _HIDDEN, 2, _INTERMEDIATE)).astype(_BF16),
        "down_proj_weight": rng.uniform(-0.05, 0.05, (num_experts, _INTERMEDIATE, _HIDDEN)).astype(_BF16),
        "packed_valid_token_count": layout["packed_valid_token_count"],
        "packed_active_block_count": layout["packed_active_block_count"],
        "packed_block_expert": layout["packed_block_expert"],
        "packed_block_row_start": layout["packed_block_row_start"],
        "activation_type": activation_type,
        "skip_gate_proj": skip_gate_proj,
        "block_size": layout["block_size"],
    }
    return layout, inputs


def _backward_inputs(counts, activation_type, skip_gate_proj, layout=None, block_size=_BLOCK_SIZE):
    layout, inputs = _forward_inputs(counts, activation_type, skip_gate_proj, layout=layout, block_size=block_size)
    checkpoints = torch_ref_wrapper(_forward_ref)(**inputs)
    inputs = dict(inputs)
    inputs["gate_up_proj_act_checkpoint_T"] = np.asarray(checkpoints["gate_up_activations_T"]).astype(_BF16)
    inputs["down_proj_act_checkpoint"] = np.asarray(checkpoints["down_activations"]).astype(_BF16)
    rng = np.random.default_rng(43)
    output_grad = rng.uniform(-0.25, 0.25, (layout["capacity"], _HIDDEN)).astype(_BF16)
    output_grad[layout["total"] :] = np.nan
    inputs["output_hidden_states_grad"] = output_grad
    # Keep argument order of the kernel entry.
    order = (
        "hidden_states",
        "expert_affinities",
        "gate_up_proj_weight",
        "down_proj_weight",
        "gate_up_proj_act_checkpoint_T",
        "down_proj_act_checkpoint",
        "output_hidden_states_grad",
        "packed_valid_token_count",
        "packed_active_block_count",
        "packed_block_expert",
        "packed_block_row_start",
        "activation_type",
        "skip_gate_proj",
        "block_size",
    )
    return layout, {name: inputs[name] for name in order}


def _run_forward(test_manager, platform_target, counts, activation_type, skip_gate_proj, block_size=_BLOCK_SIZE):
    layout, inputs = _forward_inputs(counts, activation_type, skip_gate_proj, block_size=block_size)

    def outputs(kernel_input):
        del kernel_input
        return {
            "output": np.zeros((layout["capacity"], _HIDDEN), dtype=_BF16),
            "gate_up_activations_T": np.zeros((layout["num_blocks"], 2, _INTERMEDIATE, block_size), dtype=_BF16),
            "down_activations": np.zeros((layout["num_blocks"], block_size, _HIDDEN), dtype=_BF16),
        }

    framework = UnitTestFramework(
        test_manager=test_manager,
        kernel_entry=_forward_kernel,
        torch_ref=torch_ref_wrapper(_forward_ref),
        kernel_input_generator=lambda test_config: inputs,
        output_tensor_descriptor=outputs,
    )
    framework.run_test(
        test_config=None,
        compiler_args=CompilerArgs(logical_nc_config=2, platform_target=platform_target),
        custom_comparator=_comparator(layout, skip_gate_proj),
    )


def _run_backward(test_manager, platform_target, counts, activation_type, skip_gate_proj, block_size=_BLOCK_SIZE):
    layout, inputs = _backward_inputs(counts, activation_type, skip_gate_proj, block_size=block_size)
    num_experts = len(counts)

    def outputs(kernel_input):
        del kernel_input
        return {
            "hidden_states_grad": np.zeros((layout["capacity"], _HIDDEN), dtype=_BF16),
            "expert_affinities_masked_grad": np.zeros((layout["capacity"], 1), dtype=_BF16),
            "gate_up_proj_weight_grad": np.zeros((num_experts, _HIDDEN, 2, _INTERMEDIATE), dtype=_BF16),
            "down_proj_weight_grad": np.zeros((num_experts, _INTERMEDIATE, _HIDDEN), dtype=_BF16),
        }

    framework = UnitTestFramework(
        test_manager=test_manager,
        kernel_entry=_backward_kernel,
        torch_ref=torch_ref_wrapper(_backward_ref),
        kernel_input_generator=lambda test_config: inputs,
        output_tensor_descriptor=outputs,
    )
    framework.run_test(
        test_config=None,
        compiler_args=CompilerArgs(logical_nc_config=2, platform_target=platform_target),
        custom_comparator=_comparator(layout, skip_gate_proj),
    )


def _unit_affinity_inputs(counts, use_block_tables, activation_type, skip_gate_proj, block_size):
    layout = _layout(counts, block_size) if use_block_tables else _one_expert_layout(counts[0], block_size)
    layout, inputs = _backward_inputs(counts, activation_type, skip_gate_proj, layout=layout)
    del inputs["expert_affinities"]
    inputs["use_block_tables"] = use_block_tables
    return layout, inputs


def _run_unit_affinity_forward(
    test_manager, platform_target, counts, use_block_tables, activation_type, skip_gate_proj, block_size
):
    layout, inputs = _unit_affinity_inputs(counts, use_block_tables, activation_type, skip_gate_proj, block_size)
    for name in ("gate_up_proj_act_checkpoint_T", "down_proj_act_checkpoint", "output_hidden_states_grad"):
        del inputs[name]
    block_size = layout["block_size"]

    def outputs(kernel_input):
        del kernel_input
        return {
            "output": np.zeros((layout["capacity"], _HIDDEN), dtype=_BF16),
            "gate_up_activations_T": np.zeros((layout["num_blocks"], 2, _INTERMEDIATE, block_size), dtype=_BF16),
        }

    framework = UnitTestFramework(
        test_manager=test_manager,
        kernel_entry=_unit_affinity_forward_kernel,
        torch_ref=torch_ref_wrapper(_unit_affinity_forward_ref),
        kernel_input_generator=lambda test_config: inputs,
        output_tensor_descriptor=outputs,
    )
    framework.run_test(
        test_config=None,
        compiler_args=CompilerArgs(logical_nc_config=2, platform_target=platform_target),
        custom_comparator=_comparator(layout, skip_gate_proj),
    )


def _run_unit_affinity_backward(
    test_manager, platform_target, counts, use_block_tables, activation_type, skip_gate_proj, block_size
):
    layout, inputs = _unit_affinity_inputs(counts, use_block_tables, activation_type, skip_gate_proj, block_size)
    num_experts = len(counts)

    def outputs(kernel_input):
        del kernel_input
        return {
            "hidden_states_grad": np.zeros((layout["capacity"], _HIDDEN), dtype=_BF16),
            "gate_up_proj_weight_grad": np.zeros((num_experts, _HIDDEN, 2, _INTERMEDIATE), dtype=_BF16),
            "down_proj_weight_grad": np.zeros((num_experts, _INTERMEDIATE, _HIDDEN), dtype=_BF16),
        }

    framework = UnitTestFramework(
        test_manager=test_manager,
        kernel_entry=_unit_affinity_backward_kernel,
        torch_ref=torch_ref_wrapper(_unit_affinity_backward_ref),
        kernel_input_generator=lambda test_config: inputs,
        output_tensor_descriptor=outputs,
    )
    framework.run_test(
        test_config=None,
        compiler_args=CompilerArgs(logical_nc_config=2, platform_target=platform_target),
        custom_comparator=_comparator(layout, skip_gate_proj),
    )


# (rows per expert, block tables, block size) for the bitwise no-affinity vs all-ones checks.
_UNIT_AFFINITY_BITWISE_CASES = (
    pytest.param((300, 213), True, 256, id="e2_unaligned", marks=pytest.mark.fast),
    pytest.param((300,), False, 256, id="e1_partial"),
    pytest.param((100, 0, 1025, 37, 512), True, 512, id="e5_b512"),
)


def _paired_forward_kernel(
    hidden_states,
    unit_affinities,
    gate_up_proj_weight,
    down_proj_weight,
    packed_valid_token_count,
    packed_active_block_count,
    packed_block_expert,
    packed_block_row_start,
    activation_type,
    skip_gate_proj,
    block_size,
    use_block_tables,
):
    """The forward without affinities, then with an all-ones affinity tensor, in one launch."""
    results = []
    for affinities in (None, unit_affinities):
        results.append(
            blockwise_mm_shard_on_I_packed(
                hidden_states=hidden_states,
                expert_affinities=affinities,
                gate_up_proj_weight=gate_up_proj_weight,
                down_proj_weight=down_proj_weight,
                packed_valid_token_count=packed_valid_token_count,
                packed_active_block_count=packed_active_block_count,
                block_size=block_size,
                activation_function=activation_type,
                skip_gate_proj=skip_gate_proj,
                compute_dtype=nl.bfloat16,
                accumulation_dtype=nl.float32,
                checkpoint_activation=True,
                packed_block_expert=packed_block_expert if use_block_tables else None,
                packed_block_row_start=packed_block_row_start if use_block_tables else None,
            )
        )
    (output_none, gate_up_none, _), (output_ones, gate_up_ones, _) = results
    return output_none, gate_up_none, output_ones, gate_up_ones


def _paired_forward_ref(
    hidden_states,
    unit_affinities,
    gate_up_proj_weight,
    down_proj_weight,
    packed_valid_token_count,
    packed_active_block_count,
    packed_block_expert,
    packed_block_row_start,
    activation_type,
    skip_gate_proj,
    block_size,
    use_block_tables,
):
    del use_block_tables
    ref = _forward_ref(
        hidden_states,
        unit_affinities,
        gate_up_proj_weight,
        down_proj_weight,
        packed_valid_token_count,
        packed_active_block_count,
        packed_block_expert,
        packed_block_row_start,
        activation_type,
        skip_gate_proj,
        block_size,
    )
    return {
        "output_none": ref["output"],
        "gate_up_none": ref["gate_up_activations_T"],
        "output_ones": ref["output"],
        "gate_up_ones": ref["gate_up_activations_T"],
    }


def _paired_backward(inputs, affinities, down_checkpoint):
    """The packed backward on ``_paired_inputs``-style arguments with the given affinities."""
    use_block_tables = inputs["use_block_tables"]
    hidden_grad, affinity_grad, gate_up_grad, down_grad = blockwise_mm_bwd_packed(
        hidden_states=inputs["hidden_states"],
        expert_affinities=affinities,
        gate_up_proj_weight=inputs["gate_up_proj_weight"],
        down_proj_weight=inputs["down_proj_weight"],
        gate_up_proj_act_checkpoint_T=inputs["gate_up_proj_act_checkpoint_T"],
        down_proj_act_checkpoint=down_checkpoint,
        output_hidden_states_grad=inputs["output_hidden_states_grad"],
        packed_valid_token_count=inputs["packed_valid_token_count"],
        packed_active_block_count=inputs["packed_active_block_count"],
        block_size=inputs["block_size"],
        activation_type=inputs["activation_type"],
        skip_gate_proj=inputs["skip_gate_proj"],
        compute_dtype=nl.bfloat16,
        accumulation_dtype=nl.float32,
        packed_block_expert=inputs["packed_block_expert"] if use_block_tables else None,
        packed_block_row_start=inputs["packed_block_row_start"] if use_block_tables else None,
    )
    return hidden_grad, affinity_grad, gate_up_grad, down_grad


def _paired_backward_none_kernel(
    hidden_states,
    unit_affinities,
    gate_up_proj_weight,
    down_proj_weight,
    gate_up_proj_act_checkpoint_T,
    down_proj_act_checkpoint,
    output_hidden_states_grad,
    packed_valid_token_count,
    packed_active_block_count,
    packed_block_expert,
    packed_block_row_start,
    activation_type,
    skip_gate_proj,
    block_size,
    use_block_tables,
):
    """The backward without affinities (and without the down checkpoint)."""
    del unit_affinities
    hidden_none, affinity_grad, gate_up_none, down_none = _paired_backward(locals(), None, None)
    assert affinity_grad is None, "no affinity gradient without affinities"
    return hidden_none, gate_up_none, down_none


def _paired_backward_ones_kernel(
    hidden_states,
    unit_affinities,
    gate_up_proj_weight,
    down_proj_weight,
    gate_up_proj_act_checkpoint_T,
    down_proj_act_checkpoint,
    output_hidden_states_grad,
    packed_valid_token_count,
    packed_active_block_count,
    packed_block_expert,
    packed_block_row_start,
    activation_type,
    skip_gate_proj,
    block_size,
    use_block_tables,
):
    """The backward with an all-ones affinity tensor and the down checkpoint."""
    hidden_ones, _, gate_up_ones, down_ones = _paired_backward(locals(), unit_affinities, down_proj_act_checkpoint)
    return hidden_ones, gate_up_ones, down_ones


def _paired_backward_ref(
    hidden_states,
    unit_affinities,
    gate_up_proj_weight,
    down_proj_weight,
    gate_up_proj_act_checkpoint_T,
    down_proj_act_checkpoint,
    output_hidden_states_grad,
    packed_valid_token_count,
    packed_active_block_count,
    packed_block_expert,
    packed_block_row_start,
    activation_type,
    skip_gate_proj,
    block_size,
    use_block_tables,
):
    del use_block_tables
    ref = _backward_ref(
        hidden_states,
        unit_affinities,
        gate_up_proj_weight,
        down_proj_weight,
        gate_up_proj_act_checkpoint_T,
        down_proj_act_checkpoint,
        output_hidden_states_grad,
        packed_valid_token_count,
        packed_active_block_count,
        packed_block_expert,
        packed_block_row_start,
        activation_type,
        skip_gate_proj,
        block_size,
    )
    return {
        f"{name}_{variant}": ref[key]
        for variant in ("none", "ones")
        for name, key in (
            ("hidden", "hidden_states_grad"),
            ("gate_up", "gate_up_proj_weight_grad"),
            ("down", "down_proj_weight_grad"),
        )
    }


def _paired_backward_variant_ref(variant):
    """The reference for one variant's outputs, ``<name>_<variant>``."""

    def ref(
        hidden_states,
        unit_affinities,
        gate_up_proj_weight,
        down_proj_weight,
        gate_up_proj_act_checkpoint_T,
        down_proj_act_checkpoint,
        output_hidden_states_grad,
        packed_valid_token_count,
        packed_active_block_count,
        packed_block_expert,
        packed_block_row_start,
        activation_type,
        skip_gate_proj,
        block_size,
        use_block_tables,
    ):
        both = _paired_backward_ref(**{k: v for k, v in locals().items() if k != "variant"})
        return {key: value for key, value in both.items() if key.endswith(f"_{variant}")}

    return ref


class _PairedBitwiseValidator(CustomValidator):
    """Check one output of a none/ones pair against the reference, and bitwise against its twin.

    The validators of an output pair share ``seen`` (also across launches): the second of
    the two to run compares the selected elements of both kernel results exactly.
    """

    def __init__(self, logfile=None, *, name, twin, seen, expected, mask, atol):
        super().__init__(logfile)
        self.name, self.twin, self.seen = name, twin, seen
        self.expected, self.mask, self.atol = expected, mask, atol

    def validate(self, inference_output: np.ndarray) -> bool:
        actual = np.frombuffer(inference_output.tobytes(), dtype=self.expected.dtype).reshape(self.expected.shape)
        selected = actual[self.mask]
        passed = np.allclose(
            selected.astype(np.float32), self.expected[self.mask].astype(np.float32), rtol=2e-2, atol=self.atol
        )
        if not passed:
            self._print_with_log(f"{self.name}: mismatch against the reference")
        self.seen[self.name] = selected.copy()
        if self.twin in self.seen:
            twin = self.seen[self.twin]
            equal = selected.view(np.uint16).tobytes() == twin.view(np.uint16).tobytes()
            if not equal:
                differing = int(np.count_nonzero(selected.view(np.uint16) != twin.view(np.uint16)))
                self._print_with_log(f"{self.name} vs {self.twin}: {differing} elements differ bitwise")
            self._print_with_log(f"{self.name} vs {self.twin}: bitwise equal={equal}, elements={selected.size}")
            passed = passed and equal
        return passed


def _paired_comparator(masks, seen=None):
    """Validators for ``<name>_none`` / ``<name>_ones`` pairs; ``masks`` maps a name to its mask."""
    seen = {} if seen is None else seen

    def comparator(golden, output_tensors):
        validators = {}
        for key, output_tensor in output_tensors.items():
            name, variant = key.rsplit("_", 1)
            twin = f"{name}_{'ones' if variant == 'none' else 'none'}"
            expected = np.asarray(golden[key]).astype(output_tensor.dtype)
            mask = masks[name]
            scale = float(np.max(np.abs(expected[mask].astype(np.float32)), initial=0.0))
            atol = max(1e-2 * scale, 1e-6)

            def make(key=key, twin=twin, expected=expected, mask=mask, atol=atol):
                class Validator(_PairedBitwiseValidator):
                    def __init__(self, logfile=None):
                        super().__init__(
                            logfile, name=key, twin=twin, seen=seen, expected=expected, mask=mask, atol=atol
                        )

                return Validator

            validators[key] = CustomValidatorWithOutputTensorData(validator=make(), output_ndarray=output_tensor)
        return validators

    return comparator


def _paired_inputs(counts, use_block_tables, activation_type, skip_gate_proj, block_size):
    layout, inputs = _unit_affinity_inputs(counts, use_block_tables, activation_type, skip_gate_proj, block_size)
    unit = np.ones((layout["capacity"], 1), dtype=_BF16)
    inputs = {"hidden_states": inputs.pop("hidden_states"), "unit_affinities": unit, **inputs}
    return layout, inputs


def _run_paired_forward(
    test_manager, platform_target, counts, use_block_tables, activation_type, skip_gate_proj, block_size
):
    layout, inputs = _paired_inputs(counts, use_block_tables, activation_type, skip_gate_proj, block_size)
    for name in ("gate_up_proj_act_checkpoint_T", "down_proj_act_checkpoint", "output_hidden_states_grad"):
        del inputs[name]
    block_size = layout["block_size"]
    masks = _masks(layout, skip_gate_proj)
    shapes = {
        "output": (layout["capacity"], _HIDDEN),
        "gate_up": (layout["num_blocks"], 2, _INTERMEDIATE, block_size),
    }

    def outputs(kernel_input):
        del kernel_input
        return {f"{name}_{v}": np.zeros(shape, dtype=_BF16) for v in ("none", "ones") for name, shape in shapes.items()}

    UnitTestFramework(
        test_manager=test_manager,
        kernel_entry=_paired_forward_kernel,
        torch_ref=torch_ref_wrapper(_paired_forward_ref),
        kernel_input_generator=lambda test_config: inputs,
        output_tensor_descriptor=outputs,
    ).run_test(
        test_config=None,
        compiler_args=CompilerArgs(logical_nc_config=2, platform_target=platform_target),
        custom_comparator=_paired_comparator({"output": masks["output"], "gate_up": masks["gate_up_activations_T"]}),
    )


def _run_paired_backward(
    test_manager, platform_target, counts, use_block_tables, activation_type, skip_gate_proj, block_size
):
    """The no-affinity and the all-ones backward in two launches (the backward's named HBM
    scratch allows one instance per launch), each against the reference, then bitwise."""
    layout, inputs = _paired_inputs(counts, use_block_tables, activation_type, skip_gate_proj, block_size)
    num_experts = len(counts)
    masks = _masks(layout, skip_gate_proj)
    shapes = {
        "hidden": (layout["capacity"], _HIDDEN),
        "gate_up": (num_experts, _HIDDEN, 2, _INTERMEDIATE),
        "down": (num_experts, _INTERMEDIATE, _HIDDEN),
    }
    weight_masks = {name: np.ones(shapes[name], dtype=bool) for name in ("gate_up", "down")}
    seen = {}
    for variant, kernel in (("none", _paired_backward_none_kernel), ("ones", _paired_backward_ones_kernel)):

        def outputs(kernel_input, variant=variant):
            del kernel_input
            return {f"{name}_{variant}": np.zeros(shape, dtype=_BF16) for name, shape in shapes.items()}

        UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=kernel,
            torch_ref=torch_ref_wrapper(_paired_backward_variant_ref(variant)),
            kernel_input_generator=lambda test_config: inputs,
            output_tensor_descriptor=outputs,
        ).run_test(
            test_config=None,
            compiler_args=CompilerArgs(logical_nc_config=2, platform_target=platform_target),
            custom_comparator=_paired_comparator({"hidden": masks["hidden_states_grad"], **weight_masks}, seen),
        )
    # Modes that validate outputs must have compared both launches (compile-only validates none).
    assert not seen or set(seen) == {f"{name}_{v}" for name in shapes for v in ("none", "ones")}


def _misuse_kernel(
    hidden_states,
    unit_affinities,
    gate_up_proj_weight,
    down_proj_weight,
    gate_up_proj_act_checkpoint_T,
    down_proj_act_checkpoint,
    output_hidden_states_grad,
    packed_valid_token_count,
    packed_active_block_count,
    packed_block_expert,
    packed_block_row_start,
    activation_type,
    skip_gate_proj,
    block_size,
    use_block_tables,
    misuse,
):
    """One rejected argument combination of the affinity-free forward or backward."""
    del use_block_tables
    tables = {"packed_block_expert": packed_block_expert, "packed_block_row_start": packed_block_row_start}
    common = {
        "hidden_states": hidden_states,
        "gate_up_proj_weight": gate_up_proj_weight,
        "down_proj_weight": down_proj_weight,
        "packed_valid_token_count": packed_valid_token_count,
        "packed_active_block_count": packed_active_block_count,
        "block_size": block_size,
        "skip_gate_proj": skip_gate_proj,
        "compute_dtype": nl.bfloat16,
        "accumulation_dtype": nl.float32,
        **tables,
    }
    T = hidden_states.shape[0]
    if misuse == "fwd_down_out_without_affinities":
        down_out = nl.ndarray(down_proj_act_checkpoint.shape, dtype=down_proj_weight.dtype, buffer=nl.shared_hbm)
        return blockwise_mm_shard_on_I_packed(
            expert_affinities=None,
            activation_function=activation_type,
            checkpoint_activation=True,
            down_activations_out=down_out,
            **common,
        )
    affinity_grad_out = None
    affinities = unit_affinities
    down_checkpoint = down_proj_act_checkpoint
    if misuse == "bwd_affinity_grad_out_without_affinities":
        affinities, down_checkpoint = None, None
        affinity_grad_out = nl.ndarray((T, 1), dtype=hidden_states.dtype, buffer=nl.shared_hbm)
    elif misuse == "bwd_affinities_without_down_checkpoint":
        down_checkpoint = None
    elif misuse == "bwd_down_checkpoint_without_affinities":
        affinities = None
    return blockwise_mm_bwd_packed(
        expert_affinities=affinities,
        gate_up_proj_act_checkpoint_T=gate_up_proj_act_checkpoint_T,
        down_proj_act_checkpoint=down_checkpoint,
        output_hidden_states_grad=output_hidden_states_grad,
        activation_type=activation_type,
        expert_affinities_grad_out=affinity_grad_out,
        **common,
    )


def _misuse_ref(
    hidden_states,
    unit_affinities,
    gate_up_proj_weight,
    down_proj_weight,
    gate_up_proj_act_checkpoint_T,
    down_proj_act_checkpoint,
    output_hidden_states_grad,
    packed_valid_token_count,
    packed_active_block_count,
    packed_block_expert,
    packed_block_row_start,
    activation_type,
    skip_gate_proj,
    block_size,
    use_block_tables,
    misuse,
):
    raise AssertionError(f"the kernel must reject {misuse} at trace time")


@pytest_test_metadata(name="Packed multi-expert BWMM")
@pytest_marks(["moe", "blockwise_mm", "packed", "lnc2"])
@_TRN3_ONLY
class TestPackedMultiExpertBwmm:
    """Forward and backward over unaligned per-expert row runs in one launch."""

    @pytest.mark.parametrize("activation_type, skip_gate_proj", _EXPERT_MLPS)
    @pytest.mark.parametrize("counts", _EXPERT_ROW_COUNTS)
    def test_bwmm_packed_multi_expert_forward(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        counts,
        activation_type: ActFnType,
        skip_gate_proj: bool,
    ):
        _run_forward(test_manager, platform_target, counts, activation_type, skip_gate_proj)

    @pytest.mark.parametrize("activation_type, skip_gate_proj", _EXPERT_MLPS)
    @pytest.mark.parametrize("counts", _narrow_fast(_EXPERT_ROW_COUNTS, skip_gate_proj=True))
    def test_bwmm_packed_multi_expert_backward(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        counts,
        activation_type: ActFnType,
        skip_gate_proj: bool,
    ):
        _run_backward(test_manager, platform_target, counts, activation_type, skip_gate_proj)

    @pytest.mark.parametrize("activation_type, skip_gate_proj", _EXPERT_MLPS)
    @pytest.mark.parametrize("counts, block_size", _LARGE_BLOCK_ROW_COUNTS + _FORWARD_ONLY_ROW_COUNTS)
    def test_bwmm_packed_multi_expert_forward_large_block(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        counts,
        block_size: int,
        activation_type: ActFnType,
        skip_gate_proj: bool,
    ):
        _run_forward(test_manager, platform_target, counts, activation_type, skip_gate_proj, block_size)

    @pytest.mark.parametrize("activation_type, skip_gate_proj", _EXPERT_MLPS)
    @pytest.mark.parametrize("counts, block_size", _LARGE_BLOCK_ROW_COUNTS)
    def test_bwmm_packed_multi_expert_backward_large_block(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        counts,
        block_size: int,
        activation_type: ActFnType,
        skip_gate_proj: bool,
    ):
        _run_backward(test_manager, platform_target, counts, activation_type, skip_gate_proj, block_size)

    @pytest.mark.parametrize("activation_type, skip_gate_proj", _EXPERT_MLPS)
    @pytest.mark.parametrize("counts, use_block_tables, block_size", _UNIT_AFFINITY_CASES)
    def test_bwmm_packed_unit_affinity_forward(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        counts,
        use_block_tables: bool,
        block_size: int,
        activation_type: ActFnType,
        skip_gate_proj: bool,
    ):
        _run_unit_affinity_forward(
            test_manager, platform_target, counts, use_block_tables, activation_type, skip_gate_proj, block_size
        )

    @pytest.mark.parametrize("activation_type, skip_gate_proj", _EXPERT_MLPS)
    @pytest.mark.parametrize(
        "counts, use_block_tables, block_size", _narrow_fast(_UNIT_AFFINITY_CASES, skip_gate_proj=False)
    )
    def test_bwmm_packed_unit_affinity_backward(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        counts,
        use_block_tables: bool,
        block_size: int,
        activation_type: ActFnType,
        skip_gate_proj: bool,
    ):
        _run_unit_affinity_backward(
            test_manager, platform_target, counts, use_block_tables, activation_type, skip_gate_proj, block_size
        )

    @pytest.mark.parametrize("activation_type, skip_gate_proj", _EXPERT_MLPS)
    @pytest.mark.parametrize("counts, use_block_tables, block_size", _UNIT_AFFINITY_BITWISE_CASES)
    def test_bwmm_packed_no_affinity_forward_bitwise(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        counts,
        use_block_tables: bool,
        block_size: int,
        activation_type: ActFnType,
        skip_gate_proj: bool,
    ):
        """expert_affinities=None gives bit-identical output and checkpoint to all-ones affinities."""
        _run_paired_forward(
            test_manager, platform_target, counts, use_block_tables, activation_type, skip_gate_proj, block_size
        )

    @pytest.mark.parametrize("activation_type, skip_gate_proj", _EXPERT_MLPS)
    @pytest.mark.parametrize(
        "counts, use_block_tables, block_size", _narrow_fast(_UNIT_AFFINITY_BITWISE_CASES, skip_gate_proj=True)
    )
    def test_bwmm_packed_no_affinity_backward_bitwise(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        counts,
        use_block_tables: bool,
        block_size: int,
        activation_type: ActFnType,
        skip_gate_proj: bool,
    ):
        """expert_affinities=None gives bit-identical gradients to all-ones affinities."""
        _run_paired_backward(
            test_manager, platform_target, counts, use_block_tables, activation_type, skip_gate_proj, block_size
        )

    @pytest.mark.parametrize(
        "misuse, message",
        [
            pytest.param(
                "fwd_down_out_without_affinities", "down_activations_out requires expert_affinities", id="fwd_down_out"
            ),
            pytest.param(
                "bwd_affinity_grad_out_without_affinities",
                "expert_affinities_grad_out requires expert_affinities",
                id="bwd_affinity_grad_out",
            ),
            pytest.param(
                "bwd_affinities_without_down_checkpoint",
                "Packed backward with affinities requires down_proj_act_checkpoint",
                id="bwd_no_down_checkpoint",
            ),
            pytest.param(
                "bwd_down_checkpoint_without_affinities",
                "down_proj_act_checkpoint requires expert_affinities",
                id="bwd_down_checkpoint_without_affinities",
            ),
        ],
    )
    def test_bwmm_packed_affinity_misuse_rejected(
        self, test_manager: Orchestrator, platform_target: Platforms, misuse: str, message: str
    ):
        """Each affinity-dependent argument check fires at trace time."""
        _, inputs = _paired_inputs((300, 213), True, ActFnType.SiLU, False, _BLOCK_SIZE)
        inputs["misuse"] = misuse
        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=_misuse_kernel,
            torch_ref=torch_ref_wrapper(_misuse_ref),
            kernel_input_generator=lambda test_config: inputs,
            output_tensor_descriptor=lambda kernel_input: {"result": np.zeros((1,), dtype=np.float32)},
        )
        with pytest.raises(Exception, match=message):
            framework.run_test(
                test_config=None,
                compiler_args=CompilerArgs(logical_nc_config=2, platform_target=platform_target),
            )
