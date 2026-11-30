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

"""Packed BWMM backward with weight gradients that need no fp32 scratch.

fp32 weights give fp32 weight gradients, accumulated in place; so do bf16 weights with caller-owned
fp32 weight-gradient outputs; without fp32 accumulation the bf16 weight gradients accumulate in
place too. Empty experts, the group cascade and a call
without tables are included. Rows past each block's valid count are NaN in every input. The
reference is the kernel's torch reference.
"""

import nki.language as nl
import numpy as np
import pytest
from nkilib.core.utils.common_types import ActFnType
from nkilib.experimental.moe.bwd.bwmm_bwd_packed import blockwise_mm_bwd_packed
from nkilib.experimental.moe.bwd.bwmm_bwd_packed_torch import blockwise_mm_bwd_packed_torch_ref

from test.integration.nkilib.experimental.moe.bwd.test_bwmm_packed_grouped_bwd import (
    _no_table_layout,
    _poison_checkpoint_tails,
)
from test.integration.nkilib.experimental.moe.bwd.test_bwmm_packed_multi_expert import (
    _BF16,
    _BLOCK_SIZE,
    _EXPERT_MLPS,
    _HIDDEN,
    _INTERMEDIATE,
    _TRN3_ONLY,
    _backward_inputs,
    _comparator,
    _layout,
)
from test.utils.common_dataclasses import CompilerArgs, Platforms
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

# (rows per expert or None, valid rows without tables or None, weight dtype, fp32 accumulation,
# caller-owned fp32 weight-gradient outputs).
_CASES = (
    pytest.param((1793, 0, 3329, 1), None, np.float32, True, False, id="e4_fp32_weights"),
    pytest.param((1500,), None, np.float32, True, False, id="e1_fp32_weights"),
    pytest.param(None, 1500, np.float32, True, False, id="v1500_fp32_weights"),
    pytest.param(None, 1500, _BF16, False, False, id="v1500_bf16_accumulation"),
    pytest.param((1300, 0, 700), None, _BF16, False, False, id="e3_bf16_accumulation", marks=pytest.mark.fast),
    pytest.param((1793, 0, 3329, 1), None, _BF16, True, True, id="e4_fp32_grad_out"),
    pytest.param(None, 1500, _BF16, True, True, id="v1500_fp32_grad_out"),
)


def _kernel(with_tables, fp32_accumulation, fp32_grad_out=False):
    def kernel(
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
        tables = {}
        if with_tables:
            tables = {"packed_block_expert": packed_block_expert, "packed_block_row_start": packed_block_row_start}
        grad_outs = {}
        if fp32_grad_out:
            grad_outs = {
                "gate_up_proj_weight_grad_out": nl.ndarray(
                    gate_up_proj_weight.shape, dtype=nl.float32, buffer=nl.shared_hbm
                ),
                "down_proj_weight_grad_out": nl.ndarray(down_proj_weight.shape, dtype=nl.float32, buffer=nl.shared_hbm),
            }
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
            accumulation_dtype=nl.float32 if fp32_accumulation else None,
            **tables,
            **grad_outs,
        )

    return kernel


def _reference(with_tables, fp32_accumulation):
    def ref(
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
        tables = {}
        if with_tables:
            tables = {"packed_block_expert": packed_block_expert, "packed_block_row_start": packed_block_row_start}
        result = blockwise_mm_bwd_packed_torch_ref(
            hidden_states=hidden_states.float(),
            expert_affinities=expert_affinities.float(),
            gate_up_proj_weight=gate_up_proj_weight.float(),
            down_proj_weight=down_proj_weight.float(),
            gate_up_proj_act_checkpoint_T=gate_up_proj_act_checkpoint_T.float(),
            down_proj_act_checkpoint=down_proj_act_checkpoint.float(),
            output_hidden_states_grad=output_hidden_states_grad.float(),
            packed_valid_token_count=packed_valid_token_count,
            packed_active_block_count=packed_active_block_count,
            block_size=block_size,
            activation_type=activation_type,
            skip_gate_proj=skip_gate_proj,
            compute_dtype=nl.bfloat16,
            accumulation_dtype=nl.float32 if fp32_accumulation else None,
            **tables,
        )
        return {
            name: result[name]
            for name in (
                "hidden_states_grad",
                "expert_affinities_masked_grad",
                "gate_up_proj_weight_grad",
                "down_proj_weight_grad",
            )
        }

    return ref


@pytest_test_metadata(name="Packed BWMM backward weight-gradient dtypes")
@pytest_marks(["moe", "blockwise_mm", "packed", "lnc2"])
@_TRN3_ONLY
class TestPackedWeightGradDtypeBwmmBackward:
    """Weight gradients stored in place, without an fp32 scratch."""

    @pytest.mark.parametrize("activation_type, skip_gate_proj", _EXPERT_MLPS)
    @pytest.mark.parametrize("counts, valid_rows, weight_dtype, fp32_accumulation, fp32_grad_out", _CASES)
    def test_bwmm_packed_wgrad_dtype_backward(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        counts,
        valid_rows,
        weight_dtype,
        fp32_accumulation: bool,
        fp32_grad_out: bool,
        activation_type: ActFnType,
        skip_gate_proj: bool,
    ):
        with_tables = counts is not None
        if with_tables:
            layout = _layout(counts, _BLOCK_SIZE)
        else:
            counts = (valid_rows,)
            layout = _no_table_layout(valid_rows, _BLOCK_SIZE)
        _, inputs = _backward_inputs(counts, activation_type, skip_gate_proj, layout=layout)
        _poison_checkpoint_tails(inputs, layout)
        for name in ("gate_up_proj_weight", "down_proj_weight"):
            inputs[name] = inputs[name].astype(weight_dtype)
        num_experts = len(counts)
        grad_dtype = np.float32 if fp32_grad_out else weight_dtype

        def outputs(kernel_input):
            del kernel_input
            return {
                "hidden_states_grad": np.zeros((layout["capacity"], _HIDDEN), dtype=_BF16),
                "expert_affinities_masked_grad": np.zeros((layout["capacity"], 1), dtype=_BF16),
                "gate_up_proj_weight_grad": np.zeros((num_experts, _HIDDEN, 2, _INTERMEDIATE), dtype=grad_dtype),
                "down_proj_weight_grad": np.zeros((num_experts, _INTERMEDIATE, _HIDDEN), dtype=grad_dtype),
            }

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=_kernel(with_tables, fp32_accumulation, fp32_grad_out),
            torch_ref=torch_ref_wrapper(_reference(with_tables, fp32_accumulation)),
            kernel_input_generator=lambda test_config: inputs,
            output_tensor_descriptor=outputs,
        )
        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(logical_nc_config=2, platform_target=platform_target),
            custom_comparator=_comparator(layout, skip_gate_proj),
        )
