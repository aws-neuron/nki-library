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

"""Packed BWMM backward with caller-owned outputs.

One NEFF runs the backward twice on the same inputs: with kernel-allocated results, then with
all four outputs passed in. Both result sets must match the torch reference, and each
caller-owned result must be bitwise equal to its kernel-allocated counterpart over its defined
elements.
"""

import nki.language as nl
import numpy as np
import pytest
from nkilib_src.nkilib.core.utils.common_types import ActFnType
from nkilib_src.nkilib.experimental.moe.bwd.bwmm_bwd_packed import blockwise_mm_bwd_packed

from test.integration.nkilib.experimental.moe.bwd.test_bwmm_packed_grouped_bwd import (
    _no_table_layout,
    _poison_checkpoint_tails,
    _suffixed_tensor_names,
)
from test.integration.nkilib.experimental.moe.bwd.test_bwmm_packed_multi_expert import (
    _BF16,
    _BLOCK_SIZE,
    _EXPERT_MLPS,
    _HIDDEN,
    _INTERMEDIATE,
    _TRN3_ONLY,
    _backward_inputs,
    _layout,
    _masked_validator,
    _masks,
)
from test.integration.nkilib.experimental.moe.bwd.test_bwmm_packed_wgrad_dtype_bwd import _reference
from test.utils.common_dataclasses import CompilerArgs, CustomValidator, CustomValidatorWithOutputTensorData, Platforms
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

_RESULTS = ("hidden_states_grad", "expert_affinities_masked_grad", "gate_up_proj_weight_grad", "down_proj_weight_grad")
_CALLER_PREFIX = "caller_owned_"
_KERNEL_ALLOCATED_SUFFIX = "_kernel_allocated"
# (rows per expert or None, valid rows without tables or None, fp32 accumulation, group blocks).
_CASES = (
    pytest.param((300, 213), None, True, None, id="e2_fp32_accumulation", marks=pytest.mark.fast),
    pytest.param((100, 0, 513, 37, 256), None, True, 1, id="e5_fp32_accumulation_g1"),
    pytest.param(None, 1500, True, 1, id="v1500_fp32_accumulation_g1"),
    pytest.param((1300, 0, 700), None, False, None, id="e3_bf16_accumulation"),
)


def _kernel(with_tables, fp32_accumulation, group_blocks):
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
        common = {
            "hidden_states": hidden_states,
            "expert_affinities": expert_affinities,
            "gate_up_proj_weight": gate_up_proj_weight,
            "down_proj_weight": down_proj_weight,
            "gate_up_proj_act_checkpoint_T": gate_up_proj_act_checkpoint_T,
            "down_proj_act_checkpoint": down_proj_act_checkpoint,
            "output_hidden_states_grad": output_hidden_states_grad,
            "packed_valid_token_count": packed_valid_token_count,
            "packed_active_block_count": packed_active_block_count,
            "block_size": block_size,
            "activation_type": activation_type,
            "skip_gate_proj": skip_gate_proj,
            "compute_dtype": nl.bfloat16,
            "accumulation_dtype": nl.float32 if fp32_accumulation else None,
            "packed_group_blocks": group_blocks,
        }
        if with_tables:
            common["packed_block_expert"] = packed_block_expert
            common["packed_block_row_start"] = packed_block_row_start
        # One NEFF cannot hold two kernel calls' named buffers of the same name.
        with _suffixed_tensor_names(_KERNEL_ALLOCATED_SUFFIX):
            hidden_grad, affinity_grad, gate_up_grad, down_grad = blockwise_mm_bwd_packed(**common)

        caller_owned = {
            "hidden_states_grad_out": nl.ndarray(hidden_states.shape, dtype=hidden_states.dtype, buffer=nl.shared_hbm),
            "expert_affinities_grad_out": nl.ndarray(
                expert_affinities.shape, dtype=expert_affinities.dtype, buffer=nl.shared_hbm
            ),
            "gate_up_proj_weight_grad_out": nl.ndarray(
                gate_up_proj_weight.shape, dtype=gate_up_proj_weight.dtype, buffer=nl.shared_hbm
            ),
            "down_proj_weight_grad_out": nl.ndarray(
                down_proj_weight.shape, dtype=down_proj_weight.dtype, buffer=nl.shared_hbm
            ),
        }
        caller_hidden_grad, caller_affinity_grad, caller_gate_up_grad, caller_down_grad = blockwise_mm_bwd_packed(
            **common, **caller_owned
        )
        return (
            hidden_grad,
            affinity_grad,
            gate_up_grad,
            down_grad,
            caller_hidden_grad,
            caller_affinity_grad,
            caller_gate_up_grad,
            caller_down_grad,
        )

    return kernel


def _paired_reference(with_tables, fp32_accumulation):
    reference = _reference(with_tables, fp32_accumulation)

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
        result = reference(
            hidden_states=hidden_states,
            expert_affinities=expert_affinities,
            gate_up_proj_weight=gate_up_proj_weight,
            down_proj_weight=down_proj_weight,
            gate_up_proj_act_checkpoint_T=gate_up_proj_act_checkpoint_T,
            down_proj_act_checkpoint=down_proj_act_checkpoint,
            output_hidden_states_grad=output_hidden_states_grad,
            packed_valid_token_count=packed_valid_token_count,
            packed_active_block_count=packed_active_block_count,
            packed_block_expert=packed_block_expert,
            packed_block_row_start=packed_block_row_start,
            activation_type=activation_type,
            skip_gate_proj=skip_gate_proj,
            block_size=block_size,
        )
        return {**result, **{_CALLER_PREFIX + name: result[name] for name in _RESULTS}}

    return ref


class _BitwisePairValidator(CustomValidator):
    """Tolerance check against the reference, then a bitwise check against the partner output.

    The partner is the same result from the other code path; whichever of the two is validated
    second compares the masked bits.
    """

    def __init__(self, logfile=None, *, pair, seen, reference, mask):
        super().__init__(logfile)
        self.pair = pair
        self.seen = seen
        self.reference = reference(logfile)
        self.mask = mask

    def validate(self, inference_output: np.ndarray) -> bool:
        passed = self.reference.validate(inference_output)
        own, partner = self.pair
        bits = np.frombuffer(inference_output.tobytes(), dtype=np.uint8).reshape(*self.mask.shape, -1)
        self.seen[own] = bits[self.mask]
        if partner in self.seen:
            if not np.array_equal(self.seen[own], self.seen[partner]):
                differing = np.any(self.seen[own] != self.seen[partner], axis=-1).sum()
                self._print_with_log(f"{own} differs from {partner} in {differing} elements")
                return False
        return passed


def _comparator(layout, skip_gate_proj):
    masks = _masks(layout, skip_gate_proj)
    seen = {}

    def comparator(golden, output_tensors):
        validators = {}
        for name, output_tensor in output_tensors.items():
            base = name.removeprefix(_CALLER_PREFIX)
            partner = base if name != base else _CALLER_PREFIX + base
            expected = np.asarray(golden[name]).astype(output_tensor.dtype)
            mask = np.broadcast_to(masks.get(base, np.ones(expected.shape, dtype=bool)), expected.shape)
            scale = float(np.max(np.abs(expected[mask].astype(np.float32)), initial=0.0))
            reference = _masked_validator(expected=expected, mask=mask, rtol=2e-2, atol=max(1e-2 * scale, 1e-6))

            class PairValidator(_BitwisePairValidator):
                def __init__(self, logfile=None, _pair=(name, partner), _reference=reference, _mask=mask):
                    super().__init__(logfile, pair=_pair, seen=seen, reference=_reference, mask=_mask)

            validators[name] = CustomValidatorWithOutputTensorData(
                validator=PairValidator, output_ndarray=output_tensor
            )
        return validators

    return comparator


@pytest_test_metadata(name="Packed BWMM backward caller-owned results")
@pytest_marks(["moe", "blockwise_mm", "packed", "lnc2"])
@_TRN3_ONLY
class TestPackedCallerOwnedBwmmBackward:
    """Caller-owned outputs give the kernel-allocated results bit for bit."""

    @pytest.mark.parametrize("activation_type, skip_gate_proj", _EXPERT_MLPS)
    @pytest.mark.parametrize("counts, valid_rows, fp32_accumulation, group_blocks", _CASES)
    def test_bwmm_packed_caller_owned_backward(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        counts,
        valid_rows,
        fp32_accumulation: bool,
        group_blocks,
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
        num_experts = len(counts)

        def outputs(kernel_input):
            del kernel_input
            results = {
                "hidden_states_grad": np.zeros((layout["capacity"], _HIDDEN), dtype=_BF16),
                "expert_affinities_masked_grad": np.zeros((layout["capacity"], 1), dtype=_BF16),
                "gate_up_proj_weight_grad": np.zeros((num_experts, _HIDDEN, 2, _INTERMEDIATE), dtype=_BF16),
                "down_proj_weight_grad": np.zeros((num_experts, _INTERMEDIATE, _HIDDEN), dtype=_BF16),
            }
            return {**results, **{_CALLER_PREFIX + name: array.copy() for name, array in results.items()}}

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=_kernel(with_tables, fp32_accumulation, group_blocks),
            torch_ref=torch_ref_wrapper(_paired_reference(with_tables, fp32_accumulation)),
            kernel_input_generator=lambda test_config: inputs,
            output_tensor_descriptor=outputs,
        )
        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(logical_nc_config=2, platform_target=platform_target),
            custom_comparator=_comparator(layout, skip_gate_proj),
        )
