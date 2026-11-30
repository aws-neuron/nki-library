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

"""Packed BWMM backward: weight-gradient groups do not change the fp32 addition order.

One NEFF runs the backward twice on the same inputs, with one-block groups and with
eight-block groups. The one-block run adds the blocks to the fp32 accumulators one at a time,
as the backward without groups does; the grouped run must give bitwise the same gradients at
any block count per expert, with and without block tables.
"""

import os

import numpy as np
import pytest
from nkilib_src.nkilib.core.utils.common_types import ActFnType

from test.integration.nkilib.experimental.moe.bwd.test_bwmm_packed_grouped_bwd import (
    _call_backward,
    _no_table_layout,
    _poison_checkpoint_tails,
    _suffixed_tensor_names,
    _with_reference_signature,
)
from test.integration.nkilib.experimental.moe.bwd.test_bwmm_packed_multi_expert import (
    _BF16,
    _HIDDEN,
    _INTERMEDIATE,
    _TRN3_ONLY,
    _backward_inputs,
    _backward_ref,
    _layout,
    _masked_validator,
    _masks,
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

_GROUP_BLOCKS = 8
_REFERENCE_SUFFIX = "_g1"
_GRADS = ("hidden_states_grad", "expert_affinities_masked_grad", "gate_up_proj_weight_grad", "down_proj_weight_grad")


def _rows(blocks, block_size, short):
    return blocks * block_size - short


# (blocks per expert, block size, with tables, weight dtype, activation, skip gate).
# With tables there are two experts: the first with ``blocks`` blocks (last one row short), the
# second with ``blocks`` blocks too (last one half full), so both cascades run in one call.
_SILU = (ActFnType.SiLU, False)
_SQRELU = (ActFnType.SquaredReLU, True)
_BLOCK_COUNTS = (1, 7, 8, 9, 16, 17, 33, 64)
_CASES = tuple(
    pytest.param(n, 512, tables, _BF16, *_SILU, id=f"n{n}_b512_{'e2' if tables else 'notab'}")
    for n in _BLOCK_COUNTS
    for tables in (True, False)
) + (
    # 256-row blocks: a 512-row PSUM chain would span two blocks.
    pytest.param(9, 256, True, _BF16, *_SILU, id="n9_b256_e2"),
    pytest.param(33, 256, True, _BF16, *_SILU, id="n33_b256_e2"),
    # fp32 weights: the accumulators are the outputs, compared in fp32.
    pytest.param(17, 512, True, np.float32, *_SILU, id="n17_b512_e2_fp32w"),
    pytest.param(17, 512, True, _BF16, *_SQRELU, id="n17_b512_e2_sqrelu"),
)


def _counts(blocks, block_size, with_tables):
    if not with_tables:
        return (_rows(blocks, block_size, 1),)
    return (_rows(blocks, block_size, 1), _rows(blocks, block_size, block_size // 2))


def _kernel(with_tables):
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
        args = (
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
        )
        with _suffixed_tensor_names(_REFERENCE_SUFFIX):
            reference = _call_backward(*args, 1, with_tables)
        grouped = _call_backward(*args, _GROUP_BLOCKS, with_tables)
        return tuple(grouped) + tuple(reference)

    return kernel


def _reference(**kwargs):
    golden = _backward_ref(**kwargs)
    golden.update({name + _REFERENCE_SUFFIX: golden[name] for name in _GRADS})
    return golden


class _Collect(CustomValidator):
    """Keep the output for the bitwise comparison after the run; check it against a loose reference."""

    def __init__(self, logfile=None, *, store, name, like, loose):
        super().__init__(logfile)
        self.store = store
        self.name = name
        self.like = like
        self.loose = loose

    def validate(self, inference_output: np.ndarray) -> bool:
        raw = np.frombuffer(inference_output.tobytes(), dtype=self.like.dtype).reshape(self.like.shape)
        self.store[self.name] = raw.copy()
        return self.loose(self.logfile).validate(inference_output)


def _collector(store, name, like, loose):
    class Collect(_Collect):
        def __init__(self, logfile=None):
            super().__init__(logfile, store=store, name=name, like=like, loose=loose)

    return Collect


def _comparator(layout, skip_gate_proj, store):
    masks = _masks(layout, skip_gate_proj)

    def comparator(golden, output_tensors):
        validators = {}
        for name, output_tensor in output_tensors.items():
            base = name.removesuffix(_REFERENCE_SUFFIX)
            expected = np.asarray(golden[name]).astype(output_tensor.dtype)
            mask = masks.get(base, np.ones(expected.shape, dtype=bool))
            scale = float(np.max(np.abs(expected[mask].astype(np.float32)), initial=0.0))
            loose = _masked_validator(expected=expected, mask=mask, rtol=2e-2, atol=max(1e-2 * scale, 1e-6))
            validators[name] = CustomValidatorWithOutputTensorData(
                validator=_collector(store, name, expected, loose), output_ndarray=output_tensor
            )
        return validators

    return comparator


def _bitwise_report(store, layout, skip_gate_proj):
    """Per gradient: elements whose bits differ between the grouped and the one-block run."""
    masks = _masks(layout, skip_gate_proj)
    report = {}
    for name in _GRADS:
        grouped = store[name]
        reference = store[name + _REFERENCE_SUFFIX]
        mask = masks.get(name, np.ones(grouped.shape, dtype=bool))
        bits = {2: np.uint16, 4: np.uint32}[grouped.dtype.itemsize]
        differ = (grouped.view(bits) != reference.view(bits)) & mask
        report[name] = (int(differ.sum()), int(mask.sum()))
    return report


@pytest_test_metadata(name="Packed BWMM backward group order")
@pytest_marks(["moe", "blockwise_mm", "packed", "lnc2"])
@_TRN3_ONLY
class TestPackedGroupOrderBwmmBackward:
    """Eight-block groups against one-block groups, bitwise."""

    @pytest.mark.parametrize("blocks, block_size, with_tables, weight_dtype, activation_type, skip_gate_proj", _CASES)
    def test_bwmm_packed_group_order_backward(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        blocks: int,
        block_size: int,
        with_tables: bool,
        weight_dtype,
        activation_type: ActFnType,
        skip_gate_proj: bool,
    ):
        counts = _counts(blocks, block_size, with_tables)
        layout = _layout(counts, block_size) if with_tables else _no_table_layout(counts[0], block_size)
        _, inputs = _backward_inputs(counts, activation_type, skip_gate_proj, layout=layout)
        _poison_checkpoint_tails(inputs, layout)
        for name in ("gate_up_proj_weight", "down_proj_weight"):
            inputs[name] = inputs[name].astype(weight_dtype)
        num_experts = len(counts)

        def outputs(kernel_input):
            del kernel_input
            grads = {
                "hidden_states_grad": np.zeros((layout["capacity"], _HIDDEN), dtype=_BF16),
                "expert_affinities_masked_grad": np.zeros((layout["capacity"], 1), dtype=_BF16),
                "gate_up_proj_weight_grad": np.zeros((num_experts, _HIDDEN, 2, _INTERMEDIATE), dtype=weight_dtype),
                "down_proj_weight_grad": np.zeros((num_experts, _INTERMEDIATE, _HIDDEN), dtype=weight_dtype),
            }
            grads.update({name + _REFERENCE_SUFFIX: np.zeros_like(grads[name]) for name in _GRADS})
            return grads

        store = {}
        kernel = _kernel(with_tables)
        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=kernel,
            torch_ref=torch_ref_wrapper(_with_reference_signature(_reference, kernel)),
            kernel_input_generator=lambda test_config: inputs,
            output_tensor_descriptor=outputs,
        )
        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(logical_nc_config=2, platform_target=platform_target),
            custom_comparator=_comparator(layout, skip_gate_proj, store),
        )
        if not store:
            pytest.skip("No hardware outputs to compare (compile-only or simulation mode)")
        report = _bitwise_report(store, layout, skip_gate_proj)
        line = f"GROUP_ORDER_BITWISE {blocks=} {block_size=} {with_tables=} {weight_dtype=} {activation_type=} {report}"
        print(line)
        report_path = os.environ.get("GROUP_ORDER_REPORT")
        if report_path:
            with open(report_path, "a") as report_file:
                report_file.write(line + "\n")
        assert all(differ == 0 for differ, _ in report.values()), f"grouped != one-block: {report}"
