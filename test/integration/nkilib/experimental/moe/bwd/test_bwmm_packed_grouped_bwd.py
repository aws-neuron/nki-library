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

"""Packed BWMM backward with experts long enough to form weight-gradient groups.

Each expert's blocks run as full groups of ``packed_group_blocks`` blocks, then at most one group
of each smaller power of two; the first group of an expert stores its weight gradients and the
later ones accumulate. The counts below reach every loop of that cascade, with and without block
tables. Rows past each block's valid count are NaN in every input that has them, checkpoints
included.
"""

import contextlib
import threading
from typing import Any

import nki.language as nl
import numpy as np
import pytest
from nkilib.core.utils.common_types import ActFnType
from nkilib.experimental.moe.bwd.bwmm_bwd_packed import blockwise_mm_bwd_packed

from test.integration.nkilib.experimental.moe.bwd.test_bwmm_packed_multi_expert import (
    _BF16,
    _BLOCK_SIZE,
    _EXPERT_MLPS,
    _HIDDEN,
    _INTERMEDIATE,
    _TRN3_ONLY,
    _backward_inputs,
    _backward_ref,
    _comparator,
    _layout,
)
from test.utils.common_dataclasses import CompilerArgs, InferenceArgs, Platforms
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

# (rows per expert, group blocks, block size, active blocks or None for all of them).
# Blocks per expert at B=256 and the loops they run with eight-block groups: 8 = one full
# group; 14 = full group, then 4 and 2; 10 = full group, then 2; 7 = 4 first, then 2 and 1;
# 4 = 4 first; 17 = two full groups, then 1; 9 = full group, then 1; 2 = 2 first.
_TABLE_CASES = (
    pytest.param((1793, 3329, 1), 8, _BLOCK_SIZE, None, id="e3_cascade"),
    pytest.param(
        (0, 2560, 1700, 769),
        8,
        _BLOCK_SIZE,
        None,
        id="e4_empty_mixed",
        marks=pytest.mark.fast(cases=[{"skip_gate_proj": True}]),
    ),
    pytest.param((4352,), 8, _BLOCK_SIZE, None, id="e1_two_full_groups"),
    pytest.param((2304, 512), 8, _BLOCK_SIZE, None, id="e2_hot_aligned"),
    pytest.param((1300, 0, 700, 513), 2, _BLOCK_SIZE, None, id="e4_groups_of_2"),
    # 6 and 11 blocks, then an expert without rows at the end.
    pytest.param((1300, 2600, 0), 8, _BLOCK_SIZE, None, id="e3_last_empty"),
    # 10, 2, 0, 10, 3, 1, 17 and 1 blocks.
    pytest.param((2305, 300, 0, 2560, 513, 1, 4097, 100), 8, _BLOCK_SIZE, None, id="e8_multi_group"),
    # Groups of 4 (8 = two full groups; 14 = three, then 2) and of 16 (6 = 4 + 2; 17 = 16 + 1).
    pytest.param((1793, 3329, 1), 4, _BLOCK_SIZE, None, id="e3_groups_of_4"),
    pytest.param((1300, 4100), 16, _BLOCK_SIZE, None, id="e2_groups_of_16"),
    # The tables hold 20 blocks; only the first 10 run (6 of expert 0, 4 of expert 1).
    pytest.param((1300, 2600, 700), 8, _BLOCK_SIZE, 10, id="e3_active_below_table"),
    # B=512: 8 blocks (last 1 row), 14 (last 1 row) and 1; then 0, 10, 7 (last 328) and 4 (last 1).
    pytest.param((3585, 6657, 1), 8, 512, None, id="e3_cascade_b512"),
    pytest.param((0, 5120, 3400, 1537), 8, 512, None, id="e4_empty_mixed_b512"),
    # The backward at B=1024 does not compile with neuronx-cc 2.0.404344 (NCC_ISCH715), so the
    # larger block cases use B=512.
    # B=512 in groups of 4: 9 blocks (4 + 4 + 1, last 392), 0, and 3 (2 + 1, last 1).
    pytest.param((4488, 0, 1025), 4, 512, None, id="e3_groups_of_4_b512"),
)
# (valid rows, group blocks, block size) without block tables: 17, 6, 8, 17 and 6 blocks.
_NO_TABLE_CASES = (
    pytest.param(4097, 8, _BLOCK_SIZE, id="v4097"),
    pytest.param(1500, 8, _BLOCK_SIZE, id="v1500", marks=pytest.mark.fast(cases=[{"skip_gate_proj": False}])),
    pytest.param(2048, 8, _BLOCK_SIZE, id="v2048"),
    pytest.param(8193, 8, 512, id="v8193_b512"),
    pytest.param(2687, 8, 512, id="v2687_b512"),
)
# Back to back: (rows per expert of the first call, of the second call). The second call's
# empty experts have rows in the first, and its experts' first groups overwrite what the first
# call accumulated.
_BACK_TO_BACK_CASES = (pytest.param((1300, 2600, 700, 900), (2000, 0, 3100, 0), id="e4_then_empty"),)


def _poison_checkpoint_tails(inputs, layout):
    """NaN in every checkpoint row past its block's valid count."""
    gate_up = inputs["gate_up_proj_act_checkpoint_T"]
    down = inputs["down_proj_act_checkpoint"]
    for block in range(layout["num_blocks"]):
        valid = int(layout["packed_valid_token_count"][block, 0])
        gate_up[block, :, :, valid:] = np.nan
        down[block, valid:] = np.nan


def _call_backward(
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
    group_blocks,
    with_tables,
):
    tables = {}
    if with_tables:
        tables = {"packed_block_expert": packed_block_expert, "packed_block_row_start": packed_block_row_start}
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
        packed_group_blocks=group_blocks,
        **tables,
    )


def _grouped_kernel(group_blocks, with_tables):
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
        return _call_backward(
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
            group_blocks,
            with_tables,
        )

    return kernel


def _no_table_layout(valid_rows, block_size):
    """One expert at row 0, capacity a whole number of blocks with one spare block."""
    num_blocks = -(-valid_rows // block_size) + 1
    layout = _layout((valid_rows,), block_size)
    capacity = num_blocks * block_size
    starts = np.arange(num_blocks) * block_size
    layout.update(
        capacity=capacity,
        num_blocks=num_blocks,
        packed_block_expert=np.zeros((num_blocks, 1), dtype=np.int32),
        packed_block_row_start=np.where(starts < valid_rows, starts, 0).astype(np.int32).reshape(-1, 1),
        packed_valid_token_count=np.clip(valid_rows - starts, 0, block_size).astype(np.int32).reshape(-1, 1),
    )
    return layout


def _truncated_layout(counts, block_size, active_blocks):
    """The tables of ``counts`` with an active block count below the number of table blocks."""
    layout = _layout(counts, block_size)
    assert active_blocks < layout["active_blocks"]  # noqa: S101
    layout.update(
        active_blocks=active_blocks,
        packed_active_block_count=np.array([[active_blocks]], dtype=np.int32),
    )
    return layout


def _outputs(layout, num_experts):
    def outputs(kernel_input):
        del kernel_input
        return {
            "hidden_states_grad": np.zeros((layout["capacity"], _HIDDEN), dtype=_BF16),
            "expert_affinities_masked_grad": np.zeros((layout["capacity"], 1), dtype=_BF16),
            "gate_up_proj_weight_grad": np.zeros((num_experts, _HIDDEN, 2, _INTERMEDIATE), dtype=_BF16),
            "down_proj_weight_grad": np.zeros((num_experts, _INTERMEDIATE, _HIDDEN), dtype=_BF16),
        }

    return outputs


def _run(test_manager, platform_target, layout, inputs, num_experts, group_blocks, with_tables, skip_gate_proj):
    _poison_checkpoint_tails(inputs, layout)
    framework = UnitTestFramework(
        test_manager=test_manager,
        kernel_entry=_grouped_kernel(group_blocks, with_tables),
        torch_ref=torch_ref_wrapper(_backward_ref),
        kernel_input_generator=lambda test_config: inputs,
        output_tensor_descriptor=_outputs(layout, num_experts),
    )
    framework.run_test(
        test_config=None,
        compiler_args=CompilerArgs(logical_nc_config=2, platform_target=platform_target),
        custom_comparator=_comparator(layout, skip_gate_proj),
    )


_FIRST_CALL_SUFFIX = "_first"


# The simulator runs each core's trace in its own thread, so the renaming is per thread.
_RENAME_LOCK = threading.Lock()
_RENAME_STATE: dict[str, Any] = {"users": 0, "allocate": None}
_RENAME_LOCAL = threading.local()


@contextlib.contextmanager
def _suffixed_tensor_names(suffix):
    """Append ``suffix`` to every named tensor this thread allocates inside.

    Named shared buffers are matched across cores by name, and one NEFF cannot hold two of
    the same name, so the first of two kernel calls in one NEFF gets its own names.
    """
    with _RENAME_LOCK:
        if _RENAME_STATE["users"] == 0:
            allocate = nl.ndarray

            def ndarray(*args, **kwargs):
                active = getattr(_RENAME_LOCAL, "suffix", None)
                if active and kwargs.get("name"):
                    kwargs["name"] = kwargs["name"] + active
                return allocate(*args, **kwargs)

            _RENAME_STATE["allocate"] = allocate
            nl.ndarray = ndarray  # ty: ignore[invalid-assignment]
        _RENAME_STATE["users"] += 1
    _RENAME_LOCAL.suffix = suffix
    try:
        yield
    finally:
        _RENAME_LOCAL.suffix = None
        with _RENAME_LOCK:
            _RENAME_STATE["users"] -= 1
            if _RENAME_STATE["users"] == 0:
                nl.ndarray = _RENAME_STATE["allocate"]


def _back_to_back_kernel(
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
    hidden_states_first,
    expert_affinities_first,
    gate_up_proj_act_checkpoint_T_first,
    down_proj_act_checkpoint_first,
    output_hidden_states_grad_first,
    packed_valid_token_count_first,
    packed_active_block_count_first,
    packed_block_expert_first,
    packed_block_row_start_first,
    activation_type,
    skip_gate_proj,
    block_size,
):
    """Two calls with the same weights and different rows; returns the second call's gradients."""
    with _suffixed_tensor_names(_FIRST_CALL_SUFFIX):
        _call_backward(
            hidden_states_first,
            expert_affinities_first,
            gate_up_proj_weight,
            down_proj_weight,
            gate_up_proj_act_checkpoint_T_first,
            down_proj_act_checkpoint_first,
            output_hidden_states_grad_first,
            packed_valid_token_count_first,
            packed_active_block_count_first,
            packed_block_expert_first,
            packed_block_row_start_first,
            activation_type,
            skip_gate_proj,
            block_size,
            8,
            True,
        )
    return _call_backward(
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
        8,
        True,
    )


def _back_to_back_ref(**kwargs):
    second = {k: v for k, v in kwargs.items() if not k.endswith(_FIRST_CALL_SUFFIX)}
    return _backward_ref(**second)


def _with_reference_signature(ref, kernel):
    """``ref`` under ``kernel``'s signature, which the framework matches by name."""
    import functools
    import inspect

    @functools.wraps(kernel)
    def wrapped(*args, **kwargs):
        bound = inspect.signature(kernel).bind(*args, **kwargs)
        return ref(**bound.arguments)

    return wrapped


@pytest_test_metadata(name="Packed grouped BWMM backward")
@pytest_marks(["moe", "blockwise_mm", "packed", "lnc2"])
@_TRN3_ONLY
class TestPackedGroupedBwmmBackward:
    """Weight-gradient groups and their cascade, per expert."""

    @pytest.mark.parametrize("activation_type, skip_gate_proj", _EXPERT_MLPS)
    @pytest.mark.parametrize("counts, group_blocks, block_size, active_blocks", _TABLE_CASES)
    def test_bwmm_packed_grouped_backward_tables(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        counts,
        group_blocks: int,
        block_size: int,
        active_blocks,
        activation_type: ActFnType,
        skip_gate_proj: bool,
    ):
        layout = (
            _layout(counts, block_size)
            if active_blocks is None
            else _truncated_layout(counts, block_size, active_blocks)
        )
        _, inputs = _backward_inputs(counts, activation_type, skip_gate_proj, layout=layout)
        _run(test_manager, platform_target, layout, inputs, len(counts), group_blocks, True, skip_gate_proj)

    @pytest.mark.parametrize("activation_type, skip_gate_proj", _EXPERT_MLPS)
    @pytest.mark.parametrize("valid_rows, group_blocks, block_size", _NO_TABLE_CASES)
    def test_bwmm_packed_grouped_backward_no_tables(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        valid_rows: int,
        group_blocks: int,
        block_size: int,
        activation_type: ActFnType,
        skip_gate_proj: bool,
    ):
        layout = _no_table_layout(valid_rows, block_size)
        _, inputs = _backward_inputs((valid_rows,), activation_type, skip_gate_proj, layout=layout)
        _run(test_manager, platform_target, layout, inputs, 1, group_blocks, False, skip_gate_proj)

    @pytest.mark.parametrize("activation_type, skip_gate_proj", _EXPERT_MLPS)
    @pytest.mark.parametrize("first_counts, counts", _BACK_TO_BACK_CASES)
    def test_bwmm_packed_grouped_backward_back_to_back(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        first_counts,
        counts,
        activation_type: ActFnType,
        skip_gate_proj: bool,
    ):
        """The kernel-internal fp32 accumulators keep the previous call's values on hardware.

        Two calls in one NEFF, with the same capacity and table length, and the NEFF runs twice:
        the second execution starts from the first one's scratch, and both executions must give
        the same gradients.
        """
        assert len(first_counts) == len(counts)  # noqa: S101
        # The same capacity and table length for both calls.
        block_size = _BLOCK_SIZE
        total = max(sum(first_counts), sum(counts))
        layout = _layout(counts, block_size)
        first_layout = _layout(first_counts, block_size)
        size = _layout((total,) + (0,) * (len(counts) - 1), block_size)
        for lay, cnt in ((layout, counts), (first_layout, first_counts)):
            padded = _layout(cnt, block_size)
            extra = size["num_blocks"] - padded["num_blocks"]
            for key in ("packed_block_expert", "packed_block_row_start", "packed_valid_token_count"):
                lay[key] = np.concatenate([padded[key], np.zeros((extra, 1), dtype=np.int32)])
            lay.update(capacity=size["capacity"], num_blocks=size["num_blocks"])
        _, inputs = _backward_inputs(counts, activation_type, skip_gate_proj, layout=layout)
        _, first_inputs = _backward_inputs(first_counts, activation_type, skip_gate_proj, layout=first_layout)
        _poison_checkpoint_tails(inputs, layout)
        _poison_checkpoint_tails(first_inputs, first_layout)
        # Different rows, the same weights.
        first_inputs["hidden_states"] = np.ascontiguousarray(first_inputs["hidden_states"][::-1])
        first_inputs["hidden_states"][first_layout["total"] :] = np.nan
        for name in ("gate_up_proj_weight", "down_proj_weight"):
            first_inputs[name] = inputs[name]
        for name in list(first_inputs):
            if name not in (
                "gate_up_proj_weight",
                "down_proj_weight",
                "activation_type",
                "skip_gate_proj",
                "block_size",
            ):
                inputs[name + _FIRST_CALL_SUFFIX] = first_inputs[name]
        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=_back_to_back_kernel,
            torch_ref=torch_ref_wrapper(_with_reference_signature(_back_to_back_ref, _back_to_back_kernel)),
            kernel_input_generator=lambda test_config: inputs,
            output_tensor_descriptor=_outputs(layout, len(counts)),
        )
        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(logical_nc_config=2, platform_target=platform_target),
            custom_comparator=_comparator(layout, skip_gate_proj),
            inference_args=InferenceArgs(enable_determinism_check=True, num_runs=2),
        )
