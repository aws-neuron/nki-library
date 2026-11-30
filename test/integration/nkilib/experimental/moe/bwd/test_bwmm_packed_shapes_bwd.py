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

"""Packed BWMM backward across shape classes.

Accepted shapes are checked against a per-block autograd reference, with NaN in every row past
the valid counts. They cover per-core H and I_TP residues modulo 128 (0, 32, 64, 96 and below
one tile), H from 64 to 8192, B of 256, 512 and 1024, odd expert counts with empty experts, one
expert without block tables, fp32 weights, no affinities, wide I and fp32 compute (with fp32 row
inputs). Unsupported shapes and dtypes fail with a kernel assert, and fp32 compute at I_TP=2560
fails loudly at trace time (SBUF stack).
"""

import nki.language as nl
import numpy as np
import pytest
import torch
from nkilib_src.nkilib.core.utils.common_types import ActFnType
from nkilib_src.nkilib.experimental.moe.bwd.bwmm_bwd_packed import blockwise_mm_bwd_packed

from test.integration.nkilib.experimental.moe.bwd.test_bwmm_packed_multi_expert import (
    _BF16,
    _TRN3_ONLY,
    _layout,
    _masked_validator,
    _one_expert_layout,
    run_allowing_compiler_schedule_failure,
)
from test.utils.common_dataclasses import CompilerArgs, CustomValidatorWithOutputTensorData, Platforms
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

_SILU = (ActFnType.SiLU, False)
_SQRELU = (ActFnType.SquaredReLU, True)
_E3 = (300, 0, 457)
_E5 = (129, 640, 0, 1, 77)
# neuronx-cc 2.0.404344 fails to schedule the backward at these shapes (NCC_ISCH714 /
# NCC_ISCH715, accumulation group interleaving); 2.0.410046 compiles them and they pass on
# hardware. Only that compiler error is an xfail.
_ISCH715 = pytest.mark.compiler_schedule_failure(reason="neuronx-cc cannot schedule the backward's accumulation groups")
# (H, I_TP, rows per expert or None for one expert without tables, rows without tables, B,
# expert MLP, weight dtype, fp32 compute, affinities). Ids carry the per-core H and I_TP residues.
_CASES = (
    pytest.param(512, 256, _E3, None, 256, _SILU, "bf16", False, True, id="h_r0_i_r0_e3"),
    pytest.param(320, 320, _E3, None, 256, _SQRELU, "bf16", False, True, id="h_r32_i_r32_e3"),
    pytest.param(1152, 640, _E5, None, 512, _SILU, "bf16", False, True, id="h_r64_i_r64_e5_b512", marks=_ISCH715),
    pytest.param(448, 192, _E5, None, 256, _SILU, "fp32", False, True, id="h_r96_i_sub_tile_e5_fp32_weights"),
    pytest.param(
        1088, 768, None, 700, 512, _SILU, "bf16", False, True, id="h_r32_two_reduce_slices_e1_b512", marks=_ISCH715
    ),
    pytest.param(2048, 768, _E3, None, 256, _SILU, "bf16", False, True, id="qwen3_30b_e3"),
    # The smallest H the shard split allows: 32 columns per core.
    pytest.param(64, 256, _E3, None, 256, _SILU, "bf16", False, True, id="h_min_e3"),
    pytest.param(1088, 320, _E3, None, 256, _SQRELU, "bf16", False, False, id="no_affinity_e3"),
    pytest.param(512, 256, None, 700, 512, _SILU, "bf16", False, False, id="no_affinity_e1_b512"),
    pytest.param(1024, 2560, _E3, None, 256, _SILU, "bf16", False, True, id="i2560_e3", marks=_ISCH715),
    pytest.param(1024, 4096, _E3, None, 256, _SILU, "fp32", False, True, id="fp32_weights_wide_i", marks=_ISCH715),
    pytest.param(
        1024, 256, (8300, 0, 500), None, 1024, _SILU, "bf16", True, True, id="fp32_compute_b1024_w8", marks=_ISCH715
    ),
    pytest.param(7168, 512, _E5, None, 512, _SQRELU, "bf16", False, True, id="deepseek_v3_e5_b512", marks=_ISCH715),
    pytest.param(2880, 2880, _E3, None, 256, _SILU, "bf16", False, True, id="gpt_oss_e3", marks=_ISCH715),
    pytest.param(4096, 1792, None, 700, 512, _SILU, "bf16", False, True, id="mixtral_e1_b512", marks=_ISCH715),
    pytest.param(1024, 8192, _E3, None, 256, _SILU, "bf16", False, True, id="widest_i", marks=_ISCH715),
    pytest.param(8192, 256, _E3, None, 256, _SILU, "bf16", False, True, id="widest_h", marks=_ISCH715),
    pytest.param(
        4096, 256, (1500, 0, 700), None, 1024, _SILU, "bf16", True, True, id="fp32_compute_b1024", marks=_ISCH715
    ),
)
# (H, I_TP, rows per expert, B, LNC, fp32 compute, error). fp32 compute with bf16 row inputs would
# DMA them into fp32 tiles, which hangs the device, so the kernel rejects it.
_MISMATCH = "requires hidden_states in compute_dtype"
_REJECTED = (
    pytest.param(2880, 720, _E3, 256, 2, False, "I_TP=720 must split into 32-aligned shards", id="i720"),
    pytest.param(200, 256, _E3, 256, 2, False, "H=200 must split into 32-aligned shards", id="h200"),
    pytest.param(1024, 512, _E3, 256, 1, False, "Packed backward requires LNC=2", id="lnc1"),
    pytest.param(8320, 256, _E3, 256, 2, False, "Packed backward requires H <= 8192", id="h8320"),
    pytest.param(1024, 2560, _E3, 256, 2, True, _MISMATCH, id="fp32_compute_bf16_rows"),
    pytest.param(1024, 256, (8300, 0, 500), 1024, 2, True, _MISMATCH, id="fp32_compute_bf16_rows_b1024_w8"),
)


def _kernel(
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
    use_block_tables,
    compute_fp32,
    use_affinities,
):
    hidden_states_grad, expert_affinities_grad, gate_up_proj_weight_grad, down_proj_weight_grad = (
        blockwise_mm_bwd_packed(
            hidden_states=hidden_states,
            expert_affinities=expert_affinities if use_affinities else None,
            gate_up_proj_weight=gate_up_proj_weight,
            down_proj_weight=down_proj_weight,
            gate_up_proj_act_checkpoint_T=gate_up_proj_act_checkpoint_T,
            down_proj_act_checkpoint=down_proj_act_checkpoint if use_affinities else None,
            output_hidden_states_grad=output_hidden_states_grad,
            packed_valid_token_count=packed_valid_token_count,
            packed_active_block_count=packed_active_block_count,
            block_size=block_size,
            activation_type=activation_type,
            skip_gate_proj=skip_gate_proj,
            compute_dtype=nl.float32 if compute_fp32 else nl.bfloat16,
            accumulation_dtype=nl.float32,
            packed_block_expert=packed_block_expert if use_block_tables else None,
            packed_block_row_start=packed_block_row_start if use_block_tables else None,
        )
    )
    # Without affinities there is no affinity gradient: return only the three outputs the
    # descriptor names, as the hardware capture maps outputs by position.
    if not use_affinities:
        return hidden_states_grad, gate_up_proj_weight_grad, down_proj_weight_grad
    return hidden_states_grad, expert_affinities_grad, gate_up_proj_weight_grad, down_proj_weight_grad


def _ref(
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
    use_block_tables,
    compute_fp32,
    use_affinities,
):
    """Autograd reference over the valid rows of each active block."""
    del gate_up_proj_act_checkpoint_T, down_proj_act_checkpoint, activation_type, compute_fp32
    capacity, hidden = hidden_states.shape
    hidden_grad = torch.zeros((capacity, hidden), dtype=torch.float32)
    affinity_grad = torch.zeros((capacity, 1), dtype=torch.float32)
    gate_up_grad = torch.zeros(gate_up_proj_weight.shape, dtype=torch.float32)
    down_grad = torch.zeros(down_proj_weight.shape, dtype=torch.float32)
    for block in range(int(packed_active_block_count[0, 0])):
        expert = int(packed_block_expert[block, 0]) if use_block_tables else 0
        start = int(packed_block_row_start[block, 0]) if use_block_tables else block * block_size
        rows = slice(start, start + int(packed_valid_token_count[block, 0]))
        x = hidden_states[rows].float().clone().requires_grad_(True)
        aff = expert_affinities[rows].float().clone().requires_grad_(True)
        if not use_affinities:
            aff = torch.ones_like(aff, requires_grad=True)
        gate_up_w = gate_up_proj_weight[expert].float().clone().requires_grad_(True)
        down_w = down_proj_weight[expert].float().clone().requires_grad_(True)
        gate, up = x @ gate_up_w[:, 0, :], x @ gate_up_w[:, 1, :]
        inter = torch.relu(up) ** 2 if skip_gate_proj else torch.nn.functional.silu(gate) * up
        ((inter @ down_w) * aff).backward(output_hidden_states_grad[rows].float())
        assert x.grad is not None and aff.grad is not None
        hidden_grad[rows], affinity_grad[rows] = x.grad, aff.grad
        gate_up_grad[expert] += gate_up_w.grad
        down_grad[expert] += down_w.grad
    golden = {"hidden_states_grad": hidden_grad}
    if use_affinities:
        golden["expert_affinities_masked_grad"] = affinity_grad
    golden["gate_up_proj_weight_grad"] = gate_up_grad
    golden["down_proj_weight_grad"] = down_grad
    return golden


def _inputs(
    hidden,
    inter_tp,
    counts,
    rows,
    block_size,
    mlp,
    weight_dtype,
    compute_fp32=False,
    use_affinities=True,
    activation_dtype=None,
):
    activation_type, skip_gate_proj = mlp
    if counts is None:
        layout = _one_expert_layout(rows, block_size)
        num_experts = 1
    else:
        layout = _layout(counts, block_size)
        num_experts = len(counts)
    capacity, num_blocks, total = layout["capacity"], layout["num_blocks"], layout["total"]
    rng = np.random.default_rng(42)
    bf = lambda a: torch.from_numpy(a.astype(_BF16).astype(np.float32))  # noqa: E731
    x = bf(rng.uniform(-0.25, 0.25, (capacity, hidden)))
    aff = bf(rng.uniform(0.0, 1.0, (capacity, 1)))
    w_gu = bf(rng.uniform(-0.05, 0.05, (num_experts, hidden, 2, inter_tp)))
    w_d = bf(rng.uniform(-0.05, 0.05, (num_experts, inter_tp, hidden)))
    dout = bf(rng.uniform(-0.25, 0.25, (capacity, hidden)))
    ck_gu = torch.full((num_blocks, 2, inter_tp, block_size), float("nan"))
    ck_d = torch.full((num_blocks, block_size, hidden), float("nan"))
    rnd = lambda t: t.to(torch.bfloat16).to(torch.float32)  # noqa: E731
    for block in range(layout["active_blocks"]):
        expert = int(layout["packed_block_expert"][block, 0])
        start = int(layout["packed_block_row_start"][block, 0])
        valid = int(layout["packed_valid_token_count"][block, 0])
        xr = x[start : start + valid]
        gate, up = rnd(xr @ w_gu[expert, :, 0, :]), rnd(xr @ w_gu[expert, :, 1, :])
        inter = torch.relu(up) ** 2 if skip_gate_proj else torch.nn.functional.silu(gate) * up
        ck_gu[block, 0, :, :valid] = 0 if skip_gate_proj else gate.T
        ck_gu[block, 1, :, :valid] = up.T
        ck_d[block, :valid] = rnd(rnd(inter) @ w_d[expert])
    for t in (x, aff, dout):
        t[total:] = float("nan")
    as_bf = lambda t: t.numpy().astype(_BF16)  # noqa: E731
    as_w = (lambda t: t.numpy().astype(np.float32)) if weight_dtype == "fp32" else as_bf  # noqa: E731
    # The row inputs come in the compute dtype unless a test asks otherwise.
    if activation_dtype is None:
        activation_dtype = "fp32" if compute_fp32 else "bf16"
    as_act = (lambda t: t.numpy().astype(np.float32)) if activation_dtype == "fp32" else as_bf  # noqa: E731
    inputs = {
        "hidden_states": as_act(x),
        "expert_affinities": as_bf(aff),
        "gate_up_proj_weight": as_w(w_gu),
        "down_proj_weight": as_w(w_d),
        "gate_up_proj_act_checkpoint_T": as_act(ck_gu),
        "down_proj_act_checkpoint": as_act(ck_d),
        "output_hidden_states_grad": as_act(dout),
        "packed_valid_token_count": layout["packed_valid_token_count"],
        "packed_active_block_count": layout["packed_active_block_count"],
        "packed_block_expert": layout["packed_block_expert"],
        "packed_block_row_start": layout["packed_block_row_start"],
        "activation_type": activation_type,
        "skip_gate_proj": skip_gate_proj,
        "block_size": block_size,
        "use_block_tables": counts is not None,
        "compute_fp32": compute_fp32,
        "use_affinities": use_affinities,
    }
    return layout, num_experts, inputs


def _comparator(layout, hidden):
    rows = np.zeros((layout["capacity"], 1), dtype=bool)
    rows[: layout["total"]] = True
    masks = {
        "hidden_states_grad": np.broadcast_to(rows, (layout["capacity"], hidden)),
        "expert_affinities_masked_grad": rows,
    }

    def comparator(golden, output_tensors):
        validators = {}
        for name, output_tensor in output_tensors.items():
            expected = np.asarray(golden[name]).astype(output_tensor.dtype)
            mask = masks.get(name, np.ones(expected.shape, dtype=bool))
            scale = float(np.max(np.abs(expected[mask].astype(np.float32)), initial=0.0))
            validators[name] = CustomValidatorWithOutputTensorData(
                validator=_masked_validator(expected=expected, mask=mask, rtol=2e-2, atol=max(1e-2 * scale, 1e-6)),
                output_ndarray=output_tensor,
            )
        return validators

    return comparator


def _run(
    test_manager,
    platform_target,
    hidden,
    inter_tp,
    counts,
    rows,
    block_size,
    mlp,
    weight_dtype,
    compute_fp32=False,
    use_affinities=True,
    lnc=2,
    activation_dtype=None,
):
    layout, num_experts, inputs = _inputs(
        hidden, inter_tp, counts, rows, block_size, mlp, weight_dtype, compute_fp32, use_affinities, activation_dtype
    )
    wdt = np.float32 if weight_dtype == "fp32" else _BF16

    def outputs(kernel_input):
        del kernel_input
        tensors = {"hidden_states_grad": np.zeros((layout["capacity"], hidden), dtype=inputs["hidden_states"].dtype)}
        if use_affinities:
            tensors["expert_affinities_masked_grad"] = np.zeros((layout["capacity"], 1), dtype=_BF16)
        tensors["gate_up_proj_weight_grad"] = np.zeros((num_experts, hidden, 2, inter_tp), dtype=wdt)
        tensors["down_proj_weight_grad"] = np.zeros((num_experts, inter_tp, hidden), dtype=wdt)
        return tensors

    framework = UnitTestFramework(
        test_manager=test_manager,
        kernel_entry=_kernel,
        torch_ref=torch_ref_wrapper(_ref),
        kernel_input_generator=lambda test_config: inputs,
        output_tensor_descriptor=outputs,
    )
    framework.run_test(
        test_config=None,
        compiler_args=CompilerArgs(logical_nc_config=lnc, platform_target=platform_target),
        custom_comparator=_comparator(layout, hidden),
    )


@pytest_test_metadata(name="Packed BWMM backward shape classes")
@pytest_marks(["moe", "blockwise_mm", "packed", "lnc2"])
@_TRN3_ONLY
class TestPackedShapesBwmmBackward:
    """Shape classes; unsupported shapes and dtypes are rejected."""

    @pytest.mark.parametrize(
        "hidden, inter_tp, counts, rows, block_size, mlp, weight_dtype, compute_fp32, use_affinities", _CASES
    )
    def test_bwmm_packed_shapes_backward(
        self,
        request: pytest.FixtureRequest,
        test_manager: Orchestrator,
        platform_target: Platforms,
        hidden,
        inter_tp,
        counts,
        rows,
        block_size,
        mlp,
        weight_dtype,
        compute_fp32,
        use_affinities,
    ):
        run_allowing_compiler_schedule_failure(
            request,
            lambda: _run(
                test_manager,
                platform_target,
                hidden,
                inter_tp,
                counts,
                rows,
                block_size,
                mlp,
                weight_dtype,
                compute_fp32,
                use_affinities,
            ),
        )

    @pytest.mark.parametrize("hidden, inter_tp, counts, block_size, lnc, compute_fp32, error", _REJECTED)
    def test_bwmm_packed_shapes_backward_rejected(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        hidden,
        inter_tp,
        counts,
        block_size,
        lnc,
        compute_fp32,
        error,
    ):
        with pytest.raises(Exception, match=error):  # noqa: B017
            _run(
                test_manager,
                platform_target,
                hidden,
                inter_tp,
                counts,
                None,
                block_size,
                _SILU,
                "bf16",
                compute_fp32,
                lnc=lnc,
                activation_dtype="bf16",
            )

    def test_bwmm_packed_shapes_backward_fp32_compute_sbuf_limit(
        self, test_manager: Orchestrator, platform_target: Platforms
    ):
        """fp32 compute at I_TP=2560 runs out of SBUF stack while tracing; it fails, never runs."""
        with pytest.raises(Exception, match="NCC_INKI016"):  # noqa: B017
            _run(test_manager, platform_target, 1024, 2560, _E3, None, 256, _SILU, "bf16", True)
