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

"""Generality tests for the packed BWMM forward and backward at other MoE models' shapes.

The other packed tests are at Qwen3-235B-like or small shapes. These run the packed
forward, the packed backward, and the forward followed by the backward in one kernel at
the per-rank shapes of other models, and at shapes chosen for the kernels' limits:

    Qwen3-30B-A3B   H=2048, I=768:  I_TP 768 (TP1) and 384 (TP2), E=128 top-8
    DeepSeek-V3     H=7168, I=2048: I_TP 512 (TP4), E=256 top-8
    Mixtral-8x7B    H=4096, I=14336: I_TP 1792 (TP8), E=8 top-2, so NLE=1 at EP8
    GPT-OSS-120B    H=2880, I=2880: the forward requires H % 128 == 0, so it rejects
                    H=2880 and runs at H=2816; the backward accepts H=2880. I_TP=720
                    (TP4) is not a multiple of 64, which the backward requires: 704.
    small           H=1024, I_TP 128 and 256

The hidden sizes cover every residue of H / 2 modulo 1024 that a 1024-column tiling of a
core's half of H leaves: H=1280, 1536, 1792 and 3584 leave 640, 768, 896 and 768 columns,
H=2304, 2560 and 2816 leave 128, 256 and 384, and H=7168 leaves 512.

Row counts are small: each expert spans partial and full blocks, with empty experts, odd
expert counts (3, 5) and one expert without block tables. Rows past the valid rows are
NaN in every input. Cases without affinities ("noaff") need the no-affinity path.

Set NKILIB_PACKED_GEN_DUMP_DIR to also save every output and its compared mask as .npy
files, one directory per test, to compare two kernel versions bitwise.
"""

import os
import re

import ml_dtypes
import nki
import nki.language as nl
import numpy as np
import pytest
import torch
from nkilib_src.nkilib.core.utils.common_types import ActFnType
from nkilib_src.nkilib.experimental.moe.bwd.bwmm_bwd_packed import blockwise_mm_bwd_packed
from nkilib_src.nkilib.experimental.moe.forward.bwmm_shard_on_I_packed import (
    blockwise_mm_shard_on_I_packed,
)

from test.integration.nkilib.experimental.moe.bwd.test_bwmm_packed_multi_expert import (
    run_allowing_compiler_schedule_failure,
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
_TRN3_ONLY = pytest.mark.platforms(exclude=list(set(Platforms) - {Platforms.TRN3, Platforms.TRN3_A0}))
_DUMP_ENV = "NKILIB_PACKED_GEN_DUMP_DIR"

# (H, I_TP) per shape name.
_SHAPES = {
    "qwen3_30b_tp1": (2048, 768),
    "qwen3_30b_tp2": (2048, 384),
    "deepseek_v3_tp4": (7168, 512),
    "mixtral_8x7b_tp8": (4096, 1792),
    "gpt_oss_h2816_i704": (2816, 704),
    "gpt_oss_h2816_i768": (2816, 768),
    "gpt_oss_h2880_i704": (2880, 704),
    "small_h1024_i128": (1024, 128),
    "small_h1024_i256": (1024, 256),
    "h640_i256": (640, 256),
    "h1280_i256": (1280, 256),
    "h1536_i768": (1536, 768),
    "h1792_i256": (1792, 256),
    "h2304_i256": (2304, 256),
    "h2560_i256": (2560, 256),
    "h3584_i512": (3584, 512),
}
_SILU = (ActFnType.SiLU, False)
_LNC1_UNSUPPORTED = pytest.mark.xfail(strict=True, raises=Exception, reason="the packed forward requires LNC=2")
_SQRELU = (ActFnType.SquaredReLU, True)
# neuronx-cc 2.0.404344 fails to schedule the backward at B=512 at H=7168 (with or without
# block tables) and at H=4096 / I_TP=1792 without them (NCC_ISCH714), and at the other B=512
# shapes marked here (NCC_ISCH715); the kernel before this change fails there too. Only that
# compiler error is an xfail: the cases compile and must pass with newer compilers.
_B512_BACKWARD_COMPILER_FAILURE = pytest.mark.compiler_schedule_failure(
    reason="neuronx-cc NCC_ISCH714 in the B=512 backward at large H"
)
_BACKWARD_ISCH715 = pytest.mark.compiler_schedule_failure(
    reason="neuronx-cc NCC_ISCH715 in the backward's accumulation groups"
)


def _case(shape, counts, tables, block_size, mlp=_SILU, affinities=True, lnc=2, fp32_acc=True, extra="", marks=()):
    """One case: rows per expert, block tables or not, B, MLP, affinities, LNC, accumulation."""
    hidden, intermediate = _SHAPES[shape]
    parts = [
        shape,
        f"e{len(counts)}" if tables else f"e1_notables_v{counts[0]}",
        f"b{block_size}",
        "silu" if mlp == _SILU else "sqrelu",
        "aff" if affinities else "noaff",
        f"lnc{lnc}",
        "fp32acc" if fp32_acc else "bf16acc",
    ]
    if extra:
        parts.append(extra)
    return pytest.param(
        shape, tuple(counts), tables, block_size, mlp, affinities, lnc, fp32_acc, id="-".join(parts), marks=marks
    )


_E5 = (300, 0, 129, 513, 1)
_E3 = (257, 0, 300)
_E3_B512 = (600, 0, 513)
_E5_SMALL = (1, 255, 0, 256, 130)

# Forward cases.
_FORWARD_CASES = (
    _case("qwen3_30b_tp1", _E5, True, 256),
    _case("qwen3_30b_tp1", _E5, True, 256, affinities=False),
    _case("qwen3_30b_tp1", _E3_B512, True, 512),
    _case("qwen3_30b_tp1", _E3_B512, True, 512, mlp=_SQRELU, affinities=False),
    _case("qwen3_30b_tp1", _E3, True, 256, fp32_acc=False),
    # LNC=1 is not supported: the forward fails while tracing, not with a validation
    # message.
    _case("qwen3_30b_tp1", (300,), False, 256, lnc=1, marks=_LNC1_UNSUPPORTED),
    _case("qwen3_30b_tp2", _E3, True, 256),
    _case("qwen3_30b_tp2", _E3, True, 256, affinities=False),
    _case("qwen3_30b_tp2", (600,), False, 512),
    _case("deepseek_v3_tp4", (129, 0, 200), True, 256),
    _case("deepseek_v3_tp4", (129, 0, 200), True, 256, affinities=False),
    _case("deepseek_v3_tp4", (513,), False, 512),
    _case("deepseek_v3_tp4", (513,), False, 512, affinities=False),
    _case("mixtral_8x7b_tp8", (300,), False, 256),
    _case("mixtral_8x7b_tp8", (300,), False, 256, affinities=False),
    _case("mixtral_8x7b_tp8", (600,), False, 512),
    _case("small_h1024_i128", _E5_SMALL, True, 256),
    _case("small_h1024_i128", _E5_SMALL, True, 256, mlp=_SQRELU, affinities=False),
    _case("small_h1024_i256", _E5_SMALL, True, 256),
    _case("gpt_oss_h2816_i704", (300, 0, 129), True, 256),
    _case("gpt_oss_h2816_i704", (300, 0, 129), True, 256, affinities=False),
    _case("gpt_oss_h2816_i768", (300, 0, 129), True, 256),
    _case("h640_i256", _E3, True, 256),
    _case("h640_i256", _E3, True, 256, affinities=False),
    _case("h1280_i256", (300, 213), True, 256),
    _case("h1792_i256", (300, 213), True, 256),
    _case("h1536_i768", _E3, True, 256),
    _case("h1536_i768", _E3, True, 256, affinities=False),
    _case("h1536_i768", _E3, True, 256, fp32_acc=False),
    _case("h3584_i512", _E3, True, 256),
    _case("h3584_i512", (513,), False, 512),
    # H / 2 residues of 896, 768, 128 and 256 columns: B=512, no affinities with block
    # tables and an empty expert, bf16 accumulation and SquaredReLU.
    _case("h1536_i768", (600, 427), True, 512),
    _case("h1536_i768", (300, 0, 213), True, 256, affinities=False, extra="v300_0_213"),
    _case("h1536_i768", _E3, True, 256, mlp=_SQRELU),
    _case("h3584_i512", (300, 0, 213), True, 256, affinities=False),
    _case("h3584_i512", (600, 0, 427), True, 512),
    _case("h3584_i512", _E3, True, 256, fp32_acc=False),
    _case("h3584_i512", (300, 213), True, 256, mlp=_SQRELU, affinities=False),
    _case("h2304_i256", (300, 213), True, 256),
    _case("h2304_i256", (600,), False, 512),
    _case("h2560_i256", (300, 0, 213), True, 256),
    _case("h2560_i256", (300, 213), True, 256, affinities=False),
    _case("h2560_i256", (600, 427), True, 512, mlp=_SQRELU),
)

# The forward followed by the backward in one kernel, the backward reading the forward's
# checkpoints.
_FORWARD_BACKWARD_CASES = (
    _case("qwen3_30b_tp1", _E5, True, 256),
    _case("qwen3_30b_tp1", _E5, True, 256, affinities=False),
    _case("qwen3_30b_tp2", _E3, True, 256),
    _case("deepseek_v3_tp4", (513,), False, 512, marks=_B512_BACKWARD_COMPILER_FAILURE),
    _case("deepseek_v3_tp4", (129, 0, 200), True, 256),
    _case("mixtral_8x7b_tp8", (300,), False, 256),
    _case("small_h1024_i128", _E5_SMALL, True, 256),
    _case("gpt_oss_h2816_i704", (300, 0, 129), True, 256),
    _case("h640_i256", _E3, True, 256),
    _case("h1280_i256", (300, 213), True, 256),
    _case("h1536_i768", _E3, True, 256),
    _case("h3584_i512", _E3, True, 256),
)

# Backward cases, with checkpoints from the reference forward.
_BACKWARD_CASES = (
    _case("qwen3_30b_tp1", _E5, True, 256),
    _case("qwen3_30b_tp1", _E5, True, 256, affinities=False),
    _case("qwen3_30b_tp1", _E3_B512, True, 512, marks=_BACKWARD_ISCH715),
    _case("qwen3_30b_tp1", _E3, True, 256, fp32_acc=False),
    _case("qwen3_30b_tp2", _E3, True, 256),
    _case("qwen3_30b_tp2", _E3, True, 256, affinities=False),
    _case("deepseek_v3_tp4", (129, 0, 200), True, 256),
    _case("deepseek_v3_tp4", (129, 0, 513), True, 512, marks=_B512_BACKWARD_COMPILER_FAILURE),
    _case("deepseek_v3_tp4", (513,), False, 512, marks=_B512_BACKWARD_COMPILER_FAILURE),
    _case("deepseek_v3_tp4", (513,), False, 512, affinities=False, marks=_B512_BACKWARD_COMPILER_FAILURE),
    _case("mixtral_8x7b_tp8", (300,), False, 256),
    _case("mixtral_8x7b_tp8", (300,), False, 256, affinities=False),
    _case("mixtral_8x7b_tp8", (600,), False, 512, marks=_B512_BACKWARD_COMPILER_FAILURE),
    _case("small_h1024_i128", _E5_SMALL, True, 256, mlp=_SQRELU),
    _case("small_h1024_i128", _E5_SMALL, True, 256, affinities=False),
    _case("small_h1024_i256", _E5_SMALL, True, 256),
    _case("gpt_oss_h2880_i704", (300, 0, 129), True, 256),
    _case("gpt_oss_h2880_i704", (300, 0, 129), True, 256, affinities=False),
    _case("gpt_oss_h2880_i704", (600,), False, 512, marks=_BACKWARD_ISCH715),
    _case("gpt_oss_h2816_i704", (300, 0, 129), True, 256),
    _case("h1536_i768", _E3, True, 256),
    _case("h640_i256", _E3, True, 256),
)

# Backward with fp32 weights and fp32 weight gradients, at B=256 as in the existing
# weight-gradient dtype test.
_BACKWARD_FP32_WEIGHT_CASES = (
    _case("qwen3_30b_tp1", _E3, True, 256, extra="fp32w"),
    _case("small_h1024_i128", (600,), False, 256, extra="fp32w"),
)

# Shapes each kernel rejects, with the expected message.
_FORWARD_REJECTED = (
    pytest.param(2880, 768, 256, "Hidden dim size must be multiples of 128", id="gpt_oss_h2880"),
    pytest.param(8448, 256, 256, "Hidden dims must be between 512 and 8192", id="h8448"),
    pytest.param(384, 256, 256, "Hidden dims must be between 512 and 8192", id="h384"),
    pytest.param(2048, 24, 256, "down_proj_weight I must be divisible by 16", id="i24"),
    pytest.param(2048, 768, 128, "Blocksize must be a multiple of 256", id="b128"),
)
_BACKWARD_REJECTED = (
    pytest.param(2880, 720, 256, "I_TP=720 must split into 32-aligned shards", id="gpt_oss_i720_tp4"),
    pytest.param(2880, 1440, 256, "I_TP=1440 must split into 32-aligned shards", id="gpt_oss_i1440_tp2"),
    pytest.param(2848, 768, 256, "H=2848 must split into 32-aligned shards", id="h2848"),
    pytest.param(2048, 768, 128, "Packed backward requires block_size 256, 512 or 1024", id="b128"),
    pytest.param(8320, 256, 256, "Packed backward requires H <= 8192", id="h8320"),
)


def _layout(counts, block_size):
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
        "packed_block_expert": expert_table,
        "packed_block_row_start": row_start_table,
        "packed_valid_token_count": valid_table,
        "packed_active_block_count": np.array([[block]], dtype=np.int32),
    }


def _one_expert_layout(count, block_size):
    """One expert without block tables: block g holds rows [g * B, g * B + B), plus a spare block."""
    capacity = (-(-count // block_size) + 1) * block_size
    num_blocks = capacity // block_size
    starts = np.arange(num_blocks, dtype=np.int32) * block_size
    valid = np.clip(count - starts, 0, block_size).astype(np.int32)
    return {
        "block_size": block_size,
        "capacity": capacity,
        "total": count,
        "num_blocks": num_blocks,
        "packed_block_expert": np.zeros((num_blocks, 1), dtype=np.int32),
        "packed_block_row_start": starts.reshape(num_blocks, 1),
        "packed_valid_token_count": valid.reshape(num_blocks, 1),
        "packed_active_block_count": np.array([[-(-count // block_size)]], dtype=np.int32),
    }


def _bf16(x):
    return x.to(torch.bfloat16).to(torch.float32)


def _forward_ref_impl(
    hidden_states,
    expert_affinities,
    gate_up_proj_weight,
    down_proj_weight,
    packed_valid_token_count,
    packed_active_block_count,
    packed_block_expert,
    packed_block_row_start,
    skip_gate_proj,
    block_size,
):
    """Output [T, H] and the table-indexed checkpoints, on bf16-rounded intermediates."""
    capacity, hidden = hidden_states.shape
    intermediate = down_proj_weight.shape[1]
    num_blocks = packed_valid_token_count.shape[0]
    x = hidden_states.float()
    output = torch.zeros((capacity, hidden), dtype=torch.float32)
    gate_up_ckpt = torch.zeros((num_blocks, 2, intermediate, block_size), dtype=torch.float32)
    down_ckpt = torch.zeros((num_blocks, block_size, hidden), dtype=torch.float32)
    for block in range(int(packed_active_block_count[0, 0])):
        expert = int(packed_block_expert[block, 0])
        start = int(packed_block_row_start[block, 0])
        valid = int(packed_valid_token_count[block, 0])
        rows = slice(start, start + valid)
        gate_up_w = gate_up_proj_weight[expert].float()
        gate = _bf16(x[rows] @ gate_up_w[:, 0, :])
        up = _bf16(x[rows] @ gate_up_w[:, 1, :])
        inter = torch.relu(up) ** 2 if skip_gate_proj else torch.nn.functional.silu(gate) * up
        down = _bf16(_bf16(inter) @ down_proj_weight[expert].float())
        affinity = 1.0 if expert_affinities is None else expert_affinities[rows].float()
        output[rows] = down * affinity
        if not skip_gate_proj:
            gate_up_ckpt[block, 0, :, :valid] = gate.T
        gate_up_ckpt[block, 1, :, :valid] = up.T
        down_ckpt[block, :valid] = down
    return output, gate_up_ckpt, down_ckpt


def _backward_ref_impl(
    hidden_states,
    expert_affinities,
    gate_up_proj_weight,
    down_proj_weight,
    output_hidden_states_grad,
    packed_valid_token_count,
    packed_active_block_count,
    packed_block_expert,
    packed_block_row_start,
    skip_gate_proj,
):
    """fp32 autograd over the valid rows, block by block."""
    capacity, hidden = hidden_states.shape
    hidden_grad = torch.zeros((capacity, hidden), dtype=torch.float32)
    affinity_grad = torch.zeros((capacity, 1), dtype=torch.float32)
    gate_up_grad = torch.zeros(gate_up_proj_weight.shape, dtype=torch.float32)
    down_grad = torch.zeros(down_proj_weight.shape, dtype=torch.float32)
    for block in range(int(packed_active_block_count[0, 0])):
        expert = int(packed_block_expert[block, 0])
        start = int(packed_block_row_start[block, 0])
        valid = int(packed_valid_token_count[block, 0])
        rows = slice(start, start + valid)
        x = hidden_states[rows].float().clone().requires_grad_(True)
        gate_up_w = gate_up_proj_weight[expert].float().clone().requires_grad_(True)
        down_w = down_proj_weight[expert].float().clone().requires_grad_(True)
        gate = x @ gate_up_w[:, 0, :]
        up = x @ gate_up_w[:, 1, :]
        inter = torch.relu(up) ** 2 if skip_gate_proj else torch.nn.functional.silu(gate) * up
        out = inter @ down_w
        if expert_affinities is not None:
            aff = expert_affinities[rows].float().clone().requires_grad_(True)
            out = out * aff
        out.backward(output_hidden_states_grad[rows].float())
        hidden_grad[rows] = x.grad
        if expert_affinities is not None:
            affinity_grad[rows] = aff.grad
        gate_up_grad[expert] += gate_up_w.grad
        down_grad[expert] += down_w.grad
    grads = {
        "hidden_states_grad": hidden_grad,
        "gate_up_proj_weight_grad": gate_up_grad,
        "down_proj_weight_grad": down_grad,
    }
    if expert_affinities is not None:
        grads["expert_affinities_masked_grad"] = affinity_grad
    return grads


def _forward_call(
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
    use_block_tables,
    fp32_accumulation,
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
        accumulation_dtype=nl.float32 if fp32_accumulation else None,
        checkpoint_activation=True,
        packed_block_expert=packed_block_expert if use_block_tables else None,
        packed_block_row_start=packed_block_row_start if use_block_tables else None,
    )


def _backward_call(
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
    fp32_accumulation,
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
        accumulation_dtype=nl.float32 if fp32_accumulation else None,
        packed_block_expert=packed_block_expert if use_block_tables else None,
        packed_block_row_start=packed_block_row_start if use_block_tables else None,
    )


def _forward_kernel(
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
    fp32_accumulation,
    expert_affinities=None,
):
    output, gate_up_activations_T, down_activations = _forward_call(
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
        use_block_tables,
        fp32_accumulation,
    )
    if expert_affinities is None:
        assert down_activations is None, "no down checkpoint without affinities"
        return output, gate_up_activations_T
    return output, gate_up_activations_T, down_activations


def _forward_ref(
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
    fp32_accumulation,
    expert_affinities=None,
):
    del activation_type, use_block_tables, fp32_accumulation
    output, gate_up_ckpt, down_ckpt = _forward_ref_impl(
        hidden_states,
        expert_affinities,
        gate_up_proj_weight,
        down_proj_weight,
        packed_valid_token_count,
        packed_active_block_count,
        packed_block_expert,
        packed_block_row_start,
        skip_gate_proj,
        block_size,
    )
    result = {"output": output, "gate_up_activations_T": gate_up_ckpt}
    if expert_affinities is not None:
        result["down_activations"] = down_ckpt
    return result


def _backward_kernel(
    hidden_states,
    gate_up_proj_weight,
    down_proj_weight,
    gate_up_proj_act_checkpoint_T,
    output_hidden_states_grad,
    packed_valid_token_count,
    packed_active_block_count,
    packed_block_expert,
    packed_block_row_start,
    activation_type,
    skip_gate_proj,
    block_size,
    use_block_tables,
    fp32_accumulation,
    expert_affinities=None,
    down_proj_act_checkpoint=None,
):
    hidden_states_grad, affinity_grad, gate_up_grad, down_grad = _backward_call(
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
        fp32_accumulation,
    )
    if expert_affinities is None:
        return hidden_states_grad, gate_up_grad, down_grad
    return hidden_states_grad, affinity_grad, gate_up_grad, down_grad


def _backward_ref(
    hidden_states,
    gate_up_proj_weight,
    down_proj_weight,
    gate_up_proj_act_checkpoint_T,
    output_hidden_states_grad,
    packed_valid_token_count,
    packed_active_block_count,
    packed_block_expert,
    packed_block_row_start,
    activation_type,
    skip_gate_proj,
    block_size,
    use_block_tables,
    fp32_accumulation,
    expert_affinities=None,
    down_proj_act_checkpoint=None,
):
    del gate_up_proj_act_checkpoint_T, down_proj_act_checkpoint, activation_type, block_size
    del use_block_tables, fp32_accumulation
    return _backward_ref_impl(
        hidden_states,
        expert_affinities,
        gate_up_proj_weight,
        down_proj_weight,
        output_hidden_states_grad,
        packed_valid_token_count,
        packed_active_block_count,
        packed_block_expert,
        packed_block_row_start,
        skip_gate_proj,
    )


@nki.jit
def _forward_backward_kernel(
    hidden_states,
    gate_up_proj_weight,
    down_proj_weight,
    output_hidden_states_grad,
    packed_valid_token_count,
    packed_active_block_count,
    packed_block_expert,
    packed_block_row_start,
    activation_type,
    skip_gate_proj,
    block_size,
    use_block_tables,
    fp32_accumulation,
    expert_affinities=None,
):
    """The packed forward, then the packed backward on its checkpoints, in one NEFF."""
    output, gate_up_activations_T, down_activations = _forward_call(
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
        use_block_tables,
        fp32_accumulation,
    )
    hidden_states_grad, affinity_grad, gate_up_grad, down_grad = _backward_call(
        hidden_states,
        expert_affinities,
        gate_up_proj_weight,
        down_proj_weight,
        gate_up_activations_T,
        down_activations,
        output_hidden_states_grad,
        packed_valid_token_count,
        packed_active_block_count,
        packed_block_expert,
        packed_block_row_start,
        activation_type,
        skip_gate_proj,
        block_size,
        use_block_tables,
        fp32_accumulation,
    )
    if expert_affinities is None:
        return output, hidden_states_grad, gate_up_grad, down_grad
    return output, hidden_states_grad, affinity_grad, gate_up_grad, down_grad


def _forward_backward_ref(
    hidden_states,
    gate_up_proj_weight,
    down_proj_weight,
    output_hidden_states_grad,
    packed_valid_token_count,
    packed_active_block_count,
    packed_block_expert,
    packed_block_row_start,
    activation_type,
    skip_gate_proj,
    block_size,
    use_block_tables,
    fp32_accumulation,
    expert_affinities=None,
):
    del activation_type, use_block_tables, fp32_accumulation
    tables = (packed_valid_token_count, packed_active_block_count, packed_block_expert, packed_block_row_start)
    output, _, _ = _forward_ref_impl(
        hidden_states, expert_affinities, gate_up_proj_weight, down_proj_weight, *tables, skip_gate_proj, block_size
    )
    grads = _backward_ref_impl(
        hidden_states,
        expert_affinities,
        gate_up_proj_weight,
        down_proj_weight,
        output_hidden_states_grad,
        *tables,
        skip_gate_proj,
    )
    result = {"output": output, "hidden_states_grad": grads["hidden_states_grad"]}
    if expert_affinities is not None:
        result["expert_affinities_masked_grad"] = grads["expert_affinities_masked_grad"]
    result["gate_up_proj_weight_grad"] = grads["gate_up_proj_weight_grad"]
    result["down_proj_weight_grad"] = grads["down_proj_weight_grad"]
    return result


def _dump(name, actual, mask):
    """Save an output and its compared mask under $NKILIB_PACKED_GEN_DUMP_DIR/<test>/."""
    root = os.environ.get(_DUMP_ENV)
    if not root:
        return
    test = os.environ.get("PYTEST_CURRENT_TEST", "unknown").rsplit(" ", 1)[0]
    test = re.sub(r"[^A-Za-z0-9_.\-\[\]]+", "_", test.split("::", 1)[-1])
    directory = os.path.join(root, test)
    os.makedirs(directory, exist_ok=True)
    np.save(os.path.join(directory, f"{name}.npy"), actual)
    np.save(os.path.join(directory, f"{name}.mask.npy"), mask)


class _MaskedTensorValidator(CustomValidator):
    """Compare the elements selected by a boolean mask."""

    def __init__(self, logfile=None, *, name, expected, mask, rtol, atol):
        super().__init__(logfile)
        self.name = name
        self.expected = expected
        self.mask = mask
        self.rtol = rtol
        self.atol = atol

    def validate(self, inference_output: np.ndarray) -> bool:
        actual = np.frombuffer(inference_output.tobytes(), dtype=self.expected.dtype).reshape(self.expected.shape)
        _dump(self.name, actual, self.mask)
        actual_selected = actual[self.mask].astype(np.float32)
        expected_selected = self.expected[self.mask].astype(np.float32)
        close = np.isclose(actual_selected, expected_selected, rtol=self.rtol, atol=self.atol, equal_nan=False)
        passed = bool(np.all(close))
        if not passed:
            bad = np.argwhere(self.mask)[~close]
            error = np.abs(actual_selected - expected_selected)
            self._print_with_log(
                f"packed BWMM generality mismatch in {self.name}: {int((~close).sum())} of {close.size} elements, "
                f"max_abs_error={float(np.nanmax(error)) if error.size else 0.0}, atol={self.atol}, "
                f"first bad index={bad[0].tolist()}, last bad index={bad[-1].tolist()}"
            )
        return passed


def _masked_validator(*, name, expected, mask, rtol, atol) -> type[CustomValidator]:
    class MaskedTensorValidator(_MaskedTensorValidator):
        def __init__(self, logfile=None):
            super().__init__(logfile, name=name, expected=expected, mask=mask, rtol=rtol, atol=atol)

    return MaskedTensorValidator


def _masks(layout, hidden, intermediate, skip_gate_proj):
    """Masks of the defined elements of each output: the valid rows of the active blocks."""
    capacity, block_size = layout["capacity"], layout["block_size"]
    rows = np.zeros((capacity, 1), dtype=bool)
    gate_up = np.zeros((layout["num_blocks"], 2, intermediate, block_size), dtype=bool)
    down = np.zeros((layout["num_blocks"], block_size, hidden), dtype=bool)
    for block in range(int(layout["packed_active_block_count"][0, 0])):
        valid = int(layout["packed_valid_token_count"][block, 0])
        start = int(layout["packed_block_row_start"][block, 0])
        rows[start : start + valid] = True
        gate_up[block, 0 if not skip_gate_proj else 1 :, :, :valid] = True
        down[block, :valid] = True
    return {
        "output": np.broadcast_to(rows, (capacity, hidden)),
        "hidden_states_grad": np.broadcast_to(rows, (capacity, hidden)),
        "expert_affinities_masked_grad": rows,
        "gate_up_activations_T": gate_up,
        "down_activations": down,
    }


def _comparator(layout, hidden, intermediate, skip_gate_proj):
    masks = _masks(layout, hidden, intermediate, skip_gate_proj)

    def comparator(golden, output_tensors):
        validators = {}
        for name, output_tensor in output_tensors.items():
            expected = np.asarray(golden[name]).astype(output_tensor.dtype)
            mask = masks.get(name, np.ones(expected.shape, dtype=bool))
            # Absolute tolerance relative to the tensor's scale.
            scale = float(np.max(np.abs(expected[mask].astype(np.float32)), initial=0.0))
            validators[name] = CustomValidatorWithOutputTensorData(
                validator=_masked_validator(
                    name=name, expected=expected, mask=mask, rtol=2e-2, atol=max(1e-2 * scale, 1e-6)
                ),
                output_ndarray=output_tensor,
            )
        return validators

    return comparator


def _inputs(shape, counts, tables, block_size, mlp, affinities, fp32_acc, weight_dtype=_BF16):
    """Layout and forward inputs; rows past the last valid row are NaN."""
    hidden, intermediate = _SHAPES[shape]
    layout = _layout(counts, block_size) if tables else _one_expert_layout(counts[0], block_size)
    capacity = layout["capacity"]
    num_experts = len(counts)
    rng = np.random.default_rng(1000 + hidden + intermediate + num_experts)
    hidden_states = rng.uniform(-1.0, 1.0, (capacity, hidden)).astype(_BF16)
    hidden_states[layout["total"] :] = np.nan
    gate_up = rng.uniform(-1.0, 1.0, (num_experts, hidden, 2, intermediate)) / np.sqrt(hidden)
    down = rng.uniform(-1.0, 1.0, (num_experts, intermediate, hidden)) / np.sqrt(intermediate)
    activation_type, skip_gate_proj = mlp
    inputs = {
        "hidden_states": hidden_states,
        "gate_up_proj_weight": gate_up.astype(_BF16).astype(weight_dtype),
        "down_proj_weight": down.astype(_BF16).astype(weight_dtype),
        "packed_valid_token_count": layout["packed_valid_token_count"],
        "packed_active_block_count": layout["packed_active_block_count"],
        "packed_block_expert": layout["packed_block_expert"],
        "packed_block_row_start": layout["packed_block_row_start"],
        "activation_type": activation_type,
        "skip_gate_proj": skip_gate_proj,
        "block_size": block_size,
        "use_block_tables": tables,
        "fp32_accumulation": fp32_acc,
    }
    if affinities:
        expert_affinities = rng.uniform(0.0, 1.0, (capacity, 1)).astype(_BF16)
        expert_affinities[layout["total"] :] = np.nan
        inputs["expert_affinities"] = expert_affinities
    return layout, inputs


def _output_grad(layout, hidden):
    rng = np.random.default_rng(43 + hidden)
    output_grad = rng.uniform(-1.0, 1.0, (layout["capacity"], hidden)).astype(_BF16)
    output_grad[layout["total"] :] = np.nan
    return output_grad


def _run(test_manager, platform_target, lnc, kernel, reference, inputs, outputs, comparator):
    framework = UnitTestFramework(
        test_manager=test_manager,
        kernel_entry=kernel,
        torch_ref=torch_ref_wrapper(reference),
        kernel_input_generator=lambda test_config: inputs,
        output_tensor_descriptor=lambda kernel_input: outputs,
    )
    framework.run_test(
        test_config=None,
        compiler_args=CompilerArgs(logical_nc_config=lnc, platform_target=platform_target),
        custom_comparator=comparator,
    )


def _run_backward(
    test_manager, platform_target, shape, counts, tables, block_size, mlp, affinities, lnc, fp32_acc, weight_dtype=_BF16
):
    hidden, intermediate = _SHAPES[shape]
    layout, inputs = _inputs(shape, counts, tables, block_size, mlp, affinities, fp32_acc, weight_dtype)
    checkpoint = torch_ref_wrapper(_forward_ref)(
        **{**inputs, "expert_affinities": inputs.get("expert_affinities", np.ones((layout["capacity"], 1), _BF16))}
    )
    gate_up_ckpt = np.asarray(checkpoint["gate_up_activations_T"]).astype(_BF16)
    down_ckpt = np.asarray(checkpoint["down_activations"]).astype(_BF16)
    # Poison the checkpoint columns past each block's valid rows.
    for block in range(layout["num_blocks"]):
        valid = int(layout["packed_valid_token_count"][block, 0])
        gate_up_ckpt[block, :, :, valid:] = np.nan
        down_ckpt[block, valid:] = np.nan
    inputs["gate_up_proj_act_checkpoint_T"] = gate_up_ckpt
    inputs["output_hidden_states_grad"] = _output_grad(layout, hidden)
    if affinities:
        inputs["down_proj_act_checkpoint"] = down_ckpt
    num_experts = len(counts)
    capacity = layout["capacity"]
    outputs = {"hidden_states_grad": np.zeros((capacity, hidden), dtype=_BF16)}
    if affinities:
        outputs["expert_affinities_masked_grad"] = np.zeros((capacity, 1), dtype=_BF16)
    outputs["gate_up_proj_weight_grad"] = np.zeros((num_experts, hidden, 2, intermediate), dtype=weight_dtype)
    outputs["down_proj_weight_grad"] = np.zeros((num_experts, intermediate, hidden), dtype=weight_dtype)
    _run(
        test_manager,
        platform_target,
        lnc,
        _backward_kernel,
        _backward_ref,
        inputs,
        outputs,
        _comparator(layout, hidden, intermediate, mlp[1]),
    )


def _rejected_inputs(hidden, intermediate, block_size):
    counts = (300,)
    layout = _one_expert_layout(counts[0], max(block_size, 256))
    capacity = layout["capacity"]
    num_blocks = capacity // block_size
    zeros = lambda shape: np.zeros(shape, dtype=_BF16)  # noqa: E731
    return {
        "hidden_states": zeros((capacity, hidden)),
        "gate_up_proj_weight": zeros((1, hidden, 2, intermediate)),
        "down_proj_weight": zeros((1, intermediate, hidden)),
        "packed_valid_token_count": np.zeros((num_blocks, 1), dtype=np.int32),
        "packed_active_block_count": np.ones((1, 1), dtype=np.int32),
        "packed_block_expert": np.zeros((num_blocks, 1), dtype=np.int32),
        "packed_block_row_start": np.zeros((num_blocks, 1), dtype=np.int32),
        "activation_type": ActFnType.SiLU,
        "skip_gate_proj": False,
        "block_size": block_size,
        "use_block_tables": False,
        "fp32_accumulation": True,
        "expert_affinities": zeros((capacity, 1)),
    }, num_blocks


@pytest_test_metadata(name="Packed BWMM generality")
@pytest_marks(["moe", "blockwise_mm", "packed", "lnc2"])
@_TRN3_ONLY
class TestPackedBwmmGenerality:
    """Packed forward and backward at other models' per-rank shapes."""

    @pytest.mark.parametrize("shape, counts, tables, block_size, mlp, affinities, lnc, fp32_acc", _FORWARD_CASES)
    def test_bwmm_packed_generality_forward(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        shape,
        counts,
        tables,
        block_size,
        mlp,
        affinities,
        lnc,
        fp32_acc,
    ):
        hidden, intermediate = _SHAPES[shape]
        layout, inputs = _inputs(shape, counts, tables, block_size, mlp, affinities, fp32_acc)
        capacity, num_blocks = layout["capacity"], layout["num_blocks"]
        outputs = {
            "output": np.zeros((capacity, hidden), dtype=_BF16),
            "gate_up_activations_T": np.zeros((num_blocks, 2, intermediate, block_size), dtype=_BF16),
        }
        if affinities:
            outputs["down_activations"] = np.zeros((num_blocks, block_size, hidden), dtype=_BF16)
        _run(
            test_manager,
            platform_target,
            lnc,
            _forward_kernel,
            _forward_ref,
            inputs,
            outputs,
            _comparator(layout, hidden, intermediate, mlp[1]),
        )

    @pytest.mark.parametrize(
        "shape, counts, tables, block_size, mlp, affinities, lnc, fp32_acc", _FORWARD_BACKWARD_CASES
    )
    def test_bwmm_packed_generality_forward_backward(
        self,
        request: pytest.FixtureRequest,
        test_manager: Orchestrator,
        platform_target: Platforms,
        shape,
        counts,
        tables,
        block_size,
        mlp,
        affinities,
        lnc,
        fp32_acc,
    ):
        hidden, intermediate = _SHAPES[shape]
        layout, inputs = _inputs(shape, counts, tables, block_size, mlp, affinities, fp32_acc)
        inputs["output_hidden_states_grad"] = _output_grad(layout, hidden)
        capacity, num_experts = layout["capacity"], len(counts)
        outputs = {
            "output": np.zeros((capacity, hidden), dtype=_BF16),
            "hidden_states_grad": np.zeros((capacity, hidden), dtype=_BF16),
        }
        if affinities:
            outputs["expert_affinities_masked_grad"] = np.zeros((capacity, 1), dtype=_BF16)
        outputs["gate_up_proj_weight_grad"] = np.zeros((num_experts, hidden, 2, intermediate), dtype=_BF16)
        outputs["down_proj_weight_grad"] = np.zeros((num_experts, intermediate, hidden), dtype=_BF16)
        run_allowing_compiler_schedule_failure(
            request,
            lambda: _run(
                test_manager,
                platform_target,
                lnc,
                _forward_backward_kernel,
                _forward_backward_ref,
                inputs,
                outputs,
                _comparator(layout, hidden, intermediate, mlp[1]),
            ),
        )

    @pytest.mark.parametrize("shape, counts, tables, block_size, mlp, affinities, lnc, fp32_acc", _BACKWARD_CASES)
    def test_bwmm_packed_generality_backward(
        self,
        request: pytest.FixtureRequest,
        test_manager: Orchestrator,
        platform_target: Platforms,
        shape,
        counts,
        tables,
        block_size,
        mlp,
        affinities,
        lnc,
        fp32_acc,
    ):
        run_allowing_compiler_schedule_failure(
            request,
            lambda: _run_backward(
                test_manager, platform_target, shape, counts, tables, block_size, mlp, affinities, lnc, fp32_acc
            ),
        )

    @pytest.mark.parametrize(
        "shape, counts, tables, block_size, mlp, affinities, lnc, fp32_acc", _BACKWARD_FP32_WEIGHT_CASES
    )
    def test_bwmm_packed_generality_backward_fp32_weights(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        shape,
        counts,
        tables,
        block_size,
        mlp,
        affinities,
        lnc,
        fp32_acc,
    ):
        _run_backward(
            test_manager,
            platform_target,
            shape,
            counts,
            tables,
            block_size,
            mlp,
            affinities,
            lnc,
            fp32_acc,
            weight_dtype=np.float32,
        )

    @pytest.mark.parametrize("hidden, intermediate, block_size, message", _FORWARD_REJECTED)
    def test_bwmm_packed_generality_forward_rejects(
        self, test_manager: Orchestrator, platform_target: Platforms, hidden, intermediate, block_size, message
    ):
        inputs, num_blocks = _rejected_inputs(hidden, intermediate, block_size)
        capacity = inputs["hidden_states"].shape[0]
        outputs = {
            "output": np.zeros((capacity, hidden), dtype=_BF16),
            "gate_up_activations_T": np.zeros((num_blocks, 2, intermediate, block_size), dtype=_BF16),
            "down_activations": np.zeros((num_blocks, block_size, hidden), dtype=_BF16),
        }
        with pytest.raises(Exception, match=re.escape(message)):
            _run(test_manager, platform_target, 2, _forward_kernel, _forward_ref, inputs, outputs, None)

    @pytest.mark.parametrize("hidden, intermediate, block_size, message", _BACKWARD_REJECTED)
    def test_bwmm_packed_generality_backward_rejects(
        self, test_manager: Orchestrator, platform_target: Platforms, hidden, intermediate, block_size, message
    ):
        inputs, num_blocks = _rejected_inputs(hidden, intermediate, block_size)
        capacity = inputs["hidden_states"].shape[0]
        inputs["gate_up_proj_act_checkpoint_T"] = np.zeros((num_blocks, 2, intermediate, block_size), dtype=_BF16)
        inputs["down_proj_act_checkpoint"] = np.zeros((num_blocks, block_size, hidden), dtype=_BF16)
        inputs["output_hidden_states_grad"] = np.zeros((capacity, hidden), dtype=_BF16)
        outputs = {
            "hidden_states_grad": np.zeros((capacity, hidden), dtype=_BF16),
            "expert_affinities_masked_grad": np.zeros((capacity, 1), dtype=_BF16),
            "gate_up_proj_weight_grad": np.zeros((1, hidden, 2, intermediate), dtype=_BF16),
            "down_proj_weight_grad": np.zeros((1, intermediate, hidden), dtype=_BF16),
        }
        with pytest.raises(Exception, match=re.escape(message)):
            _run(test_manager, platform_target, 2, _backward_kernel, _backward_ref, inputs, outputs, None)

    @pytest.mark.parametrize("backward", (False, True), ids=("forward", "backward"))
    def test_bwmm_packed_generality_rejects_capacity_below_block(
        self, test_manager: Orchestrator, platform_target: Platforms, backward
    ):
        """With block tables, a capacity below one block is rejected at trace time."""
        hidden, intermediate, block_size, capacity = 1024, 256, 256, 128
        inputs, num_blocks = _rejected_inputs(hidden, intermediate, block_size)
        inputs["hidden_states"] = inputs["hidden_states"][:capacity]
        inputs["expert_affinities"] = inputs["expert_affinities"][:capacity]
        inputs["use_block_tables"] = True
        message = f"Packed capacity T={capacity} must hold at least one block of {block_size} rows"
        if backward:
            inputs["gate_up_proj_act_checkpoint_T"] = np.zeros((num_blocks, 2, intermediate, block_size), dtype=_BF16)
            inputs["down_proj_act_checkpoint"] = np.zeros((num_blocks, block_size, hidden), dtype=_BF16)
            inputs["output_hidden_states_grad"] = np.zeros((capacity, hidden), dtype=_BF16)
            outputs = {
                "hidden_states_grad": np.zeros((capacity, hidden), dtype=_BF16),
                "expert_affinities_masked_grad": np.zeros((capacity, 1), dtype=_BF16),
                "gate_up_proj_weight_grad": np.zeros((1, hidden, 2, intermediate), dtype=_BF16),
                "down_proj_weight_grad": np.zeros((1, intermediate, hidden), dtype=_BF16),
            }
            kernel, reference = _backward_kernel, _backward_ref
        else:
            outputs = {
                "output": np.zeros((capacity, hidden), dtype=_BF16),
                "gate_up_activations_T": np.zeros((num_blocks, 2, intermediate, block_size), dtype=_BF16),
                "down_activations": np.zeros((num_blocks, block_size, hidden), dtype=_BF16),
            }
            kernel, reference = _forward_kernel, _forward_ref
        with pytest.raises(Exception, match=re.escape(message)):
            _run(test_manager, platform_target, 2, kernel, reference, inputs, outputs, None)
