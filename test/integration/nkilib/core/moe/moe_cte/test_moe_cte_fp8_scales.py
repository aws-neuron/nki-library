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

"""FP8 per-channel weight scales on the block-sharded MoE CTE kernel.

Checks that bwmm_shard_on_block applies gate_up_proj_scale and down_proj_scale: its
output matches the dequantized torch reference with realistic scales, doubling the
down scale doubles the output, and changing the gate/up scale changes it. Malformed
scale inputs, and scales on the experimental non-overlapping-shards kernel, must be
rejected at trace time. These run the kernel directly in the CPU simulator.
"""

from typing import final

import nki.language as nl
import numpy as np
import pytest
from nkilib.core.moe.moe_cte import MoECTEImplementation, moe_cte
from nkilib.core.moe.moe_cte.bwmm_shard_on_block import bwmm_shard_on_block
from nkilib.core.utils.common_types import ActFnType, ExpertAffinityScaleMode, QuantizationType

from test.integration.nkilib.core.moe.moe_cte.test_moe_cte_common import (
    BWMMFunc,
    generate_moe_cte_inputs,
    generate_moe_cte_unified_inputs,
    moe_cte_torch_wrapper,
)
from test.utils.common_dataclasses import Platforms
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.simulation_setup import simulate_kernel
from test.utils.unit_test_framework import torch_ref_wrapper

# The reported shape: 256 tokens, hidden 512, 2 experts, intermediate 128, block 256
TOKENS, HIDDEN, EXPERT, INTERMEDIATE, BLOCK_SIZE, TOP_K = 256, 512, 2, 128, 256, 2
LNC_DEGREE = 2
# Inputs the test harness adds for its own dispatch; the kernel does not take them
HARNESS_ONLY_KEYS = ("bwmm_func", "lnc_degree", "top_k")
# Per-channel dequantization scales of real FP8 checkpoints are small and positive
SCALE_LOW, SCALE_HIGH = 0.0005, 0.002


def _build_inputs(scale_dtype, expert_affinities_scaling_mode: ExpertAffinityScaleMode) -> dict:
    inputs = generate_moe_cte_inputs(
        bwmm_func_enum=BWMMFunc.SHARD_ON_BLOCK,
        tokens=TOKENS,
        hidden=HIDDEN,
        intermediate=INTERMEDIATE,
        expert=EXPERT,
        block_size=BLOCK_SIZE,
        top_k=TOP_K,
        dtype=nl.bfloat16,
        skip=0,
        bias=False,
        training=False,
        quantize=nl.float8_e4m3,
        activation_function=ActFnType.SiLU,
        expert_affinities_scaling_mode=expert_affinities_scaling_mode,
        lnc_degree=LNC_DEGREE,
    )
    np.random.seed(42)
    inputs["gate_up_proj_scale"] = np.random.uniform(SCALE_LOW, SCALE_HIGH, size=(EXPERT, 1, 2 * INTERMEDIATE)).astype(
        scale_dtype
    )
    inputs["down_proj_scale"] = np.random.uniform(SCALE_LOW, SCALE_HIGH, size=(EXPERT, 1, HIDDEN)).astype(scale_dtype)
    return inputs


def _run_kernel(inputs: dict, platform_target: Platforms) -> np.ndarray:
    kernel_input = {k: v for k, v in inputs.items() if k not in HARNESS_ONLY_KEYS}
    output = simulate_kernel(bwmm_shard_on_block, kernel_input, LNC_DEGREE, platform_target)[0]
    # [T+1, 2, H]: slot 0 holds the reduced output, slot 1 is scratch
    return np.asarray(output, dtype=np.float32)[:, 0, :]


def _run_reference(inputs: dict) -> np.ndarray:
    output = torch_ref_wrapper(moe_cte_torch_wrapper)(**inputs)["output"]
    return np.asarray(output, dtype=np.float32)[:, 0, :]


def _relative_error(actual: np.ndarray, expected: np.ndarray) -> float:
    return float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))


@pytest_test_metadata(name="MoE BWMM Shard-on-Block FP8 Scales")
@pytest_marks(["moe", "blockwise_mm", "lnc2", "fp8"])
@pytest.mark.simulation
@pytest.mark.platforms(exclude=[Platforms.TRN1])
@final
class TestMoeShardOnBlockFp8Scales:
    """Direct-simulation checks of FP8 per-channel scale handling in bwmm_shard_on_block."""

    @pytest.mark.parametrize(
        "scale_dtype, expert_affinities_scaling_mode",
        [
            pytest.param(np.float32, ExpertAffinityScaleMode.POST_SCALE, marks=pytest.mark.fast),
            (nl.bfloat16, ExpertAffinityScaleMode.POST_SCALE),
            (np.float32, ExpertAffinityScaleMode.PRE_SCALE),
        ],
    )
    def test_shard_on_block_applies_fp8_scales(
        self, platform_target: Platforms, scale_dtype, expert_affinities_scaling_mode: ExpertAffinityScaleMode
    ):
        inputs = _build_inputs(scale_dtype, expert_affinities_scaling_mode)
        output = _run_kernel(inputs, platform_target)

        error = _relative_error(output, _run_reference(inputs))
        print(f"FP8_SCALES rel L2 error vs dequantized reference: {error:.4%}")
        assert error < 0.01, f"relative L2 error {error:.4%} against the dequantized reference"

        doubled_down = dict(inputs, down_proj_scale=inputs["down_proj_scale"] * 2)
        output_doubled_down = _run_kernel(doubled_down, platform_target)
        assert np.allclose(output_doubled_down, 2 * output, rtol=1e-3, atol=0), (
            f"doubling down_proj_scale did not double the output "
            f"(max abs diff {np.abs(output_doubled_down - 2 * output).max():.3e})"
        )

        tripled_gate_up = dict(inputs, gate_up_proj_scale=inputs["gate_up_proj_scale"] * 3)
        output_tripled_gate_up = _run_kernel(tripled_gate_up, platform_target)
        change = _relative_error(output_tripled_gate_up, output)
        assert change > 0.01, f"tripling gate_up_proj_scale changed the output by only {change:.4%}"

    @pytest.mark.parametrize(
        "scale_overrides, message",
        [
            pytest.param({"down_proj_scale": None}, "down_proj_scale", marks=pytest.mark.fast),
            ({"gate_up_proj_scale": None}, "gate_up_proj_scale"),
            # Per-tensor scales
            (
                {
                    "gate_up_proj_scale": np.ones((EXPERT, 2, 1), dtype=np.float32),
                    "down_proj_scale": np.ones((EXPERT, 1), dtype=np.float32),
                },
                "per-channel",
            ),
            # One scale row shared by all experts
            (
                {
                    "gate_up_proj_scale": np.ones((1, 1, 2 * INTERMEDIATE), dtype=np.float32),
                    "down_proj_scale": np.ones((1, 1, HIDDEN), dtype=np.float32),
                },
                "per-channel",
            ),
        ],
    )
    def test_shard_on_block_rejects_malformed_fp8_scales(
        self, platform_target: Platforms, scale_overrides: dict, message: str
    ):
        inputs = _build_inputs(np.float32, ExpertAffinityScaleMode.POST_SCALE)
        inputs.update(scale_overrides)
        with pytest.raises(AssertionError, match=message):
            _run_kernel(inputs, platform_target)

    def test_non_overlapping_shards_rejects_fp8_scales(self, platform_target: Platforms):
        """moe_cte routes shard_on_block with non_overlapping_shards to the experimental kernel, which rejects scales."""
        inputs = generate_moe_cte_unified_inputs(
            impl=MoECTEImplementation.shard_on_block,
            tokens=1024,
            hidden=HIDDEN,
            intermediate=INTERMEDIATE,
            expert=4,
            block_size=BLOCK_SIZE,
            top_k=TOP_K,
            dtype=nl.bfloat16,
            skip=0,
            bias=False,
            training=False,
            quantize=nl.float8_e4m3,
            activation_function=ActFnType.SiLU,
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            lnc_degree=LNC_DEGREE,
            non_overlapping_shards=True,
            quantization_type=QuantizationType.ROW,
        )
        with pytest.raises(AssertionError, match="not supported"):
            simulate_kernel(moe_cte, inputs, LNC_DEGREE, platform_target)
