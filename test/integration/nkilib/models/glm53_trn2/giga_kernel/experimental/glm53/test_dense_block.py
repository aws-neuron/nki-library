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

"""Correctness and exact-shape tests for the Trn2/LNC2 GLM5.3 dense layer."""

import ml_dtypes
import numpy as np
import pytest
from nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.dense_block import (
    T_SHARDS,
    TP_SIZE,
    WORLD_RANKS,
    glm53_dense_decode_layer_tp_bf16_trn2_kernel,
)
from nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.dense_block_torch import (
    dense_mlp_local_bf16_cpu,
    glm53_dense_decode_layer_tp_bf16_trn2_torch_ref,
)

from test.integration.nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.dense_block_probes import (
    glm53_dense_mlp_local_bf16_trn2_kernel,
    glm53_dense_tp8_all_gather_probe_bf16_trn2_kernel,
    glm53_dense_tp8_reduce_scatter_probe_bf16_trn2_kernel,
)
from test.integration.nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.dense_block_probes_torch import (
    glm53_dense_mlp_local_bf16_trn2_torch_ref,
    glm53_dense_tp8_all_gather_probe_bf16_trn2_torch_ref,
    glm53_dense_tp8_reduce_scatter_probe_bf16_trn2_torch_ref,
)
from test.integration.nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.test_dense_block_utils import (
    DenseDecodeTestConfig,
    build_all_gather_probe_inputs,
    build_dense_decode_inputs,
    build_exact_local_compile_inputs,
    build_exact_production_compile_inputs,
    build_local_inputs,
    build_reduce_scatter_probe_inputs,
    contiguous_tp8_groups,
    global_token_rows,
)
from test.utils.common_dataclasses import CompilerArgs, Platforms
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_collective_framework import CollectiveUnitTestFramework
from test.utils.unit_test_framework import UnitTestFramework

_NON_TRN2 = list(set(Platforms) - {Platforms.TRN2})


def _local_output_tensors(kernel_input: dict) -> dict:
    return {"out": np.zeros_like(kernel_input["hidden"])}


@pytest.mark.parametrize("t_shard", T_SHARDS)
def test_exact_tp8_rank_mapping(t_shard: int):
    """The world's TP8 groups each gather 8 * t_shard contiguous token rows."""
    groups = contiguous_tp8_groups(WORLD_RANKS)
    assert groups == [list(range(start, start + TP_SIZE)) for start in range(0, WORLD_RANKS, TP_SIZE)]
    assert len(groups) == WORLD_RANKS // TP_SIZE
    for group in groups:
        first_row = global_token_rows(group[0], t_shard)[0]
        final_row = global_token_rows(group[-1], t_shard)[1]
        assert final_row - first_row == TP_SIZE * t_shard


def test_cpu_reference_has_explicit_bf16_staging_and_norm_semantics():
    """Check the standalone CPU oracle against the same staged expression."""
    inputs = build_local_inputs(hidden=256, intermediate=64, tokens=4, seed=7)
    actual = dense_mlp_local_bf16_cpu(**inputs).astype(np.float32)

    x = np.asarray(inputs["hidden"], dtype=np.float32)
    gamma = np.asarray(inputs["gamma"], dtype=np.float32)
    inv_rms = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + inputs["eps"])
    normed = (x * inv_rms * gamma).astype(ml_dtypes.bfloat16).astype(np.float32)
    gate = normed @ np.asarray(inputs["gate_weights"], dtype=np.float32)
    up = normed @ np.asarray(inputs["up_weights"], dtype=np.float32)
    intermediate = (gate / (1.0 + np.exp(-gate)) * up).astype(ml_dtypes.bfloat16).astype(np.float32)
    expected = (
        (intermediate @ np.asarray(inputs["down_weights"], dtype=np.float32))
        .astype(ml_dtypes.bfloat16)
        .astype(np.float32)
    )

    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=2**-7)


@pytest.mark.platforms(exclude=_NON_TRN2)
class TestGlm53DenseDecodeLayerTpBf16Trn2:
    """Exercise local LNC2 assembly, TP8 collectives, and production tracing."""

    @pytest.mark.fast
    def test_rank_local_lnc2_mlp_matches_cpu(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
    ):
        UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=glm53_dense_mlp_local_bf16_trn2_kernel,
            torch_ref=glm53_dense_mlp_local_bf16_trn2_torch_ref,
            kernel_input_generator=lambda _: build_local_inputs(),
            output_tensor_descriptor=_local_output_tensors,
        ).run_test(
            test_config=None,
            compiler_args=CompilerArgs(
                logical_nc_config=2,
                platform_target=platform_target,
            ),
            rtol=2e-2,
            atol=2e-2,
        )

    @pytest.mark.compile_only
    def test_exact_h6144_i1536_rank_local_mlp_compiles_lnc2(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
    ):
        UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=glm53_dense_mlp_local_bf16_trn2_kernel,
            kernel_input_generator=build_exact_local_compile_inputs,
            trace_only=True,
        ).run_test(
            test_config=None,
            compiler_args=CompilerArgs(
                logical_nc_config=2,
                platform_target=platform_target,
            ),
        )

    @pytest.mark.high_rank
    @pytest.mark.parametrize("t_shard", T_SHARDS)
    def test_exact_width_tp8_collective_and_residual_matches_cpu(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        t_shard: int,
    ):
        cfg = DenseDecodeTestConfig(ranks=TP_SIZE, t_shard=t_shard)
        CollectiveUnitTestFramework(
            test_manager=test_manager,
            kernel_entry=glm53_dense_decode_layer_tp_bf16_trn2_kernel,
            torch_ref=glm53_dense_decode_layer_tp_bf16_trn2_torch_ref,
            per_rank_input_generator=lambda rank_id: build_dense_decode_inputs(cfg, rank_id),
            collective_ranks=cfg.ranks,
        ).run_test(
            test_config=None,
            compiler_args=CompilerArgs(
                logical_nc_config=2,
                platform_target=platform_target,
            ),
            output_keys=["out"],
            rtol=5e-2,
            atol=5e-2,
        )

    @pytest.mark.high_rank
    def test_exact_width_tp8_program0_all_gather_publishes_full_hidden(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
    ):
        """Prove each program gets all 8T rows and the two jointly publish all columns."""
        cfg = DenseDecodeTestConfig(ranks=TP_SIZE)
        CollectiveUnitTestFramework(
            test_manager=test_manager,
            kernel_entry=glm53_dense_tp8_all_gather_probe_bf16_trn2_kernel,
            torch_ref=glm53_dense_tp8_all_gather_probe_bf16_trn2_torch_ref,
            per_rank_input_generator=lambda rank_id: build_all_gather_probe_inputs(cfg, rank_id),
            collective_ranks=cfg.ranks,
        ).run_test(
            test_config=None,
            compiler_args=CompilerArgs(
                logical_nc_config=2,
                platform_target=platform_target,
            ),
            output_keys=["out"],
            rtol=0.0,
            atol=0.0,
        )

    @pytest.mark.high_rank
    def test_exact_width_tp8_program0_reduce_scatter_publishes_full_output(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
    ):
        """Prove each PNC gets the full reduction and jointly publishes it."""
        cfg = DenseDecodeTestConfig(ranks=TP_SIZE)
        CollectiveUnitTestFramework(
            test_manager=test_manager,
            kernel_entry=glm53_dense_tp8_reduce_scatter_probe_bf16_trn2_kernel,
            torch_ref=glm53_dense_tp8_reduce_scatter_probe_bf16_trn2_torch_ref,
            per_rank_input_generator=lambda rank_id: build_reduce_scatter_probe_inputs(cfg, rank_id),
            collective_ranks=cfg.ranks,
        ).run_test(
            test_config=None,
            compiler_args=CompilerArgs(
                logical_nc_config=2,
                platform_target=platform_target,
            ),
            output_keys=["out"],
            rtol=0.0,
            atol=0.0,
        )

    @pytest.mark.compile_only
    @pytest.mark.high_rank
    @pytest.mark.skip_simulation
    @pytest.mark.parametrize("t_shard", T_SHARDS)
    def test_exact_128_rank_tp8_compiles_lnc2(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        t_shard: int,
    ):
        CollectiveUnitTestFramework(
            test_manager=test_manager,
            kernel_entry=glm53_dense_decode_layer_tp_bf16_trn2_kernel,
            torch_ref=glm53_dense_decode_layer_tp_bf16_trn2_torch_ref,
            per_rank_input_generator=lambda rank_id: build_exact_production_compile_inputs(rank_id, t_shard),
            collective_ranks=WORLD_RANKS,
        ).run_test(
            test_config=None,
            compiler_args=CompilerArgs(
                logical_nc_config=2,
                platform_target=platform_target,
            ),
            output_keys=["out"],
            profile_only=True,
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s", "-x"])
