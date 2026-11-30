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

from typing import final

import ml_dtypes
import nki
import nki.isa as nisa
import nki.language as nl
import nkilib.experimental.attention.attention_const_max as kernel_module
import nkilib.experimental.neurotile as nt
import numpy as np
import pytest
from nkilib.core.utils.common_types import AttentionLayout
from nkilib.experimental.attention.attention_const_max_torch import attention_const_max_torch_ref

from test.integration.nkilib.utils.tensor_generators import gaussian_tensor_generator
from test.utils.common_dataclasses import CompilerArgs, InferenceArgs, Platforms
from test.utils.pytest_parametrize import pytest_parametrize
from test.utils.pytest_test_metadata import pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper


def generate_inputs(N, Sq, Sk, d):
    # After RMSNorm, Q and K have std ≈ 1.0.
    # Normalized scores = (Q^T @ K) / sqrt(d) have std = std_q * std_k = 1.0.
    # softmax_max ≈ 4 sigma covers >99.99% of scores.
    gen = gaussian_tensor_generator(std=1.0)
    return {
        "q_hbm": gen(name="q_hbm", shape=(N, d, Sq), dtype=nl.bfloat16),
        "k_hbm": gen(name="k_hbm", shape=(N, d, Sk), dtype=nl.bfloat16),
        "v_hbm": gen(name="v_hbm", shape=(N, Sk, d), dtype=nl.bfloat16),
    }


_SOFTMAX_MAX = 4.0  # 4 sigma of normalized scores (Q,K after RMSNorm, scale=1/sqrt(d))
_LOUD_ROW_STRIDE = 64  # Every 64th query row is amplified in the loud-rows cases
_LOUD_ROW_GAIN = 1.5  # Gain applied to the loud query rows


@nki.jit
def attention_const_max_core_row_bias_kernel(q_hbm, k_hbm, v_hbm, c_row_hbm, softmax_scale: float):
    """Run attention_const_max_core with a per-row bias on [N, d, Sq] Q and [N, Sq] c_row_hbm.

    Each query block is pre-scaled, and its slice of c_row_hbm is broadcast to all partitions
    with one partition-stride-0 DMA, so every partition holds the same bias row.
    """
    num_heads, head_dim, seq_q = q_hbm.shape
    o_hbm = nl.ndarray((num_heads, seq_q, head_dim), dtype=q_hbm.dtype, buffer=nl.shared_hbm)
    sq_block_limit = kernel_module.max_sq_block_size()
    out_tiles_per_block = sq_block_limit // nl.tile_size.pmax
    for head_idx in range(num_heads):
        q_tiles = nt.tiles(q_hbm[head_idx], tile_size=(nl.tile_size.pmax, sq_block_limit))
        o_tiles = nt.tiles(o_hbm[head_idx], tile_size=(nl.tile_size.pmax, head_dim))
        for q_block_idx in range(q_tiles.shape[1]):
            q_loaded = q_tiles[0, q_block_idx].load()
            q_block = q_loaded.data
            sq_block_size = q_loaded.element_shape[1]
            nisa.tensor_scalar(dst=q_block, data=q_block, op0=nl.multiply, operand0=softmax_scale)
            row_bias = nl.ndarray((nl.tile_size.pmax, sq_block_size), dtype=c_row_hbm.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dst=row_bias,
                src=c_row_hbm[head_idx].ap(
                    pattern=[[0, nl.tile_size.pmax], [1, sq_block_size]], offset=q_block_idx * sq_block_limit
                ),
            )
            o_aug_psums = nt.psum_pool(
                tile_size=(nl.tile_size.pmax, head_dim + 1), element_shape=(sq_block_size, head_dim + 1)
            )
            kernel_module.attention_const_max_core(
                k_stream=kernel_module.KVBlockStream(k_hbm[head_idx], layout=AttentionLayout.HEAD_MAJOR),
                v_stream=kernel_module.KVBlockStream(
                    v_hbm[head_idx], layout=AttentionLayout.SEQ_MAJOR, transpose=False
                ),
                q_block=q_block,
                o_aug_psums=o_aug_psums,
                softmax_max=None,
                row_bias=row_bias,
            )
            for out_tile_idx in range(o_aug_psums.shape[0]):
                o_out = kernel_module._normalize(o_aug_psums[out_tile_idx].data)
                o_tiles[q_block_idx * out_tiles_per_block + out_tile_idx, 0].store(o_out)
    return o_hbm


def _row_bias_torch_ref(q_hbm, k_hbm, v_hbm, c_row_hbm, softmax_scale):
    """Exact attention: the output does not depend on the bias, so c_row_hbm is unused."""
    return attention_const_max_torch_ref(q_hbm, k_hbm, v_hbm, softmax_max=None, softmax_scale=softmax_scale)


def _cauchy_schwarz_row_bias(q, k, softmax_scale):
    """Per-row bound c_i = softmax_scale * ||q_i|| * max_j ||k_j||, [N, Sq] bf16, for [N, d, S] Q and K."""
    q_norm = np.linalg.norm(q.astype(np.float32), axis=1)
    k_max_norm = np.linalg.norm(k.astype(np.float32), axis=1).max(axis=1, keepdims=True)
    return (softmax_scale * q_norm * k_max_norm).astype(ml_dtypes.bfloat16)


@pytest_test_metadata(name="AttentionConstMax")
@final
class TestAttentionConstMax:
    @staticmethod
    def _output_tensors(kernel_input):
        q = kernel_input["q_hbm"]
        d = kernel_input["v_hbm"].shape[2]
        N = q.shape[0]
        Sq = q.shape[1] if kernel_input.get("q_layout") == AttentionLayout.SEQ_MAJOR else q.shape[2]
        return {"out": np.zeros((N, Sq, d), dtype=q.dtype)}

    # fmt: off
    @pytest_parametrize(
        "N, Sq, Sk, d, softmax_max, softmax_scale, q_layout, k_layout",
        [
            # Head-major layouts
            pytest.param(1, 512, 16384, 128, _SOFTMAX_MAX, 0.0884, AttentionLayout.HEAD_MAJOR, AttentionLayout.HEAD_MAJOR, id="512_16k"),
            pytest.param(5, 512, 43008, 128, _SOFTMAX_MAX, 0.0884, AttentionLayout.HEAD_MAJOR, AttentionLayout.HEAD_MAJOR, id="5h_512_42k"),
            pytest.param(5, 675, 43200, 128, _SOFTMAX_MAX, 0.0884, AttentionLayout.HEAD_MAJOR, AttentionLayout.HEAD_MAJOR, id="5h_675_43200"),
            pytest.param(2, 16384, 16384, 128, _SOFTMAX_MAX, 0.0884, AttentionLayout.HEAD_MAJOR, AttentionLayout.HEAD_MAJOR, id="2h_16k_16k"),
            pytest.param(1, 900, 2176, 128, _SOFTMAX_MAX, 0.0884, AttentionLayout.HEAD_MAJOR, AttentionLayout.HEAD_MAJOR, id="partial_blocks"),
            pytest.param(1, 100, 72, 128, _SOFTMAX_MAX, 0.0884, AttentionLayout.HEAD_MAJOR, AttentionLayout.HEAD_MAJOR, id="partial_sk_only"),
            pytest.param(1, 256, 200, 128, _SOFTMAX_MAX, 0.0884, AttentionLayout.HEAD_MAJOR, AttentionLayout.HEAD_MAJOR, id="full_plus_partial_sk"),
            pytest.param(1, 128, 1, 128, _SOFTMAX_MAX, 0.0884, AttentionLayout.HEAD_MAJOR, AttentionLayout.HEAD_MAJOR, id="sk_1_boundary", marks=pytest.mark.fast),
            pytest.param(5, 1, 43200, 128, _SOFTMAX_MAX, 0.0884, AttentionLayout.HEAD_MAJOR, AttentionLayout.HEAD_MAJOR, id="5h_tkg_sq1"),
            # Sequence-major layouts — Sq=675 (not 128-aligned): exercises nc_transpose remainder tile path
            pytest.param(5, 675, 43200, 128, _SOFTMAX_MAX, 0.0884, AttentionLayout.SEQ_MAJOR, AttentionLayout.HEAD_MAJOR, id="5h_675_43200_q_seq_major"),
            pytest.param(5, 675, 43200, 128, _SOFTMAX_MAX, 0.0884, AttentionLayout.HEAD_MAJOR, AttentionLayout.SEQ_MAJOR, id="5h_675_43200_k_seq_major"),
            pytest.param(5, 675, 43200, 128, _SOFTMAX_MAX, 0.0884, AttentionLayout.SEQ_MAJOR, AttentionLayout.SEQ_MAJOR, id="5h_675_43200_qk_seq_major"),
            # Sequence-major — Sq=512 (128-aligned): no remainder tile
            pytest.param(1, 512, 16384, 128, _SOFTMAX_MAX, 0.0884, AttentionLayout.SEQ_MAJOR, AttentionLayout.HEAD_MAJOR, id="512_16k_q_seq_major"),
            pytest.param(1, 512, 16384, 128, _SOFTMAX_MAX, 0.0884, AttentionLayout.SEQ_MAJOR, AttentionLayout.SEQ_MAJOR, id="512_16k_qk_seq_major"),
            # Sequence-major — Sq=1 (TKG): single sub-128 tile, both axes
            pytest.param(5, 1, 43200, 128, _SOFTMAX_MAX, 0.0884, AttentionLayout.SEQ_MAJOR, AttentionLayout.SEQ_MAJOR, id="5h_tkg_sq1_qk_seq_major", marks=pytest.mark.fast),
            # Sequence-major — Sq=128 (exact single tile)
            pytest.param(1, 128, 128, 128, _SOFTMAX_MAX, 0.0884, AttentionLayout.SEQ_MAJOR, AttentionLayout.SEQ_MAJOR, id="square_128_qk_seq_major", marks=pytest.mark.fast),
        ],
    )
    # fmt: on
    def test_attention_const_max(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        N,
        Sq,
        Sk,
        d,
        softmax_max,
        softmax_scale,
        q_layout,
        k_layout,
    ):
        def input_generator(test_config):
            inputs = generate_inputs(N, Sq, Sk, d)
            if q_layout == AttentionLayout.SEQ_MAJOR:
                inputs["q_hbm"] = inputs["q_hbm"].transpose(0, 2, 1).copy()
            if k_layout == AttentionLayout.SEQ_MAJOR:
                inputs["k_hbm"] = inputs["k_hbm"].transpose(0, 2, 1).copy()
            inputs["softmax_max"] = softmax_max
            inputs["softmax_scale"] = softmax_scale
            inputs["q_layout"] = q_layout
            inputs["k_layout"] = k_layout
            return inputs

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=kernel_module.attention_const_max,
            torch_ref=torch_ref_wrapper(attention_const_max_torch_ref),
            kernel_input_generator=input_generator,
            output_tensor_descriptor=self._output_tensors,
        )

        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(platform_target=platform_target, logical_nc_config=1),
            inference_args=InferenceArgs(),
            rtol=0.01,
            atol=1e-3,
        )

    @pytest_parametrize(
        "N, Sq, Sk, d, softmax_max, softmax_scale",
        [
            pytest.param(1, 512, 16384, 128, _SOFTMAX_MAX, 0.0884, id="tensor_max_512_16k"),
            pytest.param(
                1, 900, 2176, 128, _SOFTMAX_MAX, 0.0884, id="tensor_max_partial_blocks", marks=pytest.mark.fast
            ),
            pytest.param(5, 1, 43200, 128, _SOFTMAX_MAX, 0.0884, id="tensor_max_tkg_sq1"),
            pytest.param(5, 675, 43200, 128, _SOFTMAX_MAX, 0.0884, id="tensor_max_5h_675_43200"),
        ],
    )
    def test_attention_const_max_tensor(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        N,
        Sq,
        Sk,
        d,
        softmax_max,
        softmax_scale,
    ):
        """softmax_max supplied as a runtime [128, 1] HBM tensor instead of a scalar.

        The tensor holds the same global max replicated across all 128 partitions, so the
        result is identical to passing the scalar — this exercises the DMA-load path in
        _prepare_softmax_max.
        """

        def input_generator(test_config):
            inputs = generate_inputs(N, Sq, Sk, d)
            inputs["softmax_max"] = np.full((128, 1), softmax_max, dtype=np.float32)
            inputs["softmax_scale"] = softmax_scale
            return inputs

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=kernel_module.attention_const_max,
            torch_ref=torch_ref_wrapper(attention_const_max_torch_ref),
            kernel_input_generator=input_generator,
            output_tensor_descriptor=self._output_tensors,
        )

        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(platform_target=platform_target, logical_nc_config=1),
            inference_args=InferenceArgs(),
            rtol=0.01,
            atol=1e-3,
        )

    @pytest_parametrize(
        "N, Sq, Sk, d, softmax_max, softmax_scale",
        [
            pytest.param(
                6,
                512,
                32768,
                128,
                _SOFTMAX_MAX,
                0.0884,
                id="lnc2_6h_512_32k",
                marks=[
                    pytest.mark.fast,
                    pytest.mark.keep_fast(reason="only fast compile of the head-sharded path under LNC2"),
                ],
            ),
            pytest.param(5, 1024, 16384, 128, _SOFTMAX_MAX, 0.0884, id="lnc2_5h_1024_16k"),
            pytest.param(5, 1023, 16384, 128, _SOFTMAX_MAX, 0.0884, id="lnc2_5h_1023_16k_uneven"),
            pytest.param(5, 1350, 10800, 128, _SOFTMAX_MAX, 0.0884, id="lnc2_5h_1350_10800", marks=pytest.mark.fast),
        ],
    )
    def test_attention_const_max_lnc2(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        N,
        Sq,
        Sk,
        d,
        softmax_max,
        softmax_scale,
    ):
        def input_generator(test_config):
            inputs = generate_inputs(N, Sq, Sk, d)
            inputs["softmax_max"] = softmax_max
            inputs["softmax_scale"] = softmax_scale
            return inputs

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=kernel_module.attention_const_max,
            torch_ref=torch_ref_wrapper(attention_const_max_torch_ref),
            kernel_input_generator=input_generator,
            output_tensor_descriptor=self._output_tensors,
        )

        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(platform_target=platform_target, logical_nc_config=2),
            inference_args=InferenceArgs(),
            rtol=0.01,
            atol=1e-3,
        )

    @pytest_parametrize(
        "N, Sq, Sk, d, softmax_max, softmax_scale, std, mean",
        [
            # Higher std — scores have wider range, need larger max
            pytest.param(2, 512, 16384, 128, 10.0, 0.0884, 1.5, 0.0, id="stress_std1.5_max10"),
            pytest.param(2, 512, 16384, 128, 20.0, 0.0884, 2.0, 0.0, id="stress_std2.0_max20"),
            pytest.param(2, 512, 16384, 128, 30.0, 0.0884, 2.5, 0.0, id="stress_std2.5_max30"),
            # Non-zero mean — shifts score distribution
            pytest.param(2, 512, 16384, 128, 8.0, 0.0884, 1.0, 0.3, id="stress_mean0.3_max8"),
            pytest.param(2, 512, 16384, 128, 12.0, 0.0884, 1.2, 0.5, id="stress_mean0.5_std1.2_max12"),
            pytest.param(2, 512, 16384, 128, 15.0, 0.0884, 1.0, 1.0, id="stress_mean1.0_max15"),
            # Large Sk with higher std
            pytest.param(1, 675, 43200, 128, 12.0, 0.0884, 1.5, 0.0, id="stress_o2_std1.5_max12"),
            pytest.param(1, 675, 43200, 128, 20.0, 0.0884, 2.0, 0.0, id="stress_o2_std2.0_max20"),
            # Overly large max (tests epsilon path — many scores underflow)
            pytest.param(2, 512, 4096, 128, 15.0, 0.0884, 1.0, 0.0, id="stress_large_max15_std1"),
            pytest.param(2, 512, 4096, 128, 25.0, 0.0884, 1.0, 0.0, id="stress_large_max25_std1"),
            # Small Sq (TKG-like) with higher std
            pytest.param(5, 1, 16384, 128, 12.0, 0.0884, 1.5, 0.0, id="stress_tkg_std1.5_max12"),
            pytest.param(5, 1, 16384, 128, 20.0, 0.0884, 2.0, 0.2, id="stress_tkg_std2.0_mean0.2_max20"),
            # Combination: high std + mean + large Sk
            pytest.param(2, 512, 32768, 128, 25.0, 0.0884, 2.0, 0.3, id="stress_std2_mean0.3_sk32k_max25"),
        ],
    )
    def test_attention_const_max_stress(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        N,
        Sq,
        Sk,
        d,
        softmax_max,
        softmax_scale,
        std,
        mean,
    ):
        """Stress tests with non-ideal input distributions (higher std, non-zero mean).

        Uses relaxed tolerance (5% rtol) since bf16 precision limits accuracy when the
        score dynamic range is wide.
        """

        def input_generator(test_config):
            gen = gaussian_tensor_generator(std=std, mean=mean)
            inputs = {
                "q_hbm": gen(name="q_hbm", shape=(N, d, Sq), dtype=nl.bfloat16),
                "k_hbm": gen(name="k_hbm", shape=(N, d, Sk), dtype=nl.bfloat16),
                "v_hbm": gen(name="v_hbm", shape=(N, Sk, d), dtype=nl.bfloat16),
            }
            inputs["softmax_max"] = softmax_max
            inputs["softmax_scale"] = softmax_scale
            return inputs

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=kernel_module.attention_const_max,
            torch_ref=torch_ref_wrapper(attention_const_max_torch_ref),
            kernel_input_generator=input_generator,
            output_tensor_descriptor=self._output_tensors,
        )

        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(platform_target=platform_target, logical_nc_config=1),
            inference_args=InferenceArgs(),
            rtol=0.03,
            atol=1e-1,
        )

    @pytest_parametrize(
        "N, Sq, Sk, d, softmax_scale, loud_rows",
        [
            pytest.param(1, 512, 4096, 128, 0.0884, False, id="row_bias_512_4k", marks=pytest.mark.fast),
            pytest.param(2, 900, 2200, 128, 0.0884, False, id="row_bias_2h_900_2200"),
            pytest.param(1, 100, 72, 128, 0.0884, False, id="row_bias_partial_sk_only"),
            pytest.param(2, 1024, 16384, 128, 0.0884, True, id="row_bias_2h_1024_16k_loud_rows"),
        ],
    )
    def test_attention_const_max_core_row_bias(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        N,
        Sq,
        Sk,
        d,
        softmax_scale,
        loud_rows,
    ):
        """attention_const_max_core with a per-row bias instead of a softmax max.

        The bias is the Cauchy-Schwarz bound c_i = softmax_scale * ||q_i|| * max_j ||k_j||, which
        no score exceeds. loud_rows amplifies every 64th query row, so rows sharing a query block
        need biases several nats apart.
        """

        def input_generator(test_config):
            inputs = generate_inputs(N, Sq, Sk, d)
            if loud_rows:
                q = inputs["q_hbm"].astype(np.float32)
                q[:, :, ::_LOUD_ROW_STRIDE] *= _LOUD_ROW_GAIN
                inputs["q_hbm"] = q.astype(inputs["q_hbm"].dtype)
            inputs["c_row_hbm"] = _cauchy_schwarz_row_bias(inputs["q_hbm"], inputs["k_hbm"], softmax_scale)
            inputs["softmax_scale"] = softmax_scale
            return inputs

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=attention_const_max_core_row_bias_kernel,
            torch_ref=torch_ref_wrapper(_row_bias_torch_ref),
            kernel_input_generator=input_generator,
            output_tensor_descriptor=self._output_tensors,
        )

        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(platform_target=platform_target, logical_nc_config=1),
            inference_args=InferenceArgs(),
            rtol=0.01,
            atol=1e-3,
        )
