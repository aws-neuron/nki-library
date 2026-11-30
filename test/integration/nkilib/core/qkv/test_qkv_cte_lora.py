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

"""LoRA on the qkv_cte kernel (prefill), through the qkv dispatcher.

A prefill call is one request: every token uses adapter_ids[0], whose X @ {q,k,v}_A @ qkv_B delta is added
at the q/k/v columns before RoPE. The LoRA weights are scaled so the delta is a large fraction of the
output, and each test asserts that, so a wrong or dropped delta fails the comparison.
"""

from typing import Optional

import nki
import nki.language as nl
import numpy as np
import pytest
from nkilib_src.nkilib.core.qkv.qkv import qkv
from nkilib_src.nkilib.core.qkv.qkv_torch import qkv_torch_ref
from nkilib_src.nkilib.core.utils.common_types import NormType, QKVOutputLayout

from test.integration.nkilib.utils.tensor_generators import static_cast
from test.utils.common_dataclasses import CompilerArgs, Platforms
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

LORA_SCALE = 0.08
MIN_DELTA_FRACTION = 0.1
ADAPTER = 1


@nki.jit
def qkv_cte_lora_wrapper(
    input: nl.NkiTensor,
    fused_qkv_weights: nl.NkiTensor,
    cos_cache: Optional[nl.NkiTensor],
    sin_cache: Optional[nl.NkiTensor],
    d_head: int,
    num_q_heads: int,
    num_kv_heads: int,
    fused_rope: bool,
    load_input_with_DMA_transpose: bool,
    lora_q_A: Optional[nl.NkiTensor] = None,
    lora_k_A: Optional[nl.NkiTensor] = None,
    lora_v_A: Optional[nl.NkiTensor] = None,
    lora_qkv_B: Optional[nl.NkiTensor] = None,
    adapter_ids: Optional[nl.NkiTensor] = None,
) -> nl.NkiTensor:
    """Run the qkv dispatcher on a prefill-length input, which takes the qkv_cte path."""
    return qkv(
        input=input,
        fused_qkv_weights=fused_qkv_weights,
        output_layout=QKVOutputLayout.BSD,
        fused_norm_type=NormType.NO_NORM,
        fused_rope=fused_rope,
        cos_cache=cos_cache,
        sin_cache=sin_cache,
        d_head=d_head,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        load_input_with_DMA_transpose=load_input_with_DMA_transpose,
        lora_q_A=lora_q_A,
        lora_k_A=lora_k_A,
        lora_v_A=lora_v_A,
        lora_qkv_B=lora_qkv_B,
        adapter_ids=adapter_ids,
    )


def qkv_cte_lora_wrapper_ref(
    input,
    fused_qkv_weights,
    cos_cache,
    sin_cache,
    d_head,
    num_q_heads,
    num_kv_heads,
    fused_rope,
    load_input_with_DMA_transpose,
    lora_q_A=None,
    lora_k_A=None,
    lora_v_A=None,
    lora_qkv_B=None,
    adapter_ids=None,
):
    """Torch ref matching qkv_cte_lora_wrapper."""
    return qkv_torch_ref(
        input=input,
        fused_qkv_weights=fused_qkv_weights,
        output_layout=QKVOutputLayout.BSD,
        fused_norm_type=NormType.NO_NORM,
        fused_rope=fused_rope,
        cos_cache=cos_cache,
        sin_cache=sin_cache,
        d_head=d_head,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        load_input_with_DMA_transpose=load_input_with_DMA_transpose,
        lora_q_A=lora_q_A,
        lora_k_A=lora_k_A,
        lora_v_A=lora_v_A,
        lora_qkv_B=lora_qkv_B,
        adapter_ids=adapter_ids,
    )


def _build_inputs(batch, seqlen, hidden, n_q_heads, n_kv_heads, d_head, num_slots, rank, fused_rope, dma_transpose):
    """Random bf16 inputs; slot 0 is the all-zero base adapter and every token uses ADAPTER."""
    rng = np.random.default_rng(42)
    I = (n_q_heads + 2 * n_kv_heads) * d_head

    def bf16(x):
        return static_cast(np.asarray(x, dtype=np.float32), nl.bfloat16)

    def lora(shape):
        t = rng.standard_normal(shape).astype(np.float32) * LORA_SCALE
        t[0] = 0.0
        return bf16(t)

    angles = rng.uniform(0, 2 * np.pi, (batch, seqlen, d_head))
    return {
        "input": bf16(rng.standard_normal((batch, seqlen, hidden)) * 3.0),
        "fused_qkv_weights": bf16(rng.standard_normal((hidden, I)) / np.sqrt(hidden)),
        "cos_cache": bf16(np.cos(angles)) if fused_rope else None,
        "sin_cache": bf16(np.sin(angles)) if fused_rope else None,
        "d_head": d_head,
        "num_q_heads": n_q_heads,
        "num_kv_heads": n_kv_heads,
        "fused_rope": fused_rope,
        "load_input_with_DMA_transpose": dma_transpose,
        "lora_q_A": lora((num_slots, hidden, rank)),
        "lora_k_A": lora((num_slots, hidden, rank)),
        "lora_v_A": lora((num_slots, hidden, rank)),
        "lora_qkv_B": lora((num_slots, rank, I)),
        "adapter_ids": np.full((batch * seqlen, 1), ADAPTER, dtype=np.int32),
    }


def _ref_out(kernel_input):
    return torch_ref_wrapper(qkv_cte_lora_wrapper_ref)(**kernel_input)["out"].astype(np.float32)


def _assert_delta_is_significant(kernel_input):
    """Guard against a weak test: the LoRA delta must be a sizeable part of the golden output."""
    with_lora = _ref_out(kernel_input)
    lora_keys = ("lora_q_A", "lora_k_A", "lora_v_A", "lora_qkv_B", "adapter_ids")
    without_lora = _ref_out({**kernel_input, **dict.fromkeys(lora_keys)})
    fraction = np.linalg.norm(with_lora - without_lora) / np.linalg.norm(with_lora)
    assert fraction > MIN_DELTA_FRACTION, f"LoRA delta is only {fraction:.3f} of the output"  # noqa: S101


# batch, seqlen, hidden, n_q_heads, n_kv_heads, d_head, num_slots, rank, fused_rope, dma_transpose
LORA_CONFIGS = [
    # Llama-3.1-8B per rank at TP=32: one q and one kv head, rank 64, both input-transpose paths.
    [1, 512, 4096, 1, 1, 128, 4, 64, True, True],
    [1, 512, 4096, 1, 1, 128, 4, 64, True, False],
    # Rank 256: two rank tiles, and the concatenated A spans two 512-column matmul chunks.
    [1, 256, 4096, 1, 1, 128, 3, 256, True, True],
    # Rank 160 splits into a 128-row tile and a remainder; several heads, no RoPE.
    [1, 256, 2048, 2, 1, 128, 3, 160, False, True],
    # Batch 2, a partial last S tile, several q and kv heads.
    [2, 200, 1024, 4, 2, 64, 3, 16, False, False],
]

# Fast cells: one per input-transpose path and the multi-chunk rank, at both LNC degrees between them.
_FAST_CELLS = {
    "1-512-4096-1-1-128-4-64-True-True-2",
    "1-512-4096-1-1-128-4-64-True-False-1",
    "1-256-4096-1-1-128-3-256-True-True-1",
    "2-200-1024-4-2-64-3-16-False-False-2",
}


def _cells(configs: list[list]) -> list:
    """Each config at lnc 1 and 2, fast-marked when its id is in _FAST_CELLS."""
    params = []
    for config in configs:
        for lnc in (1, 2):
            cell_id = "-".join(map(str, (*config, lnc)))
            fast = cell_id in _FAST_CELLS
            params.append(pytest.param(*config, lnc, marks=pytest.mark.fast) if fast else pytest.param(*config, lnc))
    return params


@pytest.mark.platforms(exclude=[Platforms.TRN1])
@pytest.mark.parametrize(
    "batch, seqlen, hidden, n_q_heads, n_kv_heads, d_head, num_slots, rank, fused_rope, dma_transpose, lnc",
    _cells(LORA_CONFIGS),
)
def test_qkv_cte_lora(
    test_manager: Orchestrator,
    platform_target: Platforms,
    batch: int,
    seqlen: int,
    hidden: int,
    n_q_heads: int,
    n_kv_heads: int,
    d_head: int,
    num_slots: int,
    rank: int,
    fused_rope: bool,
    dma_transpose: bool,
    lnc: int,
):
    kernel_input = _build_inputs(
        batch, seqlen, hidden, n_q_heads, n_kv_heads, d_head, num_slots, rank, fused_rope, dma_transpose
    )
    _assert_delta_is_significant(kernel_input)
    golden_shape = _ref_out(kernel_input).shape

    framework = UnitTestFramework(
        test_manager=test_manager,
        kernel_entry=qkv_cte_lora_wrapper,
        torch_ref=torch_ref_wrapper(qkv_cte_lora_wrapper_ref),
        kernel_input_generator=lambda test_config: kernel_input,
        output_tensor_descriptor=lambda ki: {"out": np.zeros(golden_shape, dtype=nl.bfloat16)},
    )
    framework.run_test(
        test_config=None,
        compiler_args=CompilerArgs(logical_nc_config=lnc, platform_target=platform_target),
        rtol=2e-2,
        atol=2e-2,
    )
