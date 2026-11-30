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

"""qkv_cte LoRA at a fused QKV width above 4096.

Above 4096 the projection no longer holds the whole output width in PSUM: it runs the width in
I-groups of banks and evicts each group into the full-width SBUF output. The LoRA delta is added
after that loop, at absolute q/k/v column offsets. So a delta written at a group-relative offset,
or one lost when a later group reuses the banks, shows up here and not in the LoRA tests at
I <= 4096. The prefill path applies one adapter per batch, taken from the first token's id, so
every id here is that one slot.

The LoRA weights are scaled so the delta is a large part of the output, and the test asserts that
before comparing, which keeps a kernel that silently skips the delta from passing.
"""

from typing import Optional

import nki
import nki.language as nl
import numpy as np
import pytest
import torch
from nkilib_src.nkilib.core.qkv.qkv_cte import qkv_cte
from nkilib_src.nkilib.core.qkv.qkv_cte_torch import qkv_cte_torch_ref
from nkilib_src.nkilib.core.utils.common_types import NormType, QKVOutputLayout, QuantizationType

from test.integration.nkilib.utils.tensor_generators import static_cast
from test.utils.common_dataclasses import CompilerArgs, Platforms
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

# Std of the LoRA A/B entries: keeps the delta comparable to the base output at these hidden sizes.
LORA_SCALE = 0.05
# Minimum relative size of the LoRA delta in the golden output.
MIN_DELTA_FRACTION = 0.1
# Slot 0 is the reserved all-zero base adapter; the prefill path reads one adapter per batch, so
# every token routes to ACTIVE_SLOT and a delta taken from the zero slot would fail the comparison.
NUM_SLOTS = 4
ACTIVE_SLOT = 2
RANK = 16


@nki.jit
def qkv_cte_lora_wrapper(
    input: nl.NkiTensor,
    fused_qkv_weights: nl.NkiTensor,
    d_head: int,
    num_q_heads: int,
    num_kv_heads: int,
    use_dma_transpose: bool,
    lora_q_A: Optional[nl.NkiTensor] = None,
    lora_k_A: Optional[nl.NkiTensor] = None,
    lora_v_A: Optional[nl.NkiTensor] = None,
    lora_qkv_B: Optional[nl.NkiTensor] = None,
    adapter_ids: Optional[nl.NkiTensor] = None,
) -> nl.NkiTensor:
    """Run qkv_cte with the kernel-native multi-LoRA inputs, returning [B, S, I] in HBM."""
    return qkv_cte(
        input=input,
        fused_qkv_weights=fused_qkv_weights,
        output_layout=QKVOutputLayout.BSD,
        fused_norm_type=NormType.NO_NORM,
        norm_eps=1e-6,
        d_head=d_head,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        load_input_with_DMA_transpose=use_dma_transpose,
        quantization_type=QuantizationType.NONE,
        lora_q_A=lora_q_A,
        lora_k_A=lora_k_A,
        lora_v_A=lora_v_A,
        lora_qkv_B=lora_qkv_B,
        adapter_ids=adapter_ids,
    )


def qkv_cte_lora_wrapper_ref(
    input,
    fused_qkv_weights,
    d_head,
    num_q_heads,
    num_kv_heads,
    use_dma_transpose,
    lora_q_A=None,
    lora_k_A=None,
    lora_v_A=None,
    lora_qkv_B=None,
    adapter_ids=None,
):
    """The base projection, plus the batch's adapter delta at the q/k/v columns.

    The kernel takes one adapter per prefill batch from the first token's id, then adds
    input @ A_{q,k,v}[a] @ B[a] at the q, k and v columns.
    """
    result = qkv_cte_torch_ref(
        input=input,
        fused_qkv_weights=fused_qkv_weights,
        output_layout=QKVOutputLayout.BSD,
        fused_norm_type=NormType.NO_NORM,
        norm_eps=1e-6,
        d_head=d_head,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        load_input_with_DMA_transpose=use_dma_transpose,
    )
    if lora_q_A is None:
        return result

    out = result["out"]
    batch, seqlen, fused_qkv_dim = out.shape
    q_cols = num_q_heads * d_head
    kv_cols = num_kv_heads * d_head
    as_f32 = lambda t: torch.as_tensor(np.asarray(t)).to(torch.float32)  # noqa: E731
    tokens = as_f32(input).reshape(batch * seqlen, -1)
    slot = int(np.asarray(adapter_ids).reshape(-1)[0])
    a_q, a_k, a_v = as_f32(lora_q_A), as_f32(lora_k_A), as_f32(lora_v_A)
    b_fused = as_f32(lora_qkv_B)

    delta = torch.zeros((batch * seqlen, fused_qkv_dim), dtype=torch.float32)
    for a_mat, start, width in (
        (a_q, 0, q_cols),
        (a_k, q_cols, kv_cols),
        (a_v, q_cols + kv_cols, kv_cols),
    ):
        delta[:, start : start + width] = (tokens @ a_mat[slot]) @ b_fused[slot][:, start : start + width]

    result["out"] = out + delta.reshape(batch, seqlen, fused_qkv_dim).to(out.dtype)
    return result


def _build_inputs(batch, seqlen, hidden, n_q_heads, n_kv_heads, d_head, use_dma_transpose, seed=42):
    """Random bf16 inputs; slot 0 is the all-zero base adapter and every token routes to ACTIVE_SLOT."""
    rng = np.random.default_rng(seed)
    fused_qkv_dim = (n_q_heads + 2 * n_kv_heads) * d_head

    def bf16(x):
        return static_cast(np.asarray(x, dtype=np.float32), nl.bfloat16)

    def lora(shape):
        weights = rng.standard_normal(shape).astype(np.float32) * LORA_SCALE
        weights[0] = 0.0
        return bf16(weights)

    return {
        "input": bf16(rng.standard_normal((batch, seqlen, hidden))),
        "fused_qkv_weights": bf16(rng.standard_normal((hidden, fused_qkv_dim)) / np.sqrt(hidden)),
        "d_head": d_head,
        "num_q_heads": n_q_heads,
        "num_kv_heads": n_kv_heads,
        "use_dma_transpose": use_dma_transpose,
        "lora_q_A": lora((NUM_SLOTS, hidden, RANK)),
        "lora_k_A": lora((NUM_SLOTS, hidden, RANK)),
        "lora_v_A": lora((NUM_SLOTS, hidden, RANK)),
        "lora_qkv_B": lora((NUM_SLOTS, RANK, fused_qkv_dim)),
        "adapter_ids": np.full((batch * seqlen, 1), ACTIVE_SLOT, dtype=np.int32),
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


# batch, seqlen, hidden, n_q_heads, n_kv_heads, d_head, use_dma_transpose, lnc
LORA_I_TILING_CONFIGS = [
    # I = 6144 (12 banks) with chunked weights: 3 S tiles at degree 2, so the short last S block
    # runs the same group width as a full one. PE-transpose input path.
    pytest.param(1, 384, 3072, 40, 4, 128, False, 1, marks=pytest.mark.fast),
    # I = 4608 (9 banks) with prefetched weights: 1 S tile -> groups (8, 1), a partial last group.
    pytest.param(1, 256, 1024, 32, 2, 128, True, 2),
]


@pytest.mark.platforms(exclude=[Platforms.TRN1])
@pytest.mark.parametrize(
    "batch, seqlen, hidden, n_q_heads, n_kv_heads, d_head, use_dma_transpose, lnc",
    LORA_I_TILING_CONFIGS,
)
def test_qkv_cte_lora_i_tiling(
    test_manager: Orchestrator,
    platform_target: Platforms,
    batch: int,
    seqlen: int,
    hidden: int,
    n_q_heads: int,
    n_kv_heads: int,
    d_head: int,
    use_dma_transpose: bool,
    lnc: int,
):
    kernel_input = _build_inputs(batch, seqlen, hidden, n_q_heads, n_kv_heads, d_head, use_dma_transpose)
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
