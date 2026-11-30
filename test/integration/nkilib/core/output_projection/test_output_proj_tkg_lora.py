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

"""Per-token LoRA on the standalone output_projection_tkg kernel.

Each token adds attention[t] @ lora_o_A[a_t] @ lora_o_B[a_t], with attention[t] the [N * D]
input row in the projection weight's feature order (n * D + d). The LoRA weights are scaled so
the delta is a large fraction of the output, and each test asserts that, so a wrong or dropped
delta fails the comparison.
"""

from typing import Optional

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np
import pytest
import torch
from nkilib_src.nkilib.core.output_projection.output_projection_tkg import output_projection_tkg
from nkilib_src.nkilib.core.output_projection.output_projection_tkg_torch import output_projection_tkg_torch_ref
from nkilib_src.nkilib.core.utils.allocator import BufferManager, Logger
from nkilib_src.nkilib.core.utils.common_types import DtypeMode, QuantizationType

from test.integration.nkilib.utils.tensor_generators import static_cast
from test.utils.common_dataclasses import TKG_INFERENCE_ARGS, CompilerArgs, Platforms
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

# Std of the LoRA A/B entries: makes the delta comparable to the base output.
LORA_SCALE = 0.15
# Minimum relative size of the LoRA delta in the golden output.
MIN_DELTA_FRACTION = 0.1


@nki.jit
def output_proj_tkg_lora_sbuf_input_wrapper(
    attention: nl.NkiTensor,
    weight: nl.NkiTensor,
    bias: Optional[nl.NkiTensor] = None,
    quantization_type: QuantizationType = QuantizationType.NONE,
    weight_scale: Optional[nl.NkiTensor] = None,
    input_scale: Optional[nl.NkiTensor] = None,
    TRANSPOSE_OUT: bool = False,
    OUT_IN_SB: bool = False,
    sbm: Optional[BufferManager] = None,
    dtype_mode: DtypeMode = DtypeMode.NON_OCP,
    lora_o_A: Optional[nl.NkiTensor] = None,
    lora_o_B: Optional[nl.NkiTensor] = None,
    adapter_ids: Optional[nl.NkiTensor] = None,
) -> nl.NkiTensor:
    """Call output_projection_tkg with attention in SBUF, as attention_block_tkg does."""
    sbm = BufferManager(
        0,
        nl.tile_size.total_available_sbuf_size,
        logger=Logger("test_output_projection_tkg_lora_sbuf_in"),
        use_auto_alloc=True,
    )
    sbm.open_scope(name="output_proj_tkg_lora_sbuf_input_wrapper")
    attn_sb = sbm.alloc_heap(attention.shape, dtype=attention.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=attn_sb[...], src=attention[...])
    out = output_projection_tkg(
        attention=attn_sb,
        weight=weight,
        bias=bias,
        quantization_type=quantization_type,
        weight_scale=weight_scale,
        input_scale=input_scale,
        TRANSPOSE_OUT=TRANSPOSE_OUT,
        OUT_IN_SB=False,
        sbm=sbm,
        dtype_mode=dtype_mode,
        lora_o_A=lora_o_A,
        lora_o_B=lora_o_B,
        adapter_ids=adapter_ids,
    )
    sbm.close_scope()
    return out


def _build_inputs(B, n_heads, S, d_head, H, num_slots, rank, pad_rows, with_bias, seed=42):
    """Random bf16 inputs; slot 0 is the all-zero base adapter and the ids cover slot 0."""
    rng = np.random.default_rng(seed)
    BxS = B * S
    DN = n_heads * d_head

    def bf16(x):
        return static_cast(x.astype(np.float32), nl.bfloat16)

    lora_o_A = rng.standard_normal((num_slots, DN + pad_rows, rank)).astype(np.float32) * LORA_SCALE
    lora_o_A[0] = 0.0
    # Padding rows must not contribute; fill them so a kernel that reads them is caught.
    lora_o_A[:, DN:, :] = 1.0
    lora_o_A[0] = 0.0
    lora_o_B = rng.standard_normal((num_slots, rank, H)).astype(np.float32) * LORA_SCALE
    lora_o_B[0] = 0.0
    adapter_ids = np.array([[t % num_slots] for t in range(BxS)], dtype=np.int32)
    return {
        "attention": bf16(rng.standard_normal((d_head, B, n_heads, S))),
        "weight": bf16(rng.standard_normal((DN, H)) / np.sqrt(DN)),
        "bias": bf16(rng.standard_normal((1, H))) if with_bias else None,
        "quantization_type": QuantizationType.NONE,
        "weight_scale": None,
        "input_scale": None,
        "TRANSPOSE_OUT": False,
        "OUT_IN_SB": False,
        "dtype_mode": DtypeMode.NON_OCP,
        "lora_o_A": bf16(lora_o_A),
        "lora_o_B": bf16(lora_o_B),
        "adapter_ids": adapter_ids,
    }


def _assert_delta_is_significant(kernel_input):
    """Guard against a weak test: the LoRA delta must be a sizeable part of the golden output."""
    ref = torch_ref_wrapper(output_projection_tkg_torch_ref)
    with_lora = ref(**kernel_input)["out"].astype(np.float32)
    base_input = {**kernel_input, "lora_o_A": None, "lora_o_B": None, "adapter_ids": None}
    without_lora = ref(**base_input)["out"].astype(np.float32)
    fraction = np.linalg.norm(with_lora - without_lora) / np.linalg.norm(with_lora)
    assert fraction > MIN_DELTA_FRACTION, f"LoRA delta is only {fraction:.3f} of the output"  # noqa: S101


# batch, n_heads, seqlen, d_head, hidden, num_slots, rank, pad_rows, sbuf_input, with_bias
LORA_CONFIGS = [
    # One head, attention in SBUF: attention is used as x^T directly (attention_block_tkg's case).
    [8, 1, 1, 64, 512, 4, 16, 0, True, False],
    # One head, attention in HBM.
    [8, 1, 1, 64, 512, 4, 16, 0, False, True],
    # Several heads: x[t] must be in n * D + d order.
    [4, 4, 1, 64, 512, 4, 16, 0, False, False],
    [4, 2, 2, 128, 1024, 4, 16, 0, True, True],
    # lora_o_A rows padded past N * D.
    [4, 4, 1, 64, 512, 4, 16, 64, False, False],
    # More non-base slots than tokens: per-token routing instead of the slot path.
    [2, 4, 1, 64, 512, 8, 16, 0, False, False],
    # Rank above 128.
    [4, 2, 1, 64, 512, 4, 160, 0, False, False],
    # More than 128 tokens: the delta is computed per 128-token block. 5 slots so that the ids of
    # the second block differ from those of the first.
    [192, 1, 1, 64, 512, 5, 16, 0, True, False],
    [192, 1, 1, 64, 512, 5, 16, 0, False, True],
    [96, 2, 2, 128, 1024, 5, 16, 0, False, False],
    [300, 1, 1, 64, 512, 5, 16, 0, False, False],
]

# Fast cells: the minimal set that keeps the branch coverage of the full fast sweep (cost-weighted
# greedy set cover over per-test coverage); the other cells run in the full suite only.
# Keyed by test id without the platform: the config values, then lnc.
_FAST_CELLS = {
    "2-4-1-64-512-8-16-0-False-False-2",
    "4-4-1-64-512-4-16-0-False-False-1",
    "4-4-1-64-512-4-16-64-False-False-1",
    "8-1-1-64-512-4-16-0-False-True-1",
    "8-1-1-64-512-4-16-0-True-False-1",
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
    "batch, n_heads, seqlen, d_head, hidden, num_slots, rank, pad_rows, sbuf_input, with_bias, lnc",
    _cells(LORA_CONFIGS),
)
def test_output_proj_tkg_lora(
    test_manager: Orchestrator,
    platform_target: Platforms,
    lnc: int,
    batch: int,
    n_heads: int,
    seqlen: int,
    d_head: int,
    hidden: int,
    num_slots: int,
    rank: int,
    pad_rows: int,
    sbuf_input: bool,
    with_bias: bool,
):
    kernel_input = _build_inputs(batch, n_heads, seqlen, d_head, hidden, num_slots, rank, pad_rows, with_bias)
    _assert_delta_is_significant(kernel_input)

    framework = UnitTestFramework(
        test_manager=test_manager,
        kernel_entry=output_proj_tkg_lora_sbuf_input_wrapper if sbuf_input else output_projection_tkg,
        torch_ref=torch_ref_wrapper(output_projection_tkg_torch_ref),
        kernel_input_generator=lambda test_config: kernel_input,
        output_tensor_descriptor=lambda ki: {"out": np.zeros((batch * seqlen, hidden), dtype=nl.bfloat16)},
    )
    framework.run_test(
        test_config=None,
        compiler_args=CompilerArgs(logical_nc_config=lnc, platform_target=platform_target),
        rtol=2e-2,
        atol=2e-2,
        inference_args=TKG_INFERENCE_ARGS,
    )


def test_output_proj_tkg_lora_torch_ref_matches_merged_weights():
    """The torch ref's per-token delta equals projecting each token with W + A[a] @ B[a]."""
    kernel_input = _build_inputs(4, 4, 1, 64, 512, 4, 16, 64, with_bias=True)
    ref = torch_ref_wrapper(output_projection_tkg_torch_ref)
    got = ref(**kernel_input)["out"].astype(np.float32)

    attention = kernel_input["attention"].astype(np.float32)
    D, B, N, S = attention.shape
    x = torch.from_numpy(attention).permute(1, 3, 2, 0).reshape(B * S, N * D)
    W = torch.from_numpy(kernel_input["weight"].astype(np.float32))
    A = torch.from_numpy(kernel_input["lora_o_A"].astype(np.float32))[:, : N * D, :]
    Bm = torch.from_numpy(kernel_input["lora_o_B"].astype(np.float32))
    bias = torch.from_numpy(kernel_input["bias"].astype(np.float32))
    ids = kernel_input["adapter_ids"].reshape(-1)
    expected = torch.stack([x[t] @ (W + A[ids[t]] @ Bm[ids[t]]) for t in range(B * S)]) + bias
    np.testing.assert_allclose(got, expected.numpy(), rtol=1e-4, atol=1e-3)
