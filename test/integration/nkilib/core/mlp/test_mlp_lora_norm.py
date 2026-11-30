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

"""MLP LoRA with a fused residual add and RMSNorm.

The gate/up LoRA input is the gate/up projection input: norm(hidden + fused_add). The raw input is
scaled so that it differs strongly from the normalized one, and the LoRA weights are scaled so the
delta is a large fraction of the output (asserted per case), so a delta computed from the wrong
input fails the comparison. Decode routes each token to its own adapter; prefill applies
adapter_ids[0] to every token.
"""

import functools

import neuron_dtypes as dt
import nki
import nki.language as nl
import numpy as np
import pytest
import torch
from nkilib_src.nkilib.core.mlp.mlp import mlp
from nkilib_src.nkilib.core.utils.common_types import ActFnType, ComputationMode, NormType, QuantizationType

from test.utils.common_dataclasses import CompilerArgs, Platforms
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

H, I = 1024, 512
EPS = 1e-6
# Std of the LoRA A/B entries: makes the delta comparable to the base output.
LORA_SCALE = 0.1
# Minimum relative size of the LoRA delta in the golden output.
MIN_DELTA_FRACTION = 0.1


@nki.jit
def mlp_lora_norm_kernel(
    hidden_tensor,
    gate_proj_weights_tensor,
    up_proj_weights_tensor,
    down_proj_weights_tensor,
    normalization_weights_tensor,
    fused_add_tensor,
    normalization_type,
    lora_gate_A,
    lora_gate_B,
    lora_up_A,
    lora_up_B,
    lora_down_A,
    lora_down_B,
    adapter_ids,
):
    return mlp(
        hidden_tensor,
        gate_proj_weights_tensor,
        up_proj_weights_tensor,
        down_proj_weights_tensor,
        normalization_weights_tensor=normalization_weights_tensor,
        fused_add_tensor=fused_add_tensor,
        normalization_type=normalization_type,
        activation_fn=ActFnType.SiLU,
        quantization_type=QuantizationType.NONE,
        mode=ComputationMode.AUTO,
        eps=EPS,
        lora_gate_A=lora_gate_A,
        lora_gate_B=lora_gate_B,
        lora_up_A=lora_up_A,
        lora_up_B=lora_up_B,
        lora_down_A=lora_down_A,
        lora_down_B=lora_down_B,
        adapter_ids=adapter_ids,
    )


@functools.wraps(mlp_lora_norm_kernel)
def mlp_lora_norm_ref(**kw):
    """Base MLP on norm(hidden + fused_add) plus each token's adapter delta on every projection."""
    h = kw["hidden_tensor"]
    b, s, hid = h.shape
    x = h.reshape(b * s, hid).float()
    if kw["fused_add_tensor"] is not None:
        x = x + kw["fused_add_tensor"].reshape(b * s, hid).float()
    if kw["normalization_type"] == NormType.RMS_NORM:
        gamma = kw["normalization_weights_tensor"].float().reshape(-1)
        x = x * torch.rsqrt((x * x).mean(-1, keepdim=True) + EPS) * gamma
    gw, uw, dw = (
        kw[k].float() for k in ("gate_proj_weights_tensor", "up_proj_weights_tensor", "down_proj_weights_tensor")
    )
    lora = {
        k: kw[k].float() for k in ("lora_gate_A", "lora_gate_B", "lora_up_A", "lora_up_B", "lora_down_A", "lora_down_B")
    }
    ids = kw["adapter_ids"].reshape(-1)
    out = torch.zeros(b * s, hid)
    for t in range(b * s):
        a = int(ids[t])
        g = x[t] @ gw + (x[t] @ lora["lora_gate_A"][a]) @ lora["lora_gate_B"][a]
        u = x[t] @ uw + (x[t] @ lora["lora_up_A"][a]) @ lora["lora_up_B"][a]
        inter = g * torch.sigmoid(g) * u
        out[t] = inter @ dw + (inter @ lora["lora_down_A"][a]) @ lora["lora_down_B"][a]
    return {"out": out.reshape(b, s, hid)}


def _build_inputs(tokens, num_slots, rank, decode, norm_type, fused_add, seed=0):
    rng = np.random.default_rng(seed)

    def bf16(x):
        return dt.static_cast(np.asarray(x, dtype=np.float32), nl.bfloat16)

    def lora(shape):
        t = rng.standard_normal(shape) * LORA_SCALE
        t[0] = 0.0  # slot 0 is the all-zero base adapter
        return bf16(t)

    if decode:
        # Every adapter, including the base slot, appears in the batch.
        aid = np.array([[t % num_slots] for t in range(tokens)], dtype=np.int32)
    else:
        aid = np.full((tokens, 1), 1, dtype=np.int32)
    return {
        # A raw scale far from 1 makes norm(x) and x differ.
        "hidden_tensor": bf16(rng.standard_normal((1, tokens, H)) * 4.0),
        "gate_proj_weights_tensor": bf16(rng.standard_normal((H, I)) / np.sqrt(H)),
        "up_proj_weights_tensor": bf16(rng.standard_normal((H, I)) / np.sqrt(H)),
        "down_proj_weights_tensor": bf16(rng.standard_normal((I, H)) / np.sqrt(I)),
        "normalization_weights_tensor": bf16(1.0 + 0.05 * rng.standard_normal((1, H)))
        if norm_type == NormType.RMS_NORM
        else None,
        "fused_add_tensor": bf16(rng.standard_normal((1, tokens, H)) * 2.0) if fused_add else None,
        "normalization_type": norm_type,
        "lora_gate_A": lora((num_slots, H, rank)),
        "lora_gate_B": lora((num_slots, rank, I)),
        "lora_up_A": lora((num_slots, H, rank)),
        "lora_up_B": lora((num_slots, rank, I)),
        "lora_down_A": lora((num_slots, I, rank)),
        "lora_down_B": lora((num_slots, rank, H)),
        "adapter_ids": aid,
    }


def _assert_delta_is_significant(kernel_input):
    """Guard against a weak test: the LoRA delta must be a sizeable part of the golden output."""
    ref = torch_ref_wrapper(mlp_lora_norm_ref)
    with_lora = ref(**kernel_input)["out"].astype(np.float32)
    base = {**kernel_input, "adapter_ids": np.zeros_like(kernel_input["adapter_ids"])}
    without_lora = ref(**base)["out"].astype(np.float32)
    fraction = np.linalg.norm(with_lora - without_lora) / np.linalg.norm(with_lora)
    assert fraction > MIN_DELTA_FRACTION, f"LoRA delta is only {fraction:.3f} of the output"  # noqa: S101


# tokens, num_slots, rank, decode
MODES = [
    # Decode: fewer non-base slots than tokens (slot path).
    [8, 3, 16, True],
    # Decode: more non-base slots than tokens (per-token path).
    [4, 8, 16, True],
    # Prefill: one adapter for the whole request.
    [256, 3, 16, False],
    # Prefill with rank above 128: adapter rows gathered as a full 128-row block plus a remainder.
    [256, 3, 160, False],
]
MODE_IDS = ["decode_slots", "decode_per_token", "prefill", "prefill_rank160"]
NORMS = {
    "rmsnorm_fused_add": (NormType.RMS_NORM, True),
    "rmsnorm": (NormType.RMS_NORM, False),
    "no_norm": (NormType.NO_NORM, False),
}

# Fast cells: the minimal set that keeps the branch coverage of the full fast sweep (cost-weighted
# greedy set cover over per-test coverage); the other cells run in the full suite only.
_FAST_CELLS = {
    ("decode_per_token", "no_norm", 1),
    ("decode_slots", "rmsnorm", 2),
    ("decode_slots", "rmsnorm_fused_add", 1),
    ("decode_slots", "rmsnorm_fused_add", 2),
    ("prefill", "no_norm", 2),
    ("prefill", "rmsnorm", 1),
    ("prefill", "rmsnorm_fused_add", 1),
}


def _cells() -> list:
    """Every mode x norm x lnc cell, fast-marked when it is in _FAST_CELLS."""
    params = []
    for mode, mode_id in zip(MODES, MODE_IDS, strict=True):
        for norm_id, (norm_type, fused_add) in NORMS.items():
            for lnc in (1, 2):
                cell = (mode_id, norm_id, lnc)
                values, cell_id = (*mode, norm_type, fused_add, lnc), "-".join(map(str, cell))
                if cell in _FAST_CELLS:
                    params.append(pytest.param(*values, id=cell_id, marks=pytest.mark.fast))
                else:
                    params.append(pytest.param(*values, id=cell_id))
    return params


@pytest.mark.platforms(exclude=[Platforms.TRN1])
@pytest.mark.parametrize("tokens, num_slots, rank, decode, norm_type, fused_add, lnc", _cells())
def test_mlp_lora_norm(
    test_manager: Orchestrator,
    platform_target: Platforms,
    tokens: int,
    num_slots: int,
    rank: int,
    decode: bool,
    norm_type: NormType,
    fused_add: bool,
    lnc: int,
):
    kernel_input = _build_inputs(tokens, num_slots, rank, decode, norm_type, fused_add)
    _assert_delta_is_significant(kernel_input)
    UnitTestFramework(
        test_manager=test_manager,
        kernel_entry=mlp_lora_norm_kernel,
        torch_ref=torch_ref_wrapper(mlp_lora_norm_ref),
        kernel_input_generator=lambda test_config: kernel_input,
        output_tensor_descriptor=lambda ki: {"out": np.zeros((1, tokens, H), dtype=nl.bfloat16)},
    ).run_test(
        test_config=None,
        compiler_args=CompilerArgs(logical_nc_config=lnc, platform_target=platform_target),
        rtol=3e-2,
        atol=3e-2,
    )
