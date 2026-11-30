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
# @IGNORE_FAST  (accuracy/diagnostic sim tests; not part of the curated fast set)

"""MLP LoRA (gate, up and down) on the CTE path (T > TKG_BS_SEQLEN_THRESHOLD=96, mode=AUTO).

The golden applies each token's own adapter. Cases: one shared adapter (lora_shared_adapter=True, the
prefill fast path), and mixed per-token adapters (the default), which a decode batch of more than 96
tokens takes, with one and two BxS tiles.
Run: make integration-test ARGS="--test-mode=simulation -k cte_prefill <this file>"
"""

import functools

import neuron_dtypes as dt
import nki
import nki.language as nl
import numpy as np
import pytest
import torch
from nkilib.core.mlp.mlp import mlp
from nkilib.core.utils.common_types import (
    ActFnType,
    ComputationMode,
    NormType,
    QuantizationType,
)

from test.utils.common_dataclasses import CompilerArgs, Platforms
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

# hidden, intermediate, rank. Slot 0 is the reserved zero-base adapter.
H, I, R = 4096, 512, 256


def _make_kernel(shared_adapter: bool):
    @nki.jit
    def _k(
        hidden_tensor,
        gate_proj_weights_tensor,
        up_proj_weights_tensor,
        down_proj_weights_tensor,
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
            normalization_type=NormType.NO_NORM,
            activation_fn=ActFnType.SiLU,
            quantization_type=QuantizationType.NONE,
            mode=ComputationMode.AUTO,  # AUTO + T=128 -> CTE
            lora_gate_A=lora_gate_A,
            lora_gate_B=lora_gate_B,
            lora_up_A=lora_up_A,
            lora_up_B=lora_up_B,
            lora_down_A=lora_down_A,
            lora_down_B=lora_down_B,
            adapter_ids=adapter_ids,
            lora_shared_adapter=shared_adapter,
        )

    return _k


def _make_ref(kernel_fn):
    @functools.wraps(kernel_fn)
    def _ref(**kw):
        h = kw["hidden_tensor"]
        b, s, hid = h.shape
        x = h.reshape(b * s, hid).float()
        gw = kw["gate_proj_weights_tensor"].float()
        uw = kw["up_proj_weights_tensor"].float()
        dw = kw["down_proj_weights_tensor"].float()
        gA, gB = kw["lora_gate_A"].float(), kw["lora_gate_B"].float()
        uA, uB = kw["lora_up_A"].float(), kw["lora_up_B"].float()
        dA, dB = kw["lora_down_A"].float(), kw["lora_down_B"].float()
        aid = kw["adapter_ids"]
        out = torch.zeros(x.shape[0], hid)
        for t in range(x.shape[0]):
            sl = int(aid[t, 0])
            g = x[t] @ gw + (x[t] @ gA[sl]) @ gB[sl]
            u = x[t] @ uw + (x[t] @ uA[sl]) @ uB[sl]
            inter = g * torch.sigmoid(g) * u
            out[t] = inter @ dw + (inter @ dA[sl]) @ dB[sl]
        return {"out": out.reshape(b, s, hid)}

    return _ref


def _out_desc(ki):
    b, s, h = ki["hidden_tensor"].shape
    return {"out": np.zeros((b, s, h), dtype=nl.bfloat16)}


def _adapter_ids(pattern: str, num_slots: int, tokens: int) -> np.ndarray:
    if pattern == "one":
        return np.ones((tokens, 1), dtype=np.int32)
    # Mixed: every slot including the zero base, in runs and alone, in no fixed order.
    ids = np.random.default_rng(1).integers(0, num_slots, size=(tokens, 1)).astype(np.int32)
    ids[:4, 0] = 1
    ids[4:8, 0] = num_slots - 1
    return ids


@pytest.mark.platforms(exclude=[Platforms.TRN1])
@pytest.mark.parametrize(
    "lnc, NS, tokens, pattern, shared_adapter, rank",
    [
        (2, 2, 128, "one", True, R),  # prefill fast path: one adapter for every token
        (2, 2, 128, "one", False, R),  # same batch through the per-token path
        (2, 5, 128, "mixed", False, R),  # decode batch of 97-128 tokens, several adapters
        (2, 5, 256, "mixed", False, R),  # two BxS tiles
        (1, 3, 200, "mixed", False, R),  # LNC 1, partial last tile
        # Slot packs (128 // rank slots per matmul), with a partial last pack.
        (2, 6, 128, "mixed", False, 64),
        (2, 9, 256, "mixed", False, 64),
        (1, 7, 200, "mixed", False, 32),
        # Several BxS subtiles (9 slots of rank 256, 16 slots of rank 64).
        (2, 10, 512, "mixed", False, R),
        (2, 17, 512, "mixed", False, 64),
        # Decode with 32 adapters of rank 64: 128 tokens on the CTE kernel and 64 on the TKG kernel.
        (2, 33, 128, "mixed", False, 64),
        (2, 33, 64, "mixed", False, 64),
    ],
)
def test_mlp_lora_cte_prefill(
    test_manager: Orchestrator, platform_target: Platforms, lnc, NS, tokens, pattern, shared_adapter, rank
):
    _run_lora_cte_prefill(test_manager, platform_target, lnc, NS, 1, tokens, I, pattern, shared_adapter, rank)


@pytest.mark.platforms(exclude=[Platforms.TRN1])
@pytest.mark.parametrize("batch, seqlen", [(2, 128), (3, 100)])
def test_mlp_lora_cte_prefill_batched(test_manager: Orchestrator, platform_target: Platforms, batch, seqlen):
    """Batch > 1 with I >= 4096, which shards the intermediate dimension at LNC 2."""
    _run_lora_cte_prefill(test_manager, platform_target, 2, 5, batch, seqlen, 4096, "mixed", False)


def _run_lora_cte_prefill(
    test_manager: Orchestrator,
    platform_target: Platforms,
    lnc: int,
    NS: int,
    batch: int,
    seqlen: int,
    intermediate: int,
    pattern: str,
    shared_adapter: bool,
    rank: int = R,
):
    np.random.seed(42)
    rng = np.random.default_rng(0)
    _r = lambda shp, sc: torch.tensor(rng.standard_normal(shp).astype(np.float32) * sc)  # noqa: E731

    def _lora(shp, sc):
        # Multi-slot LoRA weight [NS, ...] with slot 0 (reserved zero-base placeholder)
        # forced to zero; the real adapter lives in slot 1.
        t = _r(shp, sc)
        t[0] = 0.0
        return t

    d = {
        # Unit-scale hidden: the output (max ~3) and the LoRA delta (~1) are far above the tolerance, so a
        # missing or wrong adapter fails.
        "hidden": _r((batch, seqlen, H), 1.0),
        "gate_w": _r((H, intermediate), 0.02),
        "up_w": _r((H, intermediate), 0.02),
        "down_w": _r((intermediate, H), 0.02),
        "lora_gate_A": _lora((NS, H, rank), 0.02),
        "lora_gate_B": _lora((NS, rank, intermediate), 0.02),
        "lora_up_A": _lora((NS, H, rank), 0.02),
        "lora_up_B": _lora((NS, rank, intermediate), 0.02),
        "lora_down_A": _lora((NS, intermediate, rank), 0.02),
        "lora_down_B": _lora((NS, rank, H), 0.02),
    }
    b16 = lambda t: dt.static_cast(t.float().numpy(), nl.bfloat16)  # noqa: E731
    kernel_input = {
        "hidden_tensor": b16(d["hidden"]),
        "gate_proj_weights_tensor": b16(d["gate_w"]),
        "up_proj_weights_tensor": b16(d["up_w"]),
        "down_proj_weights_tensor": b16(d["down_w"]),
        "lora_gate_A": b16(d["lora_gate_A"]),
        "lora_gate_B": b16(d["lora_gate_B"]),
        "lora_up_A": b16(d["lora_up_A"]),
        "lora_up_B": b16(d["lora_up_B"]),
        "lora_down_A": b16(d["lora_down_A"]),
        "lora_down_B": b16(d["lora_down_B"]),
        "adapter_ids": _adapter_ids(pattern, NS, batch * seqlen),
    }
    kernel_fn = _make_kernel(shared_adapter)
    framework = UnitTestFramework(
        test_manager=test_manager,
        kernel_entry=kernel_fn,
        torch_ref=torch_ref_wrapper(_make_ref(kernel_fn)),
        kernel_input_generator=lambda _: kernel_input,  # noqa: E731
        output_tensor_descriptor=_out_desc,
        check_unused_params=True,
    )
    framework.run_test(
        test_config=None,
        compiler_args=CompilerArgs(platform_target=platform_target, logical_nc_config=lnc),
        rtol=2e-2,
        atol=2e-2,
    )
