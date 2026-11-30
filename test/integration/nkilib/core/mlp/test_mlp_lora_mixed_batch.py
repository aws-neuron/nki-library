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

"""Adapter selection for the gate/up + down LoRA precompute (prefill single-select vs decode mixed).

The gate/up LoRA bias runs in the shared mlp() entry BEFORE the CTE(prefill)/TKG(decode)
dispatch and the down LoRA runs inside each dispatched path, so this test drives BOTH along
their PRODUCTION contract:

  - DECODE (TKG, T=2 <= TKG_BS_SEQLEN_THRESHOLD): genuinely mixed-batch (continuous batching
    -> different adapters per row). Per-token routing. Exercised with two DISTINCT
    real adapters (slots 1,2), one per row; the per-row golden validates per-row routing.
  - PREFILL (CTE, T=128 > threshold, mode=AUTO): single-request per batch (the scheduler
    hardcodes max_prefills_per_batch=1 -> every token shares ONE adapter), so the path was
    changed to single-adapter-select (select adapter_ids[0], compute only its delta). Driven
    with ONE adapter applied to ALL tokens (cte_single), plus the base case (cte_base:
    adapter_ids all 0 -> reserved zero-base slot -> zero delta -> pure base output).

Slot 0 is the reserved zero-base placeholder (all-zero A/B). Because the reference selects
per row (row t uses slot ``adapter_ids[t]``), a uniform adapter batch makes the per-row
golden identical to the single-select result -- so the framework's allclose is the proof
that single-select == compute-all for a production (uniform) prefill batch, and for cte_base
it is the base-row-returns-base assertion.

Run: make integration-test ARGS="--test-mode=simulation -k mixed_batch <this file>"
"""

import functools
from unittest import mock

import neuron_dtypes as dt
import nki
import nki.language as nl
import numpy as np
import pytest
import torch
from nkilib.core.mlp.mlp import mlp
from nkilib.core.mlp.mlp_tkg import mlp_tkg as mlp_tkg_module
from nkilib.core.utils.common_types import (
    ActFnType,
    ComputationMode,
    NormType,
    QuantizationType,
)

from test.utils.common_dataclasses import CompilerArgs, Platforms
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

# num_slots, hidden, intermediate, rank.
# NS=3: slot 0 = reserved zero-base placeholder; slots 1,2 = distinct real adapters.
NS, H, I, R = 3, 4096, 512, 256


def _make_kernel():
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
            mode=ComputationMode.AUTO,
            lora_gate_A=lora_gate_A,
            lora_gate_B=lora_gate_B,
            lora_up_A=lora_up_A,
            lora_up_B=lora_up_B,
            lora_down_A=lora_down_A,
            lora_down_B=lora_down_B,
            adapter_ids=adapter_ids,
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
            sl = int(aid[t, 0])  # per-row adapter slot
            g = x[t] @ gw + (x[t] @ gA[sl]) @ gB[sl]
            u = x[t] @ uw + (x[t] @ uA[sl]) @ uB[sl]
            inter = g * torch.sigmoid(g) * u
            out[t] = inter @ dw + (inter @ dA[sl]) @ dB[sl]
        return {"out": out.reshape(b, s, hid)}

    return _ref


def _out_desc(ki):
    b, s, h = ki["hidden_tensor"].shape
    return {"out": np.zeros((b, s, h), dtype=nl.bfloat16)}


@pytest.mark.platforms(exclude=[Platforms.TRN1])
@pytest.mark.parametrize(
    "tokens,scenario",
    [(2, "tkg_mixed"), (1, "tkg_t1"), (128, "cte_single"), (128, "cte_base")],
    ids=["tkg_mixed", "tkg_t1", "cte_single", "cte_base"],
)
@pytest.mark.parametrize("lnc", [2])
def test_mlp_lora_mixed_batch(test_manager: Orchestrator, platform_target: Platforms, tokens, scenario, lnc):
    rng = np.random.default_rng(0)
    _r = lambda shp, sc: torch.tensor(rng.standard_normal(shp).astype(np.float32) * sc)  # noqa: E731

    def _lora(shp, sc):
        # Multi-slot LoRA weight [NS, ...] with slot 0 (reserved zero-base placeholder)
        # forced to zero; slots 1,2 are distinct real adapters.
        t = _r(shp, sc)
        t[0] = 0.0
        return t

    # Adapter ids per contract:
    #   - tkg_mixed (DECODE): two DISTINCT real adapters, one per row (mixed-batch per-token routing).
    #   - tkg_t1 (DECODE, T=1): one real adapter on a single-token call; the T == 1 down column-tiling switch stays off.
    #   - cte_single (PREFILL): ONE adapter applied to EVERY token (single-request single-select).
    #   - cte_base (PREFILL): adapter_ids all 0 -> reserved zero-base slot -> pure base output.
    aid = np.zeros((tokens, 1), dtype=np.int32)
    if scenario == "tkg_mixed":
        aid[0, 0] = 1
        aid[1, 0] = 2
    elif scenario == "tkg_t1":
        aid[0, 0] = 2
    elif scenario == "cte_single":
        aid[:, 0] = 1
    else:  # cte_base
        aid[:, 0] = 0
    d = {
        "hidden": _r((1, tokens, H), 0.1),
        "gate_w": _r((H, I), 0.02),
        "up_w": _r((H, I), 0.02),
        "down_w": _r((I, H), 0.02),
        "lora_gate_A": _lora((NS, H, R), 0.02),
        "lora_gate_B": _lora((NS, R, I), 0.02),
        "lora_up_A": _lora((NS, H, R), 0.02),
        "lora_up_B": _lora((NS, R, I), 0.02),
        "lora_down_A": _lora((NS, I, R), 0.02),
        "lora_down_B": _lora((NS, R, H), 0.02),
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
        "adapter_ids": aid,
    }

    # Discriminator: a real-adapter row's correct per-row golden must differ from the
    # pure-base output (all rows id 0, which folds zero since slot 0's A/B are zero),
    # otherwise the test is vacuous.
    ref = _make_ref(_make_kernel())
    ref_kw = {
        "hidden_tensor": d["hidden"],
        "gate_proj_weights_tensor": d["gate_w"],
        "up_proj_weights_tensor": d["up_w"],
        "down_proj_weights_tensor": d["down_w"],
        "lora_gate_A": d["lora_gate_A"],
        "lora_gate_B": d["lora_gate_B"],
        "lora_up_A": d["lora_up_A"],
        "lora_up_B": d["lora_up_B"],
        "lora_down_A": d["lora_down_A"],
        "lora_down_B": d["lora_down_B"],
    }
    correct = ref(**ref_kw, adapter_ids=aid)["out"].reshape(tokens, H)
    base = ref(**ref_kw, adapter_ids=np.zeros((tokens, 1), dtype=np.int32))["out"].reshape(tokens, H)
    if scenario == "cte_base":
        # Base case: adapter_ids all 0 -> zero-base slot -> pure base output (correct == base
        # by construction). The framework's kernel-vs-ref allclose below IS the
        # base-row-returns-base assertion: the single-select prefill path must reproduce the
        # pure base output when adapter_ids == 0.
        assert np.allclose(correct.numpy(), base.numpy()), "ref base scenario must equal pure base"  # noqa: S101
    else:
        # Discriminator: a real-adapter row must differ from the pure-base output well above
        # tolerance, else the allclose below could pass trivially. Row 0 uses a real adapter in
        # tkg_mixed (slot 1), tkg_t1 (slot 2) and cte_single (slot 1 for all rows).
        rel = (correct[0] - base[0]).norm() / correct[0].norm()
        assert rel > 0.02, f"non-discriminating test: real-slot vs base row differ only {rel:.4f}"  # noqa: S101

    kernel_fn = _make_kernel()
    framework = UnitTestFramework(
        test_manager=test_manager,
        kernel_entry=kernel_fn,
        torch_ref=torch_ref_wrapper(_make_ref(kernel_fn)),
        kernel_input_generator=lambda _: kernel_input,
        output_tensor_descriptor=_out_desc,
        check_unused_params=True,
    )
    column_tiling_calls = []
    real_gate = mlp_tkg_module._use_b1_down_column_tiling

    def _record_gate(*args, **kwargs):
        column_tiling_calls.append(real_gate(*args, **kwargs))
        return column_tiling_calls[-1]

    with mock.patch.object(mlp_tkg_module, "_use_b1_down_column_tiling", _record_gate):
        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(platform_target=platform_target, logical_nc_config=lnc),
            rtol=2e-2,
            atol=2e-2,
        )
    if scenario == "tkg_t1":
        # LoRA runs with gate/up column tiling (the default), which the T == 1 switch excludes.
        assert column_tiling_calls and not any(column_tiling_calls), column_tiling_calls  # noqa: S101
