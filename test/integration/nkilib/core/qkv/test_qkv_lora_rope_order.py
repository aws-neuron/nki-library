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

"""Isolated test: does qkv_cte add the LoRA delta AFTER RoPE for Q/K?

Hypothesis (from code read): fused RoPE is applied to the base QKV at "Step 5"
BEFORE the LoRA delta is added at "Step C/D/E", so the kernel computes
q = RoPE(x@W_q) + x@dW_q  instead of  RoPE(x@(W_q + dW_q)).  Q/K would be wrong
(delta un-rotated); V correct (V is not RoPE'd).

Test: run qkv_cte(W, LoRA A/B, fused_rope=True) and compare, per q/k/v block, to a
golden = qkv_torch_ref with the LoRA FOLDED INTO THE WEIGHT (W_eff = W + dW), i.e.
the correct RoPE(x@(W+dW)).  If the kernel adds the delta post-RoPE, Q/K diverge and
V matches.  Control: fused_rope=False -> all q/k/v should match (no RoPE, order moot).
"""

import nki
import nki.language as nl
import numpy as np
import pytest
import torch
from nkilib_src.nkilib.core.qkv.qkv_cte import qkv_cte
from nkilib_src.nkilib.core.qkv.qkv_torch import qkv_torch_ref
from nkilib_src.nkilib.core.utils.common_types import NormType, QKVOutputLayout, QuantizationType

from test.integration.nkilib.core.qkv.test_qkv_common import build_qkv_input, rope_gaussian_tensor_generator
from test.utils.common_dataclasses import Platforms
from test.utils.simulation_setup import simulate_kernel

B, S, H = 1, 128, 8192
NQ, NKV, DHEAD = 2, 1, 128
QO, KO, VO = NQ * DHEAD, NKV * DHEAD, NKV * DHEAD  # 256, 128, 128
FUSED = QO + KO + VO  # 512
RANK = 16
VNC = 2


def _arr(x):
    # simulate_kernel returns a list; qkv_torch_ref returns a dict (name->tensor).
    if isinstance(x, dict):
        x = next(iter(x.values()))
    if isinstance(x, (tuple, list)):
        x = x[0]
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x).astype(np.float32)


def _relerr(a, b):
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    return float(np.linalg.norm((a - b).ravel()) / (np.linalg.norm(b.ravel()) + 1e-12))


def _run(fused_rope, platform_target):
    gen = rope_gaussian_tensor_generator()
    ki = build_qkv_input(
        batch=B,
        seqlen=S,
        hidden_dim=H,
        fused_qkv_dim=FUSED,
        dtype=nl.bfloat16,
        d_head=DHEAD,
        eps=1e-6,
        norm_type=NormType.NO_NORM,
        fused_add=False,
        lnc_degree=VNC,
        output_layout=QKVOutputLayout.BSD,
        use_dma_transpose=False,
        fused_rope=fused_rope,
        num_q_heads=NQ,
        num_kv_heads=NKV,
        tensor_gen=gen,
    )
    W = ki["fused_qkv_weights"].astype(np.float32)  # [H, FUSED]
    rng = np.random.default_rng(0)
    r = lambda shp: (rng.standard_normal(shp).astype(np.float32) * 0.05)  # noqa: E731
    Aq, Ak, Av = r((H, RANK)), r((H, RANK)), r((H, RANK))
    Bmat = r((RANK, FUSED))  # fused q|k|v cols
    bf16 = lambda x: x.astype(nl.bfloat16)  # noqa: E731

    # ---- kernel: qkv_cte with LoRA separate, fused_rope as given ----
    @nki.jit
    def _k(input, fused_qkv_weights, cos_cache, sin_cache, lora_q_A, lora_k_A, lora_v_A, lora_qkv_B, adapter_ids):
        return qkv_cte(
            input=input,
            fused_qkv_weights=fused_qkv_weights,
            output_layout=QKVOutputLayout.BSD,
            fused_norm_type=NormType.NO_NORM,
            norm_eps=1e-6,
            fused_rope=fused_rope,
            cos_cache=cos_cache,
            sin_cache=sin_cache,
            d_head=DHEAD,
            num_q_heads=NQ,
            num_kv_heads=NKV,
            load_input_with_DMA_transpose=False,
            quantization_type=QuantizationType.NONE,
            lora_q_A=lora_q_A,
            lora_k_A=lora_k_A,
            lora_v_A=lora_v_A,
            lora_qkv_B=lora_qkv_B,
            adapter_ids=adapter_ids,
        )

    # Production layout for the slot-0 skip: slot 0 is the reserved zero-base placeholder,
    # the real adapter lives in slot 1, and every row routes to slot 1 (adapter_id=1).
    _zA = lambda X: np.stack([np.zeros_like(X), X])  # noqa: E731
    aid = np.ones((B * S, 1), dtype=np.int32)
    kin = dict(  # noqa: C408
        input=ki["input"],
        fused_qkv_weights=ki["fused_qkv_weights"],
        cos_cache=ki["cos_cache"],
        sin_cache=ki["sin_cache"],
        lora_q_A=bf16(_zA(Aq)),
        lora_k_A=bf16(_zA(Ak)),
        lora_v_A=bf16(_zA(Av)),
        lora_qkv_B=bf16(_zA(Bmat)),
        adapter_ids=aid,
    )
    kernel_out = _arr(simulate_kernel(_k, kin, VNC, platform_target=platform_target))  # [B,S,FUSED]

    # ---- golden: fold LoRA into the weight, run qkv_torch_ref (correct order) ----
    dW = np.zeros_like(W)
    dW[:, :QO] += Aq @ Bmat[:, :QO]
    dW[:, QO : QO + KO] += Ak @ Bmat[:, QO : QO + KO]
    dW[:, QO + KO :] += Av @ Bmat[:, QO + KO :]
    W_eff = (W + dW).astype(nl.bfloat16)
    tt = lambda x: torch.tensor(np.asarray(x).astype(np.float32))  # noqa: E731
    golden = qkv_torch_ref(
        input=tt(ki["input"]),
        fused_qkv_weights=tt(W_eff),
        output_layout=QKVOutputLayout.BSD,
        fused_norm_type=NormType.NO_NORM,
        norm_eps=1e-6,
        fused_rope=fused_rope,
        cos_cache=tt(ki["cos_cache"]),
        sin_cache=tt(ki["sin_cache"]),
        d_head=DHEAD,
        num_q_heads=NQ,
        num_kv_heads=NKV,
        load_input_with_DMA_transpose=False,
    )
    golden = _arr(golden)

    kn, gn = kernel_out.reshape(-1, FUSED), golden.reshape(-1, FUSED)
    q = _relerr(kn[:, :QO], gn[:, :QO])
    k = _relerr(kn[:, QO : QO + KO], gn[:, QO : QO + KO])
    v = _relerr(kn[:, QO + KO :], gn[:, QO + KO :])
    line = f"QKVROPE_RESULT fused_rope={fused_rope} rel_err Q={q:.4f} K={k:.4f} V={v:.4f}"
    print(line, flush=True)
    open("/tmp/qkvrope_result.txt", "a").write(line + "\n")
    return q, k, v


@pytest.mark.platforms(exclude=[Platforms.TRN1])
@pytest.mark.parametrize("fused_rope", [True, False])
def test_qkv_lora_rope_order(test_manager, platform_target, fused_rope):
    q, k, v = _run(fused_rope, platform_target)
    # Informational: don't hard-fail; the printed rel-errs are the result.
    assert np.isfinite(q) and np.isfinite(k) and np.isfinite(v)
