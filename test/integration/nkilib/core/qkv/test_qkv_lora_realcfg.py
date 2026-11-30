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

"""Does the qkv_cte two-step (x@A)@B LoRA reproduce the full-model deterministic
~3x error in isolation at the REAL per-rank 8B TP=32 config?

Real per-rank config: rank=256, num_q=1, num_kv=1, d_head=128, H=4096, fused_rope.
(The earlier rope-order test used rank=16/num_q=2 and hit the ~0.3% floor.)

Metrics per q/k/v block, kernel(qkv_cte) vs golden(qkv_torch_ref with LoRA folded
into the weight = correct RoPE(x@(W+dW))):
  base_floor = kernel_base vs golden_base           (bf16 floor, no LoRA)
  full       = kernel_lora vs golden_lora           (as sigma sees it)
  delta      = (kernel_lora-kernel_base) vs (golden_lora-golden_base)
               -> the LoRA contribution's OWN relative error = two-step precision,
                  magnitude-independent.  This is the decisive number.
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

B, S, H = 1, 128, 4096  # real hidden
NQ, NKV, DHEAD = 1, 1, 128  # real per-rank head counts (8B TP=32: 32q/32=1, GQA kv=1)
QO, KO, VO = NQ * DHEAD, NKV * DHEAD, NKV * DHEAD  # 128,128,128
FUSED = QO + KO + VO  # 384
RANK = 256  # real rank (=> 2 rank-tiles in the @B matmul)
VNC = 2


def _arr(x):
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


def _kernel(ki, Aq, Ak, Av, Bmat, with_lora, platform_target):
    bf16 = lambda x: x.astype(nl.bfloat16)  # noqa: E731

    @nki.jit
    def _k(input, fused_qkv_weights, cos_cache, sin_cache, lora_q_A, lora_k_A, lora_v_A, lora_qkv_B, adapter_ids):
        return qkv_cte(
            input=input,
            fused_qkv_weights=fused_qkv_weights,
            output_layout=QKVOutputLayout.BSD,
            fused_norm_type=NormType.NO_NORM,
            norm_eps=1e-6,
            fused_rope=True,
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
    if with_lora:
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
    else:
        kin = dict(  # noqa: C408
            input=ki["input"],
            fused_qkv_weights=ki["fused_qkv_weights"],
            cos_cache=ki["cos_cache"],
            sin_cache=ki["sin_cache"],
            lora_q_A=None,
            lora_k_A=None,
            lora_v_A=None,
            lora_qkv_B=None,
            adapter_ids=None,
        )
    return _arr(simulate_kernel(_k, kin, VNC, platform_target=platform_target)).reshape(-1, FUSED)


def _golden(ki, W_eff):
    tt = lambda x: torch.tensor(np.asarray(x).astype(np.float32))  # noqa: E731
    g = qkv_torch_ref(
        input=tt(ki["input"]),
        fused_qkv_weights=tt(W_eff.astype(nl.bfloat16)),
        output_layout=QKVOutputLayout.BSD,
        fused_norm_type=NormType.NO_NORM,
        norm_eps=1e-6,
        fused_rope=True,
        cos_cache=tt(ki["cos_cache"]),
        sin_cache=tt(ki["sin_cache"]),
        d_head=DHEAD,
        num_q_heads=NQ,
        num_kv_heads=NKV,
        load_input_with_DMA_transpose=False,
    )
    return _arr(g).reshape(-1, FUSED)


def _blocks(m):
    return m[:, :QO], m[:, QO : QO + KO], m[:, QO + KO :]


@pytest.mark.platforms(exclude=[Platforms.TRN1])
def test_qkv_lora_realcfg(test_manager, platform_target):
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
        fused_rope=True,
        num_q_heads=NQ,
        num_kv_heads=NKV,
        tensor_gen=gen,
    )
    W = ki["fused_qkv_weights"].astype(np.float32)
    rng = np.random.default_rng(0)
    r = lambda shp: (rng.standard_normal(shp).astype(np.float32) * 0.05)  # noqa: E731
    Aq, Ak, Av = r((H, RANK)), r((H, RANK)), r((H, RANK))
    Bmat = r((RANK, FUSED))

    dW = np.zeros_like(W)
    dW[:, :QO] += Aq @ Bmat[:, :QO]
    dW[:, QO : QO + KO] += Ak @ Bmat[:, QO : QO + KO]
    dW[:, QO + KO :] += Av @ Bmat[:, QO + KO :]

    k_lora = _kernel(ki, Aq, Ak, Av, Bmat, with_lora=True, platform_target=platform_target)
    k_base = _kernel(ki, Aq, Ak, Av, Bmat, with_lora=False, platform_target=platform_target)
    g_lora = _golden(ki, W + dW)
    g_base = _golden(ki, W)

    names = ["Q", "K", "V"]
    out = []
    for i, nm in enumerate(names):
        kl, kb = _blocks(k_lora)[i], _blocks(k_base)[i]
        gl, gb = _blocks(g_lora)[i], _blocks(g_base)[i]
        floor = _relerr(kb, gb)
        full = _relerr(kl, gl)
        delta = _relerr(kl - kb, gl - gb)  # LoRA-contribution relative error (magnitude-independent)
        out.append(f"{nm}: floor={floor:.4f} full={full:.4f} delta={delta:.4f}")
    line = "QKV_REALCFG rank=%d NQ=%d NKV=%d | " % (RANK, NQ, NKV) + " | ".join(out)
    print(line, flush=True)
    open("/tmp/qkv_realcfg_result.txt", "a").write(line + "\n")
    assert np.isfinite(k_lora).all()
