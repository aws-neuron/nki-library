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

"""Single-adapter prefill adapter selection for the qkv_cte (prefill) LoRA.

PRODUCTION prefill layout: Neuron prefill (context-encoding) is single-request per
batch (the scheduler hardcodes max_prefills_per_batch=1), so EVERY token in a prefill
batch uses the SAME adapter. The qkv_cte prefill LoRA path was changed from
"compute every provisioned slot + per-row mask" (compute-all) to "select the ONE
active adapter (adapter_ids[0]) and compute just its delta" (single-select). This
test therefore drives the PRODUCTION layout: one adapter applied to ALL tokens.

Coverage here (semantic implication of the change):
  * SINGLE-ADAPTER cases (adapter_ids all == a): slot 1 and slot 2 each applied to
    the whole batch. The golden folds that slot's delta into the base weight for ALL
    rows -- which is exactly the compute-all result for a single-adapter batch, so a
    match is the correctness proof that single-select == compute-all here.
  * BASE case (adapter_ids all == 0): slot 0 is the reserved zero-base placeholder
    (all-zero A/B); select() picks it -> zero delta -> pure base output.
  * MIXED-adapter prefill (>=2 distinct adapters in one batch) is INTENTIONALLY NO
    LONGER SUPPORTED by this path (prefill is single-request in production); it is
    only exercised on the DECODE path (attention_block_tkg), which routes per token.

Real per-rank config: rank=256, num_q=1, num_kv=1, d_head=128, H=4096, fused_rope.
Run: make ntegration-test ARGS="--test-mode=simulation -k qkv_lora_mixed_batch <this file>"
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

B, S, H = 1, 128, 4096
NQ, NKV, DHEAD = 1, 1, 128
QO, KO, VO = NQ * DHEAD, NKV * DHEAD, NKV * DHEAD
FUSED = QO + KO + VO  # 384
RANK = 256
VNC = 2
NS = 3  # slot 0 = reserved zero-base placeholder; slots 1,2 = distinct real adapters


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


def _kernel(ki, Aq, Ak, Av, Bmat, aid, platform_target):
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

    kin = dict(  # noqa: C408
        input=ki["input"],
        fused_qkv_weights=ki["fused_qkv_weights"],
        cos_cache=ki["cos_cache"],
        sin_cache=ki["sin_cache"],
        lora_q_A=bf16(Aq),  # [NS, H, RANK]
        lora_k_A=bf16(Ak),
        lora_v_A=bf16(Av),
        lora_qkv_B=bf16(Bmat),  # [NS, RANK, FUSED]
        adapter_ids=aid,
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


def _fold(W, Aq, Ak, Av, Bmat):
    dW = np.zeros_like(W)
    dW[:, :QO] += Aq @ Bmat[:, :QO]
    dW[:, QO : QO + KO] += Ak @ Bmat[:, QO : QO + KO]
    dW[:, QO + KO :] += Av @ Bmat[:, QO + KO :]
    return W + dW


@pytest.mark.platforms(exclude=[Platforms.TRN1])
def test_qkv_lora_mixed_batch(test_manager, platform_target):
    """Single-request prefill: one adapter applied to ALL tokens, plus the base case.

    The compute-all result for a single-adapter batch is the base weight with that
    slot's delta folded into EVERY row (the numpy golden below). Single-select must
    reproduce it -- that equality is the correctness proof that replacing compute-all
    with single-select is numerically faithful for a production prefill batch.
    """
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
    z = lambda shp: np.zeros(shp, dtype=np.float32)  # noqa: E731
    # Slot 0 = reserved zero-base placeholder (all-zero A/B). Slots 1,2 = distinct real adapters.
    Aq = np.stack([z((H, RANK)), r((H, RANK)), r((H, RANK))])  # [NS, H, RANK]
    Ak = np.stack([z((H, RANK)), r((H, RANK)), r((H, RANK))])
    Av = np.stack([z((H, RANK)), r((H, RANK)), r((H, RANK))])
    Bmat = np.stack([z((RANK, FUSED)), r((RANK, FUSED)), r((RANK, FUSED))])  # [NS, RANK, FUSED]

    # Compute-all oracle for a single-adapter batch: fold that slot's delta into the
    # base weight for ALL rows (base case = pure base weight, delta folded from slot 0's
    # all-zero A/B is identically zero).
    g_base = _golden(ki, W)  # adapter_ids all == 0 -> pure base output
    g1 = _golden(ki, _fold(W, Aq[1], Ak[1], Av[1], Bmat[1]))  # adapter_ids all == 1
    g2 = _golden(ki, _fold(W, Aq[2], Ak[2], Av[2], Bmat[2]))  # adapter_ids all == 2

    # Discriminators: each real adapter must move the output well above tolerance vs the
    # base (and vs each other), else the match below could pass trivially.
    disc1 = _relerr(g1, g_base)
    disc2 = _relerr(g2, g_base)
    disc12 = _relerr(g1, g2)
    assert disc1 > 0.02, f"non-discriminating: slot1 vs base differ only {disc1:.4f}"  # noqa: S101
    assert disc2 > 0.02, f"non-discriminating: slot2 vs base differ only {disc2:.4f}"  # noqa: S101
    assert disc12 > 0.02, f"non-discriminating: slot1 vs slot2 differ only {disc12:.4f}"  # noqa: S101

    # Each production prefill batch = a single adapter applied to every token.
    cases = [
        ("base(adapter_ids==0)", np.zeros((B * S, 1), dtype=np.int32), g_base),
        ("adapter1(adapter_ids==1)", np.ones((B * S, 1), dtype=np.int32), g1),
        ("adapter2(adapter_ids==2)", np.full((B * S, 1), 2, dtype=np.int32), g2),
    ]
    names = ["Q", "K", "V"]
    for case_name, aid, golden in cases:
        k = _kernel(ki, Aq, Ak, Av, Bmat, aid, platform_target)
        for i, nm in enumerate(names):
            lo, hi = i * DHEAD, (i + 1) * DHEAD
            # Single-select kernel output vs the compute-all oracle for this adapter.
            rel = _relerr(k[:, lo:hi], golden[:, lo:hi])
            print(f"qkv_single {case_name} {nm}: rel-to-compute-all={rel:.4f}", flush=True)
            assert rel < 2e-2, f"{case_name} {nm} single-select != compute-all: {rel:.4f}"  # noqa: S101
        assert np.isfinite(k).all(), f"{case_name}: non-finite output"  # noqa: S101
