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
"""Pin the fp64 attention references to autograd through torch's scaled_dot_product_attention in float64.

Rows whose top probability is within 2^-24 of 1 (margin above ~16.6) break every fp32 softmax backward, and
float64 breaks past margin ~36.7. The peaked cases here stay between, where SDPA in float64 is exact and
can certify compute_o_fp64 and attention_bwd_fp64_torch_ref.
"""

import pytest
import torch
import torch.nn.functional as F
from nkilib_src.nkilib.core.attention.attention_bwd_torch import attention_bwd_fp64_torch_ref, compute_o_fp64

SEQ, HEAD_DIM = 128, 32


def _inputs(num_q_heads: int, num_kv_heads: int, peaked: bool, seed: int):
    g = torch.Generator().manual_seed(seed)
    k = torch.randn(1, num_kv_heads, HEAD_DIM, SEQ, dtype=torch.float64, generator=g)
    v = torch.randn(1, num_kv_heads, HEAD_DIM, SEQ, dtype=torch.float64, generator=g)
    dy = torch.randn(1, num_q_heads, HEAD_DIM, SEQ, dtype=torch.float64, generator=g)
    if peaked:
        # Every query attends mostly to its own key; with scale 0.5 and d = 32 the margins fall in ~4..20.
        q = k.repeat_interleave(num_q_heads // num_kv_heads, dim=1).clone()
        scale = 0.5
    else:
        q = torch.randn(1, num_q_heads, HEAD_DIM, SEQ, dtype=torch.float64, generator=g)
        scale = HEAD_DIM**-0.5
    return q, k, v, dy, scale


def _sdpa(q, k, v, causal: bool, scale: float):
    """O in the kernel's (B, H, d, S) layout from torch's built-in attention."""
    groups = q.shape[1] // k.shape[1]
    k_exp = k.repeat_interleave(groups, dim=1)
    v_exp = v.repeat_interleave(groups, dim=1)
    o = F.scaled_dot_product_attention(
        q.transpose(-1, -2), k_exp.transpose(-1, -2), v_exp.transpose(-1, -2), is_causal=causal, scale=scale
    )
    return o.transpose(-1, -2)


def _row_margins(q, k, causal: bool, scale: float) -> torch.Tensor:
    """Top-logit margin over the log-sum-exp of the other keys, per query row."""
    groups = q.shape[1] // k.shape[1]
    s = torch.matmul(q.transpose(-1, -2), k.repeat_interleave(groups, dim=1)) * scale
    if causal:
        s = s.masked_fill(torch.ones(SEQ, SEQ, dtype=torch.bool).triu(1), float("-inf"))
    top, idx = s.max(dim=-1, keepdim=True)
    others = torch.logsumexp(s.scatter(-1, idx, float("-inf")), dim=-1)
    return (top.squeeze(-1) - others)[..., 1:]  # row 0 of a causal mask has a single key and no margin


@pytest.mark.parametrize("num_q_heads,num_kv_heads", [(2, 2), (4, 2)], ids=["mha", "gqa"])
@pytest.mark.parametrize("causal", [False, True], ids=["noncausal", "causal"])
@pytest.mark.parametrize("peaked", [False, True], ids=["random", "peaked"])
def test_fp64_reference_matches_sdpa_autograd(num_q_heads, num_kv_heads, causal, peaked):
    q, k, v, dy, scale = _inputs(num_q_heads, num_kv_heads, peaked, seed=0)
    if peaked:
        margins = _row_margins(q, k, causal, scale)
        assert 4.0 < margins.max() < 30.0, f"peaked case must stay below the fp64 cliff, got max margin {margins.max()}"
        assert margins.max() > 12.0, "peaked case must exceed the bf16 cliff to be meaningful"

    o = compute_o_fp64(q, k, v, use_causal_mask=causal, softmax_scale=scale)
    torch.testing.assert_close(o, _sdpa(q, k, v, causal, scale), rtol=1e-10, atol=1e-12)

    # o_ref and lse_ref are unused by the fp64 reference but typed as tensors; pass the forward output and a stub.
    lse_stub = torch.zeros(1, num_q_heads, 128, SEQ // 128, dtype=torch.float64)
    ref = attention_bwd_fp64_torch_ref(q, k, v, o, dy, lse_stub, use_causal_mask=causal, softmax_scale=scale)

    q_leaf, k_leaf, v_leaf = (t.clone().requires_grad_(True) for t in (q, k, v))
    _sdpa(q_leaf, k_leaf, v_leaf, causal, scale).backward(dy)
    torch.testing.assert_close(ref["out_dq_ref"], q_leaf.grad, rtol=1e-9, atol=1e-12)
    torch.testing.assert_close(ref["out_dk_ref"], k_leaf.grad, rtol=1e-9, atol=1e-12)
    torch.testing.assert_close(ref["out_dv_ref"], v_leaf.grad, rtol=1e-9, atol=1e-12)


def test_fp64_reference_rejects_unsupported_features():
    q, k, v, dy, scale = _inputs(2, 2, peaked=False, seed=1)
    o = compute_o_fp64(q, k, v, softmax_scale=scale)
    lse_stub = torch.zeros(1, 2, 128, SEQ // 128, dtype=torch.float64)
    with pytest.raises(Exception, match="sinks"):
        attention_bwd_fp64_torch_ref(q, k, v, o, dy, lse_stub, sinks_ref=torch.zeros(1, 2), softmax_scale=scale)
