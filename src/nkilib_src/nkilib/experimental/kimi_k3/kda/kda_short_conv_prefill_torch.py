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
"""PyTorch reference implementation for the kda_short_conv_prefill kernel."""

import torch
import torch.nn.functional as F


def kda_short_conv_prefill_torch_ref(
    qkv: torch.Tensor,
    conv_weight: torch.Tensor,
    n_heads: int,
    head_dim: int,
    q_scale: float,
    eps: float = 1e-6,
) -> dict[str, torch.Tensor]:
    """
    PyTorch reference implementation of the kda_short_conv_prefill kernel.

    Causal depthwise convolution of the W - 1 history rows and the S new rows of ``qkv`` with the tap-major
    ``conv_weight``, SiLU rounded to ``qkv.dtype``, then per head: ``q = l2norm(q) * q_scale``, ``k = l2norm(k)``
    and ``v``, with ``l2norm(x) = x * rsqrt(sum(x * x) + eps)``, all [H, S, D] in float32.

    Args:
        qkv (torch.Tensor): [S + W - 1, 3 * H * D], The W - 1 input rows before the chunk, then its S rows.
        conv_weight (torch.Tensor): [W, 3 * H * D], Tap-major depthwise weights.
        n_heads (int): Number of heads H in each of q, k and v.
        head_dim (int): Head dimension D.
        q_scale (float): Factor applied to q after its L2 norm.
        eps (float): Added to every head's sum of squares before the rsqrt.

    Returns:
        dict[str, torch.Tensor]: ``{"q": q, "k": k, "v": v}``, each [H, S, D] float32.

    Notes:
        - The convolution is summed in float32 in tap order, as the kernel sums it. The SiLU output is rounded to
          ``qkv.dtype``, so pass ``qkv`` in the kernel's input dtype (a float32 copy of bfloat16 data skips that
          rounding).
    """
    W = conv_weight.shape[0]
    S = qkv.shape[0] - (W - 1)
    H, D = n_heads, head_dim
    weight = conv_weight.float()
    conv = qkv[0:S].float() * weight[0]
    for tap_idx in range(1, W):
        conv = conv + qkv[tap_idx : tap_idx + S].float() * weight[tap_idx]
    act = F.silu(conv).to(qkv.dtype).float()

    def heads(part_idx: int) -> torch.Tensor:
        """[S, H * D] channels of one of q, k, v as [H, S, D]."""
        part = act[:, part_idx * H * D : (part_idx + 1) * H * D]
        return part.reshape(S, H, D).permute(1, 0, 2).contiguous()

    def l2norm(x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)

    return {"q": l2norm(heads(0)) * q_scale, "k": l2norm(heads(1)), "v": heads(2)}
