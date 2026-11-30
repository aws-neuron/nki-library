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

"""PyTorch reference for the deformable convolution kernel."""

from typing import Optional

import torch


def deform_conv2d_torch_ref(
    input: torch.Tensor,
    offset: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    mask: Optional[torch.Tensor] = None,
    stride_h: int = 1,
    stride_w: int = 1,
    pad_h: int = 0,
    pad_w: int = 0,
    dilation_h: int = 1,
    dilation_w: int = 1,
) -> dict[str, torch.Tensor]:
    """
    PyTorch reference of deform_conv2d: torchvision.ops.deform_conv2d (torchvision::deform_conv2d) with one offset
    group and one weight group, in float64 on the call's values, returned in the input's dtype. See
    deform_conv2d_torch_math.

    Args:
        input (torch.Tensor): [N, C, H, W].
        offset (torch.Tensor): [N, 2 kh kw, Ho, Wo], (dy, dx) per kernel tap.
        weight (torch.Tensor): [Cout, C, kh, kw].
        bias (Optional[torch.Tensor]): [Cout] or None.
        mask (Optional[torch.Tensor]): [N, kh kw, Ho, Wo] (DCNv2's modulation) or None.
        stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w (int): As the convolution's.

    Returns:
        dict[str, torch.Tensor]: ``{"output": [N, Cout, Ho, Wo]}``.
    """
    out = deform_conv2d_torch_math(
        input.double(),
        offset.double(),
        weight.double(),
        None if bias is None else bias.double(),
        None if mask is None else mask.double(),
        stride_h,
        stride_w,
        pad_h,
        pad_w,
        dilation_h,
        dilation_w,
    )
    return {"output": out.to(input.dtype)}


def deform_conv2d_torch_math(
    input: torch.Tensor,
    offset: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    mask: Optional[torch.Tensor],
    stride_h: int,
    stride_w: int,
    pad_h: int,
    pad_w: int,
    dilation_h: int,
    dilation_w: int,
) -> torch.Tensor:
    """
    torchvision's deformable im2col and convolution in the inputs' dtype: tap (i, j) of output pixel (ho, wo) samples
    the input at y = (ho stride_h - pad_h) + i dilation_h + dy, x = (wo stride_w - pad_w) + j dilation_w + dx
    bilinearly (zero outside the input; a sample at y <= -1, y >= H, x <= -1 or x >= W is zero), w1 v1 + w2 v2 + w3 v3 +
    w4 v4 with w1 = hh hw ..., times the tap's mask; the columns [C kh kw, Ho Wo] are multiplied by the weight
    [Cout, C kh kw] and the bias is added.

    Returns:
        torch.Tensor: [N, Cout, Ho, Wo].
    """
    N, C, H, W = input.shape
    Cout, _, kh, kw = weight.shape
    Ho, Wo = offset.shape[2], offset.shape[3]
    dt = input.dtype
    dev = input.device
    K = kh * kw
    ho = torch.arange(Ho, dtype=dt, device=dev).view(1, 1, Ho, 1)
    wo = torch.arange(Wo, dtype=dt, device=dev).view(1, 1, 1, Wo)
    ii = torch.tensor([k // kw for k in range(K)], dtype=dt, device=dev).view(1, K, 1, 1)
    jj = torch.tensor([k % kw for k in range(K)], dtype=dt, device=dev).view(1, K, 1, 1)
    y = (ho * stride_h - pad_h) + ii * dilation_h + offset[:, 0::2]
    x = (wo * stride_w - pad_w) + jj * dilation_w + offset[:, 1::2]
    inside = (y > -1) & (y < H) & (x > -1) & (x < W)
    y0 = torch.floor(y)
    x0 = torch.floor(x)
    ly = y - y0
    lx = x - x0
    hy = 1.0 - ly
    hx = 1.0 - lx
    flat = input.reshape(N, C, H * W)

    def tap(yy, xx):
        ok = (yy >= 0) & (yy <= H - 1) & (xx >= 0) & (xx <= W - 1) & inside
        idx = (yy.clamp(0, H - 1) * W + xx.clamp(0, W - 1)).long().reshape(N, 1, -1).expand(N, C, -1)
        v = torch.gather(flat, 2, idx).reshape(N, C, K, Ho, Wo)
        return torch.where(ok.unsqueeze(1), v, torch.zeros((), dtype=dt, device=dev))

    val = (
        (hy * hx).unsqueeze(1) * tap(y0, x0)
        + (hy * lx).unsqueeze(1) * tap(y0, x0 + 1)
        + (ly * hx).unsqueeze(1) * tap(y0 + 1, x0)
        + (ly * lx).unsqueeze(1) * tap(y0 + 1, x0 + 1)
    )
    val = torch.where(inside.unsqueeze(1), val, torch.zeros((), dtype=dt, device=dev))
    if mask is not None:
        val = val * mask.unsqueeze(1)
    cols = val.reshape(N, C * K, Ho * Wo)
    out = torch.matmul(weight.reshape(Cout, C * K), cols)
    if bias is not None:
        out = out + bias.view(1, Cout, 1)
    return out.reshape(N, Cout, Ho, Wo)
