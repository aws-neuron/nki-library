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

"""PyTorch reference for the RoI Align kernel."""

import torch


def roi_align_torch_ref(
    input: torch.Tensor,
    rois: torch.Tensor,
    spatial_scale: float,
    pooled_height: int,
    pooled_width: int,
    sampling_ratio: int,
    aligned: bool = False,
) -> dict[str, torch.Tensor]:
    """
    PyTorch reference of roi_align: torchvision.ops.roi_align (torchvision::roi_align) for sampling_ratio > 0, in
    float64 on the call's values, returned in the input's dtype. See roi_align_torch_math for the arithmetic.

    Args:
        input (torch.Tensor): [N, C, H, W].
        rois (torch.Tensor): [K, 5], each (batch index, x1, y1, x2, y2) in input coordinates before spatial_scale.
        spatial_scale (float): Scale from box coordinates to input pixels.
        pooled_height (int): Output height PH.
        pooled_width (int): Output width PW.
        sampling_ratio (int): Samples per bin along each axis, > 0.
        aligned (bool): True shifts the boxes by half a pixel (torchvision's aligned=True).

    Returns:
        dict[str, torch.Tensor]: ``{"output": [K, C, PH, PW]}``.
    """
    out = roi_align_torch_math(
        input.double(), rois.double(), spatial_scale, pooled_height, pooled_width, sampling_ratio, aligned
    )
    return {"output": out.to(input.dtype)}


def roi_align_torch_math(
    input: torch.Tensor,
    rois: torch.Tensor,
    spatial_scale: float,
    pooled_height: int,
    pooled_width: int,
    sampling_ratio: int,
    aligned: bool = False,
) -> torch.Tensor:
    """
    torchvision's CPU roi_align in the dtype of input and rois, operation by operation: the box scaled and shifted
    (x * spatial_scale - offset), its size (at least 1 unless aligned), the bin sizes, sample (iy, ix) of bin (ph, pw)
    at start + ph * bin + (iy + 0.5) * bin / sampling_ratio per axis; a sample outside [-1, size] per axis adds zero,
    others are clamped to [0, size - 1] and interpolated as w1 v1 + w2 v2 + w3 v3 + w4 v4 (w1 = hy hx, ...); the
    samples are added in (iy, ix) order and divided by their count.

    Args:
        input (torch.Tensor): [N, C, H, W].
        rois (torch.Tensor): [K, 5] in input's dtype.
        spatial_scale (float), pooled_height (int), pooled_width (int), sampling_ratio (int), aligned (bool): As
            roi_align_torch_ref.

    Returns:
        torch.Tensor: [K, C, PH, PW] in input's dtype.
    """
    N, C, H, W = input.shape
    dt = input.dtype
    dev = input.device
    S = int(sampling_ratio)
    scale = torch.tensor(spatial_scale, dtype=dt, device=dev)
    offset = torch.tensor(0.5 if aligned else 0.0, dtype=dt, device=dev)
    b = rois[:, 0].long()
    x1, y1, x2, y2 = (rois[:, i] * scale - offset for i in range(1, 5))
    rw, rh = x2 - x1, y2 - y1
    if not aligned:
        rw = torch.clamp(rw, min=1.0)
        rh = torch.clamp(rh, min=1.0)
    bw = rw / pooled_width
    bh = rh / pooled_height

    def lattice(start, binsz, n):
        # [K, n, S]: start + i * bin + ((s + 0.5) * bin) / S
        i = torch.arange(n, dtype=dt, device=dev)
        s = torch.arange(S, dtype=dt, device=dev) + 0.5
        a = start[:, None, None] + i[None, :, None] * binsz[:, None, None]
        return a + (s[None, None, :] * binsz[:, None, None]) / S

    def axis(c, size):
        valid = (c >= -1.0) & (c <= size)
        c = torch.clamp(c, min=0.0)
        lo = torch.floor(c)
        top = lo >= size - 1
        lo = torch.where(top, torch.full_like(lo, size - 1), lo)
        c = torch.where(top, lo, c)
        hi = torch.where(top, lo, lo + 1)
        frac = c - lo
        return valid, lo.long(), hi.long(), 1.0 - frac, frac

    vy, ylo, yhi, hy, ly = axis(lattice(y1, bh, pooled_height), H)
    vx, xlo, xhi, hx, lx = axis(lattice(x1, bw, pooled_width), W)
    feat = input.permute(0, 2, 3, 1).reshape(N * H * W, C)
    out = None
    for iy in range(S):
        for ix in range(S):
            # [K, PH, PW] per tap
            ok = (vy[:, :, None, iy] & vx[:, None, :, ix]).to(dt)
            base = b[:, None, None] * H

            def tap(yi, xi):
                return feat[((base + yi[:, :, None, iy]) * W + xi[:, None, :, ix]).reshape(-1)].reshape(
                    -1, pooled_height, pooled_width, C
                )

            w1 = (hy[:, :, None, iy] * hx[:, None, :, ix]) * ok
            w2 = (hy[:, :, None, iy] * lx[:, None, :, ix]) * ok
            w3 = (ly[:, :, None, iy] * hx[:, None, :, ix]) * ok
            w4 = (ly[:, :, None, iy] * lx[:, None, :, ix]) * ok
            v = (
                w1[..., None] * tap(ylo, xlo)
                + w2[..., None] * tap(ylo, xhi)
                + w3[..., None] * tap(yhi, xlo)
                + w4[..., None] * tap(yhi, xhi)
            )
            out = v if out is None else out + v
    out = out / max(S * S, 1)
    return out.permute(0, 3, 1, 2).contiguous()
