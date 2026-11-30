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

"""PyTorch references for the grid sample backward kernel and the bilinear splat."""

import torch

_MODES = {"bilinear": 0, "nearest": 1}
_PADDING_MODES = {"zeros": 0, "border": 1, "reflection": 2}


def _clip_and_grad(c: torch.Tensor, size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """ATen's clip_coordinates_set_grad: c clamped to [0, size - 1], and 0 at and past the edges, else 1."""
    inside = (c > 0) & (c < size - 1)
    return torch.clamp(c, 0, size - 1), inside.to(c.dtype)


def _reflect_and_grad(c: torch.Tensor, twice_low: int, twice_high: int) -> tuple[torch.Tensor, torch.Tensor]:
    """ATen's reflect_coordinates_set_grad in c's dtype (float32): the reflected coordinate and the +-1 multiplier."""
    if twice_low == twice_high:
        return torch.zeros_like(c), torch.zeros_like(c)
    lo = twice_low / 2
    span = (twice_high - twice_low) / 2
    t = c - lo
    sign = torch.where(t < 0, -torch.ones_like(t), torch.ones_like(t))
    t = t.abs()
    extra = torch.fmod(t, span)
    flips = torch.floor(t / span)
    even = torch.fmod(flips, 2.0) == 0
    return torch.where(even, extra + lo, span - extra + lo), torch.where(even, sign, -sign)


def source_coords_fp32(g: torch.Tensor, size: int, padding_mode: str, align_corners: bool):
    """
    ATen's grid_sampler_compute_source_index_set_grad in float32 (its scalar type for float32 and 16-bit inputs):
    the source coordinate of the normalized coordinates g and its derivative with respect to g.
    """
    g = g.float()
    if align_corners:
        c = ((g + 1) / 2) * (size - 1)
        mult = (size - 1) / 2
    else:
        c = ((g + 1) * size - 1) / 2
        mult = size / 2
    gm = torch.full_like(c, mult)
    if padding_mode == "border":
        c, gc = _clip_and_grad(c, size)
        gm = gm * gc
    elif padding_mode == "reflection":
        if align_corners:
            c, gr = _reflect_and_grad(c, 0, 2 * (size - 1))
        else:
            c, gr = _reflect_and_grad(c, -1, 2 * size - 1)
        c, gc = _clip_and_grad(c, size)
        gm = gm * gr * gc
    return c, gm


def grid_sample_backward_reference(
    grad_output: torch.Tensor,
    input: torch.Tensor,
    grid: torch.Tensor,
    mode: str,
    padding_mode: str,
    align_corners: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    ATen's grid_sampler_2d_backward with its source coordinates computed as ATen computes them (float32, see
    source_coords_fp32) and everything after them in float64: (grad_input, grad_grid) in float64. The grid gradient
    jumps where a coordinate crosses a pixel or a clip edge, so a float64 evaluation of the coordinates would put some
    samples on the other side of a jump than any float32 implementation, ATen's own included.
    """
    N, C, H, W = input.shape
    _, Ho, Wo, _ = grid.shape
    go = grad_output.double().reshape(N, C, Ho * Wo)
    x = input.double().reshape(N, C, H * W)
    ix, gmx = source_coords_fp32(grid[..., 0].reshape(N, -1), W, padding_mode, align_corners)
    iy, gmy = source_coords_fp32(grid[..., 1].reshape(N, -1), H, padding_mode, align_corners)
    gi = torch.zeros(N, C, H * W, dtype=torch.float64)
    gix = torch.zeros(N, Ho * Wo, dtype=torch.float64)
    giy = torch.zeros(N, Ho * Wo, dtype=torch.float64)
    if mode == "nearest":
        cx = torch.round(ix).double()
        cy = torch.round(iy).double()
        taps = [(cx, cy, torch.ones_like(cx), None, None)]
    else:
        ixd = ix.double()
        iyd = iy.double()
        x0 = torch.floor(ixd)
        y0 = torch.floor(iyd)
        fx = ixd - x0
        fy = iyd - y0
        taps = []
        for dy in (0, 1):
            for dx in (0, 1):
                wx = fx if dx else 1 - fx
                wy = fy if dy else 1 - fy
                # d w / d ix and d w / d iy
                taps.append((x0 + dx, y0 + dy, wx * wy, (1.0 if dx else -1.0) * wy, (1.0 if dy else -1.0) * wx))
    for cx, cy, w, dwx, dwy in taps:
        ok = (cx >= 0) & (cx < W) & (cy >= 0) & (cy < H)
        idx = torch.where(ok, cy * W + cx, torch.zeros_like(cx)).long()
        okf = ok.double()
        gi.scatter_add_(2, idx.unsqueeze(1).expand(N, C, -1), go * (w * okf).unsqueeze(1))
        if dwx is not None:
            val = torch.gather(x, 2, idx.unsqueeze(1).expand(N, C, -1)) * okf.unsqueeze(1)
            dot = (val * go).sum(1)
            gix = gix + dot * dwx
            giy = giy + dot * dwy
    gg = torch.stack([gix * gmx.double(), giy * gmy.double()], -1).reshape(N, Ho, Wo, 2)
    return gi.reshape(N, C, H, W), gg


def grid_sample_backward_torch_ref(
    grad_output: torch.Tensor,
    input: torch.Tensor,
    grid: torch.Tensor,
    mode: str = "bilinear",
    padding_mode: str = "zeros",
    align_corners: bool = False,
    input_grad: bool = True,
    grid_grad: bool = True,
) -> dict[str, torch.Tensor]:
    """
    PyTorch reference of grid_sample_backward: grid_sample_backward_reference on the call's (possibly 16-bit)
    values, returned in the input's dtype, with the gradients the call requests.

    Args:
        grad_output (torch.Tensor): [N, C, Ho, Wo].
        input (torch.Tensor): [N, C, H, W].
        grid (torch.Tensor): [N, Ho, Wo, 2].
        mode (str): "bilinear" or "nearest".
        padding_mode (str): "zeros", "border" or "reflection".
        align_corners (bool): As torch.nn.functional.grid_sample.
        input_grad (bool): Return grad_input.
        grid_grad (bool): Return grad_grid.

    Returns:
        dict[str, torch.Tensor]: ``{"grad_input": [N, C, H, W], "grad_grid": [N, Ho, Wo, 2]}``, the requested ones.
    """
    gi, gg = grid_sample_backward_reference(grad_output, input, grid, mode, padding_mode, align_corners)
    out = {}
    if input_grad:
        out["grad_input"] = gi.to(input.dtype)
    if grid_grad:
        out["grad_grid"] = gg.to(grid.dtype)
    return out


def bilinear_splat_reference(input: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """
    Summation splatting in float64 on float32 target coordinates (the pixel position plus the flow, as softmax
    splatting forms them): every source pixel adds its bilinearly weighted values to the four pixels around its
    target, those inside the image.
    """
    N, C, H, W = input.shape
    ys = torch.arange(H, dtype=torch.float32).view(1, H, 1).expand(N, H, W)
    xs = torch.arange(W, dtype=torch.float32).view(1, 1, W).expand(N, H, W)
    tx = (xs + flow[:, 0].float()).double().reshape(N, -1)
    ty = (ys + flow[:, 1].float()).double().reshape(N, -1)
    x0 = torch.floor(tx)
    y0 = torch.floor(ty)
    fx = tx - x0
    fy = ty - y0
    v = input.double().reshape(N, C, H * W)
    out = torch.zeros(N, C, H * W, dtype=torch.float64)
    for dy in (0, 1):
        for dx in (0, 1):
            w = (fx if dx else 1 - fx) * (fy if dy else 1 - fy)
            cx = x0 + dx
            cy = y0 + dy
            ok = (cx >= 0) & (cx < W) & (cy >= 0) & (cy < H)
            idx = torch.where(ok, cy * W + cx, torch.zeros_like(cx)).long()
            out.scatter_add_(2, idx.unsqueeze(1).expand(N, C, -1), v * (w * ok.double()).unsqueeze(1))
    return out.reshape(N, C, H, W)


def bilinear_splat_torch_ref(input: torch.Tensor, flow: torch.Tensor) -> dict[str, torch.Tensor]:
    """
    PyTorch reference of bilinear_splat: bilinear_splat_reference on the call's (possibly 16-bit) values, returned in
    the input's dtype.

    Args:
        input (torch.Tensor): [N, C, H, W] values to splat.
        flow (torch.Tensor): [N, 2, H, W] pixel displacements (x, y).

    Returns:
        dict[str, torch.Tensor]: ``{"output": [N, C, H, W]}``.
    """
    return {"output": bilinear_splat_reference(input, flow).to(input.dtype)}
