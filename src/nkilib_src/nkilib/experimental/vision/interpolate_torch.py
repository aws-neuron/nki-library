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

"""PyTorch reference implementation and dispatching wrapper for the interpolate kernel."""

import importlib
from typing import Optional

import torch
import torch.nn.functional as F

from .interpolate import interpolate_backward_supported, interpolate_supported

_TORCH_DTYPE_NAMES = {torch.float32: "float32", torch.bfloat16: "bfloat16", torch.float16: "float16"}
_INV_SQRT2 = 0.7071067811865476
_INV_SQRT_2PI = 0.3989422804014327


_ACTIVATIONS = {
    "none": lambda t: t,
    "relu": torch.relu,
    "sigmoid": torch.sigmoid,
    "tanh": torch.tanh,
    "silu": F.silu,
    "gelu": F.gelu,
}


def interpolate_torch_ref(
    input: torch.Tensor,
    size: Optional[int | tuple[int, ...]] = None,
    scale_factor: Optional[float | tuple[float, ...]] = None,
    mode: str = "nearest",
    align_corners: Optional[bool] = None,
    recompute_scale_factor: Optional[bool] = None,
    antialias: bool = False,
    out_scale: float = 1.0,
    bias: Optional[torch.Tensor] = None,
    activation: str = "none",
    out: Optional[torch.Tensor] = None,
    out_channel_offset: int = 0,
) -> dict[str, torch.Tensor]:
    """
    PyTorch reference of interpolate: torch.nn.functional.interpolate evaluated in float64 on the call's (possibly
    16-bit) input values, then the epilogue activation(out_scale * resized + bias[c]) in float64, returned in the
    input's dtype; with out, a copy of out with channels out_channel_offset .. + C replaced by it.

    Args:
        input (torch.Tensor): [N, C, H, W] or [N, C, W] input.
        size (Optional[int | tuple[int, ...]]): As F.interpolate.
        scale_factor (Optional[float | tuple[float, ...]]): As F.interpolate.
        mode (str): As F.interpolate.
        align_corners (Optional[bool]): As F.interpolate.
        recompute_scale_factor (Optional[bool]): As F.interpolate.
        antialias (bool): As F.interpolate.
        out_scale (float): Factor of the resized values.
        bias (Optional[torch.Tensor]): [C] per-channel bias.
        activation (str): "none", "relu", "sigmoid", "tanh", "silu" or "gelu".
        out (Optional[torch.Tensor]): [N, total, *output size] tensor the result is a channel slice of.
        out_channel_offset (int): First channel of out replaced.

    Returns:
        dict[str, torch.Tensor]: ``{"output": the resized input}``, or ``{"out": out with the slice written}``.
    """
    res = F.interpolate(
        input.double(),
        size=size,
        scale_factor=scale_factor,
        mode=mode,
        align_corners=align_corners,
        recompute_scale_factor=recompute_scale_factor,
        antialias=antialias,
    )
    res = res * out_scale
    if bias is not None:
        res = res + bias.double().reshape((1, -1) + (1,) * (res.dim() - 2))
    res = _ACTIVATIONS[activation](res).to(input.dtype)
    if out is None:
        return {"output": res}
    full = out.clone()
    full[:, out_channel_offset : out_channel_offset + res.shape[1]] = res
    return {"out": full}


def interpolate_neuron(
    input: torch.Tensor,
    size: Optional[int | tuple[int, ...]] = None,
    scale_factor: Optional[float | tuple[float, ...]] = None,
    mode: str = "nearest",
    align_corners: Optional[bool] = None,
    recompute_scale_factor: Optional[bool] = None,
    antialias: bool = False,
    platform: str = "trn2",
    out_scale: float = 1.0,
    bias: Optional[torch.Tensor] = None,
    activation: str = "none",
    lnc: int = 1,
) -> torch.Tensor:
    """
    activation(out_scale * F.interpolate(input, ...) + bias[c]) for torch-neuronx: the NKI kernel with its fused
    epilogue when interpolate_supported accepts the call (decided on the host from shapes and options, without
    tracing), else the same ops in torch (the framework's own lowering). When the input or the bias requires a
    gradient, the kernel runs only if interpolate_backward_supported accepts the backward too. The backward applies
    the activation's derivative in float32 torch ops (from the output for relu, sigmoid and tanh; from the
    pre-activation, recomputed by the kernel without its activation, for silu and gelu), sums the bias gradient, and
    runs interpolate_backward on out_scale times the result. Needs torch-neuronx; use inside a
    torch.compile(backend="neuron") region.

    Args:
        input (torch.Tensor): [N, C, H, W], [N, C, W] or [N, C, D, H, W] input on the neuron device.
        size (Optional[int | tuple[int, ...]]): As F.interpolate.
        scale_factor (Optional[float | tuple[float, ...]]): As F.interpolate.
        mode, align_corners, recompute_scale_factor, antialias: As F.interpolate.
        platform (str): The Neuron platform the call compiles for ("trn2").
        out_scale (float): Factor of the resized values.
        bias (Optional[torch.Tensor]): [C] per-channel bias added after out_scale.
        activation (str): "none", "relu", "sigmoid", "tanh", "silu" or "gelu", applied last.
        lnc (int): The logical NeuronCore size (1 or 2): with 2 the kernels run as two programs.

    Returns:
        torch.Tensor: The resized input, after the epilogue.
    """
    dtype = _TORCH_DTYPE_NAMES.get(input.dtype, str(input.dtype))
    options = (size, scale_factor, mode, align_corners, recompute_scale_factor)
    bias_shape = None if bias is None else tuple(bias.shape)
    ok, _ = interpolate_supported(
        tuple(input.shape),
        *options,
        dtype=dtype,
        platform=platform,
        antialias=antialias,
        lnc=lnc,
        out_scale=out_scale,
        bias_shape=bias_shape,
        activation=activation,
    )
    if ok and bias is not None:
        ok = bias.dtype == input.dtype or bias.dtype == torch.float32
    if ok and (input.requires_grad or (bias is not None and bias.requires_grad)):
        ok, _ = interpolate_backward_supported(
            tuple(input.shape), *options, dtype=dtype, platform=platform, lnc=lnc, antialias=antialias
        )
    if not ok:
        resized = F.interpolate(
            input,
            size=size,
            scale_factor=scale_factor,
            mode=mode,
            align_corners=align_corners,
            recompute_scale_factor=recompute_scale_factor,
            antialias=antialias,
        )
        return _epilogue_torch(resized, out_scale, bias, activation)
    return _InterpolateFunction.apply(input, bias, options + (antialias,), (float(out_scale), activation), lnc)


def _epilogue_torch(t: torch.Tensor, out_scale: float, bias: Optional[torch.Tensor], activation: str) -> torch.Tensor:
    """activation(out_scale * t + bias[c]) in torch ops (the fallback of interpolate_neuron)."""
    if out_scale != 1.0:
        t = t * out_scale
    if bias is not None:
        t = t + bias.to(t.dtype).reshape((1, -1) + (1,) * (t.dim() - 2))
    return _ACTIVATIONS[activation](t)


def _kernel(name: str, lnc: int):
    """The NKI kernel interpolate or interpolate_backward wrapped for torch-neuronx (two programs at lnc=2)."""
    wrap_nki = importlib.import_module("torch_neuronx.nki_hop").wrap_nki
    fn = wrap_nki(getattr(importlib.import_module(__package__ + ".interpolate"), name))
    if lnc == 2:
        fn = fn[2]
    return fn


def _forward_kernel(input: torch.Tensor, options: tuple, out_scale: float, bias, activation: str, lnc: int):
    """The interpolate kernel with its epilogue (the epilogue arguments only when there is one)."""
    fn = _kernel("interpolate", lnc)
    if out_scale == 1.0 and bias is None and activation == "none":
        return fn(input, *options)
    return fn(input, *options, out_scale, bias, activation)


def _activation_grad(activation: str, out: torch.Tensor, pre: Optional[torch.Tensor]) -> torch.Tensor:
    """d activation / d pre-activation in float32: from the output (relu, sigmoid, tanh) or the pre-activation."""
    if activation == "relu":
        return (out > 0).to(torch.float32)
    if activation == "sigmoid":
        o = out.float()
        return o * (1.0 - o)
    if activation == "tanh":
        o = out.float()
        return 1.0 - o * o
    if pre is None:
        raise ValueError(f"the derivative of {activation} needs the pre-activation")
    z = pre.float()
    if activation == "silu":
        sig = torch.sigmoid(z)
        return sig * (1.0 + z * (1.0 - sig))
    # gelu (erf): Phi(z) + z phi(z)
    return 0.5 * (1.0 + torch.erf(z * _INV_SQRT2)) + z * torch.exp(-0.5 * z * z) * _INV_SQRT_2PI


class _InterpolateFunction(torch.autograd.Function):
    """interpolate (with its fused epilogue) forward and interpolate_backward as one differentiable op."""

    @staticmethod
    def forward(*args, **kwargs):
        ctx, input, bias, options, epi, lnc = args
        out_scale, activation = epi
        ctx.options = options
        ctx.epi = epi
        ctx.lnc = lnc
        ctx.input_size = tuple(input.shape)
        ctx.bias_dtype = None if bias is None else bias.dtype
        out = _forward_kernel(input, options, out_scale, bias, activation, lnc)
        ctx.save_for_backward(input, bias, out)
        return out

    @staticmethod
    def backward(ctx, *grad_outputs):
        (grad_output,) = grad_outputs
        input, bias, out = ctx.saved_tensors
        out_scale, activation = ctx.epi
        grad = grad_output
        if activation != "none":
            pre = None
            if activation == "silu" or activation == "gelu":
                pre = _forward_kernel(input, ctx.options, out_scale, bias, "none", ctx.lnc)
            grad = grad_output.float() * _activation_grad(activation, out, pre)
        grad_bias = None
        if bias is not None and ctx.needs_input_grad[1]:
            dims = [0] + list(range(2, grad.dim()))
            grad_bias = grad.float().sum(dim=dims).to(ctx.bias_dtype)
        grad_input = None
        if ctx.needs_input_grad[0]:
            if out_scale != 1.0:
                grad = grad * out_scale
            grad = grad.to(input.dtype).contiguous()
            grad_input = _kernel("interpolate_backward", ctx.lnc)(grad, ctx.input_size, *ctx.options)
        return grad_input, grad_bias, None, None, None


def interpolate_backward_torch_ref(
    grad_output: torch.Tensor,
    input_size: tuple,
    size: Optional[int | tuple[int, ...]] = None,
    scale_factor: Optional[float | tuple[float, ...]] = None,
    mode: str = "nearest",
    align_corners: Optional[bool] = None,
    recompute_scale_factor: Optional[bool] = None,
    antialias: bool = False,
) -> dict[str, torch.Tensor]:
    """
    PyTorch reference of interpolate_backward: the gradient of F.interpolate with respect to its input, by autograd in
    float64 on the call's (possibly 16-bit) grad_output values, returned in grad_output's dtype.

    Args:
        grad_output (torch.Tensor): The forward output's gradient.
        input_size (tuple): The forward input's shape.
        size, scale_factor, mode, align_corners, recompute_scale_factor, antialias: As F.interpolate.

    Returns:
        dict[str, torch.Tensor]: ``{"grad_input": [input_size]}``.
    """
    x = torch.zeros(tuple(input_size), dtype=torch.float64, requires_grad=True)
    out = F.interpolate(
        x,
        size=size,
        scale_factor=scale_factor,
        mode=mode,
        align_corners=align_corners,
        recompute_scale_factor=recompute_scale_factor,
        antialias=antialias,
    )
    out.backward(grad_output.double())
    return {"grad_input": x.grad.to(grad_output.dtype)}
