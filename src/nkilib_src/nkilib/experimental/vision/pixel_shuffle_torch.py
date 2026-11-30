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

"""PyTorch reference implementations and dispatching wrappers for the pixel_shuffle and pixel_unshuffle kernels."""

import importlib

import torch
import torch.nn.functional as F

from .pixel_shuffle import pixel_shuffle_supported, pixel_unshuffle_supported

_TORCH_DTYPE_NAMES = {torch.float32: "float32", torch.bfloat16: "bfloat16", torch.float16: "float16"}


def pixel_shuffle_torch_ref(input: torch.Tensor, upscale_factor: int) -> dict[str, torch.Tensor]:
    """
    PyTorch reference of pixel_shuffle: torch.nn.functional.pixel_shuffle (a permutation: the kernel matches it
    bit for bit).

    Args:
        input (torch.Tensor): [*, C r^2, H, W] input.
        upscale_factor (int): r.

    Returns:
        dict[str, torch.Tensor]: ``{"output": [*, C, H r, W r]}``.
    """
    return {"output": F.pixel_shuffle(input, upscale_factor)}


def pixel_unshuffle_torch_ref(input: torch.Tensor, downscale_factor: int) -> dict[str, torch.Tensor]:
    """
    PyTorch reference of pixel_unshuffle: torch.nn.functional.pixel_unshuffle.

    Args:
        input (torch.Tensor): [*, C, H r, W r] input.
        downscale_factor (int): r.

    Returns:
        dict[str, torch.Tensor]: ``{"output": [*, C r^2, H, W]}``.
    """
    return {"output": F.pixel_unshuffle(input, downscale_factor)}


def pixel_shuffle_neuron(input: torch.Tensor, upscale_factor: int, platform: str = "trn2", lnc: int = 1):
    """
    F.pixel_shuffle for torch-neuronx: the NKI kernel when pixel_shuffle_supported accepts the call and
    pixel_unshuffle_supported accepts its backward (decided on the host from shapes, without tracing), else
    F.pixel_shuffle itself. The backward of a pixel shuffle is the pixel unshuffle of the gradient, so it runs on the
    pixel_unshuffle kernel. Needs torch-neuronx; use inside a torch.compile(backend="neuron") region.

    Args:
        input (torch.Tensor): [*, C r^2, H, W] on the neuron device.
        upscale_factor (int): r.
        platform (str): The Neuron platform the call compiles for ("trn2").
        lnc (int): The logical NeuronCore size (1 or 2): with 2 the kernels run as two programs.

    Returns:
        torch.Tensor: [*, C, H r, W r].
    """
    return _dispatch(input, upscale_factor, True, platform, lnc)


def pixel_unshuffle_neuron(input: torch.Tensor, downscale_factor: int, platform: str = "trn2", lnc: int = 1):
    """
    F.pixel_unshuffle for torch-neuronx (see pixel_shuffle_neuron); its backward runs on the pixel_shuffle kernel.

    Args:
        input (torch.Tensor): [*, C, H r, W r] on the neuron device.
        downscale_factor (int): r.
        platform (str): The Neuron platform the call compiles for ("trn2").
        lnc (int): The logical NeuronCore size (1 or 2).

    Returns:
        torch.Tensor: [*, C r^2, H, W].
    """
    return _dispatch(input, downscale_factor, False, platform, lnc)


def _dispatch(input: torch.Tensor, factor: int, shuffle: bool, platform: str, lnc: int) -> torch.Tensor:
    """The kernel of either op when both directions are supported, else torch's op."""
    dtype = _TORCH_DTYPE_NAMES.get(input.dtype, str(input.dtype))
    shape = tuple(input.shape)
    if shuffle:
        ok, _ = pixel_shuffle_supported(shape, factor, dtype=dtype, platform=platform, lnc=lnc)
    else:
        ok, _ = pixel_unshuffle_supported(shape, factor, dtype=dtype, platform=platform, lnc=lnc)
    if ok and input.requires_grad:
        out_shape = _out_shape(shape, factor, shuffle)
        if shuffle:
            ok, _ = pixel_unshuffle_supported(out_shape, factor, dtype=dtype, platform=platform, lnc=lnc)
        else:
            ok, _ = pixel_shuffle_supported(out_shape, factor, dtype=dtype, platform=platform, lnc=lnc)
    if not ok:
        if shuffle:
            return F.pixel_shuffle(input, factor)
        return F.pixel_unshuffle(input, factor)
    return _ShuffleFunction.apply(input, factor, shuffle, lnc)


def _out_shape(shape: tuple, factor: int, shuffle: bool) -> tuple:
    """The output shape of either op."""
    lead = shape[:-3]
    C, H, W = shape[-3:]
    if shuffle:
        return lead + (C // (factor * factor), H * factor, W * factor)
    return lead + (C * factor * factor, H // factor, W // factor)


def _kernel(name: str, lnc: int):
    """The NKI kernel pixel_shuffle or pixel_unshuffle wrapped for torch-neuronx (two programs at lnc=2)."""
    wrap_nki = importlib.import_module("torch_neuronx.nki_hop").wrap_nki
    fn = wrap_nki(getattr(importlib.import_module(__package__ + ".pixel_shuffle"), name))
    if lnc == 2:
        fn = fn[2]
    return fn


class _ShuffleFunction(torch.autograd.Function):
    """pixel_shuffle or pixel_unshuffle forward, the other kernel as its exact backward."""

    @staticmethod
    def forward(*args, **kwargs):
        ctx, input, factor, shuffle, lnc = args
        ctx.factor = factor
        ctx.shuffle = shuffle
        ctx.lnc = lnc
        return _kernel("pixel_shuffle" if shuffle else "pixel_unshuffle", lnc)(input, factor)

    @staticmethod
    def backward(ctx, *grad_outputs):
        (grad_output,) = grad_outputs
        name = "pixel_unshuffle" if ctx.shuffle else "pixel_shuffle"
        grad_input = _kernel(name, ctx.lnc)(grad_output.contiguous(), ctx.factor)
        return grad_input, None, None, None
