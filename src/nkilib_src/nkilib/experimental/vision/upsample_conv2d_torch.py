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

"""PyTorch reference implementation and dispatching wrapper of the upsample_conv2d kernel."""

import importlib
from typing import Optional

import torch
import torch.nn.functional as F

from .upsample_conv2d import upsample_conv2d_supported

_TORCH_DTYPE_NAMES = {torch.float32: "float32", torch.bfloat16: "bfloat16", torch.float16: "float16"}


def upsample_conv2d_torch_ref(
    input: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor] = None
) -> dict[str, torch.Tensor]:
    """
    PyTorch reference of upsample_conv2d: F.conv2d(F.interpolate(input, scale_factor=2, mode="nearest"), weight,
    bias, padding=1).

    Args:
        input (torch.Tensor): [N, C_in, H, W] input.
        weight (torch.Tensor): [C_out, C_in, 3, 3] weights.
        bias (Optional[torch.Tensor]): [C_out] bias, or None.

    Returns:
        dict[str, torch.Tensor]: ``{"output": [N, C_out, 2 H, 2 W]}``.
    """
    upsampled = F.interpolate(input, scale_factor=2, mode="nearest")
    if bias is not None:
        bias = bias.to(upsampled.dtype)
    return {"output": F.conv2d(upsampled, weight, bias, padding=1)}


def upsample_conv2d_neuron(
    input: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor] = None, platform: str = "trn2"
) -> torch.Tensor:
    """
    F.conv2d(F.interpolate(input, scale_factor=2, mode="nearest"), weight, bias, padding=1) for torch-neuronx: the
    NKI kernel when upsample_conv2d_supported accepts the call (decided on the host from shapes, without tracing),
    the weight has the input's dtype and no gradient is needed, else the same ops in torch (the framework's own
    lowering). The kernel has no backward, so a call that needs a gradient (grad mode on and an argument that
    requires one) runs torch's ops. Needs torch-neuronx; use inside a torch.compile(backend="neuron") region.

    Args:
        input (torch.Tensor): [N, C_in, H, W] on the neuron device.
        weight (torch.Tensor): [C_out, C_in, 3, 3] (an nn.Conv2d weight).
        bias (Optional[torch.Tensor]): [C_out], or None.
        platform (str): The Neuron platform the call compiles for ("trn2").

    Returns:
        torch.Tensor: [N, C_out, 2 H, 2 W].
    """
    dtype = _TORCH_DTYPE_NAMES.get(input.dtype, str(input.dtype))
    bias_shape = None if bias is None else tuple(bias.shape)
    ok, _ = upsample_conv2d_supported(
        tuple(input.shape), tuple(weight.shape), bias_shape, dtype=dtype, platform=platform
    )
    if ok:
        ok = weight.dtype == input.dtype and (bias is None or bias.dtype in _TORCH_DTYPE_NAMES)
    if ok and torch.is_grad_enabled():
        ok = not (input.requires_grad or weight.requires_grad or (bias is not None and bias.requires_grad))
    if not ok:
        return upsample_conv2d_torch_ref(input, weight, bias)["output"]
    wrap_nki = importlib.import_module("torch_neuronx.nki_hop").wrap_nki
    kernel = wrap_nki(importlib.import_module(__package__ + ".upsample_conv2d").upsample_conv2d)
    if bias is None:
        return kernel(input.contiguous(), weight.contiguous())
    return kernel(input.contiguous(), weight.contiguous(), bias.contiguous())
