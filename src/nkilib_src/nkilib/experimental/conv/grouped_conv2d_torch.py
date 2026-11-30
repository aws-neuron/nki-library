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

"""PyTorch reference implementation of grouped_conv2d for kernel testing."""

from typing import Optional

import torch
import torch.nn.functional as F

from ...core.utils.common_types import ActFnType

# The kernel's activations (get_nl_act_fn_from_type) as torch functions. Swish is nl.gelu_apprx_sigmoid,
# x * sigmoid(1.702 * x), not SiLU.
_TORCH_ACTIVATIONS = {
    ActFnType.SiLU: F.silu,
    ActFnType.Swish: lambda x: x * torch.sigmoid(1.702 * x),
    ActFnType.GELU: F.gelu,
    ActFnType.GELU_Tanh_Approx: lambda x: F.gelu(x, approximate="tanh"),
    ActFnType.ReLU: F.relu,
}


def grouped_conv2d_torch_ref(
    x_in: torch.Tensor,
    filters: torch.Tensor,
    groups: int,
    bias: Optional[torch.Tensor] = None,
    stride: tuple[int, int] = (1, 1),
    padding: tuple[int, int, int, int] = (0, 0, 0, 0),
    dilation: tuple[int, int] = (1, 1),
    activation_fn: Optional[ActFnType] = None,
) -> dict[str, torch.Tensor]:
    """
    PyTorch reference of grouped_conv2d: torch.nn.functional.conv2d(groups=groups), then the bias and the activation.

    Args:
        x_in (torch.Tensor): [B, C_in, H, W] input.
        filters (torch.Tensor): [K_h, K_w, C_in / groups, C_out] filters (the Conv2d weight permuted with (2, 3, 1, 0)).
        groups (int): Number of channel groups.
        bias (Optional[torch.Tensor]): [C_out] bias. Default None.
        stride (tuple[int, int]): (stride_h, stride_w). Default (1, 1).
        padding (tuple[int, int, int, int]): (pad_h_top, pad_h_bottom, pad_w_left, pad_w_right) zeros. Default 0.
        dilation (tuple[int, int]): (dilation_h, dilation_w). Default (1, 1).
        activation_fn (Optional[ActFnType]): Activation applied after the bias. Default None.

    Returns:
        dict[str, torch.Tensor]: {"out": [B, C_out, H_out, W_out]}.
    """
    pad_h_top, pad_h_bottom, pad_w_left, pad_w_right = padding
    x_padded = F.pad(x_in, (pad_w_left, pad_w_right, pad_h_top, pad_h_bottom), mode="constant", value=0)
    weight = filters.permute(3, 2, 0, 1)  # [C_out, C_in / groups, K_h, K_w]
    out = F.conv2d(x_padded, weight, bias=bias, stride=stride, dilation=dilation, groups=groups)
    if activation_fn != None:
        out = _TORCH_ACTIVATIONS[activation_fn](out)
    return {"out": out.detach()}
