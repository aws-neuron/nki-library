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

"""PyTorch reference for the 5-D grid sample kernel."""

import torch
import torch.nn.functional as F


def grid_sample_3d_torch_ref(
    input: torch.Tensor,
    grid: torch.Tensor,
    mode: str = "bilinear",
    padding_mode: str = "zeros",
    align_corners: bool = False,
) -> dict[str, torch.Tensor]:
    """
    PyTorch reference of grid_sample_3d: torch.nn.functional.grid_sample of the 5-D input, in float64 on the call's
    (possibly 16-bit) values, returned in the input's dtype.

    Args:
        input (torch.Tensor): [N, C, D, H, W].
        grid (torch.Tensor): [N, Do, Ho, Wo, 3], normalized (x, y, z) coordinates.
        mode (str): "bilinear" (trilinear) or "nearest".
        padding_mode (str): "zeros", "border" or "reflection".
        align_corners (bool): As torch.nn.functional.grid_sample.

    Returns:
        dict[str, torch.Tensor]: ``{"output": [N, C, Do, Ho, Wo]}``.
    """
    out = F.grid_sample(
        input.double(), grid.double(), mode=mode, padding_mode=padding_mode, align_corners=align_corners
    )
    return {"output": out.to(input.dtype)}
