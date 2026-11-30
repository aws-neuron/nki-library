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

"""PyTorch reference for ms_deformable_attention_sbuf_gather: the semantics of ms_deformable_attention_torch_ref."""

import torch

from .ms_deformable_attention_torch import ms_deformable_attention_torch_ref


def ms_deformable_attention_sbuf_gather_torch_ref(
    value: torch.Tensor,
    spatial_shapes,
    level_start_index,
    sampling_locations: torch.Tensor,
    attention_weights: torch.Tensor,
    value_layout: str = "BLNC",
    sampling_locations_layout: str = "BQHLP2",
    align_corners: bool = False,
    padding_mode: str = "zeros",
) -> dict[str, torch.Tensor]:
    """Multi-scale deformable attention forward, as ms_deformable_attention_torch_ref computes it.

    Returns:
        dict[str, torch.Tensor]: ``{"output": (B, N_q, N_h * C_h)}``.
    """
    output = ms_deformable_attention_torch_ref(
        value,
        spatial_shapes,
        level_start_index,
        sampling_locations,
        attention_weights,
        value_layout=value_layout,
        sampling_locations_layout=sampling_locations_layout,
        align_corners=align_corners,
        padding_mode=padding_mode,
    )
    return {"output": output}
