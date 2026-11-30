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

"""PyTorch reference for the bitonic_sort kernel."""

import torch


def bitonic_sort_torch_ref(
    x: torch.Tensor,
    descending: bool = False,
    stable: bool = False,
    values_only: bool = False,
    lengths: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """
    Row-wise sort matching bitonic_sort: torch.sort along the last dimension with int32 indices.

    The kernel's result is always stable, so the reference always sorts stably; for stable=False any
    order of equal keys is a valid result and the tests compare those modes up to ties.

    Args:
        x (torch.Tensor): [R, N], fp32, bf16, fp16 or int32 input.
        descending (bool): Sort largest first (NaN first).
        stable (bool): Accepted for signature parity with the kernel.
        values_only (bool): Return only the values.
        lengths (torch.Tensor | None): [R] int32, optional. Row r sorts only x[r, :lengths[r]] (clamped to
            [0, N]); the positions after it keep x's values and their own indices.

    Returns:
        dict[str, torch.Tensor]: "values" [R, N] in x's dtype and, unless values_only, "indices" [R, N] int32.
    """
    if lengths is None:
        values, indices = torch.sort(x, dim=-1, descending=descending, stable=True)
    else:
        row_len = x.shape[-1]
        values = x.clone()
        indices = torch.arange(row_len).expand(x.shape).clone()
        for row, length in enumerate(lengths.clamp(0, row_len).tolist()):
            values[row, :length], indices[row, :length] = torch.sort(
                x[row, :length], descending=descending, stable=True
            )
    if values_only:
        return {"values": values}
    return {"values": values, "indices": indices.to(torch.int32)}
