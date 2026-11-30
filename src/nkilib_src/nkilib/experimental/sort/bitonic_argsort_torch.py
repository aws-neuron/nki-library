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

"""PyTorch reference for the bitonic_argsort subkernel."""

import torch


def bitonic_argsort_torch_ref(
    data: torch.Tensor,
    descending: bool = False,
    output_in_sbuf: bool = False,
) -> torch.Tensor:
    """
    Stable argsort along the last dimension, as bitonic_argsort computes it.

    Args:
        data (torch.Tensor): [R, N] or [N], fp32, bf16, fp16 or int32.
        descending (bool): Sort largest first (NaN first).
        output_in_sbuf (bool): Accepted for signature parity with the kernel.

    Returns:
        torch.Tensor: [R, N] (or [N]) int32 indices of torch.sort(stable=True).
    """
    return torch.sort(data, dim=-1, descending=descending, stable=True).indices.to(torch.int32)
