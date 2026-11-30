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

"""PyTorch references for the grouped_mm kernels."""

import torch

from ._plan import DMA_TRANSPOSE


def _ranges(offs: torch.Tensor) -> list[tuple[int, int]]:
    ends = offs.to(torch.int64).tolist()
    return list(zip([0] + ends[:-1], ends))


def grouped_mm_2d_3d_torch_ref(
    a: torch.Tensor,
    b: torch.Tensor,
    offs: torch.Tensor,
    b_transposed: bool = False,
    dma_transpose: bool = DMA_TRANSPOSE,
    zero_unassigned_rows: bool = True,
) -> dict[str, torch.Tensor]:
    """
    Reference for grouped_mm_2d_3d: out[i] = a[i] @ b[e] for row i of expert e, in fp32.

    Args:
        a (torch.Tensor): [R, D] token rows.
        b (torch.Tensor): [E, D, F] expert matrices, or [E, F, D] if b_transposed.
        offs (torch.Tensor): [E] cumulative expert end offsets.
        b_transposed (bool): b holds each expert as [F, D].
        dma_transpose (bool): Accepted for signature parity with the kernel.
        zero_unassigned_rows (bool): Accepted for signature parity with the kernel; the reference always zeroes them.

    Returns:
        dict[str, torch.Tensor]: "out" [R, F] float32; rows offs[E - 1]: are zero.
    """
    weights = b.float().transpose(-2, -1) if b_transposed else b.float()
    out = torch.zeros(a.shape[0], weights.shape[2], dtype=torch.float32)
    for expert, (start, end) in enumerate(_ranges(offs)):
        out[start:end] = a[start:end].float() @ weights[expert]
    return {"out": out}


def grouped_mm_2d_2d_torch_ref(a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor) -> dict[str, torch.Tensor]:
    """
    Reference for grouped_mm_2d_2d: out[e] = a[rows_e].T @ b[rows_e], in fp32.

    Args:
        a (torch.Tensor): [T, D1] token rows.
        b (torch.Tensor): [T, D2] token rows.
        offs (torch.Tensor): [E] cumulative expert end offsets.

    Returns:
        dict[str, torch.Tensor]: "out" [E, D1, D2] float32; an expert with no rows gets zeros.
    """
    out = torch.zeros(offs.shape[0], a.shape[1], b.shape[1], dtype=torch.float32)
    for expert, (start, end) in enumerate(_ranges(offs)):
        out[expert] = a[start:end].float().T @ b[start:end].float()
    return {"out": out}
