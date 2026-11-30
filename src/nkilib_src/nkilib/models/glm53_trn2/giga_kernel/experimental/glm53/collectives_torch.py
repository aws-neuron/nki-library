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

"""Row collectives shared by the GLM5.3 gigakernel torch references."""

import neuron_dtypes as ndt
import numpy as np
import torch
import torch.distributed as dist


def all_gather_rows(rows: np.ndarray, group_size: int, pg) -> np.ndarray:
    """AllGather a ``[T_local, W]`` block and concatenate on the ROW axis.

    Args:
        rows (np.ndarray): [T_local, W] this rank's block.
        group_size (int): Ranks in the collective group.
        pg: The torch process group.

    Returns:
        np.ndarray: [T_local * group_size, W] in ``rows``' dtype.
    """
    local = torch.from_numpy(np.ascontiguousarray(rows).astype(np.float32))
    gathered = [torch.zeros_like(local) for _ in range(group_size)]
    dist.all_gather(gathered, local, group=pg)
    return ndt.static_cast(torch.cat(gathered, dim=0).numpy(), rows.dtype)


def reduce_scatter_rows(partial: np.ndarray, group_size: int, pg) -> np.ndarray:
    """Sum a ``[T_group, W]`` partial across the group and scatter the rows back.

    Args:
        partial (np.ndarray): [T_group, W] this rank's partial contribution.
        group_size (int): Ranks in the collective group.
        pg: The torch process group.

    Returns:
        np.ndarray: [T_group / group_size, W] fp32.
    """
    chunks = list(torch.from_numpy(np.ascontiguousarray(partial).astype(np.float32)).chunk(group_size, dim=0))
    out = torch.zeros_like(chunks[0])
    dist.reduce_scatter(out, chunks, op=dist.ReduceOp.SUM, group=pg)
    return out.numpy()
