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

"""PyTorch reference implementation for the exact k-nearest-neighbour kernel."""

import torch


def knn_points_torch_ref(queries: torch.Tensor, points: torch.Tensor, k: int) -> dict[str, torch.Tensor]:
    """
    PyTorch reference of knn_points: the k nearest points (squared Euclidean distance) of every query.

    Distances are computed in fp64 from coordinate differences (no |q|^2 + |p|^2 - 2 q.p cancellation), in chunks
    of queries to bound memory.

    Args:
        queries (torch.Tensor): [B, M, D] query coordinates.
        points (torch.Tensor): [B, N, D] point coordinates.
        k (int): Number of neighbours per query.

    Returns:
        dict[str, torch.Tensor]: ``{"dists": [B, M, k] float32 ascending squared distances,
        "idx": [B, M, k] int32 point indices}``.
    """
    q = queries.double()
    p = points.double()
    B, M, _ = q.shape
    chunk = max(1, (1 << 24) // max(1, p.shape[1]))
    dists = []
    idx = []
    for m0 in range(0, M, chunk):
        d2 = torch.cdist(q[:, m0 : m0 + chunk], p, compute_mode="donot_use_mm_for_euclid_dist") ** 2
        v, i = torch.topk(d2, k, dim=-1, largest=False, sorted=True)
        dists.append(v)
        idx.append(i)
    return {"dists": torch.cat(dists, 1).float(), "idx": torch.cat(idx, 1).int()}
