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

"""PyTorch reference for kda_spec_verify: the fp32 token-by-token gated delta rule over the commit then the window tokens."""

import torch


def _gated_delta_step(
    state: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, beta: torch.Tensor
) -> torch.Tensor:
    """One token of the KDA recurrence for every (sequence, head) pair.

    state [B, H, D, D] (key, value), k, v, g [B, H, D], beta [B, H]:
        S = diag(exp(g)) S
        S = S + beta k (v - S^T k)^T
    """
    state = state * g.exp().unsqueeze(-1)
    pred = torch.einsum("bhk,bhkv->bhv", k, state)
    return state + torch.einsum("bhk,bhv->bhkv", k * beta.unsqueeze(-1), v - pred)


def kda_spec_verify_torch_ref(
    state: torch.Tensor,
    has_initial_state: torch.Tensor,
    commit_k: torch.Tensor,
    commit_v: torch.Tensor,
    commit_g: torch.Tensor,
    commit_beta: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
) -> dict:
    """KDA speculative-decoding verify step, token by token in fp32.

    Args mirror ``kda_spec_verify``: ``state`` [B, H, D, D], ``has_initial_state`` [B, 1]
    (0 for a new sequence, whose state is taken as zero and never read), commit and window
    ``k``, ``v``, ``g`` (and window ``q``) [B, RW, H, D], ``beta`` [B, RW, H].

    Returns:
        dict with ``out`` [B, RW, H, D], the window tokens' outputs from the committed
        state, and ``committed_state`` [B, H, D, D], the state after the commit tokens.
    """
    B, RW, H, D = q.shape
    keep = has_initial_state.reshape(B, 1, 1, 1) != 0
    S = torch.where(keep, state.float(), torch.zeros((), dtype=torch.float32))
    for t in range(RW):
        S = _gated_delta_step(
            S, commit_k[:, t].float(), commit_v[:, t].float(), commit_g[:, t].float(), commit_beta[:, t].float()
        )
    committed_state = S
    out = torch.zeros((B, RW, H, D), dtype=torch.float32)
    for t in range(RW):
        S = _gated_delta_step(S, k[:, t].float(), v[:, t].float(), g[:, t].float(), beta[:, t].float())
        out[:, t] = torch.einsum("bhk,bhkv->bhv", q[:, t].float(), S)
    return {"out": out, "committed_state": committed_state}
