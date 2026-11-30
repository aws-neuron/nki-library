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

"""PyTorch reference for GLM5.3's MoE routing (GlmMoeDsaTopkRouter, one expert group).

The bias is added to the sigmoid SCORES (not the logits) and only to select experts, the returned
weights are gathered from the PRE-bias scores, the L1 renormalization divides by (sum + 1e-20), and
the result is scaled by routed_scaling_factor. The gigakernel's router
(``experimental/glm53/moe_router.py``) implements the same math; the MoE layer's torch reference
calls this one.
"""

import torch


def router_topk_torch_ref(
    x: torch.Tensor,
    w: torch.Tensor,
    w_bias: torch.Tensor,
    expert_affinities: torch.Tensor | None,  # noqa: ARG001
    expert_index: torch.Tensor | None,  # noqa: ARG001
    k: int,
    routed_scaling_factor: float = 1.0,
):
    """GLM5.3 routing: sigmoid scores, bias-steered top-K selection, L1-normalized and scaled weights.

    Args:
        x: Input tensor [T, H].
        w: Router weight [H, E].
        w_bias: Router bias [1, E] or [E]; added to the sigmoid SCORES for expert selection only.
        expert_affinities: Unused; kept so callers pass the same arguments as the library router reference.
        expert_index: Unused; kept so callers pass the same arguments as the library router reference.
        k: Number of top experts to select per token.

    Returns:
        dict with keys:
            expert_index: [T, k] indices of the selected experts, best first
            expert_affinities: [T, E] L1-normalized, routed_scaling_factor-scaled PRE-bias scores of
                the selected experts, zero elsewhere

    Notes:
        - expert_index is returned in descending-score order. The gigakernel's router returns only the
          dense affinities: it keeps every expert whose biased score is at least the top_k-th value,
          which is the same set unless several experts tie at that value, when it keeps all of them.
    """
    # Router logits [T, E]. The bias does NOT join the logits: e_score_correction_bias is added to
    # the sigmoid SCORES and only to select experts, never to the returned weights.
    router_logits_out = x @ w

    T, E = router_logits_out.shape

    # scores = sigmoid(logits); scores_for_choice = scores + bias drives SELECTION ONLY.
    expert_affinities_full = torch.sigmoid(router_logits_out)
    scores_for_choice = expert_affinities_full + w_bias

    ind = torch.argsort(-scores_for_choice, dim=-1)
    expert_index_out = ind[..., :k]  # [T, k]

    # Gather the PRE-bias scores of the selected experts into a sparse [T, E] tensor, then L1
    # normalize per token and apply routed_scaling_factor.
    expert_affinities_select = torch.zeros((T, E), dtype=expert_affinities_full.dtype)
    for token_idx in range(T):
        for topk_idx in range(k):
            expert_idx = expert_index_out[token_idx][topk_idx]
            expert_affinities_select[token_idx][expert_idx] = expert_affinities_full[token_idx][expert_idx]

    denominator = torch.sum(expert_affinities_select, dim=1, keepdim=True) + 1e-20
    expert_affinities_out = expert_affinities_select / denominator * routed_scaling_factor

    return {
        "expert_index": expert_index_out,
        "expert_affinities": expert_affinities_out,
    }
