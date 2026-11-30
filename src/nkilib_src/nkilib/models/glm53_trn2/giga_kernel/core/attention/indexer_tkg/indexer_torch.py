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

"""
Torch references for the GLM5.3 DSA indexer kernels.

Written against ``modeling_glm_moe_dsa.py``'s ``GlmMoeDsaIndexer``, with the one documented departure the
kernels make on purpose: the score is ranked in bfloat16, because ``nisa.topk`` accepts nothing else. It is
reproduced here rather than papered over, so the tests measure the kernels against what they are specified
to do.
"""

import numpy as np
import torch

SNAKE_PARTITIONS = 16
"""Partitions ``nisa.topk`` devotes to one logical row. Fixes the candidate slot order below."""

MASK_BOUND = 1.0e30
"""Magnitude of the residency clamp. Must match ``indexer_constants.MASK_BOUND``."""


def indexer_residency_mask_np(positions, key_base: int, num_keys: int, num_tokens: int) -> np.ndarray:
    """
    Host-side twin of ``indexer_residency_mask``: the additive key-residency mask in the score loop's
    key-major layout, ``[128, (num_keys / 128) * num_tokens]`` fp32 with element
    ``[p, tile * num_tokens + t]`` being ``0.0`` if ``key_base + tile * 128 + p < positions[0]`` and
    ``-MASK_BOUND`` otherwise, for every token ``t``.
    """
    n_tiles = num_keys // 128
    key_pos = key_base + np.arange(num_keys, dtype=np.int64).reshape(n_tiles, 128).T  # [p, tile]
    tile_mask = np.where(key_pos < int(positions[0]), 0.0, -MASK_BOUND).astype(np.float32)
    return np.repeat(tile_mask[:, :, None], num_tokens, axis=2).reshape(128, n_tiles * num_tokens)


def indexer_residency_keep_np(mask_add: np.ndarray, num_keys: int, num_tokens: int) -> np.ndarray:
    """``[num_tokens, num_keys]`` bool keep set decoded from the key-major additive mask."""
    n_tiles = num_keys // 128
    m = np.asarray(mask_add, dtype=np.float32).reshape(128, n_tiles, num_tokens)  # [p, tile, t]
    return np.transpose(m, (2, 1, 0)).reshape(num_tokens, num_keys) == 0.0


def indexer_q_proj_torch_ref(
    q_resid: torch.Tensor,  # [T_q, q_lora_rank]
    wq_b: torch.Tensor,  # [q_lora_rank, q_shard]
) -> dict[str, torch.Tensor]:
    """
    Reference for the column-sharded indexer query up-projection.

    No RoPE and no norm, matching the kernel: RoPE needs whole heads and so runs after the gather, and
    the reference applies no second norm to an already-normalized latent.
    """

    return {"q_shard": torch.matmul(q_resid, wq_b)}


def indexer_kv_score_reference(
    q: torch.Tensor,  # [T_q, num_heads * head_dim]  COMPLETE, post all-to-all
    hidden_states: torch.Tensor,  # [T_q, hidden]
    wk: torch.Tensor,  # [hidden, head_dim]
    k_norm_weight: torch.Tensor,  # [1, head_dim] fp32
    k_norm_bias: torch.Tensor,  # [1, head_dim] fp32
    weights_proj: torch.Tensor,  # [hidden, num_heads]
    cos: torch.Tensor,  # [T_q, rope_dim // 2]
    sin: torch.Tensor,  # [T_q, rope_dim // 2]
    k_cache: torch.Tensor,  # [num_keys, head_dim]
    new_slot_mapping: torch.Tensor,  # [T_q] int32
    positions: torch.Tensor,  # [T_q] int32
    mask_add: torch.Tensor,  # [128, (num_keys / 128) * T_q] fp32 KEY-MAJOR, 0.0 keep / -MASK_BOUND drop
    num_heads: int,
    rope_dim: int,
    key_base: int,
    norm_eps: float = 1e-6,
    rank_in_bf16: bool = True,
    key_start: int = 0,
    key_count: int = -1,
    write_key_cache: bool = True,
    scores_out: torch.Tensor = None,  # noqa: ARG001 -- output placement only
) -> dict[str, torch.Tensor]:
    """
    Reference for the key projection, RoPE, cache write, and head-reduced score.

    ``index_scores`` holds local keys ``[key_start, key_start + key_count)``; the cache write is
    skipped unless ``write_key_cache``.

    The prior cache is scored before the write, ``k_new`` is scored directly, and the owned causal
    sibling scores are overlaid into the local candidate row.
    """

    tokens, hidden = hidden_states.shape
    head_dim = wk.shape[1]
    num_keys = k_cache.shape[0]

    # --- this step's key: project, LayerNorm, rotate the LEADING rope_dim ---
    k_new = _layernorm(torch.matmul(hidden_states, wk), k_norm_weight, k_norm_bias, norm_eps)
    k_new = _rope_leading(k_new.unsqueeze(1), cos.unsqueeze(1), sin.unsqueeze(1), rope_dim).squeeze(1)

    prior_cache = k_cache.clone()
    cache = k_cache.clone()
    slots = new_slot_mapping.reshape(-1).long()
    for i in range(slots.numel()):
        if write_key_cache and 0 <= slots[i] < num_keys:
            cache[slots[i]] = k_new[i].to(cache.dtype)

    # --- query: rotate the leading rope_dim of every head ---
    q_heads = q.reshape(tokens, num_heads, head_dim)
    q_rot = _rope_leading(q_heads, cos.unsqueeze(1), sin.unsqueeze(1), rope_dim).float()

    # --- score, in fp32 as the reference does, then narrowed once on the way out ---
    raw = torch.einsum("thd,ed->the", q_rot, prior_cache.float()) * (float(head_dim) ** -0.5)
    scores = torch.relu(raw)

    w = torch.matmul(hidden_states.float(), weights_proj.float()) * (float(num_heads) ** -0.5)
    index_scores = torch.einsum("th,the->te", w, scores)

    # Residency mask: keep a key only if its GLOBAL position precedes this step's own tokens. The
    # kernel receives that decision as the precomputed additive mask (indexer_residency_mask_np); the
    # reference reads the keep set off it and applies the clamp the model semantics call for.
    keep = torch.as_tensor(indexer_residency_keep_np(mask_add, num_keys, tokens))
    index_scores = torch.minimum(index_scores, torch.where(keep, MASK_BOUND, -MASK_BOUND))
    current_raw = torch.einsum("thd,id->thi", q_rot, k_new.float()) * (float(head_dim) ** -0.5)
    current_scores = torch.einsum("th,thi->ti", w, torch.relu(current_raw))
    index_scores = _overlay_current_scores(
        index_scores,
        current_scores,
        new_slot_mapping,
        positions,
        key_base,
    )

    if key_count < 0:
        key_count = num_keys - key_start
    index_scores = index_scores[:, key_start : key_start + key_count]
    return {
        "index_scores": index_scores.to(torch.bfloat16) if rank_in_bf16 else index_scores,
        "k_cache": cache,
    }


def indexer_kv_score_torch_ref(
    q: torch.Tensor,
    hidden_states: torch.Tensor,
    wk: torch.Tensor,
    k_norm_weight: torch.Tensor,
    k_norm_bias: torch.Tensor,
    weights_proj: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    k_cache: torch.Tensor,
    new_slot_mapping: torch.Tensor,
    positions: torch.Tensor,
    mask_add: torch.Tensor,
    num_heads: int,
    rope_dim: int,
    key_base: int,
    norm_eps: float = 1e-6,
    key_start: int = 0,
    key_count: int = -1,
    write_key_cache: bool = True,
    scores_out: torch.Tensor = None,
) -> dict[str, torch.Tensor]:
    """``indexer_kv_score``'s reference at the kernel's signature: bf16 scores, as the kernel writes them.
    See ``indexer_kv_score_reference``."""
    return indexer_kv_score_reference(
        q,
        hidden_states,
        wk,
        k_norm_weight,
        k_norm_bias,
        weights_proj,
        cos,
        sin,
        k_cache,
        new_slot_mapping,
        positions,
        mask_add,
        num_heads,
        rope_dim,
        key_base,
        norm_eps=norm_eps,
        key_start=key_start,
        key_count=key_count,
        write_key_cache=write_key_cache,
        scores_out=scores_out,
    )


def _overlay_current_scores(
    index_scores: torch.Tensor,
    current_scores: torch.Tensor,
    new_slot_mapping: torch.Tensor,
    positions: torch.Tensor,
    key_base: int,
) -> torch.Tensor:
    """Overlay owned causal current-key scores into a clone of the prior-cache score matrix."""
    out = index_scores.clone()
    num_keys = out.shape[1]
    slots = new_slot_mapping.reshape(-1).long()
    pos = positions.reshape(-1).long()
    for query in range(pos.numel()):
        for sibling in range(pos.numel()):
            slot = int(slots[sibling])
            owned = 0 <= slot < num_keys and key_base + slot == int(pos[sibling])
            if owned and int(pos[sibling]) <= int(pos[query]):
                out[query, slot] = current_scores[query, sibling]
    return out


def indexer_topk_local_reference(
    index_scores: torch.Tensor,  # [T_q, num_candidates] bf16
    topk: int,
    key_base: int,
    rank_in_bf16: bool = True,
) -> dict[str, torch.Tensor]:
    """
    Reference for stage 1 of the context-parallel top-k.

    Reproduces the kernel's SLOT ORDER as well as its selection, because both are part of the contract
    the merge stage reads. ``nisa.topk`` returns its results snaked and in ASCENDING value order, so
    output ordinal ``o`` -- the ``o``-th smallest of the selected set -- lands at slot
    ``(o % 16) * (topk // 16) + (o // 16)``.

    Tie order is left to the hardware, so a test comparing slots elementwise will disagree on the
    threshold tie group. Compare the selected multiset instead; in bfloat16 that group is routinely
    tens of keys wide.
    """

    tokens, num_candidates = index_scores.shape
    k_cols = topk // SNAKE_PARTITIONS

    scores_f32 = index_scores.float()
    values = torch.zeros((tokens, topk), dtype=torch.float32)
    positions = torch.full((tokens, topk), -1, dtype=torch.int32)

    for t in range(tokens):
        # Ascending, so ordinal 0 is the smallest of the selected set.
        top = torch.topk(scores_f32[t], topk, largest=True)
        order = torch.argsort(top.values)
        sel_val = top.values[order]
        sel_idx = top.indices[order]

        for ordinal in range(topk):
            slot = (ordinal % SNAKE_PARTITIONS) * k_cols + (ordinal // SNAKE_PARTITIONS)
            values[t, slot] = sel_val[ordinal]
            live = sel_val[ordinal] > -0.5 * MASK_BOUND
            positions[t, slot] = int(key_base + sel_idx[ordinal]) if live else -1

    del num_candidates
    # Reported with the snake's two trailing axes intact, matching the kernel's output contract.
    return {
        "cand_values": (
            values.reshape(tokens, SNAKE_PARTITIONS, k_cols).to(torch.bfloat16)
            if rank_in_bf16
            else values.reshape(tokens, SNAKE_PARTITIONS, k_cols)
        ),
        "cand_positions": positions.reshape(tokens, SNAKE_PARTITIONS, k_cols),
    }


def indexer_topk_local_torch_ref(
    index_scores: torch.Tensor,
    topk: int,
    key_base: int,
    rows_contiguous: bool = False,  # noqa: ARG001 -- a load layout choice, same selection either way
) -> dict[str, torch.Tensor]:
    """``indexer_topk_local``'s reference at the kernel's signature: bf16 candidate values. See
    ``indexer_topk_local_reference``."""
    return indexer_topk_local_reference(index_scores, topk, key_base)


def _layernorm(x: torch.Tensor, gain: torch.Tensor, bias: torch.Tensor, eps: float) -> torch.Tensor:
    """
    Applies a TRUE LayerNorm over the last dim, in fp32.

    Distinct from the RMSNorm used elsewhere in this fork on two counts: it subtracts the mean, and it
    adds a bias. Substituting the RMSNorm would change the selection, not merely the scale, because the
    bias breaks any uniform-positive-scaling argument.
    """

    x_f32 = x.float()
    mean = x_f32.mean(-1, keepdim=True)
    centred = x_f32 - mean
    var = centred.pow(2).mean(-1, keepdim=True)
    normed = centred * torch.rsqrt(var + eps)
    return (normed * gain.float() + bias.float()).to(x.dtype)


def _rope_leading(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rope_dim: int) -> torch.Tensor:
    """
    Applies HF's indexer RoPE to the LEADING ``rope_dim`` of the last axis, passing the tail through.

    Leading, not trailing: the reference cats ``[q_rot, q_pass]``, which is the opposite of the MLA
    path's ``[q_nope, q_pe]``. The input pairs are interleaved, but HF returns the rotated values
    half-packed as ``[all_even_rotated, all_odd_rotated]``.
    """

    rot, passthrough = x[..., :rope_dim], x[..., rope_dim:]
    even, odd = rot[..., ::2], rot[..., 1::2]
    even_rotated = even * cos - odd * sin
    odd_rotated = odd * cos + even * sin
    return torch.cat([even_rotated, odd_rotated, passthrough], dim=-1)


def indexer_topk_merge_torch_ref(
    cand_values: torch.Tensor,  # [T_q, degree * topk] bf16
    cand_positions: torch.Tensor,  # [T_q, degree * topk] int32
    topk: int,
    publish_key_major: bool = False,
    positions_out: torch.Tensor = None,  # noqa: ARG001 -- output placement only
    positions_km_out: torch.Tensor = None,  # noqa: ARG001 -- output placement only
    rows_contiguous: bool = False,  # noqa: ARG001 -- a load layout choice, same selection either way
    split_program: int = -1,  # noqa: ARG001 -- which program gathers which rows, same result
) -> dict[str, torch.Tensor]:
    """
    Reference for stage 2 of the context-parallel top-k.

    Same slot convention as stage 1: ascending value order, snaked, so ordinal ``o`` lands at slot
    ``(o % 16) * (topk // 16) + (o // 16)``. A dead candidate carries the mask sentinel and so ranks
    below every live one; when it is selected anyway its -1 passes straight through, which is the right
    answer for a shard with fewer than ``topk`` live keys.
    """
    if publish_key_major:
        raise ValueError("the reference returns only the token-major selection")

    tokens = cand_values.shape[0]
    k_cols = topk // SNAKE_PARTITIONS

    values_f32 = cand_values.float()
    out = torch.full((tokens, topk), -1, dtype=torch.int32)

    for t in range(tokens):
        top = torch.topk(values_f32[t], topk, largest=True)
        order = torch.argsort(top.values)
        sel_idx = top.indices[order]
        for ordinal in range(topk):
            slot = (ordinal % SNAKE_PARTITIONS) * k_cols + (ordinal // SNAKE_PARTITIONS)
            out[t, slot] = int(cand_positions[t, sel_idx[ordinal]])

    return {"topk_positions": out.reshape(tokens, SNAKE_PARTITIONS, k_cols)}
