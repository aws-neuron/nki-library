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
Torch references for the three GLM5.3 MLA decode projection kernels.

``_rmsnorm`` and ``_rope_hf_halfsplit`` match the model reference: RoPE reads interleaved input pairs
but emits the rotated even lanes followed by the rotated odd lanes.

Each reference is written to state the SHARD CONTRACT as plainly as the math, because that is what
these kernels are for: the down-projection emits a partial that must be gathered, and the output
projection emits a partial sum that must be reduced.
"""

import torch

P_MAX = 128
"""Partition-dim max. Fixes the tiling of the feature-major query outputs."""


def mla_decode_down_proj_torch_ref(
    hidden_states: torch.Tensor,  # [T, hidden]
    wq_a: torch.Tensor,  # [hidden, q_lora_shard]
    wkv_a: torch.Tensor,  # [hidden, kv_row_shard]
    input_norm_w: torch.Tensor | None = None,  # [1, hidden] fp32
    norm_eps: float = 1e-6,
    out_pair_sbuf: torch.Tensor = None,
) -> dict[str, torch.Tensor]:
    """
    Reference for the two column-sharded down-projections.

    Deliberately does NOT normalize either output. Both output norms reduce over the axis the column
    shard splits, so they belong after the caller's AllGather -- see ``mla_decode_q_kv_up_torch_ref``.
    The layer's INPUT norm is applied, because it reduces over hidden, which is not sharded.
    """
    if out_pair_sbuf is not None:
        raise ValueError("the reference returns the two projections separately")

    hidden = hidden_states
    if input_norm_w is not None:
        hidden = _rmsnorm(hidden, input_norm_w, norm_eps)

    return {
        "q_latent_shard": torch.matmul(hidden, wq_a),
        "kv_row_shard": torch.matmul(hidden, wkv_a),
    }


def mla_decode_q_kv_up_torch_ref(
    q_latent: torch.Tensor,  # [T, q_lora_rank]  COMPLETE, post-AllGather
    kv_row: torch.Tensor,  # [T, R + C]        COMPLETE, post-AllGather, [k_pe | kv_latent]
    q_norm_w: torch.Tensor,  # [1, q_lora_rank] fp32
    kv_norm_w: torch.Tensor,  # [1, C] fp32
    wq_b: torch.Tensor,  # [q_lora_rank, num_heads * qk_head_dim / degree]  this rank's COLUMNS
    q_absorb_w: torch.Tensor,  # [num_heads / degree, qk_nope, C]  the heads of those columns
    cos: torch.Tensor,  # [T, qk_rope // 2]
    sin: torch.Tensor,  # [T, qk_rope // 2]
    num_heads: int,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    kv_lora_rank: int,
    norm_eps: float = 1e-6,
    query_in_sbuf: bool = False,
) -> dict[str, torch.Tensor]:
    """
    Reference for the post-AllGather norms, query up-projection, RoPE, and W_UK absorb.

    When ``wq_b`` is column-sharded, this rank holds only its own columns and the matching heads of
    ``q_absorb_w``. The reference returns those rank-local heads exactly as the communication-free
    kernel leaf does; the architecture-level attention orchestrator owns the gather.

    The two query outputs are emitted in the kernel's TILED feature-major layout: latent feature ``c``
    of token ``t`` head ``h`` sits at ``[c % P_MAX, c // P_MAX, t, h]``. That is not a cosmetic
    detail -- it is the layout ``mla_decode_attention`` indexes its score matmuls with, and getting the
    two tiling axes the wrong way round produces a tensor of the right shape and wrong contents, which
    is exactly the bug a shape-only check would miss.
    """
    tokens = q_latent.shape[0]
    qk_head_dim = qk_nope_head_dim + qk_rope_head_dim

    # Norms run on the COMPLETE axes. Reducing over a shard would scale by the shard degree.
    q_latent_normed = _rmsnorm(q_latent, q_norm_w, norm_eps)
    packed = torch.matmul(q_latent_normed, wq_b)
    degree = num_heads * qk_head_dim // wq_b.shape[1]
    heads_local = num_heads // degree
    q = packed.view(tokens, heads_local, qk_head_dim)

    q_nope = q[..., :qk_nope_head_dim]
    q_pe = _rope_hf_halfsplit(q[..., qk_nope_head_dim:], cos.unsqueeze(1), sin.unsqueeze(1))

    # The row is [k_pe | kv_latent]: k_pe is rotated and NOT normalized, the latent is the reverse.
    k_pe = kv_row[..., :qk_rope_head_dim]
    kv_latent = kv_row[..., qk_rope_head_dim:]
    k_pe_rotated = _rope_hf_halfsplit(k_pe.unsqueeze(1), cos.unsqueeze(1), sin.unsqueeze(1)).squeeze(1)
    kv_latent_normed = _rmsnorm(kv_latent, kv_norm_w, norm_eps)

    q_absorbed = torch.einsum("thd,hdc->thc", q_nope, q_absorb_w)
    q_pe_feature_major = q_pe.permute(2, 0, 1).contiguous()
    # The SBUF tile, and the unsharded HBM output, are P_MAX tall with zeros past the rope rows.
    if degree == 1 or query_in_sbuf:
        q_pe_out = _to_padded_feature_major(q_pe, qk_rope_head_dim)
    else:
        q_pe_out = q_pe_feature_major
    return {
        "q_absorbed": _to_tiled_feature_major(q_absorbed, kv_lora_rank),
        "q_pe": q_pe_out,
        "kv_row_new": torch.cat([k_pe_rotated, kv_latent_normed], dim=-1),
        # Published for the DSA indexer, which consumes this same normalized latent. The
        # down-projection's output is NOT a substitute: it is un-normalized.
        "q_latent_normed": q_latent_normed,
    }


def mla_decode_out_proj_torch_ref(
    ctx: torch.Tensor,  # [T, num_heads, C]
    out_absorb_w: torch.Tensor,  # [C, num_heads, v_head_dim], latent-major
    o_proj_w: torch.Tensor,  # [num_heads * v_head_dim, hidden_shard]
    output_buffer=None,  # noqa: ARG001 -- output placement only
    ctx_t_sbuf: torch.Tensor = None,
) -> dict[str, torch.Tensor]:
    """
    Reference for the W_UV absorb fused with the row-parallel output projection.

    The result is a PARTIAL SUM over heads, not the layer's output: o_proj's contraction is
    ``num_heads * v_head_dim``, which the head shard splits, so only summing across the head-sharded ranks
    completes it. This reference reproduces exactly one rank's contribution, which is what the kernel
    computes.
    """
    if ctx_t_sbuf is not None:
        raise ValueError("the reference reads ctx")

    tokens, num_heads, _ = ctx.shape

    attn = torch.einsum("thc,chv->thv", ctx.float(), out_absorb_w.float())
    attn_flat = attn.reshape(tokens, num_heads * out_absorb_w.shape[2])

    return {"attn_out": torch.matmul(attn_flat, o_proj_w.float()).to(ctx.dtype)}


def _to_tiled_feature_major(x_thc: torch.Tensor, feature_dim: int) -> torch.Tensor:
    """
    Reshapes ``[T, Nh, F]`` to the kernel's ``[P_MAX, F / P_MAX, T, Nh]`` tiling.

    Feature ``f`` lands at ``[f % P_MAX, f // P_MAX]``, so the reshape must split F as
    ``(F / P_MAX, P_MAX)`` -- tile index OUTER, partition INNER -- before the partition axis is moved
    to the front. Splitting it the other way transposes the two and silently permutes every feature.
    """

    n_tiles = feature_dim // P_MAX
    return x_thc.permute(2, 0, 1).reshape(n_tiles, P_MAX, *x_thc.shape[:2]).permute(1, 0, 2, 3).contiguous()


def _to_padded_feature_major(x_thf: torch.Tensor, feature_dim: int) -> torch.Tensor:
    """
    Reshapes ``[T, Nh, F]`` to ``[P_MAX, T, Nh]``, zero-filled above ``F``.

    The kernel declares this output P_MAX-tall to match the attention core's contract and zeroes the
    unused partitions, so the reference pads with zeros rather than leaving them undefined.
    """

    tokens, heads = x_thf.shape[0], x_thf.shape[1]
    out = torch.zeros((P_MAX, tokens, heads), dtype=x_thf.dtype)
    out[0:feature_dim] = x_thf.permute(2, 0, 1)
    return out


def _rmsnorm(x: torch.Tensor, gamma: torch.Tensor, eps: float) -> torch.Tensor:
    """
    Applies RMSNorm the way the model does: fp32 accumulation with an fp32 gamma, then cast back.

    Computes ``x * rsqrt(mean(x^2) + eps) * gamma``.
    """

    input_dtype = x.dtype
    x_f32 = x.to(torch.float32)
    variance = x_f32.pow(2).mean(-1, keepdim=True)
    normalized = x_f32 * torch.rsqrt(variance + eps)
    return (gamma.to(torch.float32) * normalized).to(input_dtype)


def _rope_hf_halfsplit(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """
    Applies HF GLM RoPE: read interleaved pairs, then emit rotated-even followed by rotated-odd.

    ``cos`` and ``sin`` carry half the rotated width, and the rotation is
    ``even' = even * cos - odd * sin`` and ``odd' = odd * cos + even * sin``.
    """

    even = x[..., ::2]
    odd = x[..., 1::2]
    rotated_even = even * cos - odd * sin
    rotated_odd = odd * cos + even * sin
    return torch.cat((rotated_even, rotated_odd), dim=-1)


def mla_cp_combine_torch_ref(
    ctx_local: torch.Tensor,  # [T, Nh, C]  normalized partial context
    lse_all: torch.Tensor,  # [cp_degree, T, Nh] fp32
    cp_rank: int,
) -> dict[str, torch.Tensor]:
    """
    Reference for the context-parallel softmax combine.

    Computes the weight as a softmax over the rank axis, which is what the kernel does and is
    algebraically ``exp(lse_r - lse*)`` without ever forming a log or exponentiating a positive number.
    """

    lse = lse_all.float()
    m = lse.amax(dim=0, keepdim=True)
    e = torch.exp(lse - m)
    s = e.sum(dim=0)

    weight = e[cp_rank] / s
    lse_combined = m.squeeze(0) + torch.log(s)

    scaled = ctx_local.float() * weight.unsqueeze(-1)

    return {
        "scaled_ctx": scaled.to(ctx_local.dtype),
        "lse_combined": lse_combined,
    }
