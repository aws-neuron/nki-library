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

"""Torch reference for the EAGLE3 draft decode kernel, composed from the library's own references.

``eagle3_draft_decode_torch_ref`` mirrors ``eagle3_draft_decode_kernel``: the ``fc`` fold, then
one draft layer per pass, with the caches carried from pass to pass. In each layer the attention
half uses ``AttentionBlockTkgTorchRef`` and the dense MLP half uses ``mlp_torch_ref``; only the
collectives (emulated by summing every rank's partial), the residual adds, the EAGLE3 input
norms, the embedding gather and the sampling tail are written here. Both collectives are
all-reduces because the draft replicates tokens across TP and shards heads, so the reference
needs every rank's weight shard. Everything computes in fp32.
"""

from typing import Optional, Sequence

import torch

from ...core.mlp.mlp_torch import mlp_torch_ref
from ...core.utils.common_types import (
    ActFnType,
    NormType,
    QuantizationType,
)
from ..transformer.attention_block_tkg_torch import AttentionBlockTkgTorchRef


def _attention_partial(
    X_normed: torch.Tensor,
    W_qkv: torch.Tensor,
    W_out: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    K_cache: torch.Tensor,
    V_cache: torch.Tensor,
    active_blocks_table: torch.Tensor,
    attention_mask: torch.Tensor,
    kv_cache_update_idx: torch.Tensor,
    pos_ids: torch.Tensor,
    eps: float,
    hidden_actual: int,
    softmax_scale: float,
    k_scale: Optional[torch.Tensor],
    v_scale: Optional[torch.Tensor],
    fp8_packed: bool,
) -> dict:
    """One rank's O-projection partial over the full token set, and its updated caches.

    Every flag matches the kernel's call, including ``rmsnorm_X_enabled=False`` (the EAGLE3
    input norms run before attention), no biases and ``sink=None`` (a Llama draft head has
    neither).
    """
    ref = AttentionBlockTkgTorchRef()
    # X_normed is [B_attn, S_tkg, 2H], the kernel's 3-D contract.
    return ref(
        X=X_normed,
        X_hidden_dim_actual=hidden_actual,
        rmsnorm_X_enabled=False,
        rmsnorm_X_eps=eps,
        rmsnorm_X_gamma=None,
        W_qkv=W_qkv,
        bias_qkv=None,
        quantization_type_qkv=QuantizationType.NONE,
        weight_dequant_scale_qkv=None,
        input_dequant_scale_qkv=None,
        rmsnorm_QK_pre_rope_enabled=False,
        rmsnorm_QK_pre_rope_eps=0.0,
        rmsnorm_QK_pre_rope_W_Q=None,
        rmsnorm_QK_pre_rope_W_K=None,
        cos=cos,
        sin=sin,
        rope_contiguous_layout=True,
        rmsnorm_QK_post_rope_enabled=False,
        rmsnorm_QK_post_rope_eps=0.0,
        rmsnorm_QK_post_rope_W_Q=None,
        rmsnorm_QK_post_rope_W_K=None,
        skip_attention=False,
        K_cache_transposed=False,
        active_blocks_table=active_blocks_table,
        K_cache=K_cache,
        V_cache=V_cache,
        attention_mask=attention_mask,
        sink=None,
        softmax_scale=softmax_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        update_cache=True,
        kv_cache_update_idx=kv_cache_update_idx,
        W_out=W_out,
        bias_out=None,
        quantization_type_out=QuantizationType.NONE,
        weight_dequant_scale_out=None,
        input_dequant_scale_out=None,
        transposed_out=False,
        transposed_in=False,
        out_in_sb=False,
        enable_fa_s_prior_tiling=False,
        fp8_packed=fp8_packed,
        pos_ids=pos_ids,
        swa_start_pos_ids=None,
    )


def _rms_half(t: torch.Tensor, gamma: torch.Tensor, eps: float, hidden_actual: int) -> torch.Tensor:
    """One padding-aware RMSNorm over the last axis, as the model's padded RMSNorm computes it.

    The variance uses only the first ``hidden_actual`` columns (not a sum over every column
    divided by ``hidden_actual``), and the padding columns of the output are zeroed.
    """
    t32 = t.to(torch.float32)
    real = t32[..., :hidden_actual]
    var = real.pow(2).mean(dim=-1, keepdim=True)
    y = t32 * torch.rsqrt(var + eps) * gamma.to(torch.float32).reshape(-1)
    y = y.clone()
    y[..., hidden_actual:] = 0.0
    return y


def _tail_logits(rows, final_norm_weight, lm_head_ranks, padded_norm_eps):
    """Final RMSNorm -> lm_head over every shard: the full-vocabulary fp32 logits of ``rows``.

    The norm is the kernel's tail norm (the MLP path's fused RMSNorm): a mean over the
    padded width with the padded-width epsilon ``eps * hidden_actual / H``, no padding
    zeroing. With zero padding columns in ``rows`` it is the model's padding-aware norm
    times ``sqrt(H / hidden_actual)``, a positive constant that no argmax sees.
    """
    fnw = final_norm_weight.to(torch.float32).reshape(-1)
    rms = torch.sqrt(rows.pow(2).mean(dim=-1, keepdim=True) + padded_norm_eps)
    normed = (rows / rms) * fnw
    # Concatenating the shards in rank order reproduces the full vocabulary layout, so index
    # g * V_local + i is the id the kernel builds from the gathered position.
    return torch.cat([normed @ w.to(torch.float32) for w in lm_head_ranks], dim=-1)


def _tail_tokens(logits_full: torch.Tensor) -> torch.Tensor:
    """One argmax per row over the full vocabulary, ``[T_all]`` int64.

    Deliberately not the kernel's algorithm: the kernel argmaxes each vocabulary shard and
    combines across ranks, while this takes one torch.argmax over the concatenated shards.
    torch.argmax returns the first maximal index, the kernel's tie-break as well.
    """
    return torch.argmax(logits_full, dim=-1).to(torch.int64)


def _draft_layer_ref(
    *,
    target_hidden: torch.Tensor,
    embed_ids_ranks: Sequence[torch.Tensor],
    cos: torch.Tensor,
    sin: torch.Tensor,
    attention_mask: torch.Tensor,
    kv_cache_update_idx: torch.Tensor,
    pos_ids: torch.Tensor,
    active_blocks_table: torch.Tensor,
    K_cache_ranks: Sequence[torch.Tensor],
    V_cache_ranks: Sequence[torch.Tensor],
    W_qkv_ranks: Sequence[torch.Tensor],
    W_out_ranks: Sequence[torch.Tensor],
    gate_proj_ranks: Sequence[torch.Tensor],
    up_proj_ranks: Sequence[torch.Tensor],
    down_proj_ranks: Sequence[torch.Tensor],
    embed_weight_ranks: Sequence[torch.Tensor],
    post_attn_layernorm_weight: torch.Tensor,
    input_norm_weight: torch.Tensor,
    hidden_norm_weight: torch.Tensor,
    B_attn: int,
    S_tkg: int,
    eps: float,
    padded_norm_eps: float,
    hidden_actual: int,
    softmax_scale: float,
    k_scale: Optional[torch.Tensor],
    v_scale: Optional[torch.Tensor],
    fp8_packed: bool,
) -> tuple:
    """One draft layer pass over every TP rank of one replica, without the tail.

    Returns:
        ``(out, kv)``: ``out [T, H]`` fp32, and ``kv`` the list of every TP rank's
        ``(K_cache, V_cache)`` after the pass.
    """
    T, H = target_hidden.shape
    tp_size = len(W_qkv_ranks)

    # ── the fused embedding ──
    # Gather every rank's shard and sum, which checks the -1 masking: an id outside a shard
    # must contribute nothing there.
    embeds = torch.zeros(T, H, dtype=torch.float32)
    for w_r, ids in zip(embed_weight_ranks, embed_ids_ranks):
        ids_r = ids.reshape(-1).to(torch.int64)
        valid = (ids_r >= 0) & (ids_r < w_r.shape[0])
        if valid.any():
            embeds[valid] = embeds[valid] + w_r[ids_r[valid]].to(torch.float32)

    # ── the two EAGLE3 input norms ──
    # Two independent reductions, one per half, each with its own gamma. They divide by the
    # real width, so they take the model's epsilon as is, as in the kernel.
    X_normed = torch.cat(
        [
            _rms_half(embeds, input_norm_weight, eps, hidden_actual),
            _rms_half(target_hidden, hidden_norm_weight, eps, hidden_actual),
        ],
        dim=-1,
    ).reshape(B_attn, S_tkg, 2 * H)

    # ── attention: per-rank partials, then AllReduce[TP] ──
    partials, kv = [], []
    for r in range(tp_size):
        res = _attention_partial(
            X_normed=X_normed,
            W_qkv=W_qkv_ranks[r],
            W_out=W_out_ranks[r],
            cos=cos,
            sin=sin,
            K_cache=K_cache_ranks[r],
            V_cache=V_cache_ranks[r],
            active_blocks_table=active_blocks_table,
            attention_mask=attention_mask,
            kv_cache_update_idx=kv_cache_update_idx,
            pos_ids=pos_ids,
            eps=eps,
            hidden_actual=hidden_actual,
            softmax_scale=softmax_scale,
            k_scale=k_scale,
            v_scale=v_scale,
            fp8_packed=fp8_packed,
        )
        kv.append((res["K_cache_updated"], res["V_cache_updated"]))
        partials.append(res["X_out"].reshape(-1, H).to(torch.float32))
    attn_full = torch.stack(partials, dim=0).sum(dim=0)

    # ── residual add #1 from the normed target-hidden half (EAGLE3 norm_before_residual) ──
    resid1 = attn_full + X_normed[..., H:].reshape(-1, H)

    # ── dense MLP: intermediate-sharded partials over every token, then AllReduce[TP] ──
    mlp_partials = []
    for r in range(tp_size):
        out = mlp_torch_ref[1](
            hidden_tensor=resid1.reshape(1, T, H),
            gate_proj_weights_tensor=gate_proj_ranks[r].to(torch.float32),
            up_proj_weights_tensor=up_proj_ranks[r].to(torch.float32),
            down_proj_weights_tensor=down_proj_ranks[r].to(torch.float32),
            normalization_weights_tensor=post_attn_layernorm_weight.to(torch.float32),
            normalization_type=NormType.RMS_NORM,
            activation_fn=ActFnType.SiLU,
            quantization_type=QuantizationType.NONE,
            # The kernel's MLP norm divides by the padded width.
            eps=padded_norm_eps,
        )
        mlp_partials.append(out["out"].reshape(-1, H))
    mlp_full = torch.stack(mlp_partials, dim=0).sum(dim=0)

    # ── residual add #2 ──
    return resid1 + mlp_full, kv


def _fc_ref(aux, fc_weight_ranks, fc_norm_weight, fc_norm_mask, eps, hidden_actual):
    """The draft's ``fc`` on one replica: masked RMSNorm over ``n_aux * H``, then the full projection.

    One variance over the real columns (``fc_norm_mask`` 1), ``hidden_actual`` per ``H``;
    the padding columns are zeroed with a select, so a NaN there does not leak. The column
    shards concatenate in TP rank order, as the kernel's all-gather lays them out. Returns
    ``[T, H]`` fp32.
    """
    H = fc_weight_ranks[0].shape[-1] * len(fc_weight_ranks)
    real = fc_norm_mask.reshape(1, -1).to(torch.bool)
    a = torch.where(real, aux.to(torch.float32), torch.zeros((), dtype=torch.float32))
    var = a.pow(2).sum(dim=-1, keepdim=True) / ((aux.shape[-1] // H) * hidden_actual)
    a = a * torch.rsqrt(var + eps) * fc_norm_weight.to(torch.float32).reshape(1, -1)
    w = torch.cat([w_r.to(torch.float32) for w_r in fc_weight_ranks], dim=-1)
    return a @ w


def _local_ids(target_ids: torch.Tensor, start: int, end: int) -> torch.Tensor:
    """Target ids -> one rank's local embedding ids, -1 outside its shard ``[start, end)``."""
    inside = (target_ids >= start) & (target_ids < end)
    return torch.where(inside, target_ids - start, torch.full_like(target_ids, -1))


def eagle3_draft_decode_torch_ref(
    *,
    rank: int,
    replicas: Sequence[dict],
    fc_weight_ranks: Sequence[torch.Tensor],
    W_qkv_ranks: Sequence[torch.Tensor],
    W_out_ranks: Sequence[torch.Tensor],
    gate_proj_ranks: Sequence[torch.Tensor],
    up_proj_ranks: Sequence[torch.Tensor],
    down_proj_ranks: Sequence[torch.Tensor],
    embed_weight_ranks: Sequence[torch.Tensor],
    vocab_bounds_ranks: Sequence[tuple],
    lm_head_ranks: Sequence[torch.Tensor],
    fc_norm_weight: torch.Tensor,
    fc_norm_mask: torch.Tensor,
    post_attn_layernorm_weight: torch.Tensor,
    input_norm_weight: torch.Tensor,
    hidden_norm_weight: torch.Tensor,
    final_norm_weight: torch.Tensor,
    d2t_table: torch.Tensor,
    eps: float,
    hidden_actual: int,
    softmax_scale: float,
    kv_store_dtype: torch.dtype,
    k_scale: Optional[torch.Tensor] = None,
    v_scale: Optional[torch.Tensor] = None,
) -> dict:
    """Expected output of ``eagle3_draft_decode_kernel`` for ``rank``, and its tail logits.

    Runs every pass of every lm_head DP replica: the replicas meet in each pass's tail, which
    scores the sampled rows of the whole DP column. Pass 0 scores each replica's
    ``tail_row_idx`` rows; the recurrent passes score every row. The caches carry from pass to
    pass, so a recurrent pass attends to what the earlier passes wrote. As in the kernel,
    ``B_attn`` and ``S_tkg`` come from ``kv_cache_update_idx0``, ``n_rec`` from
    ``kv_cache_update_idx_r``, and a K cache with one more dimension than V is packed fp8.

    Args:
        rank: The global rank whose outputs to return. Its TP rank is ``rank % tp_size`` and
            its replica ``rank // tp_size``, with ``tp_size = len(W_qkv_ranks)``.
        replicas: One dict per lm_head DP replica, in DP-rank order, with the per-replica
            inputs of the kernel: ``aux0``, ``input_ids0``, ``tail_row_idx``, ``bonus_ids`` (or
            None), ``active_blocks_table``, ``cos0``, ``sin0``, ``attention_mask0``,
            ``kv_cache_update_idx0``, ``pos_ids0``, ``cos_r``, ``sin_r``, ``attention_mask_r``,
            ``kv_cache_update_idx_r``, ``pos_ids_r``, and the per-TP-rank caches
            ``K_cache_ranks`` and ``V_cache_ranks``.
        fc_weight_ranks ... embed_weight_ranks: Per-TP-rank weight shards.
        vocab_bounds_ranks: Each TP rank's embedding shard ``(start, end)``.
        lm_head_ranks: The lm_head shards of the whole lm_head group, in group rank order.
        eps, hidden_actual, softmax_scale: The kernel's model scalars.
        kv_store_dtype: The cache storage dtype. The caches are rounded to it after every
            pass, as the kernel stores them.

    Returns:
        ``{"drafts": [B_attn, 1 + n_rec] int32}``, then ``stacked [B_attn, 2 + n_rec]`` when
        the replica has ``bonus_ids``, then ``K_cache`` and ``V_cache``: the kernel's output
        order. Then ``logits_full``, ``[1 + n_rec, B_attn, V_draft]`` fp32, the tail logits
        of this replica's rows in the draft vocabulary, which the kernel does not return.
    """
    tp_size = len(W_qkv_ranks)
    my_dp, my_tp = rank // tp_size, rank % tp_size
    d2t = torch.as_tensor(d2t_table).reshape(-1).to(torch.int64)
    H = W_out_ranks[0].shape[-1]
    padded_norm_eps = eps * hidden_actual / H
    B_attn, S_tkg = replicas[0]["kv_cache_update_idx0"].shape
    n_rec = replicas[0]["kv_cache_update_idx_r"].shape[0]
    fp8_packed = replicas[0]["K_cache_ranks"][0].ndim == replicas[0]["V_cache_ranks"][0].ndim + 1

    def store(kv):
        return [(k.to(kv_store_dtype).to(torch.float32), v.to(kv_store_dtype).to(torch.float32)) for k, v in kv]

    caches = [
        [(rep["K_cache_ranks"][r].to(torch.float32), rep["V_cache_ranks"][r].to(torch.float32)) for r in range(tp_size)]
        for rep in replicas
    ]
    states: list = [None] * len(replicas)
    prev_ids: list = [None] * len(replicas)
    drafts: list = [[] for _ in replicas]
    my_logits = []
    for k in range(1 + n_rec):
        rows = []
        for d, rep in enumerate(replicas):
            if k == 0:
                x = _fc_ref(rep["aux0"], fc_weight_ranks, fc_norm_weight, fc_norm_mask, eps, hidden_actual)
                ids = torch.as_tensor(rep["input_ids0"]).reshape(-1).to(torch.int64)
                s_k = S_tkg
                cos_k, sin_k, mask_k = rep["cos0"], rep["sin0"], rep["attention_mask0"]
                idx_k, pos_k = rep["kv_cache_update_idx0"], rep["pos_ids0"]
            else:
                x, ids, s_k = states[d], prev_ids[d], 1
                cos_k, sin_k, mask_k = rep["cos_r"][k - 1], rep["sin_r"][k - 1], rep["attention_mask_r"]
                idx_k, pos_k = rep["kv_cache_update_idx_r"][k - 1], rep["pos_ids_r"][k - 1]
            out, kv = _draft_layer_ref(
                target_hidden=x,
                embed_ids_ranks=[_local_ids(ids, lo, hi) for lo, hi in vocab_bounds_ranks],
                cos=cos_k,
                sin=sin_k,
                attention_mask=mask_k,
                kv_cache_update_idx=idx_k,
                pos_ids=pos_k,
                active_blocks_table=rep["active_blocks_table"],
                K_cache_ranks=[c[0] for c in caches[d]],
                V_cache_ranks=[c[1] for c in caches[d]],
                W_qkv_ranks=W_qkv_ranks,
                W_out_ranks=W_out_ranks,
                gate_proj_ranks=gate_proj_ranks,
                up_proj_ranks=up_proj_ranks,
                down_proj_ranks=down_proj_ranks,
                embed_weight_ranks=embed_weight_ranks,
                post_attn_layernorm_weight=post_attn_layernorm_weight,
                input_norm_weight=input_norm_weight,
                hidden_norm_weight=hidden_norm_weight,
                B_attn=B_attn,
                S_tkg=s_k,
                eps=eps,
                padded_norm_eps=padded_norm_eps,
                hidden_actual=hidden_actual,
                softmax_scale=softmax_scale,
                k_scale=k_scale,
                v_scale=v_scale,
                fp8_packed=fp8_packed,
            )
            caches[d] = store(kv)
            if k == 0:
                out = out[torch.as_tensor(rep["tail_row_idx"]).reshape(-1).to(torch.int64)]
            states[d] = out
            rows.append(out)
        # One tail over the rows of every replica, in DP-rank order; replica d owns rows
        # [d * B_attn, (d + 1) * B_attn) of the result (its dp_row_offset).
        logits_full = _tail_logits(torch.cat(rows, dim=0), final_norm_weight, lm_head_ranks, padded_norm_eps)
        my_logits.append(logits_full[my_dp * B_attn : (my_dp + 1) * B_attn])
        tokens = _tail_tokens(logits_full)
        for d in range(len(replicas)):
            target = d2t[tokens[d * B_attn : (d + 1) * B_attn]]
            drafts[d].append(target)
            prev_ids[d] = target

    golden = {"drafts": torch.stack(drafts[my_dp], dim=1).to(torch.int32)}
    bonus = replicas[my_dp].get("bonus_ids")
    if bonus is not None:
        golden["stacked"] = torch.cat([torch.as_tensor(bonus).reshape(-1, 1).to(torch.int32), golden["drafts"]], dim=1)
    golden["K_cache"], golden["V_cache"] = caches[my_dp][my_tp]
    golden["logits_full"] = torch.stack(my_logits, dim=0)
    return golden
