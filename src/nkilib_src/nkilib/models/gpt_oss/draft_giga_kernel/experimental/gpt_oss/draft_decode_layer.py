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

"""EAGLE3 draft decode kernel for GPT-OSS-120B: the whole draft step of one decode step.

``eagle3_draft_decode_kernel`` folds the ``fc`` projection of the target's aux hidden states,
then runs the draft decoder layer (TP attention, dense SwiGLU MLP, two all-reduces, with the
embedding, the two EAGLE3 input norms and the sampling tail fused) once per draft pass.
"""

from dataclasses import dataclass

import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl

from ...core.mlp.mlp_parameters import MLPParameters
from ...core.mlp.mlp_tkg.mlp_tkg import mlp_tkg
from ...core.mlp.mlp_tkg.mlp_tkg_constants import MLPTKGConstants
from ...core.mlp.mlp_tkg.mlp_tkg_gate_up_projection import (
    run_gate_up_projection_non_lhs_rhs_swap,
)
from ...core.mlp.mlp_tkg.mlp_tkg_utils import input_norm_load
from ...core.utils.allocator import SbufManager, create_auto_alloc_manager
from ...core.utils.common_types import ActFnType, NormType, QuantizationType
from ...core.utils.dma_names import dma_name, set_dma_name_scope
from ...core.utils.kernel_assert import kernel_assert
from ...core.utils.kernel_helpers import div_ceil, resolve_dtype_to_nki
from ...core.utils.logging import get_logger
from ..trace_caches import reset_trace_state
from ..transformer.attention_block_tkg import attention_block_tkg

P_MAX = nl.tile_size.pmax

# Bytes per partition of each manually allocated SBUF manager: mlp_tkg's own default budget,
# near the SBUF ceiling.
_SBUF_BUDGET = 200 * 1024

# Largest S_tkg the decode QKV kernel takes; above it qkv() selects the prefill kernel, which
# this decode-only package does not have.
_S_TKG_MAX = 96

# Buffer class of every HBM tensor that is an operand of a collective. nki builds differ on
# whether a collective source may be shared_hbm at LNC 1; private_hbm sources and
# destinations are accepted by all of them. Keep both ends of a src/dst pair in the same
# class. Kernel I/O is shared_hbm regardless, so a kernel output is copied into a
# private_hbm buffer before it feeds a collective.
_COLLECTIVE_HBM = nl.private_hbm

# Added to a non-maximal candidate in the fused tail's cross-rank argmax, so a minimum picks
# the lowest vocabulary index among the maxima. Far above any vocabulary index, and small
# enough that index + sentinel cannot overflow uint32.
_TAIL_SENTINEL = 1 << 30

# oob_mode.skip for the fused-embedding gather: a token outside this rank's vocabulary shard
# carries id -1, and skip leaves that partition untouched, so the pre-zeroed row adds nothing
# to the cross-rank sum.
_OOB_SKIP = nisa.oob_mode.skip

# Largest free-axis length that nisa.max8 and nisa.nc_find_index8 accept per partition. A
# wider vocabulary shard is argmaxed in chunks, for example the 25136 columns of a
# 201088-entry vocabulary split over 8 ranks.
_MAX8_FMAX = 16384

# Identity for a running maximum: below every real logit and representable in fp32.
_NEG_INF_F32 = -3.0e38


@dataclass(frozen=True)
class _DraftLayer:
    """What every pass of the draft layer shares: weights, caches, groups and scalars."""

    W_qkv: nl.NkiTensor
    W_out: nl.NkiTensor
    K_cache: nl.NkiTensor
    V_cache: nl.NkiTensor
    k_scale: nl.NkiTensor | None
    v_scale: nl.NkiTensor | None
    fp8_packed: bool
    active_blocks_table: nl.NkiTensor
    post_attn_layernorm_weight: nl.NkiTensor
    gate_proj_weight: nl.NkiTensor
    up_proj_weight: nl.NkiTensor
    down_proj_weight: nl.NkiTensor
    embed_weight: nl.NkiTensor
    input_norm_weight: nl.NkiTensor
    hidden_norm_weight: nl.NkiTensor
    final_norm_weight: nl.NkiTensor
    lm_head_weight: nl.NkiTensor
    tp_group: ncc.ReplicaGroup
    embed_group: ncc.ReplicaGroup
    lm_head_group: ncc.ReplicaGroup
    lm_head_group_size: int
    lm_head_dp_group: ncc.ReplicaGroup | None
    lm_head_dp_size: int
    B_attn: int
    # The model's RMSNorm epsilon, for the norms that divide by the real width.
    eps: float
    # eps * hidden_actual / H, for the norms that divide by the padded width H.
    padded_norm_eps: float
    hidden_actual: int
    softmax_scale: float


def _draft_embed_and_concat(target_hidden, embed_weight, embed_ids, embed_group, B_attn, S_tkg, _t):
    """Gather the token embeddings and build ``concat(embeds, target_hidden)`` in HBM.

    The embedding table is vocabulary-sharded over the embedding group. Each rank gathers
    the rows of the tokens in its own shard (the others carry id -1) and one all-reduce
    completes every row.

    Dimensions:
        T: B_attn * S_tkg tokens, H: hidden width, V_local: this rank's vocabulary rows

    Args:
        target_hidden: ``[T, H]`` in HBM, the target-hidden half of the QKV input.
        embed_weight: ``[V_local, H]`` in HBM, this rank's embedding rows.
        embed_ids: ``[T, 1]`` int32 local vocabulary indices in HBM, -1 outside the shard.
        embed_group: The embedding group to sum over.
        B_attn, S_tkg: The token layout, ``T = B_attn * S_tkg``.
        _t: The pass tag, for tensor names.

    Returns:
        ``[B_attn, S_tkg, 2H]`` in HBM: the embeddings in columns ``[0, H)`` and
        ``target_hidden`` in ``[H, 2H)``, un-normed.

    Notes:
        An all-reduce, not reduce-scatter + all-gather: the draft replicates tokens across
        TP, so every rank needs every summed row. ``oob_mode.skip`` leaves a skipped
        partition untouched, so the destination tile is zeroed first.
    """
    T_tokens, H = target_hidden.shape
    dtype = resolve_dtype_to_nki(target_hidden.dtype)
    emb_partial = nl.ndarray((T_tokens, H), dtype=dtype, buffer=_COLLECTIVE_HBM, name="draft_embed_partial" + _t)
    ids_sb = nl.load(embed_ids)
    emb_sb = nl.ndarray((T_tokens, H), dtype=dtype, buffer=nl.sbuf)
    nisa.memset(emb_sb, value=0)
    nisa.dma_copy(
        dst=emb_sb,
        src=embed_weight.ap([[H, T_tokens], [1, H]], offset=0, vector_offset=ids_sb, indirect_dim=0),
        oob_mode=_OOB_SKIP,
        name=dma_name("draft_embed_gather"),
    )
    nl.store(emb_partial, value=emb_sb)

    emb_full = nl.ndarray((T_tokens, H), dtype=dtype, buffer=_COLLECTIVE_HBM, name="draft_embed_full" + _t)
    ncc.all_reduce(dsts=[emb_full], srcs=[emb_partial], op=nl.add, replica_group=embed_group)

    X_cat = nl.ndarray((B_attn, S_tkg, 2 * H), dtype=dtype, buffer=nl.private_hbm, name="draft_X_cat" + _t)
    X_cat_flat = X_cat.flatten_dims(start_dim=0, end_dim=1)
    nisa.dma_copy(dst=X_cat_flat.slice(dim=1, start=0, end=H), src=emb_full, name=dma_name("draft_x_cat_embeds"))
    nisa.dma_copy(
        dst=X_cat_flat.slice(dim=1, start=H, end=2 * H), src=target_hidden, name=dma_name("draft_x_cat_hidden")
    )
    return X_cat


def _eagle3_input_norms(X_cat, gamma_embed, gamma_hidden, X_out, eps, hidden_actual, sbm):
    """The two EAGLE3 input norms: one padding-aware RMSNorm per ``H``-wide half of ``X_cat``.

    ``X_cat`` is ``concat(embeds, target_hidden)``. Each half gets its own reciprocal RMS
    over its first ``hidden_actual`` columns and its own gamma, and its padding columns are
    zeroed, as the model's padded RMSNorm computes them. One RMSNorm over the whole ``2H``
    (what ``rmsnorm_tkg`` and the QKV fused norm compute) is a different function.

    Tokens sit on the partition axis and each half is a free-axis slice, so each reduction
    is a plain free-axis reduce.

    Args:
        X_cat: ``[B, S, 2H]`` in HBM, the un-normed QKV input.
        gamma_embed, gamma_hidden: ``[1, H]`` gammas of the embedding and target-hidden halves.
        X_out: ``[B, S, 2H]`` in HBM, receives the normed input.
        eps: The model's RMSNorm epsilon.
        hidden_actual: Real (unpadded) width of one half, the variance denominator.
        sbm: A manually allocated SBUF manager.

    Pseudocode:
        for p, gamma in enumerate((gamma_embed, gamma_hidden)):
            x_p = x[:, p*H:(p+1)*H]
            y[:, p*H:(p+1)*H] = x_p * rsqrt(mean(x_p[:, :hidden_actual] ** 2) + eps) * gamma
            y[:, p*H + hidden_actual:(p+1)*H] = 0
    """
    flat_in = X_cat.flatten_dims(start_dim=0, end_dim=1)
    flat_out = X_out.flatten_dims(start_dim=0, end_dim=1)
    T, H2 = flat_in.shape
    H = H2 // 2

    sbm.open_scope()
    dt = flat_in.dtype
    x_sb = sbm.alloc_stack((T, H2), dtype=dt, buffer=nl.sbuf, name="splitnorm_x")
    nisa.dma_copy(dst=x_sb, src=flat_in)
    y_sb = sbm.alloc_stack((T, H2), dtype=dt, buffer=nl.sbuf, name="splitnorm_y")

    for half, gamma in enumerate((gamma_embed, gamma_hidden)):
        lo, hi = half * H, (half + 1) * H
        x_half = x_sb.slice(dim=1, start=lo, end=hi)

        # The variance uses the real columns only, so non-zero padding does not change it.
        x_real = x_half.slice(dim=1, start=0, end=hidden_actual)
        sq = sbm.alloc_stack((T, hidden_actual), dtype=nl.float32, buffer=nl.sbuf, name=f"splitnorm_sq{half}")
        # Square on the Scalar engine, which is otherwise idle here.
        nisa.activation(dst=sq, data=x_real, op=nl.square)
        ss = sbm.alloc_stack((T, 1), dtype=nl.float32, buffer=nl.sbuf, name=f"splitnorm_ss{half}")
        nisa.tensor_reduce(dst=ss, data=sq, op=nl.add, axis=1)
        nisa.tensor_scalar(dst=ss, data=ss, operand0=1.0 / hidden_actual, op0=nl.multiply, operand1=eps, op1=nl.add)
        inv = sbm.alloc_stack((T, 1), dtype=nl.float32, buffer=nl.sbuf, name=f"splitnorm_inv{half}")
        nisa.activation(dst=inv, data=ss, op=nl.rsqrt)

        # tensor_scalar broadcasts along the free axis only, so broadcast the [1, H] gamma
        # over the T partitions with one zero-partition-stride DMA.
        gamma_bc = sbm.alloc_stack((T, H), dtype=nl.float32, buffer=nl.sbuf, name=f"splitnorm_g{half}")
        nisa.dma_copy(dst=gamma_bc, src=gamma.ap([[0, T], [1, H]], offset=0))
        scaled = sbm.alloc_stack((T, H), dtype=nl.float32, buffer=nl.sbuf, name=f"splitnorm_sc{half}")
        nisa.tensor_scalar(dst=scaled, data=x_half, operand0=inv, op0=nl.multiply)
        nisa.tensor_tensor(
            dst=y_sb.slice(dim=1, start=lo, end=hi),
            data1=scaled,
            data2=gamma_bc,
            op=nl.multiply,
        )
        # Zero the padding columns of the output, as the model's padded RMSNorm does.
        if hidden_actual < H:
            nisa.memset(y_sb.slice(dim=1, start=lo + hidden_actual, end=hi), value=0)

    nisa.dma_copy(dst=flat_out, src=y_sb)
    sbm.close_scope()


def _draft_layer_pass(
    layer: _DraftLayer,
    target_hidden,
    embed_ids,
    cos,
    sin,
    attention_mask,
    kv_cache_update_idx,
    pos_ids,
    S_tkg,
    _t,
    tail_row_idx,
):
    """One pass of the draft decoder layer, traced inline: embedding to sampled ids.

    The QKV input is ``concat(norm(embed(embed_ids)), norm(target_hidden))``, and the
    residual of add #1 is its normed target-hidden half (EAGLE3 ``norm_before_residual``).
    The draft replicates tokens across TP and shards heads, so both collectives are
    all-reduces and every rank keeps the full token set.

    Args:
        layer: What every pass shares.
        target_hidden: ``[T, H]`` in HBM, ``T = B_attn * S_tkg``.
        embed_ids: ``[T, 1]`` int32 local embedding ids in HBM, -1 outside this rank's shard.
        cos, sin: ``[head_dim // 2, B_attn, S_tkg]`` RoPE tables.
        attention_mask: ``[S_tkg, B_attn, q_heads, S_tkg]`` active mask.
        kv_cache_update_idx: ``[B_attn, S_tkg]`` uint32 cache write slots.
        pos_ids: ``[B_attn, S_tkg]`` fp32 positions.
        S_tkg: Query tokens per sequence in this pass.
        _t: The pass tag. It prefixes every tensor, allocator and DMA name of the pass, so it
            is unique per pass.
        tail_row_idx: ``[n_rows]`` int32 rows the tail scores, or None for every row.

    Returns:
        ``(out, tokens)``: ``out [T, H]`` in HBM and ``tokens [T_all, 1]`` uint32
        full-vocabulary ids of the scored rows of the whole lm_head DP column (see
        ``_draft_tail``).
    """
    # One DMA-name scope per pass, so a profile of the step reads by pass and stage.
    set_dma_name_scope(f"{_t.lstrip('_')}_")

    T_tokens, H = target_hidden.shape
    B_attn = layer.B_attn
    dtype = resolve_dtype_to_nki(target_hidden.dtype)

    X_cat = _draft_embed_and_concat(target_hidden, layer.embed_weight, embed_ids, layer.embed_group, B_attn, S_tkg, _t)

    _sbm = create_auto_alloc_manager()
    _sbm.set_name_prefix(f"draft_attn{_t}_")

    # ════════════════ the two EAGLE3 input norms ════════════════
    # They divide by the real width (hidden_actual), so they take the model's epsilon as is.
    _norm_sbm = SbufManager(0, _SBUF_BUDGET, get_logger("draft_split_norm"))
    _norm_sbm.set_name_prefix(f"draft_norm{_t}_")
    X_in = nl.ndarray((B_attn, S_tkg, 2 * H), dtype=dtype, buffer=nl.private_hbm, name="draft_X_normed" + _t)
    _eagle3_input_norms(
        X_cat,
        layer.input_norm_weight,
        layer.hidden_norm_weight,
        X_in,
        layer.eps,
        layer.hidden_actual,
        _norm_sbm,
    )
    x_resid = X_in.flatten_dims(start_dim=0, end_dim=1).slice(dim=1, start=H, end=2 * H)

    # ════════════════ Attention ════════════════
    attn_out, _K_upd, _V_upd = attention_block_tkg(
        X=X_in,
        X_hidden_dim_actual=layer.hidden_actual,
        # attention_block_tkg's input norm is ONE RMSNorm over all 2H columns, which is not
        # the EAGLE3 split norm. The split norm runs above, so this epsilon is unused.
        rmsnorm_X_enabled=False,
        rmsnorm_X_eps=layer.eps,
        rmsnorm_X_gamma=None,
        W_qkv=layer.W_qkv,
        # The draft head has no attention bias.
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
        K_cache_transposed=False,
        active_blocks_table=layer.active_blocks_table,
        K_cache=layer.K_cache,
        V_cache=layer.V_cache,
        attention_mask=attention_mask,
        # The draft head is a Llama layer: no attention sinks.
        sink=None,
        # The next pass attends to the K/V this pass writes.
        update_cache=True,
        kv_cache_update_idx=kv_cache_update_idx,
        W_out=layer.W_out,
        bias_out=None,
        quantization_type_out=QuantizationType.NONE,
        weight_dequant_scale_out=None,
        input_dequant_scale_out=None,
        transposed_out=False,
        out_in_sb=False,
        transposed_in=False,
        softmax_scale=layer.softmax_scale,
        enable_fa_s_prior_tiling=False,
        pos_ids=pos_ids,
        # Full attention only, so no sliding-window start positions.
        swa_start_pos_ids=None,
        k_scale=layer.k_scale,
        v_scale=layer.v_scale,
        fp8_packed=layer.fp8_packed,
        sbm=_sbm,
    )  # [T_attn, H] per-rank O-proj partial

    # ════════════════ AllReduce[TP] over the attention output ════════════════
    # All-reduce, not reduce-scatter: the draft replicates tokens, so every rank keeps the
    # full token set. For the same reason the MLP needs no all-gather in front of it.
    attn_full = nl.ndarray(
        (T_tokens, H),
        dtype=resolve_dtype_to_nki(attn_out.dtype),
        buffer=_COLLECTIVE_HBM,
        name="draft_attn_full" + _t,
    )
    ar_src = nl.ndarray(
        (T_tokens, H),
        dtype=resolve_dtype_to_nki(attn_out.dtype),
        buffer=_COLLECTIVE_HBM,
        name="draft_ar_src" + _t,
    )
    nisa.dma_copy(dst=ar_src, src=attn_out, name=dma_name("attn_ar_src_store"))
    ncc.all_reduce(dsts=[attn_full], srcs=[ar_src], op=nl.add, replica_group=layer.tp_group)

    # ════════════════ residual add #1, on the full token set ════════════════
    x_sb = nl.load(x_resid)
    a_sb = nl.load(attn_full)
    resid1_sb = nl.ndarray((T_tokens, H), dtype=dtype, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=resid1_sb, data1=x_sb, data2=a_sb, op=nl.add)
    resid1 = nl.ndarray((T_tokens, H), dtype=dtype, buffer=nl.private_hbm, name="draft_resid1" + _t)
    nl.store(resid1, value=resid1_sb)

    # ══════════════ Dense SwiGLU MLP -> AllReduce[TP] ══════════════
    # Each rank owns 1/tp_size of the intermediate dimension and holds every token, so its
    # MLP output is a directly summable partial. mlp_tkg takes 3-D [B, S, H] input and
    # output; a 2-D [T, H] output would collapse to one row. Its fused RMSNorm divides by
    # the padded width, hence the padded-width epsilon.
    _mlp_shape = (1, T_tokens, H)
    mlp_out = nl.ndarray(_mlp_shape, dtype=dtype, buffer=_COLLECTIVE_HBM, name="draft_mlp_out" + _t)

    mlp_params = MLPParameters(
        hidden_tensor=resid1.reshape(_mlp_shape),
        gate_proj_weights_tensor=layer.gate_proj_weight,
        up_proj_weights_tensor=layer.up_proj_weight,
        down_proj_weights_tensor=layer.down_proj_weight,
        normalization_weights_tensor=layer.post_attn_layernorm_weight,
        normalization_type=NormType.RMS_NORM,
        activation_fn=ActFnType.SiLU,
        quantization_type=QuantizationType.NONE,
        eps=layer.padded_norm_eps,
        # hidden_size and intermediate_size come from the weight shapes.
        use_tkg_gate_up_proj_column_tiling=True,
        use_tkg_down_proj_column_tiling=True,
    )
    # mlp_tkg needs a manually allocated SbufManager. Give it a per-pass name prefix: the
    # default names repeat for a second pass in the same kernel and the trace fails with a
    # duplicate op name.
    mlp_sbm = SbufManager(0, _SBUF_BUDGET, get_logger("mlp_tkg"))
    mlp_sbm.set_name_prefix(f"mlp{_t}_")
    (mlp_result,) = mlp_tkg(mlp_params, mlp_out, None, mlp_sbm)

    mlp_full = nl.ndarray((T_tokens, H), dtype=dtype, buffer=_COLLECTIVE_HBM, name="draft_mlp_full" + _t)
    ncc.all_reduce(
        dsts=[mlp_full],
        srcs=[mlp_result.reshape((T_tokens, H))],
        op=nl.add,
        replica_group=layer.tp_group,
    )

    # ════════════════ residual add #2 ════════════════
    out = nl.ndarray((T_tokens, H), dtype=dtype, buffer=nl.shared_hbm, name="draft_out" + _t)
    m_sb = nl.load(mlp_full)
    out_sb = nl.ndarray((T_tokens, H), dtype=dtype, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=out_sb, data1=resid1_sb, data2=m_sb, op=nl.add)
    nl.store(out, value=out_sb)

    tokens = _draft_tail(out, layer, T_tokens, H, _t, tail_row_idx)
    return out, tokens


def _draft_tail(out, layer: _DraftLayer, T_tokens, H, _t, tail_row_idx):
    """Fused sampling tail: final RMSNorm -> lm_head shard -> cross-rank argmax.

    Each rank argmaxes its own vocabulary shard, and the ranks of the lm_head group exchange
    one value and one index per row instead of the ``[T, vocab]`` logits. With lm_head data
    parallelism the tail first all-gathers the scored rows over the lm_head DP column (the
    ranks at one TP position across the DP replicas), so every rank of the lm_head group
    scores the same rows.

    Args:
        out: ``[T_tokens, H]`` layer output in HBM.
        layer: What every pass shares: the final-norm gamma, the ``[H, V_local]`` lm_head
            shard, the lm_head group and DP column, and the padded-width epsilon.
        T_tokens, H, _t: Shapes and the pass tag.
        tail_row_idx: Optional ``[n_rows]`` int32 row selector. Without it every row is
            scored.

    Returns:
        ``tokens [T_all, 1]`` uint32 ids in the full vocabulary, with
        ``T_all = n_rows * lm_head_dp_size``, in DP-rank order.

    Notes:
        Ties resolve to the lowest vocabulary index, as torch.argmax does: inside a shard
        through nc_find_index8 and a strictly-greater chunk reduction, across ranks through a
        masked minimum.
    """
    lm_head_weight = layer.lm_head_weight
    V_local = lm_head_weight.shape[-1]
    dtype = resolve_dtype_to_nki(out.dtype)
    G = layer.lm_head_group_size
    lm_head_dp_size = layer.lm_head_dp_size

    # ── row selection: score only the sampled rows ──
    # One indirect DMA gathers the selected rows into a collective-class buffer, which then
    # stands in for `out`.
    if tail_row_idx is not None:
        n_rows = tail_row_idx.shape[0]
        idx_sb = nl.load(tail_row_idx.reshape((n_rows, 1)))
        sel_sb = nl.ndarray((n_rows, H), dtype=dtype, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=sel_sb,
            src=out.ap([[H, n_rows], [1, H]], offset=0, vector_offset=idx_sb, indirect_dim=0),
            name=dma_name("draft_tail_row_gather"),
        )
        selected = nl.ndarray((n_rows, H), dtype=dtype, buffer=_COLLECTIVE_HBM, name="draft_tail_selected" + _t)
        nl.store(selected, value=sel_sb)
        out = selected
        T_tokens = n_rows
    T_all = T_tokens * lm_head_dp_size
    # The projection puts the scored rows on the partition axis, and the combine below
    # transposes them back, so every row of the DP column fits in one tile.
    kernel_assert(
        T_all <= P_MAX,
        f"the fused tail scores {T_tokens} rows x lm_head DP {lm_head_dp_size} = {T_all} rows, "
        f"at most {P_MAX} are supported",
    )

    # ── lm_head DP: gather the rows of the whole DP column ──
    # The gathered rows stay 3-D, [DP, T_tokens, H], one slab per DP rank.
    if lm_head_dp_size > 1:
        # The all-gather takes collective-class operands. Without a row selector, `out` is the
        # shared_hbm layer output, so the rows go through a collective-class copy.
        rows_src = nl.ndarray((1, T_tokens, H), dtype=dtype, buffer=_COLLECTIVE_HBM, name="draft_tail_rows_src" + _t)
        nl.store(rows_src.reshape((T_tokens, H)), value=nl.load(out))
        rows = nl.ndarray(
            (lm_head_dp_size, T_tokens, H), dtype=dtype, buffer=_COLLECTIVE_HBM, name="draft_tail_rows" + _t
        )
        # Concatenates along dim 0 in DP-group rank order.
        ncc.all_gather(dsts=[rows], srcs=[rows_src], collective_dim=0, replica_group=layer.lm_head_dp_group)
    else:
        rows = out.reshape((1, T_tokens, H))

    tail_sbm = SbufManager(0, _SBUF_BUDGET, get_logger("draft_tail"))
    tail_sbm.set_name_prefix(f"draft_tail{_t}_")
    tail_sbm.open_scope()

    # The per-rank winner of every row, tokens on the free axis, [1, T_all], so one
    # collective exchanges all rows.
    local_max_t = tail_sbm.alloc_stack((1, T_all), dtype=nl.float32, buffer=nl.sbuf, name="draft_tail_lmaxt")
    local_idx_t = tail_sbm.alloc_stack((1, T_all), dtype=nl.float32, buffer=nl.sbuf, name="draft_tail_lidxt")

    # ── norm -> lm_head -> local argmax, tokens on the partition axis ──
    tail_sbm.open_scope()
    tail_sbm.set_name_prefix(f"draft_tail{_t}_proj_")

    # The lm_head is a plain [H, V_local] projection, the shape of an MLP up-projection, so
    # reuse that path. I comes from the gate weight (the lm_head weight), H from the down
    # weight's last dimension, and skip_gate_proj computes one projection. MLPParameters
    # reads H from the down weight, and the down projection never runs here, so any
    # [*, H] tensor stands in for it.
    tail_params = MLPParameters(
        hidden_tensor=rows,
        gate_proj_weights_tensor=lm_head_weight,
        up_proj_weights_tensor=lm_head_weight,
        down_proj_weights_tensor=layer.post_attn_layernorm_weight,
        normalization_weights_tensor=layer.final_norm_weight,
        normalization_type=NormType.RMS_NORM,
        quantization_type=QuantizationType.NONE,
        eps=layer.padded_norm_eps,
        skip_gate_proj=True,
        use_tkg_gate_up_proj_column_tiling=True,
    )
    tail_dims = MLPTKGConstants.calculate_constants(tail_params)

    # Applies the final RMSNorm and returns SBUF [H0, H1_shard, T].
    hidden_sb = input_norm_load(rows, tail_params, tail_dims, tail_sbm)

    # The runner requires an output tile. Only the skipped post-processing writes it.
    logits_unused = tail_sbm.alloc_stack(
        (tail_dims.I0, div_ceil(tail_dims.I, tail_dims.I0), tail_dims.T),
        dtype=nl.float32,
        buffer=nl.sbuf,
        name="draft_tail_logits_unused",
    )

    # Call the projection runner directly and skip its post-processing, which applies the
    # activation: the lm_head has none. up_sb_view holds the raw matmul.
    _tiles, _gate_v, up_sb_view, _recv, _fused, _fp32 = run_gate_up_projection_non_lhs_rhs_swap(
        hidden=hidden_sb,
        output=logits_unused,
        params=tail_params,
        dims=tail_dims,
        sbm=tail_sbm,
    )

    # up_sb_view is [T_all, V_local] fp32 in SBUF, tokens on partitions and vocabulary on the
    # free axis: the layout max8 wants. Argmax it in chunks of _MAX8_FMAX and reduce the chunk
    # winners with strictly-greater in ascending order, so a tie keeps the earlier chunk (the
    # first maximal index).
    local_max = tail_sbm.alloc_stack((T_all, 1), dtype=nl.float32, buffer=nl.sbuf, name="draft_tail_lmax")
    local_idx_f32 = tail_sbm.alloc_stack((T_all, 1), dtype=nl.float32, buffer=nl.sbuf, name="draft_tail_lidxf")
    nisa.memset(dst=local_max, value=_NEG_INF_F32)
    nisa.memset(dst=local_idx_f32, value=0.0)

    for _v0 in range(0, V_local, _MAX8_FMAX):
        _v1 = min(_v0 + _MAX8_FMAX, V_local)
        chunk = up_sb_view.slice(dim=1, start=_v0, end=_v1)

        top_vals = tail_sbm.alloc_stack((T_all, 8), dtype=nl.float32, buffer=nl.sbuf, name=f"draft_tail_top_vals{_v0}")
        nisa.max8(dst=top_vals, src=chunk)
        # nc_find_index8 returns the first occurrence of each value; column 0 is the argmax.
        top_idx = tail_sbm.alloc_stack((T_all, 8), dtype=nl.uint32, buffer=nl.sbuf, name=f"draft_tail_top_idx{_v0}")
        nisa.nc_find_index8(dst=top_idx, data=chunk, vals=top_vals)

        cand_val = top_vals.slice(dim=1, start=0, end=1)
        # The index is local to the chunk; shift it to the shard's numbering.
        cand_idx = tail_sbm.alloc_stack((T_all, 1), dtype=nl.float32, buffer=nl.sbuf, name=f"draft_tail_cidx{_v0}")
        nisa.tensor_copy(dst=cand_idx, src=top_idx.slice(dim=1, start=0, end=1))
        if _v0:
            nisa.tensor_scalar(dst=cand_idx, data=cand_idx, operand0=float(_v0), op0=nl.add)

        # gt is 1.0 where this chunk beats the running best, else 0.0, used as an exact
        # arithmetic select: every index here is far below 2**24.
        gt = tail_sbm.alloc_stack((T_all, 1), dtype=nl.float32, buffer=nl.sbuf, name=f"draft_tail_gt{_v0}")
        nisa.tensor_tensor(dst=gt, data1=cand_val, data2=local_max, op=nl.greater)

        keep = tail_sbm.alloc_stack((T_all, 1), dtype=nl.float32, buffer=nl.sbuf, name=f"draft_tail_keep{_v0}")
        nisa.tensor_scalar(dst=keep, data=gt, operand0=-1.0, op0=nl.multiply, operand1=1.0, op1=nl.add)
        take = tail_sbm.alloc_stack((T_all, 1), dtype=nl.float32, buffer=nl.sbuf, name=f"draft_tail_take{_v0}")
        nisa.tensor_tensor(dst=take, data1=gt, data2=cand_idx, op=nl.multiply)
        nisa.tensor_tensor(dst=keep, data1=keep, data2=local_idx_f32, op=nl.multiply)
        nisa.tensor_tensor(dst=local_idx_f32, data1=take, data2=keep, op=nl.add)
        nisa.tensor_tensor(dst=local_max, data1=local_max, data2=cand_val, op=nl.max)

    # Tokens on partitions -> tokens on the free axis. The Tensor engine transposes up to 128
    # rows (into PSUM); the Vector engine only 32.
    tps_max = nl.ndarray((1, T_all), dtype=nl.float32, buffer=nl.psum)
    tps_idx = nl.ndarray((1, T_all), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_transpose(dst=tps_max, data=local_max, engine=nisa.tensor_engine)
    nisa.nc_transpose(dst=tps_idx, data=local_idx_f32, engine=nisa.tensor_engine)
    nisa.tensor_copy(dst=local_max_t, src=tps_max)
    nisa.tensor_copy(dst=local_idx_t, src=tps_idx)
    tail_sbm.close_scope()

    # ── exchange one value and one index per token, then combine ──
    # The index travels as fp32 so one coalesced all_gather (one dtype for every src and dst)
    # carries both tensors; fp32 is exact for every integer below 2**24. An HBM all_gather
    # concatenates along dim 0 only, so [1, T_all] per rank becomes [G, T_all].
    local_max_hbm = nl.ndarray((1, T_all), dtype=nl.float32, buffer=_COLLECTIVE_HBM, name="draft_tail_lmax" + _t)
    local_idx_hbm = nl.ndarray((1, T_all), dtype=nl.float32, buffer=_COLLECTIVE_HBM, name="draft_tail_lidx" + _t)
    nl.store(local_max_hbm, value=local_max_t)
    nl.store(local_idx_hbm, value=local_idx_t)

    gathered_max = nl.ndarray((G, T_all), dtype=nl.float32, buffer=_COLLECTIVE_HBM, name="draft_tail_gmax" + _t)
    gathered_idx = nl.ndarray((G, T_all), dtype=nl.float32, buffer=_COLLECTIVE_HBM, name="draft_tail_gidx" + _t)
    ncc.all_gather(
        dsts=[gathered_max, gathered_idx],
        srcs=[local_max_hbm, local_idx_hbm],
        collective_dim=0,
        replica_group=layer.lm_head_group,
    )

    tokens = nl.ndarray((T_all, 1), dtype=nl.uint32, buffer=nl.shared_hbm, name="draft_tokens" + _t)

    # The full-vocabulary offset of each gathered position: the position along the gathered
    # axis is the owning rank, so id = local_index + position * V_local. No per-rank constant
    # enters the graph. channel_multiplier 0 gives every partition the row [0, V, ..., (G-1)V].
    offsets = tail_sbm.alloc_stack((P_MAX, G), dtype=nl.uint32, buffer=nl.sbuf, name="draft_tail_off")
    nisa.iota(dst=offsets, offset=0, pattern=[[V_local, G]], channel_multiplier=0)

    tail_sbm.open_scope()
    tail_sbm.set_name_prefix(f"draft_tail{_t}_combine_")
    # Back to [T_all, G]: tokens on partitions, the group on the free axis.
    gmax_t = nl.load(gathered_max)
    gidx_t = nl.load(gathered_idx)
    gmax_sb = tail_sbm.alloc_stack((T_all, G), dtype=nl.float32, buffer=nl.sbuf, name="draft_tail_gmax_sb")
    gidx_f32 = tail_sbm.alloc_stack((T_all, G), dtype=nl.float32, buffer=nl.sbuf, name="draft_tail_gidx_f32")
    tps_gmax = nl.ndarray((T_all, G), dtype=nl.float32, buffer=nl.psum)
    tps_gidx = nl.ndarray((T_all, G), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_transpose(dst=tps_gmax, data=gmax_t, engine=nisa.tensor_engine)
    nisa.nc_transpose(dst=tps_gidx, data=gidx_t, engine=nisa.tensor_engine)
    nisa.tensor_copy(dst=gmax_sb, src=tps_gmax)
    nisa.tensor_copy(dst=gidx_f32, src=tps_gidx)
    gidx_sb = tail_sbm.alloc_stack((T_all, G), dtype=nl.uint32, buffer=nl.sbuf, name="draft_tail_gidx_u32")
    nisa.tensor_copy(dst=gidx_sb, src=gidx_f32)

    global_idx = tail_sbm.alloc_stack((T_all, G), dtype=nl.uint32, buffer=nl.sbuf, name="draft_tail_gidx_full")
    nisa.tensor_tensor(dst=global_idx, data1=gidx_sb, data2=offsets.slice(dim=0, start=0, end=T_all), op=nl.add)

    # Argmax across the group, lowest vocabulary index among equal maxima: add the sentinel
    # to every non-maximal candidate, then take the minimum. Every rank combines the same
    # gathered data, so every rank picks the same token.
    best_val = tail_sbm.alloc_stack((T_all, 1), dtype=nl.float32, buffer=nl.sbuf, name="draft_tail_bval")
    nisa.tensor_reduce(dst=best_val, data=gmax_sb, op=nl.max, axis=1)
    not_max = tail_sbm.alloc_stack((T_all, G), dtype=nl.uint32, buffer=nl.sbuf, name="draft_tail_notmax")
    nisa.tensor_scalar(dst=not_max, data=gmax_sb, operand0=best_val, op0=nl.not_equal)
    penalty = tail_sbm.alloc_stack((T_all, G), dtype=nl.uint32, buffer=nl.sbuf, name="draft_tail_pen")
    nisa.tensor_scalar(dst=penalty, data=not_max, operand0=_TAIL_SENTINEL, op0=nl.multiply)
    candidates = tail_sbm.alloc_stack((T_all, G), dtype=nl.uint32, buffer=nl.sbuf, name="draft_tail_cand")
    nisa.tensor_tensor(dst=candidates, data1=global_idx, data2=penalty, op=nl.add)
    tokens_sb = tail_sbm.alloc_stack((T_all, 1), dtype=nl.uint32, buffer=nl.sbuf, name="draft_tail_tok")
    nisa.tensor_reduce(dst=tokens_sb, data=candidates, op=nl.min, axis=1)
    nl.store(tokens, value=tokens_sb)
    tail_sbm.close_scope()

    tail_sbm.close_scope()
    return tokens


def _local_target_ids(tokens_hbm, dp_row_offset, d2t_table, B_attn):
    """This rank's rows of the DP-gathered draft ids, mapped to the target vocabulary.

    ``tokens_hbm`` holds the ids of every row of the lm_head DP column, ``[T_all, 1]``
    uint32, in DP-rank order; this rank's rows start at ``dp_row_offset``. ``d2t_table``
    maps a draft id to a target id. Returns ``[B_attn, 1]`` int32 in SBUF.
    """
    idx = nl.ndarray((B_attn, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=idx, offset=0, pattern=[[0, 1]], channel_multiplier=1)
    off = nl.ndarray((B_attn, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=off, src=dp_row_offset.reshape((1, 1)).ap([[0, B_attn], [1, 1]], offset=0))
    nisa.tensor_tensor(dst=idx, data1=idx, data2=off, op=nl.add)
    draft_u32 = nl.ndarray((B_attn, 1), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=draft_u32,
        src=tokens_hbm.ap([[1, B_attn], [1, 1]], offset=0, vector_offset=idx, indirect_dim=0),
        name=dma_name("draft_next_rows"),
    )
    draft_i32 = nl.ndarray((B_attn, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=draft_i32, src=draft_u32)
    V_draft = d2t_table.shape[0]
    target = nl.ndarray((B_attn, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=target,
        src=d2t_table.reshape((V_draft, 1)).ap(
            [[1, B_attn], [1, 1]], offset=0, vector_offset=draft_i32, indirect_dim=0
        ),
        name=dma_name("draft_next_d2t"),
    )
    return target


def _local_embed_ids(target, vocab_bounds, n_rows, _t):
    """Map target-vocabulary ids to this rank's local embedding ids in HBM.

    ``target`` is ``[n_rows, 1]`` int32 in SBUF and ``vocab_bounds = [start, end)`` is this
    rank's embedding shard. Returns ``[n_rows, 1]`` int32 in HBM: ``id - start`` inside the
    shard and -1 outside, the contract of the fused embedding gather. Integer arithmetic
    only: ``local = (id - start) * inside + (inside - 1)`` with ``inside`` in {0, 1}.
    """
    bounds = nl.ndarray((n_rows, 2), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=bounds, src=vocab_bounds.reshape((1, 2)).ap([[0, n_rows], [1, 2]], offset=0))
    lo = bounds.slice(dim=1, start=0, end=1)
    hi = bounds.slice(dim=1, start=1, end=2)
    ge = nl.ndarray((n_rows, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=ge, data1=target, data2=lo, op=nl.greater_equal)
    lt = nl.ndarray((n_rows, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=lt, data1=target, data2=hi, op=nl.less)
    inside = nl.ndarray((n_rows, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=inside, data1=ge, data2=lt, op=nl.multiply)
    rel = nl.ndarray((n_rows, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=rel, data1=target, data2=lo, op=nl.subtract)
    nisa.tensor_tensor(dst=rel, data1=rel, data2=inside, op=nl.multiply)
    minus = nl.ndarray((n_rows, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=minus, data=inside, operand0=-1, op0=nl.add)
    local = nl.ndarray((n_rows, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=local, data1=rel, data2=minus, op=nl.add)
    ids_hbm = nl.ndarray((n_rows, 1), dtype=nl.int32, buffer=nl.private_hbm, name="draft_embed_ids" + _t)
    nl.store(ids_hbm, value=local)
    return ids_hbm


def _draft_fc(aux, fc_weight, fc_norm_weight, fc_norm_mask, eps, hidden_actual, tp_group, tp_size, H, _t):
    """The draft's ``fc``: masked RMSNorm, ``[T, n_aux * H] x [n_aux * H, H/tp]``, all-gather -> ``[T, H]``.

    The norm takes ONE variance over the real columns of the ``n_aux`` concatenated aux
    hidden states (``fc_norm_mask`` is 1 on a real column), ``n_aux * hidden_actual`` of
    them, and zeroes the padding columns. The projection is column-parallel over the TP
    group and runs on the MLP up-projection path; the TP group all-gathers the column shards
    in rank order.

    Returns ``[T, H]`` in private HBM, this rank's full fc output.
    """
    T, H3 = aux.shape
    fc_denom = (H3 // H) * hidden_actual
    dtype = resolve_dtype_to_nki(aux.dtype)
    sbm = SbufManager(0, _SBUF_BUDGET, get_logger("draft_fc"))
    sbm.set_name_prefix(f"draft_fc{_t}_")
    sbm.open_scope()

    x_sb = sbm.alloc_stack((T, H3), dtype=dtype, buffer=nl.sbuf, name="x")
    nisa.dma_copy(dst=x_sb, src=aux)
    real = sbm.alloc_stack((T, H3), dtype=nl.uint8, buffer=nl.sbuf, name="real")
    nisa.dma_copy(dst=real, src=fc_norm_mask.ap([[0, T], [1, H3]], offset=0))
    # Zero the padding columns with a select, not a mask multiply: the target's padding
    # columns can hold inf or NaN, and 0 * NaN is NaN.
    nisa.tensor_copy_predicated(dst=x_sb, src=0.0, predicate=real, reverse_pred=True)
    # Square on the Scalar engine; the Vector engine keeps the select, the reduce and the
    # two scalings.
    sq = sbm.alloc_stack((T, H3), dtype=nl.float32, buffer=nl.sbuf, name="sq")
    nisa.activation(dst=sq, data=x_sb, op=nl.square)
    ss = sbm.alloc_stack((T, 1), dtype=nl.float32, buffer=nl.sbuf, name="ss")
    nisa.tensor_reduce(dst=ss, data=sq, op=nl.add, axis=1)
    nisa.tensor_scalar(dst=ss, data=ss, operand0=1.0 / fc_denom, op0=nl.multiply, operand1=eps, op1=nl.add)
    inv = sbm.alloc_stack((T, 1), dtype=nl.float32, buffer=nl.sbuf, name="inv")
    nisa.activation(dst=inv, data=ss, op=nl.rsqrt)
    gamma_bc = sbm.alloc_stack((T, H3), dtype=nl.float32, buffer=nl.sbuf, name="gamma")
    nisa.dma_copy(dst=gamma_bc, src=fc_norm_weight.ap([[0, T], [1, H3]], offset=0))
    # y = x * inv * gamma, padding zero. The padded rows of the fc weight are zero as well.
    xm = sbm.alloc_stack((T, H3), dtype=nl.float32, buffer=nl.sbuf, name="xm")
    nisa.tensor_scalar(dst=xm, data=x_sb, operand0=inv, op0=nl.multiply)
    y_sb = sbm.alloc_stack((T, H3), dtype=dtype, buffer=nl.sbuf, name="y")
    nisa.tensor_tensor(dst=y_sb, data1=xm, data2=gamma_bc, op=nl.multiply)
    normed = nl.ndarray((1, T, H3), dtype=dtype, buffer=nl.private_hbm, name="draft_fc_normed" + _t)
    nl.store(normed.reshape((T, H3)), value=y_sb)

    # [T, n_aux * H] x [n_aux * H, I] with I = H / tp, on the MLP up-projection path, no norm.
    fc_params = MLPParameters(
        hidden_tensor=normed,
        gate_proj_weights_tensor=fc_weight,
        up_proj_weights_tensor=fc_weight,
        down_proj_weights_tensor=fc_norm_weight,  # donates H3 through its last dim
        normalization_weights_tensor=fc_norm_weight,
        normalization_type=NormType.NO_NORM,
        quantization_type=QuantizationType.NONE,
        eps=eps,
        skip_gate_proj=True,
        use_tkg_gate_up_proj_column_tiling=True,
    )
    fc_dims = MLPTKGConstants.calculate_constants(fc_params)
    hidden_sb = input_norm_load(normed, fc_params, fc_dims, sbm)
    unused = sbm.alloc_stack(
        (fc_dims.I0, div_ceil(fc_dims.I, fc_dims.I0), fc_dims.T), dtype=nl.float32, buffer=nl.sbuf, name="unused"
    )
    _tiles, _g, up_sb_view, _r, _f, _fp = run_gate_up_projection_non_lhs_rhs_swap(
        hidden=hidden_sb, output=unused, params=fc_params, dims=fc_dims, sbm=sbm
    )
    I = fc_weight.shape[-1]
    kernel_assert(I * tp_size == H, f"fc shard width {I} x tp {tp_size} must equal H {H}")
    part_sb = sbm.alloc_stack((T, I), dtype=dtype, buffer=nl.sbuf, name="part")
    nisa.tensor_copy(dst=part_sb, src=up_sb_view)
    part = nl.ndarray((1, T, I), dtype=dtype, buffer=_COLLECTIVE_HBM, name="draft_fc_part" + _t)
    nl.store(part.reshape((T, I)), value=part_sb)
    gathered = nl.ndarray((tp_size, T, I), dtype=dtype, buffer=_COLLECTIVE_HBM, name="draft_fc_gathered" + _t)
    ncc.all_gather(dsts=[gathered], srcs=[part], collective_dim=0, replica_group=tp_group)
    # Slab r holds columns [r*I, (r+1)*I) of the full output: TP rank order is column order.
    x_full = nl.ndarray((T, H), dtype=dtype, buffer=nl.private_hbm, name="draft_fc_out" + _t)
    for r in range(tp_size):
        nisa.dma_copy(dst=x_full[:, r * I : (r + 1) * I], src=gathered[r], name=dma_name(f"draft_fc_slab{r}"))
    sbm.close_scope()
    return x_full


@nki.jit
def eagle3_draft_decode_kernel(
    # Tensors, in the order the step uses them. fc fold:
    aux0: nl.NkiTensor,
    fc_weight: nl.NkiTensor,
    fc_norm_weight: nl.NkiTensor,
    fc_norm_mask: nl.NkiTensor,
    # Embedding and the two EAGLE3 input norms:
    input_ids0: nl.NkiTensor,
    embed_weight: nl.NkiTensor,
    vocab_bounds: nl.NkiTensor,
    input_norm_weight: nl.NkiTensor,
    hidden_norm_weight: nl.NkiTensor,
    # Attention, pass 0 then the recurrent passes:
    W_qkv: nl.NkiTensor,
    W_out: nl.NkiTensor,
    K_cache: nl.NkiTensor,
    V_cache: nl.NkiTensor,
    active_blocks_table: nl.NkiTensor,
    cos0: nl.NkiTensor,
    sin0: nl.NkiTensor,
    attention_mask0: nl.NkiTensor,
    kv_cache_update_idx0: nl.NkiTensor,
    pos_ids0: nl.NkiTensor,
    cos_r: nl.NkiTensor,
    sin_r: nl.NkiTensor,
    attention_mask_r: nl.NkiTensor,
    kv_cache_update_idx_r: nl.NkiTensor,
    pos_ids_r: nl.NkiTensor,
    # MLP:
    post_attn_layernorm_weight: nl.NkiTensor,
    gate_proj_weight: nl.NkiTensor,
    up_proj_weight: nl.NkiTensor,
    down_proj_weight: nl.NkiTensor,
    # Sampling tail and the next pass's ids:
    final_norm_weight: nl.NkiTensor,
    lm_head_weight: nl.NkiTensor,
    tail_row_idx: nl.NkiTensor,
    d2t_table: nl.NkiTensor,
    dp_row_offset: nl.NkiTensor,
    # Collective groups:
    tp_replica_ranks: tuple,
    embed_replica_ranks: tuple,
    lm_head_replica_ranks: tuple,
    lm_head_dp_replica_ranks: tuple,
    # Model scalars:
    eps: float,
    hidden_actual: int,
    softmax_scale: float,
    # Optional tensors stay after every other argument: a framework that flattens tensor
    # arguments positionally cannot carry a None in the middle of the list.
    k_scale: nl.NkiTensor = None,
    v_scale: nl.NkiTensor = None,
    bonus_ids: nl.NkiTensor = None,
):
    """The whole EAGLE3 draft decode step of GPT-OSS-120B in one kernel, LNC 1.

    The draft head is one Llama decoder layer with a dense SwiGLU MLP. Pass 0 folds the
    ``fc`` projection of the target's aux hidden states, runs the layer on every token of
    the step, and samples one row per sequence through the fused tail. Each of the ``n_rec``
    recurrent passes takes the previous pass's sampled hidden rows as the target-hidden half,
    maps the previous ids through ``d2t_table`` to this rank's local embedding ids on chip,
    runs the layer on one token per sequence and samples again. No host round trip or kernel
    launch sits between passes.

    One pass: the vocabulary-sharded embedding gather (an all-reduce over the embedding
    group), the two EAGLE3 input norms (two independent padding-aware RMSNorms over the
    halves of ``concat(embeds, target_hidden)``), attention (QKV, RoPE, paged attention with
    the in-kernel cache write, output projection), an all-reduce over TP, residual add #1
    from the normed target-hidden half, the post-attention RMSNorm and dense MLP, a second
    all-reduce and residual add #2, and the sampling tail (final norm, lm_head shard,
    per-shard argmax, one all-gather of a value and an index per row, cross-rank combine).

    Dimensions:
        B_attn: sequences per replica, S_tkg: query tokens per sequence in pass 0, both read
        from ``kv_cache_update_idx0``; T0 = B_attn * S_tkg tokens of pass 0 (replicated
        across TP, not sharded)
        n_rec: recurrent passes after pass 0, read from ``kv_cache_update_idx_r``; n_pass: 1 + n_rec
        H: padded hidden width (3072 for GPT-OSS), hidden_actual: real width (2880)
        n_aux: aux hidden states (3), I_local: intermediate width per rank, V_local:
        vocabulary columns per lm_head rank

    Args:
        aux0 (nl.NkiTensor): ``[T0, n_aux * H]`` the target's aux hidden states, pre-fc.
        fc_weight (nl.NkiTensor): ``[n_aux * H, H / tp]``, this rank's column shard,
            ``[in, out]``. Its rows at padding columns are zero, and so are its output
            columns at the draft's own padding positions.
        fc_norm_weight (nl.NkiTensor): ``[1, n_aux * H]`` gamma of the fc input norm.
        fc_norm_mask (nl.NkiTensor): ``[1, n_aux * H]`` uint8, 1 on a real (unpadded) column
            and 0 on a padding column, in the aux layout: ``hidden_actual`` real columns per
            ``H``. The padding columns of ``aux0`` may hold anything, inf and NaN included.
        input_ids0 (nl.NkiTensor): ``[T0]`` int32 target-vocabulary ids of pass 0.
        embed_weight (nl.NkiTensor): ``[vocab / embed_tp, H]`` embedding shard.
        vocab_bounds (nl.NkiTensor): ``[2]`` int32, this rank's embedding shard
            ``[start, end)``.
        input_norm_weight, hidden_norm_weight (nl.NkiTensor): ``[1, H]`` gammas of the two
            EAGLE3 input norms (embedding half, target-hidden half).
        W_qkv (nl.NkiTensor): ``[2H, head_dim * (q_heads + 2 * kv_heads)]`` QKV weight of
            this rank's head shard.
        W_out (nl.NkiTensor): ``[q_heads * head_dim, H]`` output-projection weight, divided
            by ``v_scale`` with an fp8 KV cache.
        K_cache, V_cache (nl.NkiTensor): Paged KV caches, updated in place. A K cache with
            one more dimension than V selects the packed fp8 layout.
        active_blocks_table (nl.NkiTensor): ``[B_attn, max_blocks]`` block table.
        cos0, sin0 (nl.NkiTensor): ``[head_dim // 2, B_attn, S_tkg]`` RoPE tables of pass 0.
        attention_mask0 (nl.NkiTensor): ``[S_tkg, B_attn, q_heads, S_tkg]`` pass-0 mask.
        kv_cache_update_idx0 (nl.NkiTensor): ``[B_attn, S_tkg]`` uint32 pass-0 write slots.
        pos_ids0 (nl.NkiTensor): ``[B_attn, S_tkg]`` fp32 pass-0 positions.
        cos_r, sin_r (nl.NkiTensor): ``[n_rec, head_dim // 2, B_attn, 1]`` recurrent RoPE.
        attention_mask_r (nl.NkiTensor): ``[1, B_attn, q_heads, 1]`` recurrent mask.
        kv_cache_update_idx_r (nl.NkiTensor): ``[n_rec, B_attn, 1]`` uint32 write slots.
        pos_ids_r (nl.NkiTensor): ``[n_rec, B_attn, 1]`` fp32 recurrent positions.
        post_attn_layernorm_weight (nl.NkiTensor): ``[1, H]`` gamma of the MLP's fused norm,
            pre-scaled by ``sqrt(hidden_actual / H)`` (see Notes).
        gate_proj_weight, up_proj_weight (nl.NkiTensor): ``[H, I_local]``.
        down_proj_weight (nl.NkiTensor): ``[I_local, H]``.
        final_norm_weight (nl.NkiTensor): ``[1, H]`` final-norm gamma.
        lm_head_weight (nl.NkiTensor): ``[H, V_local]`` lm_head shard of the draft vocabulary.
        tail_row_idx (nl.NkiTensor): ``[B_attn]`` int32, the sampled row of each sequence
            in pass 0.
        d2t_table (nl.NkiTensor): ``[V_draft]`` int32 draft-to-target id map.
        dp_row_offset (nl.NkiTensor): ``[1]`` int32, this rank's first row in the
            DP-gathered ids: its lm_head DP rank times ``B_attn``.
        tp_replica_ranks (tuple): The TP mesh as a tuple of tuples of global ranks. The
            kernel builds every ReplicaGroup itself: a ReplicaGroup cannot be pickled to the
            compile workers or carried across a framework op boundary.
        embed_replica_ranks (tuple): The embedding group mesh, which the vocabulary of
            ``embed_weight`` is sharded over.
        lm_head_replica_ranks (tuple): The lm_head group mesh, which the vocabulary of
            ``lm_head_weight`` is sharded over: TP x lm_head DP ranks.
        lm_head_dp_replica_ranks (tuple): The lm_head DP column mesh (the ranks at one TP
            position across the DP replicas), or ``()`` without lm_head data parallelism.
        eps (float): The model's RMSNorm epsilon.
        hidden_actual (int): Real hidden width.
        softmax_scale (float): Attention softmax scale, ``1 / sqrt(head_dim)``, divided by
            ``k_scale`` with an fp8 KV cache.
        k_scale, v_scale (nl.NkiTensor): Scales of an fp8 KV cache, which holds
            ``K * k_scale`` and ``V * v_scale``: ``[1, 1]``, or ``[128, 1]`` holding one
            value, in fp32, fp16 or bf16. The kernel reads them as fp32.
        bonus_ids (nl.NkiTensor): Optional ``[B_attn]`` int32 bonus token of each sequence.

    Returns:
        ``drafts [B_attn, n_pass]`` int32, this rank's draft ids in the target vocabulary,
        one column per pass; then ``stacked [B_attn, 1 + n_pass]`` (bonus column first) when
        ``bonus_ids`` is given; then ``K_cache, V_cache``, written in place, so a caller can
        alias them input to output.

    Notes:
        - Pass k attends to the K/V that passes 0 to k-1 wrote into the cache in this call.
        - The head must be an EAGLE3 head with ``norm_before_fc`` and
          ``norm_before_residual``: the kernel always norms the aux hidden states before
          ``fc``, and the residual of add #1 is the normed target-hidden half.
        - A padded hidden width (``H > hidden_actual``): the input norms and the fc norm
          divide by the real width and take ``eps``. The MLP's fused norm and the tail's
          final norm divide by the padded width, so the kernel gives them
          ``eps * hidden_actual / H``. With ``post_attn_layernorm_weight`` pre-scaled by
          ``sqrt(hidden_actual / H)`` and the padding columns of the residual stream at
          zero, the MLP norm equals the model's padding-aware norm. The final norm needs no
          pre-scale: without it every logit is scaled by ``sqrt(H / hidden_actual)``, which
          no argmax sees.
        - Every rank of the lm_head group samples the same ids.

    Pseudocode:
        x = fc(aux0)
        out, tok = layer(x, embed_ids(input_ids0), ...)          # pass 0, tail on tail_row_idx
        state = out[tail_row_idx]
        for k in 1..n_rec:
            ids = d2t(tok[my rows]); drafts[:, k-1] = ids
            out, tok = layer(state, embed_ids(ids), ...)         # one token per sequence
            state = out
        drafts[:, n_rec] = d2t(tok[my rows])

        layer(h, e):
            X = concat(rms(embed(e)) * g_in, rms(h) * g_hidden)
            r = X[:, H:] + all_reduce_tp(attention(X))
            out = r + all_reduce_tp(mlp(rms(r) * g_post))
            tok = argmax(rms(out) * g_final @ lm_head)
    """
    # Reset the trace-scoped module state first: a trace that raised part way never reached
    # its own cleanup.
    reset_trace_state()

    H = W_out.shape[-1]
    B_attn, S_tkg = kv_cache_update_idx0.shape
    n_rec = kv_cache_update_idx_r.shape[0]
    T0 = B_attn * S_tkg
    tp_size = len(tp_replica_ranks[0])
    lm_head_group_size = len(lm_head_replica_ranks[0])
    lm_head_dp_size = len(lm_head_dp_replica_ranks[0]) if lm_head_dp_replica_ranks else 1
    kernel_assert(
        B_attn > 0 and 0 < S_tkg <= _S_TKG_MAX and T0 <= P_MAX,
        f"B_attn ({B_attn}) * S_tkg ({S_tkg}) must be in [1, {P_MAX}] and S_tkg <= {_S_TKG_MAX}: "
        "above either bound qkv() selects the prefill kernel, which this decode-only package does not have",
    )
    kernel_assert(0 < hidden_actual <= H, f"hidden_actual ({hidden_actual}) must be in [1, H = {H}]")
    kernel_assert(n_rec >= 1, f"n_rec ({n_rec}, the leading dim of kv_cache_update_idx_r) must be at least 1")
    kernel_assert(
        tuple(aux0.shape[:1]) == (T0,) and aux0.shape[1] % H == 0,
        f"aux0 {tuple(aux0.shape)} must be [B_attn * S_tkg = {T0}, n_aux * H] with H = {H}",
    )
    kernel_assert(
        resolve_dtype_to_nki(fc_norm_mask.dtype) == nl.uint8 and tuple(fc_norm_mask.shape) == (1, aux0.shape[1]),
        f"fc_norm_mask must be uint8 [1, {aux0.shape[1]}], got {fc_norm_mask.dtype} {tuple(fc_norm_mask.shape)}",
    )
    kernel_assert(
        tuple(tail_row_idx.shape) == (B_attn,), f"tail_row_idx {tuple(tail_row_idx.shape)} must be [B_attn = {B_attn}]"
    )
    for _name, _rec in (("cos_r", cos_r), ("sin_r", sin_r), ("pos_ids_r", pos_ids_r)):
        kernel_assert(_rec.shape[0] == n_rec, f"{_name} {tuple(_rec.shape)} must have n_rec = {n_rec} leading rows")
    kernel_assert(
        tuple(kv_cache_update_idx_r.shape) == (n_rec, B_attn, 1),
        f"kv_cache_update_idx_r {tuple(kv_cache_update_idx_r.shape)} must be [n_rec, B_attn = {B_attn}, 1]",
    )
    kernel_assert(
        lm_head_group_size == tp_size * lm_head_dp_size,
        f"the lm_head group ({lm_head_group_size} ranks) must be the TP group ({tp_size}) x the lm_head DP "
        f"column ({lm_head_dp_size})",
    )

    tp_group = ncc.ReplicaGroup(tp_replica_ranks)

    # A packed fp8 K cache carries a trailing pair axis, one dimension more than V.
    _kv_packed = K_cache.ndim == V_cache.ndim + 1

    lm_head_group = ncc.ReplicaGroup(lm_head_replica_ranks)
    lm_head_dp_group = ncc.ReplicaGroup(lm_head_dp_replica_ranks) if lm_head_dp_size > 1 else None
    embed_group = ncc.ReplicaGroup(embed_replica_ranks)
    layer = _DraftLayer(
        W_qkv=W_qkv,
        W_out=W_out,
        K_cache=K_cache,
        V_cache=V_cache,
        k_scale=k_scale,
        v_scale=v_scale,
        fp8_packed=_kv_packed,
        active_blocks_table=active_blocks_table,
        post_attn_layernorm_weight=post_attn_layernorm_weight,
        gate_proj_weight=gate_proj_weight,
        up_proj_weight=up_proj_weight,
        down_proj_weight=down_proj_weight,
        embed_weight=embed_weight,
        input_norm_weight=input_norm_weight,
        hidden_norm_weight=hidden_norm_weight,
        final_norm_weight=final_norm_weight,
        lm_head_weight=lm_head_weight,
        tp_group=tp_group,
        embed_group=embed_group,
        lm_head_group=lm_head_group,
        lm_head_group_size=lm_head_group_size,
        lm_head_dp_group=lm_head_dp_group,
        lm_head_dp_size=lm_head_dp_size,
        B_attn=B_attn,
        eps=eps,
        padded_norm_eps=eps * hidden_actual / H,
        hidden_actual=hidden_actual,
        softmax_scale=softmax_scale,
    )

    set_dma_name_scope("fc_")
    x0 = _draft_fc(aux0, fc_weight, fc_norm_weight, fc_norm_mask, eps, hidden_actual, tp_group, tp_size, H, "_fc")
    n_pass = 1 + n_rec
    drafts = nl.ndarray((B_attn, n_pass), dtype=nl.int32, buffer=nl.shared_hbm, name="draft_ids_out")
    stacked = None
    if bonus_ids is not None:
        stacked = nl.ndarray((B_attn, 1 + n_pass), dtype=nl.int32, buffer=nl.shared_hbm, name="draft_stacked_out")
        bonus_sb = nl.load(bonus_ids.reshape((B_attn, 1)))
        nl.store(stacked[:, 0:1], value=bonus_sb)
    dtype = resolve_dtype_to_nki(x0.dtype)

    # Pass-0 embedding ids: the caller's target ids against this rank's shard, on chip.
    set_dma_name_scope("p0pre_")
    ids0_sb = nl.load(input_ids0.reshape((T0, 1)))
    embed_ids0 = _local_embed_ids(ids0_sb, vocab_bounds, T0, "_p0")

    # ── pass 0 ──
    out0, tokens0 = _draft_layer_pass(
        layer,
        x0,
        embed_ids0,
        cos0,
        sin0,
        attention_mask0,
        kv_cache_update_idx0,
        pos_ids0,
        S_tkg,
        "_p0",
        tail_row_idx,
    )

    # The sampled rows of pass 0 are the recurrent state: the target-hidden half of pass 1.
    # One indirect DMA gathers them.
    idx_sb = nl.load(tail_row_idx.reshape((B_attn, 1)))
    sel_sb = nl.ndarray((B_attn, H), dtype=dtype, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=sel_sb,
        src=out0.ap([[H, B_attn], [1, H]], offset=0, vector_offset=idx_sb, indirect_dim=0),
        name=dma_name("draft_state_p0"),
    )
    state = nl.ndarray((B_attn, H), dtype=dtype, buffer=nl.private_hbm, name="draft_state_p1")
    nl.store(state, value=sel_sb)
    prev_tokens = tokens0

    for k in range(1, n_rec + 1):
        _t = f"_p{k}"
        set_dma_name_scope(f"p{k}_")
        # The previous pass's ids: column k-1 of the outputs and the embedding ids of this
        # pass.
        target_prev = _local_target_ids(prev_tokens, dp_row_offset, d2t_table, B_attn)
        nl.store(drafts[:, k - 1 : k], value=target_prev)
        if stacked is not None:
            nl.store(stacked[:, k : k + 1], value=target_prev)
        ids_k = _local_embed_ids(target_prev, vocab_bounds, B_attn, _t)
        state, prev_tokens = _draft_layer_pass(
            layer,
            state,
            ids_k,
            cos_r[k - 1],
            sin_r[k - 1],
            attention_mask_r,
            kv_cache_update_idx_r[k - 1],
            pos_ids_r[k - 1],
            1,
            _t,
            None,
        )

    # The last pass's ids, column n_rec.
    set_dma_name_scope("plast_")
    target_last = _local_target_ids(prev_tokens, dp_row_offset, d2t_table, B_attn)
    nl.store(drafts[:, n_rec : n_rec + 1], value=target_last)
    if stacked is not None:
        nl.store(stacked[:, n_pass : n_pass + 1], value=target_last)
    set_dma_name_scope(None)

    if stacked is not None:
        return drafts, stacked, K_cache, V_cache
    return drafts, K_cache, V_cache
