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

"""Full GPT-OSS decoder layer with collectives: DP x TP attention + EP MoE (LNC=1).

Composes the two validated collective blocks into one fused ``@nki.jit`` layer:

    residual = x
    x = AllGather[TP] -> attention_block_tkg(input_layernorm + QKV + RoPE +
                          paged attn + sinks + O-proj partial) -> ReduceScatter[TP]
    x = residual + x
    residual = x
    x = AllGather[EP] -> moe_block_tkg(post_attn_layernorm + router top-k +
                          MXFP4 SwiGLU expert) -> ReduceScatter[EP]
    x = residual + x

Two collective topologies coexist in one NEFF (precedent: attention_block_tkg
composes KVDP+CP groups): ``tp_replica_group`` is the per-DP-replica TP group
(e.g. ``[[0..7],[8..15]]`` for DP2TP8), ``ep_replica_group`` spans all ranks
(``[[0..15]]`` for EP16). ncc collectives take the group per call.

Token bookkeeping (DP2 x TP8, EP16, global batch B tokens):
  * rank r is in DP replica ``d = r // TP`` at TP position ``p = r % TP``; it owns
    the SP shard ``B/(DP*TP)`` of its replica's ``B/DP`` tokens.
  * Attention AllGather[TP] reconstructs the replica's ``B/DP`` tokens for QKV;
    O-proj RS[TP] returns ``B/(DP*TP)`` per rank. So each rank holds ``B/16`` after
    attention. The residual add is at that ``B/16`` shard granularity.
  * MoE AllGather[EP] over all 16 ranks concatenates ``16 * B/16 = B`` tokens (both
    DP replicas), so every expert sees every token; RS[EP] returns ``B/16`` per
    rank. The layout is consistent end-to-end (token-SP over the 16-rank world).

All attention weights are the per-rank TP head shard (bf16); the expert weights
are this rank's single MXFP4 local expert; the router is replicated.
"""

import os as _os
import re

import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl
from nki.collectives import ReplicaGroup

from ...core.attention.attention_tkg import (
    _ABT_CACHE,
    _ABT_V_REARRANGED_CACHE,
    _ATTN_STASH_ACTIVE,
    _FULL_ATTN_STASH,
    _MASK_PREFETCH_FIFO,
    prefetch_attn_first_tile,
)
from ...core.attention.attention_tkg_utils import is_qk_swapped
from ...core.attention.gen_mask_tkg import gen_mask_tkg_hbm
from ...core.moe.moe_tkg.all_expert_mx_impl import _reset_uniq_names
from ...core.moe.moe_tkg.down_projection_mx import _DOWN_PREFETCH_FIFO, _MOE_OUT_SBUF_CAPTURE, prefetch_down_weight_sb
from ...core.moe.moe_tkg.eplb import EPLB as _EPLB_CTX
from ...core.moe.moe_tkg.eplb import zht_on
from ...core.moe.moe_tkg.gate_up_projection_mx import _GATE_UP_PREFETCH_FIFO, prefetch_gate_up_weight_sb
from ...core.moe.moe_tkg.moe_tkg import moe_tkg as _moe_tkg
from ...core.qkv.qkv_tkg import _WQKV_PREFETCH_FIFO, prefetch_wqkv_sb
from ...core.router_topk.router_topk import XSBLayout_tp201__2 as _ROUTER_X_SB_LAYOUT
from ...core.router_topk.router_topk import router_topk as _router_topk
from ...core.subkernels.rmsnorm_mx_quantize_tkg import rmsnorm_mx_quantize_tkg as _rmsnorm_mx_quantize_tkg
from ...core.utils import dma_policy as _dma_policy
from ...core.utils.allocator import create_auto_alloc_manager, sizeinbytes
from ...core.utils.common_types import (
    ActFnType,
    ExpertAffinityScaleMode,
    MoEAllToAllVStrategy,
    QuantizationType,
    RouterActFnType,
)
from ...core.utils.dma_names import dma_name, inst_name, record_schedule_handle, set_dma_name_scope
from ...core.utils.engine_pin import ref_engine
from ...core.utils.kernel_assert import kernel_assert
from ...core.utils.layer_reuse import layer_tensor, reset_parity_tensors
from ..transformer.attention_block_tkg import _ABT_FOLD_CACHE, _KVQ_SCALE_STASH, attention_block_tkg


@nki.jit
def gpt_oss_decode_layer_dp_tp_ep_kernel(
    # ── input (SP token shard) ──
    x_shard: nl.NkiTensor,  # [B/(DP*TP), H]
    # ── attention (per-rank TP head shard) ──
    input_layernorm_weight: nl.NkiTensor,  # [1, H] input RMSNorm gamma
    W_qkv: nl.NkiTensor,
    bias_qkv: nl.NkiTensor,
    W_out: nl.NkiTensor,
    bias_out: nl.NkiTensor,
    cos: nl.NkiTensor,
    sin: nl.NkiTensor,
    sink: nl.NkiTensor,
    K_cache: nl.NkiTensor,
    V_cache: nl.NkiTensor,
    active_blocks_table: nl.NkiTensor,
    attention_mask: nl.NkiTensor,
    kv_cache_update_idx: nl.NkiTensor,
    pos_ids: nl.NkiTensor,
    swa_start_pos_ids: nl.NkiTensor,
    # ── MoE (this rank's 1 MXFP4 expert; router replicated) ──
    post_attn_layernorm_weight: nl.NkiTensor,  # [1, H] MoE RMSNorm gamma
    router_weights: nl.NkiTensor,
    router_bias: nl.NkiTensor,
    expert_gate_up_weights: nl.NkiTensor,
    expert_down_weights: nl.NkiTensor,
    expert_gate_up_weights_scale: nl.NkiTensor,
    expert_down_weights_scale: nl.NkiTensor,
    expert_gate_up_bias: nl.NkiTensor,
    expert_down_bias: nl.NkiTensor,
    rank_id: nl.NkiTensor,
    # ── groups + scalars ──
    tp_replica_group: ReplicaGroup,
    ep_replica_group: ReplicaGroup,
    tp_size: int,
    ep_size: int,
    B_attn: int,  # tokens per DP replica seen by attention = B / DP
    S_tkg: int,
    top_k: int,
    eps: float,
    hidden_actual: int,
    softmax_scale: float,
    gate_clamp_upper_limit: float,
    up_clamp_upper_limit: float,
    up_clamp_lower_limit: float,
):
    """One rank's full decoder layer (see module docstring). Returns [B/(DP*TP), H]."""
    # Positional call (NKI tracer rejects keyword args to nested functions).
    _layer_out = _decode_layer_body(
        x_shard,
        input_layernorm_weight,
        W_qkv,
        bias_qkv,
        W_out,
        bias_out,
        cos,
        sin,
        sink,
        K_cache,
        V_cache,
        active_blocks_table,
        attention_mask,
        kv_cache_update_idx,
        pos_ids,
        swa_start_pos_ids,
        post_attn_layernorm_weight,
        router_weights,
        router_bias,
        expert_gate_up_weights,
        expert_down_weights,
        expert_gate_up_weights_scale,
        expert_down_weights_scale,
        expert_gate_up_bias,
        expert_down_bias,
        rank_id,
        tp_replica_group,
        ep_replica_group,
        tp_size,
        ep_size,
        B_attn,
        S_tkg,
        top_k,
        eps,
        hidden_actual,
        softmax_scale,
        gate_clamp_upper_limit,
        up_clamp_upper_limit,
        up_clamp_lower_limit,
    )
    # Clear the scope so it does not leak into the next kernel traced in the same process
    # (a leaked scope makes an unrelated kernel emit names and trip dma_name()'s duplicate guard).
    set_dma_name_scope(None)
    return _layer_out


def _unpack_prequant_rows(rows_hbm, T_ep, H, quant_dtype, row_width=None):
    """AllGather'd per-token rows [T_ep, row_width] -> moe's [H0, H/512, T_ep] quant/scale pair.

    The row layout exists because HBM AllGather concatenates on dim 0 only, while moe wants T
    innermost. Quant data is [:, :H], MX scales [:, H:H+H/4]; both need the same token->partition
    transpose. Per-tile widths SUM to the global width -- they do not multiply it.
    ``row_width`` > H+H/4 means extra payload (affinities) rides in the same row; it is ignored
    here but must be sliced off before the views, whose reshapes assume the H-derived widths.
    """
    H0 = nl.tile_size.pmax
    n_h512 = H // 512
    H_pack = H + H // 4
    quant_sb = nl.ndarray((H0, n_h512, T_ep), dtype=quant_dtype, buffer=nl.sbuf)
    scale_sb = nl.ndarray((H0, n_h512, T_ep), dtype=nl.uint8, buffer=nl.sbuf)
    # PE has no uint8 input and needs dst dtype == src dtype, so bitcast scales to a 1-byte
    # float for the transpose (same trick as norm_tkg_utils._UINT8_TP_VIEW_DTYPE); 1-byte PSUM
    # needs the stride-2 layout.
    _u8 = nl.float8_e5m2
    # T_ep rides the PARTITION axis on load and the transpose FREE axis, both capped at 128. At
    # T_shard=1, T_ep == 128 and this is a single tile; T_shard>1 needs it tiled or the load
    # asserts "dma_copy dst partition dimension 256 exceeds maximum 128".
    for t0 in range(0, T_ep, H0):
        t_n = min(H0, T_ep - t0)
        rows_sb = nl.load(rows_hbm[t0 : t0 + t_n, 0:H_pack])
        q_src = rows_sb[:, 0:H].view(nl.float32).reshape((t_n, n_h512, H0))
        s_src = rows_sb[:, H:H_pack].view(_u8).reshape((t_n, n_h512, H0))
        for h in nl.affine_range(n_h512):
            q_psum = nl.ndarray((H0, t_n), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_transpose(data=q_src[:, h, :], dst=q_psum, name=inst_name(f"pq_repack_q_transpose_t{t0}_h{h}"))
            nisa.tensor_copy(
                dst=quant_sb[:, h, t0 : t0 + t_n].view(nl.float32),
                src=q_psum,
                name=inst_name(f"pq_repack_q_copy_t{t0}_h{h}"),
            )
            s_psum = nl.ndarray((H0, t_n, 2), dtype=_u8, buffer=nl.psum)
            nisa.nc_transpose(
                data=s_src[:, h, :], dst=s_psum[:, :, 0], name=inst_name(f"pq_repack_s_transpose_t{t0}_h{h}")
            )
            nisa.tensor_copy(
                dst=scale_sb[:, h, t0 : t0 + t_n].view(_u8),
                src=s_psum[:, :, 0],
                name=inst_name(f"pq_repack_s_copy_t{t0}_h{h}"),
            )
    return quant_sb, scale_sb


# VLLM_NEURON_MEGA_PREZERO_XLAYER=1: layer 0 zero-fills layer 1's MoE output buffer and stashes it
# here; layer 1 pops it instead of zeroing its own. Trace-time only, keyed by the consuming layer's
# tag, and reset on every produce so nothing leaks into a later trace.
_PREZERO_XLAYER_STASH: dict = {}
# AFF_EM_FLAT constants (identity, ones), built in the first layer and reused by the rest.
_AFF_FLAT_CONST: dict = {}
# AG_DST_PINGPONG (default on): the TP AllGather output buffers of consecutive layers alternate between
# two kernel-lifetime shared_hbm buffers instead of one per layer. With a per-layer buffer the allocator
# reuses the slot a layer just freed, so layer L+1's AllGather output overlaps layer L's; the runtime
# then runs a pre-AllGather handshake (the previous output must be drained) before every AllGather.
# Two alternating buffers never overlap the previous same-group output and the handshake is skipped.
# Measured on the real-data step-253 replay as a post-compile def.json edit: -30 us per run,
# outputs bit-identical. Keyed by layer parity; cleared on every kernel entry.
_AG_DST_PINGPONG: dict = {}


def _load_named(src: nl.NkiTensor, name: str | None, dge_mode: "nisa.dge_mode | None" = None) -> nl.NkiTensor:
    """``nl.load(src)`` with an instruction name: same SBUF allocation and DMA, but ``name=`` on the copy, and
    ``dge_mode=`` on it when given (HANDOFF_STATIC_DMA)."""
    dst = nl.ndarray(src.shape, dtype=src.dtype, buffer=nl.sbuf)
    if dge_mode is None:
        nisa.dma_copy(dst=dst, src=src, name=name)
    else:
        nisa.dma_copy(dst=dst, src=src, dge_mode=dge_mode, name=name)
    return dst


def _handoff_static(which: str) -> bool:
    """VLLM_NEURON_MEGA_HANDOFF_STATIC_DMA: issue the layer hand-off DMAs between the MoE ReduceScatter and the next
    layer's TP AllGather with static descriptors (``dge_mode=none``) instead of hardware DGE. "1" = all three; or a comma
    list of ``rs`` (ReduceScatter result load), ``r1`` (residual load), ``ag`` (AllGather source store, when the previous
    layer hands its output over in SBUF). Data movement only: the same bytes, addresses and instruction names."""
    v = _os.environ.get("VLLM_NEURON_MEGA_HANDOFF_STATIC_DMA", "")
    if v in ("", "0"):
        return False
    sites = {x.strip() for x in v.split(",")}
    kernel_assert(
        v == "1" or sites <= {"rs", "r1", "ag"},
        f"VLLM_NEURON_MEGA_HANDOFF_STATIC_DMA must be unset, 0, 1 or a comma list of rs, r1, ag, got {v!r}",
    )
    return v == "1" or which in sites


def _emit_moe_out_prezero(T_ep, H, pz_dtype, moe_out_private, buf_name, dma_base, layer=-1):
    """Allocate the [T_ep, H] MoE output buffer and zero-fill it with static-DGE stores.

    Module-level (not nested in _decode_layer_body) because the NKI tracer rejects direct calls to
    inner functions. ``dma_base`` names the memset/stores under the active dma_name scope, so the
    same helper serves a layer's own prezero and a cross-layer one without a name collision.
    ``layer`` is the layer that owns the buffer (DGE_TBL_PARITY reuses one buffer per layer parity).
    """
    pz_esize = 1 if pz_dtype == nl.float8_e4m3fn else 2
    prezero_out = layer_tensor(
        "moe_out_pz",
        layer,
        (T_ep, H),
        pz_dtype,
        nl.private_hbm if moe_out_private else nl.shared_hbm,
        buf_name,
    )
    pz_tile_T = min(T_ep, nl.tile_size.pmax)
    pz_H_u32 = H * pz_esize // 4
    pz_zero_sb = nl.ndarray((pz_tile_T, pz_H_u32), dtype=nl.uint32, buffer=nl.sbuf)
    if _os.environ.get("VLLM_NEURON_MEGA_PREZERO_ON_ACT") == "1":
        # PREZERO_ON_ACT: zero the tile on ACT (uint32 x 0 tensor_scalar) instead of a Vector memset. Same
        # instruction name, so pins and schedule entries still bind.
        nisa.tensor_scalar(
            dst=pz_zero_sb,
            data=pz_zero_sb,
            op0=nl.multiply,
            operand0=0,
            engine=nisa.engine.scalar,
            name=inst_name(f"{dma_base}_memset"),
        )
    else:
        nisa.memset(pz_zero_sb, 0, engine=nisa.vector_engine, name=inst_name(f"{dma_base}_memset"))
    for pz_t in range(T_ep // pz_tile_T):
        nisa.dma_copy(
            src=pz_zero_sb[:, :],
            dst=prezero_out.ap(
                [[pz_H_u32, pz_tile_T], [1, pz_H_u32]],
                offset=pz_t * pz_tile_T * pz_H_u32,
                dtype=nl.uint32,
            ),
            dge_mode=nisa.dge_mode.none,
            name=dma_name(f"{dma_base}_t{pz_t}"),
        )
    return prezero_out


def _moe_pad_keep_mask(pos_ids, rank_id, tp_size, B_attn, S_tkg):
    """[T_shard, 1] fp32 SBUF mask of this rank's MoE tokens: 1.0 for a real row, 0.0 for a pad row.

    VLLM_NEURON_MEGA_MOE_SKIP_PADS. vLLM pads the unused decode rows with position 0, and a real decode
    row has position >= its prompt length >= 1, so a pad row is a row whose absolute position is 0 (the
    window-frame pos_ids_swa can be 0 for a real row and is not used). This rank's MoE tokens are rows
    p * T_shard .. p * T_shard + T_shard - 1 of its replica's flattened [B_attn * S_tkg] positions, at TP
    position p = rank_id % tp_size: the TP ReduceScatter hands rank p that slice, and vLLM selects the
    same rows for x_shard. This needs TP groups that are contiguous blocks of tp_size ranks, and rank_id
    = the rank's index in the all-rank EP group, as the GK caller builds them. Built once per kernel
    (positions are layer-invariant); module-level because the NKI tracer rejects direct calls to inner
    functions.
    """
    T_shard = B_attn * S_tkg // tp_size
    kernel_assert(tp_size & (tp_size - 1) == 0, f"MOE_SKIP_PADS needs a power-of-two tp_size, got {tp_size}")
    rid = nl.ndarray((1, 1), dtype=nl.uint32, buffer=nl.sbuf, name="moe_pad_rank_id_sb")
    nisa.dma_copy(
        src=rank_id[0:1, 0:1],
        dst=rid[0:1, 0:1],
        engine=nisa.engine.sync,
        dge_mode=nisa.dge_mode.hwdge,
        name="moe_pad_rank_id_load",
    )
    off = nl.ndarray((1, 1), dtype=nl.uint32, buffer=nl.sbuf, name="moe_pad_pos_off_sb")
    nisa.tensor_scalar(dst=off, data=rid, op0=nl.bitwise_and, operand0=tp_size - 1, name="moe_pad_pos_off_tp")
    nisa.tensor_scalar(dst=off, data=off, op0=nl.multiply, operand0=T_shard, name="moe_pad_pos_off_mul")
    pos_sb = nl.ndarray((T_shard, 1), dtype=pos_ids.dtype, buffer=nl.sbuf, name="moe_pad_pos_sb")
    nisa.dma_copy(
        src=pos_ids.reshape((1, B_attn * S_tkg)).ap(
            pattern=[[1, T_shard], [1, 1]],
            offset=0,
            scalar_offset=off,
            indirect_dim=1,
        ),
        dst=pos_sb[0:T_shard, 0:1],
        dge_mode=nisa.dge_mode.swdge,
        name="moe_pad_pos_load",
    )
    keep = nl.ndarray((T_shard, 1), dtype=nl.float32, buffer=nl.sbuf, name="moe_pad_keep_sb")
    nisa.tensor_scalar(dst=keep, data=pos_sb, op0=nl.not_equal, operand0=0.0, name="moe_pad_keep")
    return keep


def _decode_layer_body(
    x_shard,
    input_layernorm_weight,
    W_qkv,
    bias_qkv,
    W_out,
    bias_out,
    cos,
    sin,
    sink,
    K_cache,
    V_cache,
    active_blocks_table,
    attention_mask,
    kv_cache_update_idx,
    pos_ids,
    swa_start_pos_ids,
    post_attn_layernorm_weight,
    router_weights,
    router_bias,
    expert_gate_up_weights,
    expert_down_weights,
    expert_gate_up_weights_scale,
    expert_down_weights_scale,
    expert_gate_up_bias,
    expert_down_bias,
    rank_id,
    tp_replica_group,
    ep_replica_group,
    tp_size,
    ep_size,
    B_attn,
    S_tkg,
    top_k,
    eps,
    hidden_actual,
    softmax_scale,
    gate_clamp_upper_limit,
    up_clamp_upper_limit,
    up_clamp_lower_limit,
    layer_tag="",
    is_last_layer=True,
    pregen_mask=None,
    k_scale=None,
    v_scale=None,
    fp8_packed=False,
    x_full=None,
    prewarm_extra_blk_table=None,
    dloc_token_counter=None,
    pad_keep=None,
):
    """One decoder layer's compute (NOT @nki.jit — a reusable body).

    NOTE: called POSITIONALLY (the NKI tracer does not support keyword arguments
    on nested-function calls inside a kernel). Argument order must match both
    call sites (the single-layer entry and the mega-kernel loop).

    Takes this rank's SP token shard ``[B/(DP*TP), H]`` plus this layer's weights
    and KV cache, and returns the post-layer SP token shard ``[B/(DP*TP), H]`` in
    the SAME layout, so a multi-layer kernel can feed it straight into the next
    layer. All collectives/tensors are per-call (the two ReplicaGroups and the
    shared cos/sin/pos_ids/block table are reused across layers; the weights and
    KV cache are per-layer).

    ``pad_keep`` (VLLM_NEURON_MEGA_MOE_SKIP_PADS): the [T_shard, 1] mask from _moe_pad_keep_mask. Pad
    rows then get zero affinity for every expert before the EP affinity AllGather, so no expert counts
    them or runs them in an MoE block; real rows' affinities are multiplied by exactly 1.0. None leaves
    the layer unchanged.

    ``layer_tag``: a unique per-layer suffix appended to every named HBM buffer,
    so that when the body is inlined once per layer in the mega kernel the op/
    buffer names stay globally unique (NKI requires unique op names in one NEFF).
    """
    _t = str(layer_tag)
    _layer = int(_t[2:]) if _t.startswith("_L") and _t[2:].isdigit() else -1
    # Scope every DMA name emitted while tracing this layer, so the subkernels inlined below
    # (attention, qkv, moe, ...) produce stable per-layer instruction names for the DMA-order
    # constraint file instead of positional I-<n> ones. See core/utils/dma_names.py.
    set_dma_name_scope(f"{_t.lstrip('_')}_")
    # The previous layer may hand its output over as the [T_shard * H / 128, 128]-style wide SBUF view
    # (RESID_P128 below), so take H from the layer's norm gamma and T_shard from the attention token count.
    H = input_layernorm_weight.shape[-1]
    T_shard = B_attn * S_tkg // tp_size
    kernel_assert(x_shard.shape[0] * x_shard.shape[1] == T_shard * H, "layer input size mismatch")
    dtype = x_shard.dtype
    T_attn = T_shard * tp_size  # B/DP: tokens per DP replica (attention gather)
    T_ep = T_shard * ep_size  # B: global tokens (EP gather)

    # PROTOTYPE (tracer only): inter-layer SBUF hand-off. When on, the previous
    # layer's output arrives as an SBUF [T_shard, H] tensor (x_shard) instead of HBM,
    # and this layer keeps its own output in SBUF too (returned to the next layer),
    # storing to HBM only on the last layer. x_shard is consumed twice below: as the
    # AllGather[TP] source (dma_copy accepts SBUF src) and in residual add #1
    # (nl.load only reads HBM, so branch on the buffer type).
    _sbuf_interlayer = bool(_os.environ.get("VLLM_NEURON_MEGA_SBUF_INTERLAYER"))
    _moe_sbuf_collective = bool(_os.environ.get("VLLM_NEURON_MEGA_MOE_SBUF_COLLECTIVE"))
    # SHARED-MEM COLLECTIVE (NKI >=0.7.0b1): with the shared-memory collective enabled at LNC=1
    # (NKI_LNC1_SHARED_HBM=1), shared_hbm is reserved for AllGather DESTINATIONS only -- collective
    # sources, ReduceScatter destinations, and per-rank scratch must be private_hbm, or the compiler
    # asserts ("a collective's src tensors must not be on shared_hbm") and a shared src row silently
    # corrupts peers. Off (pre-0.7.0b1, where shared_hbm is demoted to private at LNC=1 anyway), keep
    # the original layout so the old toolchain is byte-identical. Keyed off the same flag that turns
    # on the shared-mem collective -- the buffer layout is a pure function of it.
    _v = _os.environ.get("NKI_LNC1_SHARED_HBM")
    _lnc1_shared_hbm = _v is not None and _v not in ("0", "")
    # Buffer for tensors that must be per-rank once the shared-mem collective is on.
    _priv = nl.private_hbm if _lnc1_shared_hbm else nl.shared_hbm
    # FP8 EP ReduceScatter: RS is ~3.8x slower per byte than pure movement (31.1 vs 118.6 GB/s),
    # so halving the payload is the lever that shortens it. Safe because with 128 experts and
    # top_k=4 each rank's partial is zero for ~124 of the 128 global tokens.
    _fp8_rs = bool(_os.environ.get("VLLM_NEURON_MEGA_FP8_RS"))
    # fp8-RS "at source" (HBM collective only): instead of the load->cast->store staging, ask the MoE
    # to WRITE its output directly in fp8 (output_dtype=fp8), so the EP ReduceScatter reads the fp8
    # moe_out with no staging. The MoE casts its already-in-SBUF expert output to fp8 at its scatter
    # (single write, E_L=1 -> no fp8 accumulation), eliminating the ~T_ep*H reload+store. Plain cast
    # (no FP8_RS_SCALE) since the cast lives inside the MoE. Requires the fp8-output MoE path.
    _fp8_rs_at_src = _fp8_rs and not _moe_sbuf_collective and bool(_os.environ.get("VLLM_NEURON_MEGA_FP8_RS_AT_SRC"))
    # Pre-gather quantize+router: RMSNorm+MX-quantize+router are per-token ops, so running them
    # after the EP AllGather makes all T_ep ranks recompute T_ep identical copies (the swizzle
    # alone moves exactly T*H*2 bytes). Do them for THIS rank's token and gather the results.
    # DLoC REQUIRES this path: the dynamic MoE consumes the pre-quantized fp8 hidden + the router's
    # sparse affinities, both produced only here. There is no non-prequant DLoC variant, so this is
    # unconditionally on (the env var is retained only as a historical no-op toggle).
    _prequant_moe = True
    # FUSE_RESID2 handoff: read once here, consumed by the fp8-RS branches (which set _fuse_rs_src /
    # _fuse_rs_scale) and residual add #2. Paths that never set _fuse_rs_src fall through to the plain
    # tensor_tensor add even when the flag is on.
    _fuse_resid2 = bool(_os.environ.get("VLLM_NEURON_MEGA_FUSE_RESID2"))
    _fuse_rs_src = None
    _fuse_rs_scale = 1.0
    _prequant_aff16 = bool(_os.environ.get("VLLM_NEURON_MEGA_PREQUANT_AFF16"))
    # Fuse the two EP AllGathers (affinity + quant) into one over a packed [quant | scale | aff] buffer,
    # then consume it in place in the MoE (no receive-side unpack). The in-place affinity read requires
    # a 2-byte affinity, so FUSE_AG forces fp16 affinities.
    _fuse_ag = bool(_os.environ.get("VLLM_NEURON_MEGA_FUSE_AG"))
    # VLLM_NEURON_MEGA_AFF_EXPERT_MAJOR (default on; 0 disables): gather the router affinities
    # transposed ([E, T_shard] per rank) so the MoE's rank slice (this rank's expert for all T_ep tokens)
    # is one T_shard-element descriptor per rank instead of one single-element descriptor per token
    # (512 -> 128 descriptors). The slice is issued by GpSimd between the affinity and quant AllGather
    # triggers, so its ~11 us of descriptor generation delayed the quant AllGather on every rank: with
    # the transpose the routing result is ready 12 us earlier and the quant AllGather shrinks
    # 27.5 -> 16 us per layer, against ~7 us of load + PE transpose + store before the affinity
    # AllGather. c512 step-253 replay, pins re-bound: 8849 8851 8865 us vs 8960-8984 (-4 us/layer).
    _aff_expert_major = _os.environ.get("VLLM_NEURON_MEGA_AFF_EXPERT_MAJOR", "1") == "1" and not _fuse_ag
    _aff_em_flat = _os.environ.get("VLLM_NEURON_MEGA_AFF_EM_FLAT") == "1"
    _prequant_aff16 = _prequant_aff16 or _fuse_ag
    _fp8_rs_scale = float(_os.environ.get("VLLM_NEURON_MEGA_FP8_RS_SCALE", "1") or 1)
    # Attention output stays in SBUF and the TP ReduceScatter runs as a SBUF collective;
    # residual add #1 stays in SBUF; only the resid1 result is written to HBM for the EP AllGather.
    _sbuf_attn_rs = bool(_os.environ.get("VLLM_NEURON_MEGA_SBUF_ATTN_RS"))
    # KV CACHE UPDATE (VLLM_NEURON_MEGA_KV_UPDATE=1): write this decode token's K/V back into
    # the paged K_cache/V_cache in-place (attention_block_tkg(update_cache=True) returns the
    # updated caches). The @nki.jit mega kernel returns them so the harness can alias them onto
    # the K_cache/V_cache input buffers (test passes *.must_alias_input). Correctness note: each
    # layer writes its own K_cache[li_k] slice, so caches MUST be stacked per-layer (leading dim
    # == num_layers); do NOT combine with SHARE_LAYER_INPUTS (all layers would alias slice 0).
    # PROFILING note: SHARE_LAYER_INPUTS must be DISABLED for a representative profile. With it on,
    # every layer indexes the SAME shared weight/cache tensors (leading dim 1 -> li_*=0), so the
    # compiler keeps per-layer weights SBUF-resident across layers and skips the re-load DMA that a
    # real 36-distinct-layer decode pays. A shared-input profile therefore UNDERCOUNTS weight DMA
    # (and any KV-update-vs-baseline DMA delta is dominated by that layer_input_count 1<->36
    # difference, not the KV write). Profile KV-update AND its baseline with sharing off.
    _kv_update = bool(_os.environ.get("VLLM_NEURON_MEGA_KV_UPDATE"))
    _x_in_sbuf = _sbuf_interlayer and (getattr(x_shard, "buffer", None) == nl.sbuf)
    # VLLM_NEURON_MEGA_RESID_P128 (default on; 0 disables): run residual add #2 -- the fp8 ReduceScatter
    # result dequant + add -- on the [T_shard * H / 128, ...] view of the same bytes, i.e. 128 partitions x
    # 96 elements instead of T_shard=4 partitions x 3072: the Vector engine streams a partition's elements
    # serially, so the 4-wide layout costs 2.8 us per layer on the critical path between the MoE
    # ReduceScatter and the next layer's AllGather (0.1 us at 128 wide). The layer output is handed to the
    # next layer in that layout; the next layer stores it to its AllGather source through the same view
    # and reloads the [T_shard, H] copy it needs for residual add #1 from there, off the critical path.
    _P = nl.tile_size.pmax
    _resid_p128 = (
        _os.environ.get("VLLM_NEURON_MEGA_RESID_P128", "1") == "1" and _sbuf_interlayer and (T_shard * H) % _P == 0
    )
    _x_p128 = _x_in_sbuf and tuple(x_shard.shape) != (T_shard, H)  # previous layer handed over the wide view

    # Per-layer SBUF manager with a unique name prefix so attention_block_tkg's
    # internal named buffers stay globally unique when inlined once per layer.
    _sbm = create_auto_alloc_manager()
    _sbm.set_name_prefix(f"attn{_t}_")

    # ── PROTOTYPE: prefetch this layer's MoE gate/up weight into SBUF NOW, before
    # attention, so the ~9 MB HBM->SBUF DMA overlaps the attention matmuls instead
    # of stalling the first MoE gate matmul. moe_block_tkg's leaf loader pops the
    # enqueued SBUF buffer (FIFO per gate/up idx) instead of alloc+DMA. LNC=1
    # no-shard => full I, no I-offset/padding. (Tracer frontend only.)
    # This placement (before attention) is the measured optimum. Five alternatives were tried and
    # all lost: after attention (+92 us, starves both EP collectives), after the EP collectives
    # (INFERENCE_FAILURE at L36), split into 4/8/16 DMAs (monotonically worse), immediately before
    # RS-TP (inflates RS-TP 7.89 -> 12.83 us), and true depth-2 cross-layer pipelining (+0.53 ms,
    # destroys the cross-layer residency the single-buffer form already gets). See
    # scheduling-experiment/FULL128_TUNING.md for the per-arm numbers.
    # Gate/up prefetch is ON by default (the measured optimum above). Set
    # VLLM_NEURON_MEGA_GATE_UP_PREFETCH=0 to DISABLE it for A/B profiling (the MoE loader
    # falls back to alloc+DMA on an empty FIFO, gate_up_projection_mx.py:571 — no crash).
    _gate_up_prefetch = _os.environ.get("VLLM_NEURON_MEGA_GATE_UP_PREFETCH", "1") not in ("", "0", "false", "False")
    _I_gu = expert_gate_up_weights.shape[-1]
    if _gate_up_prefetch:
        for _gu_idx in (0, 1):  # 0=gate, 1=up (fused)
            prefetch_gate_up_weight_sb(
                weight=expert_gate_up_weights,
                expert_idx=0,
                gate_or_up_idx=_gu_idx,
                H=H,
                I_local=_I_gu,
                I_offset=0,
                I_local_padded=0,
                name=f"gup_prefetch_{_gu_idx}" + _t,
            )
    # Down weight too: gate/up is already prefetched, so the down stream is the last large DMA
    # still on the critical path. LNC=1 => no I-sharding, so n_I512_tiles is the full I/512 and
    # tile_offset is 0 (shape [E_L, I_p, I/512, H]).
    if _os.environ.get("VLLM_NEURON_MEGA_DOWN_PREFETCH"):
        prefetch_down_weight_sb(
            weight=expert_down_weights,
            expert_idx=0,
            H=H,
            tile_I=nl.tile_size.pmax,
            n_I512_tiles=expert_down_weights.shape[2],
            tile_offset=0,
            name="down_prefetch" + _t,
        )

    # Zero the MoE output buffer here, before attention, instead of inside the MoE right after the
    # router (VLLM_NEURON_MEGA_PREZERO_OUTPUT=1). The 1.5 MB zero-fill otherwise occupies the DMA
    # rings exactly when the router's small stores that feed the EP AllGather trigger need them,
    # delaying both EP gathers by ~3.8 us per layer. Data movement only; outputs are bit-identical.
    _prezero_out = None
    _moe_out_private = False
    _pz_dtype = None
    # PREZERO_XLAYER: the previous layer already zeroed this layer's buffer (see _PREZERO_XLAYER_STASH).
    _prezero_xlayer = _os.environ.get("VLLM_NEURON_MEGA_PREZERO_XLAYER") == "1"
    if _os.environ.get("VLLM_NEURON_MEGA_PREZERO_OUTPUT") == "1":
        _pz_dtype = nl.float8_e4m3fn if _fp8_rs_at_src else dtype
        # MOE_OUT_PRIVATE: the collective source must be private HBM under the LNC1 shared-memory mode,
        # so writing the MoE output there directly lets the EP ReduceScatter read it without the
        # 1.5 MB moe_out -> fp8mrs_src staging copy that otherwise sits between the last MoE store and
        # the collective trigger.
        _moe_out_private = _os.environ.get("VLLM_NEURON_MEGA_MOE_OUT_PRIVATE") == "1"
        if _prezero_xlayer and _t in _PREZERO_XLAYER_STASH:
            _prezero_out = _PREZERO_XLAYER_STASH.pop(_t)
        else:
            _prezero_out = _emit_moe_out_prezero(
                T_ep, H, _pz_dtype, _moe_out_private, "moe_out_pz" + _t, "prezero_output", _layer
            )

    # ════════════════ Attention (input RMSNorm fused inside) ════════════════
    # Dispatch: AllGather[TP] SP shard -> this replica's full [B/DP, H]. Layer 0
    # may instead be handed the already-gathered (TP-replicated) input as x_full,
    # in which case the dma_copy + AllGather[TP] is skipped.
    if x_full is not None:
        X = x_full.reshape((B_attn, S_tkg, H))
    else:
        # _priv (see above): collective SRC is per-rank; the AllGather DST stays shared.
        a_src = nl.ndarray((T_shard, H), dtype=dtype, buffer=_priv, name="a_src" + _t)
        if _os.environ.get("VLLM_NEURON_MEGA_AG_DST_PINGPONG", "1") == "1":
            # layer_tag is "_L{i}" in the mega kernel; anything else gets slot 0.
            _pp = int(_t[2:]) % 2 if _t.startswith("_L") and _t[2:].isdigit() else 0
            if _pp not in _AG_DST_PINGPONG:
                _AG_DST_PINGPONG[_pp] = nl.ndarray(
                    (T_attn, H), dtype=dtype, buffer=nl.shared_hbm, name=f"a_dst_pp{_pp}"
                )
            a_dst = _AG_DST_PINGPONG[_pp]
        else:
            a_dst = nl.ndarray((T_attn, H), dtype=dtype, buffer=nl.shared_hbm, name="a_dst" + _t)
        nisa.dma_copy(
            dst=a_src.reshape(tuple(x_shard.shape)) if _x_p128 else a_src,
            src=x_shard,
            **({"dge_mode": nisa.dge_mode.none} if _x_in_sbuf and _handoff_static("ag") else {}),
            name=dma_name("attn_ag_src_store"),
        )
        _attn_ag = ncc.all_gather(
            dsts=[a_dst], srcs=[a_src], replica_group=tp_replica_group, collective_dim=0, name=dma_name("attn_ag")
        )
        # ATTN_INPUT_GUARD=1: the layer's first bulk GpSimd DMA (the full-attention V gathers, else the router
        # weight load) waits for this AllGather to complete. Otherwise, on a rank that waits long here, that bulk
        # DMA is issued before the attention input arrives and the input load's small packets queue behind it.
        if _os.environ.get("VLLM_NEURON_MEGA_ATTN_INPUT_GUARD") == "1" and _attn_ag is not None:
            record_schedule_handle("attn_input_ag", _attn_ag)
        X = a_dst.reshape((B_attn, S_tkg, H))

    # KV UPDATE: capture the updated caches attention returns (they alias K_cache/V_cache
    # in-place when update_cache=True). When off, these are the new-token HBM tensors (unused).
    attn_out, _K_upd, _V_upd = attention_block_tkg(
        X=X,
        X_hidden_dim_actual=hidden_actual,
        rmsnorm_X_enabled=True,  # <-- the layer's input_layernorm
        rmsnorm_X_eps=eps,
        rmsnorm_X_gamma=input_layernorm_weight,
        W_qkv=W_qkv,
        bias_qkv=bias_qkv,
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
        active_blocks_table=active_blocks_table,
        prewarm_extra_blk_table=prewarm_extra_blk_table,
        K_cache=K_cache,
        V_cache=V_cache,
        # MASK HOIST (tracer only): when a pre-generated FULL mask is supplied, pass it
        # as attention_mask with pos_ids/swa_start=None so attention_block_tkg LOADS it
        # (cheap DMA) instead of regenerating gen_mask_tkg on-chip every layer. The mask
        # is layer-invariant (depends only on pos_ids/swa_start/block_len, not the block
        # table), so the caller builds one full-attn + one SWA mask once and reuses them.
        attention_mask=pregen_mask if pregen_mask is not None else attention_mask,
        sink=sink,
        update_cache=_kv_update,
        kv_cache_update_idx=kv_cache_update_idx,
        W_out=W_out,
        bias_out=bias_out,
        quantization_type_out=QuantizationType.NONE,
        weight_dequant_scale_out=None,
        input_dequant_scale_out=None,
        transposed_out=False,
        out_in_sb=_sbuf_attn_rs,  # SBUF [T_attn, H] output -> SBUF TP ReduceScatter (no HBM staging)
        transposed_in=False,
        softmax_scale=softmax_scale,
        pos_ids=None if pregen_mask is not None else pos_ids,
        swa_start_pos_ids=None if pregen_mask is not None else swa_start_pos_ids,
        # FP8 KV cache: raw fp8 K/V + scales; softmax_scale is pre-fused with k_scale
        # and W_out pre-fused with v_scale by the caller. None (unset) => bf16/fp16 KV.
        k_scale=k_scale,
        v_scale=v_scale,
        fp8_packed=fp8_packed,  # packed K [nb, bl//2, d, 2] -> DMA-gather-transpose path
        sbm=_sbm,  # per-layer name prefix -> unique attention buffer names
    )  # [B/DP, H] per-rank O-proj partial
    resid1 = nl.ndarray((T_shard, H), dtype=dtype, buffer=_priv, name="resid1" + _t)  # per-rank scratch
    # PREZERO_XLAYER: layer 0 zero-fills layer 1's MoE output buffer as the LAST stores of its SWA
    # section, immediately before the TP ReduceScatter (RS-1). Layer 1's own prezero is otherwise emitted
    # at the top of layer 1, which is two BIR blocks later (after L0's MoE dynamic loop) -- and
    # order_constraints cannot move an op across a block, so a DMA-order JSON alone cannot put it here.
    # VLLM_NEURON_MEGA_PREZERO_XLAYER_LAYERS="0+1+2" ("+" or ","; the replay harness splits its
    # kernel-env list on ",", so pass "+" there): the producer layers (default "0" when only
    # PREZERO_XLAYER=1 is set, i.e. L0 zeroes L1's buffer). Each listed layer i zeroes layer i+1's.
    _pz_layers = _os.environ.get("VLLM_NEURON_MEGA_PREZERO_XLAYER_LAYERS", "0")
    _pz_my_idx = int(_t[2:]) if _t.startswith("_L") and _t[2:].isdigit() else -1
    _pz_next_tag = (
        f"_L{_pz_my_idx + 1}"
        if (
            _prezero_xlayer
            and _prezero_out is not None
            and str(_pz_my_idx) in {x.strip() for x in re.split(r"[,+]", _pz_layers)}
            and not is_last_layer
        )
        else None
    )
    if _sbuf_attn_rs:
        # PROTOTYPE (tracer only): attention_block_tkg emitted its [T_attn, H] O-proj partial
        # straight to SBUF (out_in_sb=True). Feed it to reduce_scatter as a SBUF collective
        # (src SBUF + dst SBUF, collective_dim=0), dropping the ars_src HBM staging copy.
        # Residual add #1 then runs fully in SBUF; only the result is written to HBM (resid1)
        # for the pre-MoE EP AllGather (whose RMSNorm reads its input from HBM).
        attn_shard_sb = nl.ndarray((T_shard, H), dtype=attn_out.dtype, buffer=nl.sbuf)
        if _pz_next_tag is not None:
            _PREZERO_XLAYER_STASH.clear()
            _PREZERO_XLAYER_STASH[_pz_next_tag] = _emit_moe_out_prezero(
                T_ep, H, _pz_dtype, _moe_out_private, "moe_out_pz" + _pz_next_tag, "prezero_next_output", _pz_my_idx + 1
            )
        ncc.reduce_scatter(
            dsts=[attn_shard_sb],
            srcs=[attn_out],
            op=nl.add,
            replica_group=tp_replica_group,
            collective_dim=0,
            name=dma_name("attn_rs"),
        )
        if _x_p128:
            # the [T_shard, H] copy of this layer's input, from the AllGather source just stored above
            x_sb = nl.ndarray((T_shard, H), dtype=dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=x_sb, src=a_src, name=dma_name("resid1_x_reload"))
        else:
            x_sb = x_shard if _x_in_sbuf else _load_named(x_shard, dma_name("resid1_x_load"))
        resid1_sb = nl.ndarray((T_shard, H), dtype=dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=resid1_sb, data1=x_sb, data2=attn_shard_sb, op=nl.add, name=inst_name("resid1_add_sbuf"))
        nisa.dma_copy(dst=resid1, src=resid1_sb, name=dma_name("resid1_store"))
    else:
        ars_src = nl.ndarray((T_attn, H), dtype=attn_out.dtype, buffer=_priv, name="ars_src" + _t)
        attn_shard = nl.ndarray((T_shard, H), dtype=attn_out.dtype, buffer=_priv, name="attn_shard" + _t)
        nisa.dma_copy(dst=ars_src, src=attn_out, name=dma_name("attn_rs_src_store"))
        if _pz_next_tag is not None:
            _PREZERO_XLAYER_STASH.clear()
            _PREZERO_XLAYER_STASH[_pz_next_tag] = _emit_moe_out_prezero(
                T_ep, H, _pz_dtype, _moe_out_private, "moe_out_pz" + _pz_next_tag, "prezero_next_output", _pz_my_idx + 1
            )
        ncc.reduce_scatter(
            dsts=[attn_shard],
            srcs=[ars_src],
            op=nl.add,
            replica_group=tp_replica_group,
            collective_dim=0,
            name=dma_name("attn_rs"),
        )

        # ── residual add #1 (token-SP, B/(DP*TP) shard) ──
        # Element-wise add of two [T_shard, H] HBM tensors: DMA both into SBUF
        # ([T_shard<=128] on the partition axis, H on the free axis), tensor_tensor
        # add on-chip, then store the SBUF result back to HBM.
        # x_shard may already be resident in SBUF (inter-layer hand-off); nl.load reads HBM
        # only, so use the SBUF tensor directly in that case.
        if _x_p128:
            x_sb = nl.ndarray((T_shard, H), dtype=dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=x_sb, src=a_src, name=dma_name("resid1_x_reload"))
        else:
            x_sb = x_shard if _x_in_sbuf else nl.load(x_shard)
        a_sb = nl.load(attn_shard)
        resid1_sb = nl.ndarray((T_shard, H), dtype=dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=resid1_sb, data1=x_sb, data2=a_sb, op=nl.add, name=inst_name("resid1_add_hbm"))
        nl.store(resid1, value=resid1_sb)
    if _prequant_moe:
        H_pack = H + H // 4
        # VLLM_NEURON_MEGA_PQ_SCALE_COMPACT=1: ship only the real MX scales in the EP dispatch row. quantize_mx
        # writes one scale per 32-value block (8 partitions x 4) into partitions 0-3, 32-35, 64-67, 96-99 of each
        # 128-partition H tile, so 96 of the row's H/4 = 768 scale bytes carry data. The compact row is
        # [quant H | scale H/32] (3,840 -> 3,168 B at H = 3072): the dispatch AllGather moves 17.5% fewer bytes,
        # and the MoE re-expands the scales in SBUF before its transposes, so the matmul inputs are unchanged.
        # The producer and the MoE pick the layout from the row width; FUSE_AG keeps the full row.
        if _os.environ.get("VLLM_NEURON_MEGA_PQ_SCALE_COMPACT") == "1" and not _fuse_ag:
            # The scale moves split the row into fixed groups that fit 1024 < H <= 8192.
            kernel_assert(1024 < H <= 8192, f"VLLM_NEURON_MEGA_PQ_SCALE_COMPACT needs 1024 < H <= 8192, got H={H}")
            H_pack = H + H // 32  # one MX scale per 32 values (8 partitions x 4)
        E_total = router_weights.shape[-1]
        # Dense buffers on BOTH ends: a collective cannot read/write a sub-range of a wider
        # tensor ("Output pattern is not contiguous"), and feeding a gather from a bitcast slice
        # of a shared row silently corrupts the payload (rank0 fine, all peers garbage).
        pq_src = nl.ndarray((T_shard, H_pack), dtype=nl.float8_e4m3fn, buffer=_priv, name="pq_src" + _t)
        pq_norm_sb = nl.ndarray((nl.tile_size.pmax, T_shard, H // nl.tile_size.pmax), dtype=nl.float16, buffer=nl.sbuf)
        # Packed layout is selected by output_quant.shape == (T, H+H/4) with output_scale=None.
        _rmsnorm_mx_quantize_tkg(
            input=resid1.reshape((1, T_shard, H)),
            gamma=post_attn_layernorm_weight,
            output=pq_norm_sb,
            output_quant=pq_src,
            output_scale=None,
            eps=eps,
            hidden_actual=hidden_actual,
            hidden_dim_tp=True,
        )
        # Router on this rank's own token; its affinities are what every other rank would have
        # computed for it. router_topk stores via _hbm_tiled_store_view, which assumes the dst's
        # last dim IS its row pitch -> must be a dense [T, E] tensor.
        # The affinity gather costs 21.6 us to move only 64 KB (13.5 us above the AllGather
        # model) while the 8x-larger quant gather takes 13.2 us -- it is overhead-dominated, so
        # halving the payload is the only handle. Affinities are softmax probabilities in [0,1]
        # used to rank/scale top_k=4; moe already runs them in fp16 on its dynamic path
        # (moe_block_tkg.py:324) and io_dtype is derived from this buffer's dtype, so fp16 flows
        # through consistently.
        _aff_dt = nl.float16 if _prequant_aff16 else nl.float32
        aff_src = nl.ndarray((T_shard, E_total), dtype=_aff_dt, buffer=_priv, name="aff_src" + _t)
        eidx_sb = nl.ndarray((T_shard, top_k), dtype=nl.uint32, buffer=nl.sbuf)
        quant_dst = layer_tensor("quant_dst", _layer, (T_ep, H_pack), nl.float8_e4m3fn, nl.shared_hbm, "quant_dst" + _t)
        # DLoC affinity sparsity: router_pre_norm=False + norm_topk_prob=False applies the
        # activation only to the top_k winners (ACT2 pipeline) and scatters them into a
        # zero-init [T, E] buffer, so each row has E-k structural zeros. The dynamic MoE loop
        # skips blocks via nonzero_with_count over the per-expert affinity column, so this
        # sparsity is what makes DLoC skip work -- affinities arrive already "masked", with no
        # separate expert_index masking needed. (With router_pre_norm=True the activation would
        # cover all E and the buffer would be dense; that is the only case moe_block_tkg sets
        # mask_unselected_experts=True.)
        # use_indirect_dma_scatter: perf knob only, NOT correctness -- both scatter_indirect_dma
        # (True) and scatter_one_hot (False, current) write into the same zero-init buffer, so
        # sparsity holds either way. Production DLoC used True; worth benchmarking both for this
        # gigakernel. NOTE: SIGMOID + router_pre_norm=False would REQUIRE True (router_topk.py:241);
        # we use SOFTMAX so either is valid.
        # With the expert-major gather the router's token-major HBM store is dead: hand the router an SBUF
        # affinities tensor instead; it then skips the store and returns its one-hot [T_shard, E] fp32 tile
        # (outputs[2]), which the transpose below reads directly (saves the store + reload round trip).
        _aff_router_sb = nl.ndarray((T_shard, E_total), dtype=nl.float32, buffer=nl.sbuf) if _aff_expert_major else None
        if pad_keep is not None and not _aff_expert_major:
            raise ValueError(
                "VLLM_NEURON_MEGA_MOE_SKIP_PADS masks the router's SBUF affinity tile, so it needs the expert-major "
                "affinity gather (VLLM_NEURON_MEGA_AFF_EXPERT_MAJOR on and VLLM_NEURON_MEGA_FUSE_AG off)"
            )
        _router_outs = _router_topk(
            x=pq_norm_sb,
            w=router_weights,
            w_bias=router_bias,
            router_logits=None,
            expert_affinities=_aff_router_sb if _aff_expert_major else aff_src,
            expert_index=eidx_sb,
            act_fn=RouterActFnType.SOFTMAX,
            k=top_k,
            x_hbm_layout=0,
            x_sb_layout=_ROUTER_X_SB_LAYOUT,
            router_pre_norm=False,
            norm_topk_prob=False,
            use_column_tiling=True,
            use_PE_broadcast_w_bias=True,
            skip_store_expert_index=True,
            skip_store_router_logits=True,
        )
        # Two separate gathers. Fusing them into one wider collective was measured twice and
        # regressed (+0.15 ms): the collective it removes is the already-hidden 256 B affinity
        # gather (10.7 of 12.5 us overlapped), while the local DMAs that build the fused row add
        # unhidden serial work. Issuing the quant gather before the router also lost.
        aff_dst = layer_tensor("aff_dst", _layer, (T_ep, E_total), _aff_dt, nl.shared_hbm, "aff_dst" + _t)
        # DLoC ordering: gather AFFINITIES FIRST, then the (8x larger) quant. The dynamic MoE's
        # _find_expert_routed_tokens runs nonzero_with_count over the affinity column to decide
        # which blocks to skip -- that routing compute depends ONLY on aff_dst, not quant_dst. By
        # landing affinities first, the block-decision work overlaps the still-in-flight quant
        # gather instead of waiting behind it. (The quant data isn't consumed until a surviving
        # block is actually computed.)
        # fp8 AllGather is unsupported (runtime error 1202) -> bitcast to bf16, identical bytes.
        # Two separate gathers: ncc's coalesced list-form is correct but pathologically slow for
        # these mismatched widths (490 us vs 13.7 us, +235% e2e).
        # FUSE_AG (A/B knob): manually pack aff_src + pq_src into ONE contiguous bf16 buffer, run a
        # SINGLE AllGather, then unpack into quant_dst / aff_dst. This trades two collectives' fixed
        # overhead for pack+unpack DMAs. Whether it wins hinges on whether the two gathers actually
        # serialize on the wire in this c512 dynamic-loop config (expert compute waits for BOTH
        # gathers regardless) -- prior "hidden affinity" measurements may be c128 leftovers. Byte-
        # movement only: view the dense fp8/aff tensors as bf16 so the fused buffer is plain bf16
        # (no strided-slice views on the collective). Pack/unpack tile over the partition axis since
        # T_ep can exceed the 128-partition SBUF limit.
        # c512 real-data replay (step 253, DGE notifications off, no SBUF pins): fused AG 18.8 us
        # replaces 7.1 + 1.4 + 27.6 us of AG/gap/AG, but the routing chain (rank slice, nonzero,
        # dynamic-loop block barriers; ~30 us to the first expert matmul) no longer overlaps the quant
        # gather, so the MoE head grows by about the same amount: 10032/10050 us vs 9894-9961 us for
        # the two-gather default. Stays off.
        if _fuse_ag:
            # Pack [hidden_quant | hidden_scale | aff] per row into one contiguous bf16 buffer and run
            # ONE AllGather. The MoE then consumes fused_ag_dst in place: quant/scale via the prequant
            # adapter's row-pitch (=H_concat) gather, and affinities via a strided fp16 view fed to the
            # existing rank-slice (mask_expert_affinities). No receive-side unpack. Byte-movement only:
            # view the dense fp8/fp16 producer outputs as bf16 so the fused buffer stays plain bf16.
            _P = nl.tile_size.pmax
            _Wq = H_pack // 2  # fp8 quant+scale payload width in bf16 units (H_pack is even)
            _Wa = E_total  # fp16 aff width in bf16 units (FUSE_AG forces fp16 affinities)
            _W_pack = _Wq + _Wa
            fused_ag_src = nl.ndarray((T_shard, _W_pack), dtype=nl.bfloat16, buffer=_priv, name="fused_ag_src" + _t)
            fused_ag_dst = nl.ndarray(
                (T_ep, _W_pack), dtype=nl.bfloat16, buffer=nl.shared_hbm, name="fused_ag_dst" + _t
            )
            _pq_bf = pq_src.view(nl.bfloat16)
            for _t0 in range(0, T_shard, _P):
                _tn = min(_P, T_shard - _t0)
                nl.store(fused_ag_src[_t0 : _t0 + _tn, :_Wq], value=nl.load(_pq_bf[_t0 : _t0 + _tn, :]))
            # Affinities EXPERT-MAJOR in the rows' trailing columns: row t holds experts
            # 32t..32t+31 for all T_shard tokens (col _Wq + (e % 32) * T_shard + token). A rank's
            # token-major row would make the consumer's rank slice (expert e for all T_ep tokens) T_ep
            # single-element descriptors (~11 us of descriptor generation, on the MoE critical path
            # once the affinity gather is fused); expert-major makes it one T_shard-element descriptor
            # per rank. Produced with one PE transpose ([T_shard, E] -> [E, T_shard]) and one
            # contiguous store per 32-expert group.
            if E_total != 32 * T_shard:
                raise ValueError(f"FUSE_AG expert-major packing needs E == 32 * T_shard, got {E_total=} {T_shard=}")
            _aff_sb = nl.ndarray((T_shard, E_total), dtype=aff_src.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=_aff_sb, src=aff_src, name=dma_name("fused_ag_aff_load"))
            _affT_ps = nl.ndarray((E_total, T_shard), dtype=aff_src.dtype, buffer=nl.psum)
            nisa.nc_transpose(dst=_affT_ps, data=_aff_sb, name=inst_name("fused_ag_aff_xpose"))
            _affT_sb = nl.ndarray((E_total, T_shard), dtype=aff_src.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=_affT_sb, src=_affT_ps, name=inst_name("fused_ag_aff_xpose_copy"))
            _fused_aff = fused_ag_src.view(aff_src.dtype)
            for _g in range(T_shard):
                nisa.dma_copy(
                    dst=_fused_aff[_g : _g + 1, _Wq : _Wq + 32 * T_shard].reshape((32, T_shard)),
                    src=_affT_sb[32 * _g : 32 * _g + 32, :],
                    name=dma_name(f"fused_ag_aff_store_g{_g}"),
                )
            ncc.all_gather(
                dsts=[fused_ag_dst],
                srcs=[fused_ag_src],
                replica_group=ep_replica_group,
                collective_dim=0,
                name=dma_name("moe_fused_ag"),
            )
        else:
            _aff_ag_src = aff_src
            if _aff_expert_major:
                # [T_shard, E] token-major -> expert-major rows: pk[g, e_lo * T_shard + t] = aff[t, g * EPR + e_lo]
                # with EPR = E // T_shard experts per row; read as [E, T_shard] that is simply aff^T, so the
                # repack is one PE transpose between a contiguous load and a contiguous store (an
                # element-wise HBM->HBM DMA runs 512 four-byte elements through one queue: ~19 us).
                _epr = E_total // T_shard
                if E_total % T_shard or _epr & (_epr - 1) or E_total > nl.tile_size.pmax:
                    raise ValueError(
                        f"AFF_EXPERT_MAJOR needs E <= 128 and E / T_shard a power of two, got {E_total=} {T_shard=}"
                    )
                _aff_pk = nl.ndarray((T_shard, E_total), dtype=_aff_dt, buffer=_priv, name="aff_pk" + _t)
                _aff_em_sb = _router_outs[2]  # the router's one-hot scattered [T_shard, E] fp32 tile
                if _aff_em_flat:
                    # AFF_EM_FLAT: build aff^T as ONE partition [1, E * T_shard] (flat index e * T_shard + t,
                    # the same bytes as the [E, T_shard] tile) so the store is one contiguous 1-partition
                    # descriptor instead of E tiny ones spread over 16 DMA rings, whose completion
                    # semaphore holds the AllGather trigger ~7 us. R[t, e, t'] = aff[t, e] * (t == t'),
                    # then ones[T_shard, 1]^T @ R sums over t. Exact: one nonzero term per output.
                    _ET = E_total * T_shard
                    # ident [T_shard, T_shard] and ones [T_shard, 1] are built once (first layer) and reused.
                    if _pz_my_idx <= 0 or "ident" not in _AFF_FLAT_CONST:
                        _AFF_FLAT_CONST.clear()
                        _flat_ident = nl.ndarray(
                            (T_shard, T_shard), dtype=nl.float32, buffer=nl.sbuf, name="aff_flat_ident"
                        )
                        nisa.iota(
                            dst=_flat_ident,
                            pattern=[[-1, T_shard]],
                            offset=0,
                            channel_multiplier=1,
                            name=inst_name("aff_em_flat_iota"),
                        )
                        nisa.tensor_scalar(
                            dst=_flat_ident,
                            data=_flat_ident,
                            op0=nl.equal,
                            operand0=0.0,
                            name=inst_name("aff_em_flat_ident"),
                        )
                        if pad_keep is not None:
                            # MOE_SKIP_PADS: zero a pad row's diagonal entry, so every product below is
                            # aff * 0 for that row (all experts) and aff * 1.0 (exact) for a real row. Once
                            # per kernel: the identity is shared by every layer.
                            nisa.tensor_scalar(
                                dst=_flat_ident,
                                data=_flat_ident,
                                op0=nl.multiply,
                                operand0=pad_keep,
                                name=inst_name("aff_em_flat_ident_pads"),
                            )
                        _flat_ones = nl.ndarray((T_shard, 1), dtype=_aff_dt, buffer=nl.sbuf, name="aff_flat_ones")
                        nisa.memset(dst=_flat_ones, value=1.0, name=inst_name("aff_em_flat_ones"))
                        _AFF_FLAT_CONST.update(ident=_flat_ident, ones=_flat_ones)
                    _flat_ident = _AFF_FLAT_CONST["ident"]
                    _flat_ones = _AFF_FLAT_CONST["ones"]
                    _flat_r = nl.ndarray(
                        (T_shard, E_total, T_shard), dtype=_aff_dt, buffer=nl.sbuf, name="aff_flat_r" + _t
                    )
                    for _tq in range(T_shard):
                        nisa.tensor_scalar(
                            dst=_flat_r[:, :, _tq],
                            data=_aff_em_sb,
                            op0=nl.multiply,
                            operand0=_flat_ident[:, _tq : _tq + 1],
                            engine=nisa.vector_engine,
                            name=inst_name(f"aff_em_flat_mask_t{_tq}"),
                        )
                    _aff_em_ps = nl.ndarray((1, _ET), dtype=nl.float32, buffer=nl.psum)
                    nisa.nc_matmul(
                        dst=_aff_em_ps,
                        stationary=_flat_ones,
                        moving=_flat_r.reshape((T_shard, _ET)),
                        name=inst_name("aff_em_xpose"),
                    )
                    _aff_emT_sb = nl.ndarray((1, _ET), dtype=_aff_dt, buffer=nl.sbuf, name="aff_flat_emT" + _t)
                    _aff_store_dst = _aff_pk.reshape((1, _ET))
                else:
                    if pad_keep is not None:
                        # MOE_SKIP_PADS: zero the pad rows (token on the partition axis) of the router's
                        # [T_shard, E] tile before the transpose; real rows are multiplied by exactly 1.0.
                        nisa.tensor_scalar(
                            dst=_aff_em_sb,
                            data=_aff_em_sb,
                            op0=nl.multiply,
                            operand0=pad_keep,
                            name=inst_name("aff_em_pads"),
                        )
                    _aff_em_ps = nl.ndarray((E_total, T_shard), dtype=nl.float32, buffer=nl.psum)
                    nisa.nc_transpose(dst=_aff_em_ps, data=_aff_em_sb, name=inst_name("aff_em_xpose"))
                    _aff_emT_sb = nl.ndarray((E_total, T_shard), dtype=_aff_dt, buffer=nl.sbuf)
                    _aff_store_dst = _aff_pk.reshape((E_total, T_shard))
                # the cast to the affinity dtype moves here from the router's HBM store
                nisa.tensor_copy(
                    dst=_aff_emT_sb,
                    src=_aff_em_ps,
                    engine=ref_engine(nisa.engine.vector),
                    name=inst_name("aff_em_xpose_copy"),
                )
                # Sync HWDGE queue: left to the compiler the store lands on the Scalar queue behind this
                # layer's 16 MB gate/up weight prefetch, whose in-order completion semaphore then holds the
                # affinity AllGather trigger ~4 us after the store's packets land. (HWDGE allows sync/scalar.)
                # AFF_EM_STORE_ENGINE=scalar|gpsimd: issue the store from the Scalar HWDGE queue or as SW DGE.
                _aff_store_eng = _os.environ.get("VLLM_NEURON_MEGA_AFF_EM_STORE_ENGINE", "sync")
                if _aff_store_eng == "gpsimd":
                    _aff_store_kw = dict(dge_mode=nisa.dge_mode.swdge, engine=nisa.engine.gpsimd)
                elif _aff_store_eng == "scalar":
                    _aff_store_kw = dict(dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar)
                else:
                    _aff_store_kw = dict(dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
                nisa.dma_copy(
                    dst=_aff_store_dst,
                    src=_aff_emT_sb,
                    name=dma_name("aff_em_store"),
                    **_aff_store_kw,
                )
                _aff_ag_src = _aff_pk
            # AG3_CC_STREAM=<id>: issue the quant AllGather (AG3) before the affinity AllGather (AG2), on CC
            # stream <id>, so AG3 runs under the router tail and AG2 instead of queueing behind them. This swaps
            # the two collectives' program order (op ids). Needs an NKI whose all_gather takes stream_id and a
            # compiler that keeps each collective on its stream.
            _ag3_stream = int(_os.environ.get("VLLM_NEURON_MEGA_AG3_CC_STREAM", "0") or 0)
            # AG3_CC_STREAM_AFTER_AG2=1 (with AG3_CC_STREAM=<id>): keep the AG2 -> AG3 program order and put only
            # AG3 on CC stream <id>.
            _ag3_after_raw = _os.environ.get("VLLM_NEURON_MEGA_AG3_CC_STREAM_AFTER_AG2", "")
            kernel_assert(
                _ag3_after_raw in ("", "0", "1"),
                f"VLLM_NEURON_MEGA_AG3_CC_STREAM_AFTER_AG2 must be unset, 0 or 1, got {_ag3_after_raw!r}",
            )
            _ag3_after = _ag3_after_raw == "1"
            kernel_assert(
                not _ag3_after or _ag3_stream,
                "VLLM_NEURON_MEGA_AG3_CC_STREAM_AFTER_AG2=1 needs VLLM_NEURON_MEGA_AG3_CC_STREAM=<stream id>, got "
                f"AG3_CC_STREAM={_ag3_stream}",
            )
            if _ag3_stream and not _ag3_after:
                ncc.all_gather(
                    dsts=[quant_dst.view(nl.bfloat16)],
                    srcs=[pq_src.view(nl.bfloat16)],
                    replica_group=ep_replica_group,
                    collective_dim=0,
                    stream_id=_ag3_stream,
                    name=dma_name("moe_quant_ag"),
                )
            ncc.all_gather(
                dsts=[aff_dst],
                srcs=[_aff_ag_src],
                replica_group=ep_replica_group,
                collective_dim=0,
                name=dma_name("moe_aff_ag"),
            )
            if not _ag3_stream or _ag3_after:
                ncc.all_gather(
                    dsts=[quant_dst.view(nl.bfloat16)],
                    srcs=[pq_src.view(nl.bfloat16)],
                    replica_group=ep_replica_group,
                    collective_dim=0,
                    name=dma_name("moe_quant_ag"),
                    **(dict(stream_id=_ag3_stream) if _ag3_stream else {}),
                )
        # DLoC (static CC + dynamic MoE), DISABLED + separate tensors: feed the dynamic all-expert
        # kernel the gathered tensors directly, no packed [T, H_concat] buffer. quant_dst is the
        # packed [T_ep, H_pack] fp8 (hidden_quant | hidden_scale) -- moe_tkg reads H from the down
        # weights and T from hidden_input.shape[0], so the trailing scale cols are transparent, and
        # the new _layout_adapter_prequant_mx_hbm gathers+transposes it without re-quantizing
        # (fp8 dtype => already MX-quantized). aff_dst is the router's sparse [T_ep, E] scatter
        # (router_pre_norm=False leaves E-k structural zeros per row); the kernel rank-slices it to
        # this rank's E_L experts, and nonzero_with_count skips blocks with no routed tokens -> real
        # DLoC. Output is [T_ep, H] position-aligned (no token-index cols), ready for ReduceScatter.
        # DLoC block size 128 for the global-T=512 config: T_ep=512 -> 4 blocks. Larger blocks ease
        # DMA throttling and lower the probability that a dynamic block gets triggered. Requires
        # T_ep/2 >= block_size (256 >= 128) and block_size | T_ep (128 | 512), which hold for the
        # target configs; moe_tkg's _is_valid_block_size asserts otherwise.
        _dloc_block_size = 128
        _E_L = expert_gate_up_weights.shape[0]
        # Dummy expert_index: moe_tkg's affinity-mask block reads K = expert_index.shape[-1] for
        # DISABLED + POST_SCALE, but with mask_unselected_experts=False it only rank-slices (never
        # reads the values), so a shape-only [T_ep, top_k] placeholder suffices.
        _eidx_dummy = nl.ndarray((T_ep, top_k), dtype=nl.uint32, buffer=_priv, name="eidx_dummy" + _t)
        if _fuse_ag:
            # In-place consumption of the fused [quant | scale | aff] buffer (no unpack):
            #  - hidden_input = fp8 view -> [T_ep, H_concat]; prequant adapter reads quant/scale with
            #    row pitch H_concat, striding over the trailing affinity columns.
            #  - expert_affinities = strided fp16 view of the affinity columns -> [T_ep, E_total]; the
            #    normal mask_expert_affinities rank-slices it to [T_ep, E_L] (rank-correct).
            _moe_hidden = fused_ag_dst.view(nl.float8_e4m3fn)  # [T_ep, _W_pack*2] fp8
            # The rank slice (mask_expert_affinities) builds its access pattern from the tensor it is
            # given, with the row pitch = shape[1]; a strided column view would be read with the
            # affinity count as pitch (the FUSE_AG wrong-output bug). Hand it the whole fp16 row and
            # the column at which the affinities start.
            _moe_aff = fused_ag_dst.view(nl.float16)  # [T_ep, _W_pack] fp16; affinities at col _Wq
            _moe_aff_col = _Wq
            _moe_aff_pk = T_shard  # expert-major packing (see the producer above)
        else:
            _moe_hidden = quant_dst  # packed [T_ep, H_pack] fp8 (hidden_quant | hidden_scale)
            _moe_aff = aff_dst  # sparse [T_ep, E]; kernel rank-slices to [T_ep, E_L]
            _moe_aff_col = 0
            _moe_aff_pk = T_shard if _aff_expert_major else 0
        moe_out = _moe_tkg(
            hidden_input=_moe_hidden,
            expert_gate_up_weights=expert_gate_up_weights,
            expert_down_weights=expert_down_weights,
            expert_affinities=_moe_aff,
            expert_index=_eidx_dummy,  # shape-only (K); values unused when mask_unselected=False
            is_all_expert=True,
            is_all_expert_dynamic=True,
            block_size=_dloc_block_size,
            all_to_all_v_strategy=MoEAllToAllVStrategy.DISABLED,
            prequant_packed_affinity=_fuse_ag,
            expert_affinities_col_offset=_moe_aff_col,
            expert_affinities_packed_expert_major=_moe_aff_pk,
            mask_unselected_experts=False,  # affinities already sparse from the router scatter
            rank_id=rank_id,
            expert_gate_up_weights_scale=expert_gate_up_weights_scale,
            expert_down_weights_scale=expert_down_weights_scale,
            expert_gate_up_bias=expert_gate_up_bias,
            expert_down_bias=expert_down_bias,
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            activation_fn=ActFnType.Swish,
            gate_clamp_upper_limit=gate_clamp_upper_limit,
            up_clamp_upper_limit=up_clamp_upper_limit,
            up_clamp_lower_limit=up_clamp_lower_limit,
            # fp8-RS at source: MoE writes its output directly in fp8 so the RS reads it with no
            # staging (E_L=1 -> the DLoC scatter is a single write, so this is one clean cast).
            output_dtype=(nl.float8_e4m3fn if _fp8_rs_at_src else dtype),
            output=_prezero_out,
            routed_token_counter=dloc_token_counter,
        )  # [T_ep, H] position-aligned

    # Combine: ReduceScatter[EP] sum per-expert partials + re-shard -> [B/(DP*TP), H]. moe_shard holds
    # the (dequantized) reduced result, so it is always the layer dtype even when moe_out is fp8.
    moe_shard = nl.ndarray((T_shard, H), dtype=dtype, buffer=_priv, name="moe_shard" + _t)
    moe_shard_sb = None
    # Pop the SBUF-captured MoE output if the static all-expert path stashed one in the FIFO. DLoC
    # never fills it (its blockwise dynamic MoE scatters the result to HBM), so moe_out_sb is None
    # under DLoC and we fall through to the fp8/bf16 HBM paths below.
    moe_out_sb = _MOE_OUT_SBUF_CAPTURE.pop(0).reshape((T_ep, H)) if _MOE_OUT_SBUF_CAPTURE else None
    if moe_out_sb is not None:
        # PROTOTYPE (tracer only): the MX all-expert MoE already accumulated its full [T_ep, H] result
        # in an SBUF buffer; down_projection_mx stashed it in a FIFO instead of spilling to HBM. Feed
        # reduce_scatter straight from SBUF (src SBUF + dst SBUF, collective_dim=0), removing the
        # ~T_ep*H HBM staging copy.
        # reduce_scatter requires src/dst same dtype; the captured accumulator is
        # activation_compute_dtype (bf16), which may differ from moe_out.dtype. Keep the
        # collective in the accumulator dtype, then let the HBM store cast to moe_out.dtype.
        if _fp8_rs:
            _rs_dt = nl.float8_e4m3fn  # OCP E4M3 (max 448); NEURON_RT_ENABLE_OCP=1 on trn3
            rs_src = nl.ndarray((T_ep, H), dtype=_rs_dt, buffer=nl.sbuf)
            if _fp8_rs_scale != 1:
                nisa.tensor_scalar(
                    dst=rs_src,
                    data=moe_out_sb,
                    op0=nl.multiply,
                    operand0=_fp8_rs_scale,
                    name=inst_name("moe_rs_fifo_src_scale"),
                )
            else:
                nisa.tensor_copy(dst=rs_src, src=moe_out_sb, name=inst_name("moe_rs_fifo_src_copy"))
            rs_dst = nl.ndarray((T_shard, H), dtype=_rs_dt, buffer=nl.sbuf)
            # NOTE: all_to_all + a local partition-sum was tested here as a movement-only
            # replacement (arm `pqA2Apatch`, needs the mesh-a2a descriptor patch to run at all)
            # and is NOT faster: 23.15 us vs 23.56 us for the same 393216 B, e2e -7.78% vs
            # -14.65%. The 118.6 GB/s "movement" rate was fitted on AllGather (one row
            # broadcast); an a2a is a full transpose, so per-rank wire traffic is ~T_ep x larger
            # for the same dst size. Do not retry.
            # RS-EP has the least compute hidden behind it (0.64 of 22 us). DMA QoS priority was
            # tested at both extremes (0 and 3) and is inert for this traffic mix; multi-stream CC
            # is unreachable from the NKI path. Staging through dense HBM to make the collective
            # ONE_D also did not help. See FULL128_TUNING.md.
            ncc.reduce_scatter(
                dsts=[rs_dst],
                srcs=[rs_src],
                op=nl.add,
                replica_group=ep_replica_group,
                collective_dim=0,
                name=dma_name("moe_rs"),
            )
            # FUSE_RESID2: the fp8-RS dequant here and residual add #2 below are two full-width
            # Vector passes over the same [T_shard, H] data. scalar_tensor_tensor computes
            # (rs_dst * 1/scale) + resid1 in ONE pass, removing a Vector op that the
            # exclusive-critical-path analysis measures at ~1 us/layer (Vector is the busiest
            # engine and is exclusively on the critical path 17.67 us/layer). Deferred: the
            # residual operand is loaded below, so set a marker and let residual #2 do the fusion.
            moe_shard_sb = nl.ndarray((T_shard, H), dtype=moe_out_sb.dtype, buffer=nl.sbuf)
            if _fuse_resid2:
                _fuse_rs_src = rs_dst
                _fuse_rs_scale = 1.0 / _fp8_rs_scale if _fp8_rs_scale != 1 else 1.0
            elif _fp8_rs_scale != 1:
                nisa.tensor_scalar(
                    dst=moe_shard_sb,
                    data=rs_dst,
                    op0=nl.multiply,
                    operand0=1.0 / _fp8_rs_scale,
                    name=inst_name("moe_rs_fifo_dequant_scale"),
                )
            else:
                nisa.tensor_copy(dst=moe_shard_sb, src=rs_dst, name=inst_name("moe_rs_fifo_dequant_copy"))
        else:
            moe_shard_sb = nl.ndarray((T_shard, H), dtype=moe_out_sb.dtype, buffer=nl.sbuf)
            ncc.reduce_scatter(
                dsts=[moe_shard_sb],
                srcs=[moe_out_sb],
                op=nl.add,
                replica_group=ep_replica_group,
                collective_dim=0,
                name=dma_name("moe_rs"),
            )
        # Inter-layer SBUF keeps moe_shard_sb resident and skips the HBM round-trip;
        # otherwise store back to HBM (reloaded below).
        if not _sbuf_interlayer:
            nl.store(moe_shard, value=moe_shard_sb)
    elif _fp8_rs_at_src:
        # fp8-RS at source (HBM collective): moe_out was written directly in fp8 by the MoE
        # (output_dtype=fp8), so the RS reads it with NO load/cast/store staging. Just RS the fp8
        # HBM tensor, then dequant (plain fp8->bf16 cast; no scale -- the MoE cast had none) into
        # moe_shard_sb for residual add #2.
        _rs_dt = nl.float8_e4m3fn  # OCP E4M3 (max 448); NEURON_RT_ENABLE_OCP=1 on trn3
        rs_dst = nl.ndarray((T_shard, H), dtype=_rs_dt, buffer=_priv, name="fp8rs_dst" + _t)
        # moe_out is _moe_tkg's shared_hbm output; under the shared-mem collective a collective src
        # must be private_hbm, so stage it into a per-rank fp8 buffer first (payload already fp8).
        # Off, the src stays moe_out (no staging -- preserves this branch's "no reload" property).
        if _lnc1_shared_hbm and not (_prezero_out is not None and _moe_out_private):
            _mrs_src = nl.ndarray((T_ep, H), dtype=_rs_dt, buffer=nl.private_hbm, name="fp8mrs_src" + _t)
            nisa.dma_copy(dst=_mrs_src, src=moe_out, name=dma_name("moe_fp8_rs_src_store"))
        else:
            _mrs_src = moe_out  # already private HBM (MOE_OUT_PRIVATE) or shared-mem mode off
        ncc.reduce_scatter(
            dsts=[rs_dst],
            srcs=[_mrs_src],
            op=nl.add,
            replica_group=ep_replica_group,
            collective_dim=0,
            name=dma_name("moe_rs"),
        )
        _rs_dst_sb = _load_named(
            rs_dst.reshape((_P, T_shard * H // _P)) if (_resid_p128 and _fuse_resid2) else rs_dst,
            dma_name("moe_rs_dst_load"),
            nisa.dge_mode.none if _handoff_static("rs") else None,
        )
        # FUSE_RESID2: this branch's dequant is a plain fp8->dtype cast with NO scale, and residual
        # add #2 already casts its MoE operand implicitly. Hand the fp8 RS result straight to residual
        # #2 and let its add dequant it in-line (scalar_tensor_tensor with scale 1.0), removing this
        # standalone full-width Vector pass over [T_shard, H]. Same handoff as the fp8-RS branch above.
        # _fuse_rs_scale stays at its 1.0 default -- this branch has no dequant scale.
        if _fuse_resid2:
            _fuse_rs_src = _rs_dst_sb
        else:
            moe_shard_sb = nl.ndarray((T_shard, H), dtype=dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=moe_shard_sb, src=_rs_dst_sb, name=inst_name("moe_rs_atsrc_dequant_copy"))
            if not _sbuf_interlayer:
                nl.store(moe_shard, value=moe_shard_sb)
    elif _fp8_rs:
        # fp8 EP ReduceScatter (DLoC path). moe_out is HBM-resident (assembled by the dynamic MoE via
        # indirect scatter, so it can't live in SBUF like the SBUF-collective path above). Two placements
        # of the collective are provided (A/B via MOE_SBUF_COLLECTIVE, reused here as "run the combine
        # collective from SBUF"): both first load moe_out and cast it to fp8 in SBUF (the Vector cast
        # dominates the added cost), differing only in where the RS runs. RS in fp8 halves EP wire
        # traffic (1B vs 2B/elt). FP8_RS_SCALE manages the fp8 quant range; moe_tkg still accumulates in
        # bf16, so only the collective is fp8 (least-loss placement). Reached only when the FIFO SBUF
        # path above did not fire (moe_out_sb is None), which is always the case under DLoC, so here
        # MOE_SBUF_COLLECTIVE selects the SBUF vs HBM fp8 variant.
        _rs_dt = nl.float8_e4m3fn  # OCP E4M3 (max 448); NEURON_RT_ENABLE_OCP=1 on trn3
        if _moe_sbuf_collective:
            # SBUF collective. SBUF reduce_scatter requires a 2D, free-contiguous tensor with
            # collective_dim=0 (partition). Reshape moe_out [T_ep, H] -> [ep_size, T_shard*H]: partition
            # becomes ep_size (<=128, unlike T_ep) and each rank's T_shard tokens ride the free dim; this
            # reshape maps partition p -> rank p's tokens. Cast to fp8 in SBUF, RS SBUF->SBUF (drops the
            # fp8 HBM store). Catch: RS output is [1, T_shard*H] with the tokens in the FREE dim (the
            # scattered partition collapses to 1), but residual add #2 needs [T_shard, H] with tokens on
            # PARTITION. Relayout to [T_shard, H] FIRST while still fp8 (a small HBM store+reload), THEN
            # dequant -- dequanting in the [1, T_shard*H] layout would stream all T_shard*H elements through
            # a single Vector lane (~4x the cost of dequanting [T_shard, H] across T_shard lanes).
            _TH = T_shard * H
            rs_src_sb = nl.ndarray((ep_size, _TH), dtype=_rs_dt, buffer=nl.sbuf)
            # Tile the load+cast over the free dim (chunk = H) so the per-chunk DMA loads pipeline with
            # the per-chunk Vector casts on separate engines -- a monolithic [ep_size, T_shard*H] load
            # then one big cast would serialize (~load + ~cast); tiling overlaps them (~max). Same
            # pipelining the HBM variant gets from its per-T_ep tiling.
            moe_out_2d = moe_out.reshape((ep_size, _TH))
            for _c0 in range(0, _TH, H):
                _mo_sb = nl.load(moe_out_2d[:, _c0 : _c0 + H])
                if _fp8_rs_scale != 1:
                    nisa.tensor_scalar(
                        dst=rs_src_sb[:, _c0 : _c0 + H],
                        data=_mo_sb,
                        op0=nl.multiply,
                        operand0=_fp8_rs_scale,
                        name=inst_name(f"moe_rs_sbuf_src_scale_c{_c0}"),
                    )
                else:
                    nisa.tensor_copy(
                        dst=rs_src_sb[:, _c0 : _c0 + H], src=_mo_sb, name=inst_name(f"moe_rs_sbuf_src_copy_c{_c0}")
                    )
            rs_dst_sb = nl.ndarray((1, _TH), dtype=_rs_dt, buffer=nl.sbuf)
            ncc.reduce_scatter(
                dsts=[rs_dst_sb],
                srcs=[rs_src_sb],
                op=nl.add,
                replica_group=ep_replica_group,
                collective_dim=0,
                name=dma_name("moe_rs"),
            )
            # fp8 relayout through HBM: store the [1, T_shard*H] contiguous bytes, reload with T_shard on
            # the partition axis. Then dequant [T_shard, H] uses all T_shard lanes.
            rs_dst_hbm = nl.ndarray((T_shard, H), dtype=_rs_dt, buffer=_priv, name="fp8rs_dst" + _t)
            nl.store(rs_dst_hbm.reshape((1, _TH)), value=rs_dst_sb)
            _rs_dst_re = nl.load(rs_dst_hbm)  # [T_shard, H] fp8, T_shard on partition
            moe_shard_sb = nl.ndarray((T_shard, H), dtype=moe_out.dtype, buffer=nl.sbuf)
            if _fp8_rs_scale != 1:
                nisa.tensor_scalar(
                    dst=moe_shard_sb,
                    data=_rs_dst_re,
                    op0=nl.multiply,
                    operand0=1.0 / _fp8_rs_scale,
                    name=inst_name("moe_rs_sbuf_dequant_scale"),
                )
            else:
                nisa.tensor_copy(dst=moe_shard_sb, src=_rs_dst_re, name=inst_name("moe_rs_sbuf_dequant_copy"))
            if not _sbuf_interlayer:
                nl.store(moe_shard, value=moe_shard_sb)
        else:
            # HBM collective: stage the fp8 payload through an HBM buffer, RS in fp8 over HBM. Send side
            # tiles the load+cast over T_ep (= T_shard * ep_size), which can exceed 128 partitions.
            _H0 = nl.tile_size.pmax
            rs_src = nl.ndarray((T_ep, H), dtype=_rs_dt, buffer=_priv, name="fp8rs_src" + _t)
            for _t0 in range(0, T_ep, _H0):
                _tn = min(_H0, T_ep - _t0)
                _mo_sb = nl.load(moe_out[_t0 : _t0 + _tn, :])
                _q_sb = nl.ndarray((_tn, H), dtype=_rs_dt, buffer=nl.sbuf)
                if _fp8_rs_scale != 1:
                    nisa.tensor_scalar(
                        dst=_q_sb,
                        data=_mo_sb,
                        op0=nl.multiply,
                        operand0=_fp8_rs_scale,
                        name=inst_name(f"moe_rs_hbm_src_scale_t{_t0}"),
                    )
                else:
                    nisa.tensor_copy(dst=_q_sb, src=_mo_sb, name=inst_name(f"moe_rs_hbm_src_copy_t{_t0}"))
                nl.store(rs_src[_t0 : _t0 + _tn, :], value=_q_sb)
            rs_dst = nl.ndarray((T_shard, H), dtype=_rs_dt, buffer=_priv, name="fp8rs_dst" + _t)
            ncc.reduce_scatter(
                dsts=[rs_dst],
                srcs=[rs_src],
                op=nl.add,
                replica_group=ep_replica_group,
                collective_dim=0,
                name=dma_name("moe_rs"),
            )
            # Receive side: [T_shard, H] fits one tile (T_shard << 128). Dequant -> moe_shard_sb (bf16),
            # consumed by residual add #2 below (SBUF-resident when interlayer, else stored to HBM).
            _rs_dst_sb = nl.load(rs_dst)
            moe_shard_sb = nl.ndarray((T_shard, H), dtype=moe_out.dtype, buffer=nl.sbuf)
            if _fp8_rs_scale != 1:
                nisa.tensor_scalar(
                    dst=moe_shard_sb,
                    data=_rs_dst_sb,
                    op0=nl.multiply,
                    operand0=1.0 / _fp8_rs_scale,
                    name=inst_name("moe_rs_hbm_dequant_scale"),
                )
            else:
                nisa.tensor_copy(dst=moe_shard_sb, src=_rs_dst_sb, name=inst_name("moe_rs_hbm_dequant_copy"))
            if not _sbuf_interlayer:
                nl.store(moe_shard, value=moe_shard_sb)
    else:
        # moe_out is _moe_tkg's shared_hbm output; under the shared-mem collective a collective src
        # must be private_hbm, so stage it into a per-rank buffer first. Off, RS straight from moe_out.
        if _lnc1_shared_hbm:
            mrs_src = nl.ndarray((T_ep, H), dtype=moe_out.dtype, buffer=nl.private_hbm, name="mrs_src" + _t)
            nisa.dma_copy(dst=mrs_src, src=moe_out, name=dma_name("moe_rs_src_store"))
        else:
            mrs_src = moe_out
        ncc.reduce_scatter(
            dsts=[moe_shard],
            srcs=[mrs_src],
            op=nl.add,
            replica_group=ep_replica_group,
            collective_dim=0,
            name=dma_name("moe_rs"),
        )

    # ── residual add #2 -> layer output [B/(DP*TP), H] ──
    # Same HBM -> SBUF -> tensor_tensor(add) -> HBM idiom as residual add #1.
    out = nl.ndarray((T_shard, H), dtype=dtype, buffer=nl.shared_hbm, name="mega_out" + _t)
    _wide = _resid_p128 and _fuse_resid2 and _fuse_rs_src is not None and tuple(_fuse_rs_src.shape) != (T_shard, H)
    _o_shape = tuple(_fuse_rs_src.shape) if _wide else (T_shard, H)
    out_sb = nl.ndarray(_o_shape, dtype=dtype, buffer=nl.sbuf)
    # Named so the DMA-order JSON can place it (it is only read after the MoE RS).
    r_sb = nl.ndarray(_o_shape, dtype=dtype, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=r_sb,
        src=resid1.reshape(_o_shape) if _wide else resid1,
        **({"dge_mode": nisa.dge_mode.none} if _handoff_static("r1") else {}),
        name=dma_name("resid2_resid1_load"),
    )
    if _fuse_resid2 and _fuse_rs_src is not None:
        # One pass: (fp8_rs * scale) + resid1 -> out_sb, dequanting (fp8->out dtype, implicit) and
        # adding in a single Vector op -- replaces a standalone dequant cast plus the add.
        nisa.scalar_tensor_tensor(
            dst=out_sb,
            data=_fuse_rs_src,
            op0=nl.multiply,
            operand0=_fuse_rs_scale,
            op1=nl.add,
            operand1=r_sb,
            name=inst_name("resid2_fused_stt"),
        )
    else:
        # residual1 add MoE: source the MoE shard from SBUF when we kept it resident
        # (inter-layer), else reload from HBM. tensor_tensor casts moe_shard_sb (bf16) to
        # out_sb dtype (fp16) implicitly.
        if _sbuf_interlayer and moe_shard_sb is not None:
            mo_sb = moe_shard_sb
        else:
            mo_sb = nl.load(moe_shard)
        nisa.tensor_tensor(dst=out_sb, data1=r_sb, data2=mo_sb, op=nl.add, name=inst_name("resid2_add"))
    # Inter-layer SBUF: hand the output to the next layer straight from SBUF; store to
    # HBM only on the final layer (the @nki.jit kernel must return an HBM tensor).
    if _sbuf_interlayer and not is_last_layer:
        return out_sb
    nisa.dma_copy(dst=out.reshape(_o_shape) if _wide else out, src=out_sb, name=dma_name("layer_out_store"))
    return out


@nki.jit
def gpt_oss_decode_mega_kernel(
    # ── input (SP token shard) ──
    x_shard: nl.NkiTensor,  # [B/(DP*TP), H]
    # ── per-layer weights: STACKED on a leading layer axis [num_layers, ...] ──
    # (NKI rejects Python-list kernel args; integer-indexing an HBM tensor removes
    #  dim 0, so W[i] yields that layer's tensor in the exact per-layer shape.)
    input_layernorm_weight: nl.NkiTensor,  # [L, 1, H]
    W_qkv: nl.NkiTensor,  # [L, H, (q + 2*kv)*d]
    bias_qkv: nl.NkiTensor,  # [L, 1, (q + 2*kv)*d]
    W_out: nl.NkiTensor,  # [L, q*d, H]
    bias_out: nl.NkiTensor,  # [L, 1, H]
    sink: nl.NkiTensor,  # [L, q, 1]
    K_cache: nl.NkiTensor,  # [L, nb, kv, block_len, d]
    V_cache: nl.NkiTensor,  # [L, nb, kv, block_len, d]
    post_attn_layernorm_weight: nl.NkiTensor,  # [L, 1, H]
    router_weights: nl.NkiTensor,  # [L, H, E]
    router_bias: nl.NkiTensor,  # [L, 1, E]
    expert_gate_up_weights: nl.NkiTensor,  # [L, ...] this rank's expert / layer
    expert_down_weights: nl.NkiTensor,  # [L, ...]
    expert_gate_up_weights_scale: nl.NkiTensor,  # [L, ...]
    expert_down_weights_scale: nl.NkiTensor,  # [L, ...]
    expert_gate_up_bias: nl.NkiTensor,  # [L, ...]
    expert_down_bias: nl.NkiTensor,  # [L, ...]
    swa_start_pos_ids: nl.NkiTensor,  # [L, B_attn, S_tkg] per-layer SWA starts
    #   (full layers = 0 -> window [0,pos] = full causal)
    # ── shared attention control (same absolute positions + active mask) ──
    cos: nl.NkiTensor,
    sin: nl.NkiTensor,
    active_blocks_table: nl.NkiTensor,  # FULL block table [B_attn, nbf]; used by full (odd) layers
    active_blocks_table_swa: nl.NkiTensor,  # TRIMMED block table [B_attn, num_swa]; used by sliding (even) layers
    attention_mask: nl.NkiTensor,  # active-token mask; identical for SWA/full layers
    kv_cache_update_idx: nl.NkiTensor,
    pos_ids: nl.NkiTensor,  # ABSOLUTE positions [B_attn, S_tkg]; used by full (odd) layers
    pos_ids_swa: nl.NkiTensor,  # positions SHIFTED into the trimmed frame; used by sliding (even) layers
    rank_id: nl.NkiTensor,
    # ── groups + scalars ──
    tp_replica_group: ReplicaGroup,
    ep_replica_group: ReplicaGroup,
    num_layers: int,
    tp_size: int,
    ep_size: int,
    B_attn: int,
    S_tkg: int,
    top_k: int,
    eps: float,
    hidden_actual: int,
    softmax_scale: float,
    gate_clamp_upper_limit: float,
    up_clamp_upper_limit: float,
    up_clamp_lower_limit: float,
    # ── optional FP8 KV cache scales (layer-invariant; None => bf16/fp16 KV) ──
    # softmax_scale must already be k_scale-fused, W_out already v_scale-fused (caller).
    k_scale: nl.NkiTensor = None,
    v_scale: nl.NkiTensor = None,
    # SWA-group KV write index: paired SWA/full layers share a buffer but get
    # disjoint block IDs, so sliding layers write with this and full layers with
    # kv_cache_update_idx. None => both use kv_cache_update_idx (golden path).
    kv_cache_update_idx_swa: nl.NkiTensor = None,
    # Layer-0 pre-gathered (TP-replicated) attention input, letting layer 0 skip
    # its redundant input AllGather. None => layer 0 AllGathers x_shard (golden).
    x_first_full: nl.NkiTensor = None,
    # Optional aliased uint32[1, 36] HBM counter (instrumentation): each rank adds, per layer, the
    # routed-token assignments seen by its local expert(s). Loaded once, stored once before return.
    # With VLLM_NEURON_MEGA_DLOC_TOKEN_COUNTER set and no tensor passed, the kernel allocates a
    # zeroed counter itself and returns it as an extra last output. Either way the kernel has one more
    # I/O tensor, which renumbers its positional top-level instruction (inst__I-36-0 -> inst__I-37-0)
    # that every SBUF pin and schedule-lock entry is prefixed with; rename them for a counter run.
    dloc_token_counter: nl.NkiTensor = None,
    # VLLM_NEURON_MEGA_MOE_ZHT (core/moe/moe_tkg/eplb.py): per-rank hot-expert copy table [L, 1, 16] int32 and this
    # rank's own expert stacks (expert_* layouts; the invalid-host reload sources). None: the knob is inert.
    eplb_table: nl.NkiTensor = None,
    eplb_own_gate_up_weights: nl.NkiTensor = None,
    eplb_own_gate_up_weights_scale: nl.NkiTensor = None,
    eplb_own_gate_up_bias: nl.NkiTensor = None,
    eplb_own_down_weights: nl.NkiTensor = None,
    eplb_own_down_weights_scale: nl.NkiTensor = None,
    eplb_own_down_bias: nl.NkiTensor = None,
):
    """Multi-layer GPT-OSS decode "mega kernel": stack ``num_layers`` fused
    DP x TP attention + EP MoE decoder layers in one NEFF.

    Each layer's output ``[B/(DP*TP), H]`` is the next layer's input (same SP
    layout), so the layers chain by threading the running ``x`` shard through
    :func:`_decode_layer_body`. Per-layer weights, KV caches, per-layer SWA starts
    and per-layer attention masks are passed **stacked on a leading layer axis**
    ``[num_layers, ...]`` (NKI kernels do not accept Python-list arguments;
    integer-indexing an HBM tensor removes dim 0, so ``W_qkv[i]`` is layer ``i``'s
    tensor in its natural per-layer shape). The RoPE tables, active-token mask,
    kv-update index, and both ReplicaGroups are shared across layers.

    **SWA block-table trimming (matches production vllm-neuron decode).** Real
    GPT-OSS alternates even = sliding-window (window 128), odd = full attention.
    Rather than reading the full context and masking scores (equal cost), the
    sliding layers read a **trimmed** block table covering only the window's
    ``num_swa`` blocks, so they touch far fewer KV blocks from HBM (e.g. 2 blocks
    vs 80 at block_len 128 / S_ctx 10240) — genuinely cheaper, exactly as the
    model runner's ``_compute_swa_decode_tensors`` does. So two block tables and
    two position vectors are passed: the full ``active_blocks_table`` / absolute
    ``pos_ids`` for odd (full) layers, and the trimmed ``active_blocks_table_swa``
    / window-frame ``pos_ids_swa`` (= pos - start_block*block_len) for even
    (sliding) layers. Because the stored K carries its own absolute-position RoPE,
    relabelling positions into the trimmed frame leaves the attention output
    bit-identical to the full-frame windowed result. ``swa_start_pos_ids`` is
    per-layer so the in-kernel banded window mask still matches.

    **Shared (layer-invariant) stacked inputs.** Every per-layer stacked tensor
    may be passed with a leading axis of either ``num_layers`` (distinct per
    layer) OR ``1`` (one copy, reused for every layer). This lets a caller avoid
    dumping/uploading ``num_layers`` identical copies of large layer-invariant
    tensors (e.g. the MoE expert weights are the same for every layer; a profiling
    run may also share one KV cache) — cutting host-side input serialization and
    transfer, which dominate wall time at long context. Selection is by leading
    dim: ``W[i]`` when ``W.shape[0] == num_layers``, else ``W[0]``. Correctness
    runs pass distinct ``[num_layers, ...]`` tensors as before; only the leading
    dim changes, not the per-layer shape. The leading dim and ``num_layers`` are
    both trace-time constants, so this is a pure Python index choice (NOT a
    runtime tensor branch, and NOT a nested traced call — both of which the NKI
    tracer rejects).

    Returns the final post-layer SP token shard ``[B/(DP*TP), H]``.
    """
    # ── Reset the trace-scoped module caches (MANDATORY) ─────────────────────
    # The prefetch FIFOs and the block-table memos are module globals. They are only valid
    # WITHIN one trace: the FIFOs hand SBUF buffers from a producer to a consumer inside this
    # kernel, and the memo keys use id() of trace-local tensors, which CPython recycles across
    # traces. Left over, a second trace in the same process pops another trace's buffers (the
    # down-weight FIFO consumer is unconditional -- it pops whenever non-empty) and silently
    # computes with the wrong weights. That regressed the golden gate to cosine 0.887 while the
    # profile runs, which trace once per process, looked fine. Clear on every kernel entry.
    _GATE_UP_PREFETCH_FIFO[0].clear()
    _GATE_UP_PREFETCH_FIFO[1].clear()
    _WQKV_PREFETCH_FIFO.clear()
    _AG_DST_PINGPONG.clear()
    _reset_uniq_names()  # per-trace name de-dup counter (see all_expert_mx_impl._uniq_name)
    reset_parity_tensors()  # DGE_TBL_PARITY tensors (see core/utils/layer_reuse.py)
    dloc_token_counter_sb = None
    if dloc_token_counter is not None:
        kernel_assert(dloc_token_counter.shape == (1, 36), "dloc_token_counter must have shape (1, 36)")
        kernel_assert(dloc_token_counter.dtype == nl.uint32, "dloc_token_counter must have dtype uint32")
        kernel_assert(num_layers <= 36, "dloc_token_counter has one slot for each of the 36 GPT-OSS layers")
        dloc_token_counter_sb = nl.ndarray((1, 36), dtype=nl.uint32, buffer=nl.sbuf, name="dloc_token_counter_sb")
        nisa.dma_copy(dst=dloc_token_counter_sb, src=dloc_token_counter, name="dloc_token_counter_load")
    elif _os.environ.get("VLLM_NEURON_MEGA_DLOC_TOKEN_COUNTER", "") not in ("", "0"):
        kernel_assert(num_layers <= 36, "dloc_token_counter has one slot for each of the 36 GPT-OSS layers")
        dloc_token_counter = nl.ndarray((1, 36), dtype=nl.uint32, buffer=nl.shared_hbm, name="dloc_token_counter")
        dloc_token_counter_sb = nl.ndarray((1, 36), dtype=nl.uint32, buffer=nl.sbuf, name="dloc_token_counter_sb")
        nisa.memset(dst=dloc_token_counter_sb, value=0, name="dloc_token_counter_zero")
    # No per-layer name scope is active here, so the counter's load / zero / store carry literal names.
    # Trace-time DMA issue policy (dge_mode / engine per DMA name), see core/utils/dma_policy.py.
    _dma_policy.install_from_env()
    _MASK_PREFETCH_FIFO.clear()
    # Name the ops traced before the first layer (mask hoist, ...) under a prologue scope; each layer
    # sets its own scope in _decode_layer_body.
    set_dma_name_scope("P_")
    _FULL_ATTN_STASH[0] = None
    _ATTN_STASH_ACTIVE[0] = False
    _DOWN_PREFETCH_FIFO.clear()
    _MOE_OUT_SBUF_CAPTURE.clear()
    _ABT_CACHE.clear()
    _ABT_V_REARRANGED_CACHE.clear()
    _ABT_FOLD_CACHE.clear()
    _KVQ_SCALE_STASH.clear()
    # MOE_SKIP_PADS (VLLM_NEURON_MEGA_MOE_SKIP_PADS=1, default off): keep vLLM's pad decode rows
    # (position 0) out of the MoE routing. Identical pad rows otherwise all route to the same ~4 experts
    # in every layer, so those experts' ranks run more MoE blocks and the EP combine waits for them.
    # Off: no instruction changes.
    _pad_keep = None
    if _os.environ.get("VLLM_NEURON_MEGA_MOE_SKIP_PADS", "") not in ("", "0"):
        _pad_keep = _moe_pad_keep_mask(pos_ids, rank_id, tp_size, B_attn, S_tkg)

    # ── MASK HOIST (tracer only, env-gated) ──────────────────────────────────
    # The prior causal/SWA attention mask is layer-invariant (depends only on
    # pos_ids/swa_start/block_len, not the block table). Instead of regenerating it
    # in-kernel every layer (gen_mask_tkg, once per FA-tile per layer), build ONE
    # full-attn mask + ONE SWA mask to HBM here via gen_mask_tkg_hbm, then pass the
    # matching pre-generated mask per layer with pos_ids=None so attention just LOADS
    # it. Full layers use the full block-table span (S_ctx); SWA layers use the
    # trimmed span (num_swa*block_len). Derive each mask layout with the same
    # is_qk_swapped predicate used by attention because the two prior lengths can
    # select different paths.
    _hoist_mask = bool(_os.environ.get("VLLM_NEURON_MEGA_HOIST_MASK"))
    # Packed fp8 KV: stacked K_cache is 6D [L, nb, kv, block_len//2, d, 2] vs the normal
    # 5D [L, nb, kv, block_len, d]. Derive the TRUE block_len (2x the stored dim when packed).
    _kv_packed = K_cache.ndim == 6
    _mask_full = None
    _mask_swa = None
    if _hoist_mask:
        _blk_len = K_cache.shape[3] * 2 if _kv_packed else K_cache.shape[3]
        _q_head = sink.shape[1]  # [L, q, 1] -> per-rank q heads
        _kv_heads = K_cache.shape[2]
        _d_head = K_cache.shape[-2] if _kv_packed else K_cache.shape[-1]
        _s_prior_full = active_blocks_table.shape[-1] * _blk_len
        _s_prior_swa = active_blocks_table_swa.shape[-1] * _blk_len
        _qk_swapped_full = is_qk_swapped(
            bs=B_attn,
            q_head=_q_head,
            d_head=_d_head,
            s_active=S_tkg,
            curr_sprior=_s_prior_full,
            lnc=nl.num_programs(0),
            p_max=nl.tile_size.pmax,
            block_len=_blk_len,
            is_2byte_kv=sizeinbytes(K_cache.dtype) == 2,
            fp8_packed=_kv_packed,
            fuse_rope=False,
            kv_heads=_kv_heads,
        )
        _qk_swapped_swa = is_qk_swapped(
            bs=B_attn,
            q_head=_q_head,
            d_head=_d_head,
            s_active=S_tkg,
            curr_sprior=_s_prior_swa,
            lnc=nl.num_programs(0),
            p_max=nl.tile_size.pmax,
            block_len=_blk_len,
            is_2byte_kv=sizeinbytes(K_cache.dtype) == 2,
            fp8_packed=_kv_packed,
            fuse_rope=False,
            kv_heads=_kv_heads,
        )
        _pos_full = pos_ids.reshape((1, B_attn * S_tkg))
        _pos_swa = pos_ids_swa.reshape((1, B_attn * S_tkg))
        # swa_start for the SWA mask is layer-invariant across sliding layers; take
        # any sliding layer's (they're all equal). Use layer 0 (sliding).
        _swa_start0 = swa_start_pos_ids[0].reshape((1, B_attn * S_tkg))
        # active_mask overlay: the small active-token mask the caller already passes.
        # Distinct name_prefix per call: gen_mask_tkg_hbm uses hardcoded op/buffer
        # names, so two calls in one NEFF collide ("duplicate instruction name")
        # without a prefix.
        _mask_full = gen_mask_tkg_hbm(
            _pos_full,
            B_attn,
            _q_head,
            S_tkg,
            _s_prior_full,
            start_pos_hbm=None,
            block_len=_blk_len,
            active_mask=attention_mask,
            transposed_out=_qk_swapped_full,
            name_prefix="megamask_full_",
        )
        _mask_swa = gen_mask_tkg_hbm(
            _pos_swa,
            B_attn,
            _q_head,
            S_tkg,
            _s_prior_swa,
            start_pos_hbm=_swa_start0,
            block_len=_blk_len,
            active_mask=attention_mask,
            transposed_out=_qk_swapped_swa,
            name_prefix="megamask_swa_",
        )

    # PROTOTYPE: prefetch the NEXT layer's QKV weight into SBUF during THIS layer, so the
    # W_qkv load overlaps this layer's MoE compute instead of stalling next layer's QKV
    # matmul. Emitted after _decode_layer_body(i) returns (i.e. after this layer's up/down
    # weight DMAs), so it never starves the critical MoE loads; the DMA-order JSON owns the
    # final placement. The next layer's qkv matmul pops the FIFO (qkv_tkg.py). Opt-in
    # (default OFF); last layer has no successor. See prefetch_wqkv_sb.
    _wqkv_prefetch = bool(_os.environ.get("VLLM_NEURON_MEGA_WQKV_PREFETCH"))
    # P5 (5.2): wqkv_prefetch is issued at the END of layer i for layer i+1, giving a measured
    # depth of 83.70 us for a 0.76 us transfer -- 82.95 us of SURPLUS. The 40,960 B buffer (x53)
    # therefore sits resident across layer i's MoE inside the gate band (0x32420-0x3DFE0), which is
    # the WAR source in 5.2. LATE mode defers the SAME call (same op name, so pins and order files
    # still bind) to the TOP of layer i+1, cutting residency to ~the transfer time.
    _wqkv_pf_late = _os.environ.get("VLLM_NEURON_MEGA_WQKV_PREFETCH_LATE") == "1"
    _wqkv_pf_pending = []
    # PROTOTYPE: prefetch the NEXT full-attn layer's first-FA-tile mask (and later KV) during the
    # preceding SWA layer's MoE. Full-attn layers share params, so we stash a running full layer's
    # (cfg, atp) and reuse it. Only meaningful with the hoisted (pre-generated) mask. Opt-in.
    _mask_prefetch = bool(_os.environ.get("VLLM_NEURON_MEGA_MASK_PREFETCH")) and _hoist_mask
    # CROSS-LAYER down-weight prefetch (VLLM_NEURON_MEGA_DOWN_W_XLAYER_PREFETCH=1, opt-in): at the
    # end of a FULL-attn layer's MoE (odd i), DMA the NEXT (sliding) layer's expert down weight into
    # SBUF and enqueue it; the sliding layer's _load_expert pops _DOWN_PREFETCH_FIFO instead of
    # issuing its own down_w_load. Net effect: the MoE section that precedes a full-attn layer has
    # no down-weight DMA, so its DMA time is left to the W_qkv / mask prefetches. Works with any
    # MOE_WEIGHTS_UPFRONT mode: a layer that finds a prefetched buffer in the FIFO pops it and
    # skips its own (up-front or deferred) down load; odd layers load their own as configured.
    _down_xpf = _os.environ.get("VLLM_NEURON_MEGA_DOWN_W_XLAYER_PREFETCH") == "1"
    # Pre-warm the FULL block table's index chain in layer 0 rather than layer 1, so it lands in a
    # block the DMA-order JSON can hoist within. Needs the pre-warm machinery it piggybacks on.
    _abt_prewarm_xlayer = (
        bool(_os.environ.get("VLLM_NEURON_MEGA_ABT_PREWARM_XLAYER"))
        and bool(_os.environ.get("VLLM_NEURON_MEGA_BLK_IDX_PREWARM"))
        and bool(_os.environ.get("VLLM_NEURON_MEGA_ABT_REUSE"))
    )
    if _down_xpf and _os.environ.get("VLLM_NEURON_MEGA_DOWN_PREFETCH"):
        raise ValueError("VLLM_NEURON_MEGA_DOWN_W_XLAYER_PREFETCH=1 conflicts with VLLM_NEURON_MEGA_DOWN_PREFETCH")
    x = x_shard
    for i in range(num_layers):
        # Real GPT-OSS: even layers slide (trimmed table + window-frame positions),
        # odd layers are full attention (full table + absolute positions). Selecting
        # the trimmed table for sliding layers is what makes them cheaper on device,
        # mirroring the production decode path.
        # P5: flush a deferred wqkv prefetch here, at the TOP of the consuming layer.
        while _wqkv_pf_pending:
            _pf_li, _pf_layer = _wqkv_pf_pending.pop(0)
            prefetch_wqkv_sb(W_qkv[_pf_li], name=f"wqkv_prefetch_L{_pf_layer}")
        _sliding = i % 2 == 0
        _abt = active_blocks_table_swa if _sliding else active_blocks_table
        _pos = pos_ids_swa if _sliding else pos_ids
        # Sliding layers write with the SWA-group index when provided, else the
        # shared kv_cache_update_idx (see the param docstring).
        _upd = kv_cache_update_idx_swa if (_sliding and kv_cache_update_idx_swa is not None) else kv_cache_update_idx
        # Pre-generated mask for this layer (None unless the hoist is on): sliding
        # layers get the SWA mask, full layers the full-attn mask.
        _pregen_mask = (_mask_swa if _sliding else _mask_full) if _hoist_mask else None
        # Per-tensor layer index: ``i`` if stacked per-layer (leading dim ==
        # num_layers), else ``0`` to reuse the single shared copy (leading dim ==
        # 1). Both operands are trace-time Python ints (static shape, scalar arg),
        # so each subscript is plain HBM integer-indexing (dim 0 removed) decided
        # during tracing -- NOT a runtime tensor branch and NOT a nested traced
        # call (the NKI tracer rejects both). Computed inline per tensor (no helper
        # fn, since the tracer forbids direct calls to inner functions).
        li_iln = i if input_layernorm_weight.shape[0] == num_layers else 0
        li_qkv = i if W_qkv.shape[0] == num_layers else 0
        li_bqkv = i if bias_qkv.shape[0] == num_layers else 0
        li_wout = i if W_out.shape[0] == num_layers else 0
        li_bout = i if bias_out.shape[0] == num_layers else 0
        li_sink = i if sink.shape[0] == num_layers else 0
        # KV cache axis: leading dim == num_layers -> per-layer (li=i, golden);
        # == 1 -> shared copy (li=0); else the HMA group_size==num_layers//2 stack
        # where SWA layer 2j and full layer 2j+1 share buffer j==i//2. Checked in
        # this order so a small num_layers can't misclassify.
        li_k = i if K_cache.shape[0] == num_layers else (0 if K_cache.shape[0] == 1 else i // 2)
        li_v = i if V_cache.shape[0] == num_layers else (0 if V_cache.shape[0] == 1 else i // 2)
        li_swa = i if swa_start_pos_ids.shape[0] == num_layers else 0
        li_paln = i if post_attn_layernorm_weight.shape[0] == num_layers else 0
        li_rw = i if router_weights.shape[0] == num_layers else 0
        li_rb = i if router_bias.shape[0] == num_layers else 0
        li_egu = i if expert_gate_up_weights.shape[0] == num_layers else 0
        li_edn = i if expert_down_weights.shape[0] == num_layers else 0
        li_egus = i if expert_gate_up_weights_scale.shape[0] == num_layers else 0
        li_edns = i if expert_down_weights_scale.shape[0] == num_layers else 0
        li_egub = i if expert_gate_up_bias.shape[0] == num_layers else 0
        li_edb = i if expert_down_bias.shape[0] == num_layers else 0
        # PROTOTYPE cross-layer prefetch: let this layer's attention snapshot its (cfg, atp) when
        # it is a FULL-attn layer (odd i), so the NEXT full layer's first-tile loads can be
        # prefetched with identical params. SWA layers (even i) do not stash.
        _ATTN_STASH_ACTIVE[0] = _mask_prefetch and (not _sliding)
        # CROSS-BLOCK ABT PRE-WARM (VLLM_NEURON_MEGA_ABT_PREWARM_XLAYER=1, opt-in): build the FULL
        # table's index chain during layer 0 instead of layer 1.
        #
        # Layer 1's chain (active_blk_table_load -> reshape_stt -> nc_transpose -> fold_major/u32
        # cast) is what gates its MM1 K gather-transposes. Because it is first emitted in layer 1, it
        # lands in a LATER BIR block than layer 0's MoE -- measured: the load is instruction 4 of its
        # block, and that block starts ~500 instructions after RS-1. order_constraints reorders only
        # within a single block, so a DMA-order JSON asking for the load ahead of L0_router_w_load
        # cannot be honoured; it saturates at the head of its own block. Warming the full geometry
        # here puts the chain in layer 0's block, where the JSON can place it before the MoE barrier.
        #
        # Only layer 0 needs it: the warm populates attention_tkg's identity-keyed caches, so every
        # later full layer hits. Guarded on both tables being distinct (they are: SWA is trimmed).
        _pw_extra_abt = None
        if (
            _abt_prewarm_xlayer
            and i == 0
            and active_blocks_table is not None
            and active_blocks_table_swa is not None
            and active_blocks_table is not active_blocks_table_swa
        ):
            _pw_extra_abt = active_blocks_table
        # MOE_ZHT: hand the MoE this layer's copy-table row and the own-expert stacks (module global)
        if eplb_table is not None and zht_on():
            kernel_assert(
                expert_gate_up_weights.shape[0] == num_layers and eplb_own_down_bias is not None,
                f"MOE_ZHT needs per-layer expert stacks ({expert_gate_up_weights.shape[0]} vs {num_layers} layers) "
                "and all eplb_own_* inputs",
            )
            _EPLB_CTX[0] = {
                "tab": eplb_table[i],
                "layer": i,
                "own": {
                    "gate_up_weights": eplb_own_gate_up_weights,
                    "gate_up_weights_scale": eplb_own_gate_up_weights_scale,
                    "gate_up_bias": eplb_own_gate_up_bias,
                    "down_weights": eplb_own_down_weights,
                    "down_weights_scale": eplb_own_down_weights_scale,
                    "down_bias": eplb_own_down_bias,
                },
            }
        # Positional call (NKI tracer rejects keyword args to nested functions);
        # order must match _decode_layer_body's signature.
        x = _decode_layer_body(
            x,
            input_layernorm_weight[li_iln],
            W_qkv[li_qkv],
            bias_qkv[li_bqkv],
            W_out[li_wout],
            bias_out[li_bout],
            cos,
            sin,
            sink[li_sink],
            K_cache[li_k],
            V_cache[li_v],
            _abt,
            attention_mask,
            _upd,
            _pos,
            swa_start_pos_ids[li_swa],
            post_attn_layernorm_weight[li_paln],
            router_weights[li_rw],
            router_bias[li_rb],
            expert_gate_up_weights[li_egu],
            expert_down_weights[li_edn],
            expert_gate_up_weights_scale[li_egus],
            expert_down_weights_scale[li_edns],
            expert_gate_up_bias[li_egub],
            expert_down_bias[li_edb],
            rank_id,
            tp_replica_group,
            ep_replica_group,
            tp_size,
            ep_size,
            B_attn,
            S_tkg,
            top_k,
            eps,
            hidden_actual,
            softmax_scale,
            gate_clamp_upper_limit,
            up_clamp_upper_limit,
            up_clamp_lower_limit,
            f"_L{i}",  # unique per-layer buffer-name suffix
            (i == num_layers - 1),  # is_last_layer: only the final layer spills to HBM
            _pregen_mask,  # hoisted mask (None unless VLLM_NEURON_MEGA_HOIST_MASK)
            k_scale,  # FP8 KV scales (layer-invariant; None unless FP8-KV on)
            v_scale,
            _kv_packed,  # packed fp8 K layout (6D stacked K_cache)
            (x_first_full if i == 0 else None),  # layer-0 pre-gathered input
            _pw_extra_abt,  # extra block table to pre-warm in THIS layer's block (see above)
            (dloc_token_counter_sb[:, i : i + 1] if dloc_token_counter_sb is not None else None),
            _pad_keep,  # MOE_SKIP_PADS mask (None unless VLLM_NEURON_MEGA_MOE_SKIP_PADS)
        )
        _EPLB_CTX[0] = None
        # Prefetch NEXT layer's W_qkv now (after this layer's up/down weight DMAs). The
        # next layer's QKV matmul pops the FIFO instead of alloc+DMA. Same per-tensor
        # leading-dim rule as the call above (shared copy -> index 0).
        # Cross-layer down-weight prefetch for the NEXT (sliding) layer, issued right after this
        # full-attn layer's own MoE weight DMAs and BEFORE the W_qkv prefetch (see _down_xpf).
        if _down_xpf and (not _sliding) and (i + 1 < num_layers):
            _li_edn_next = (i + 1) if expert_down_weights.shape[0] == num_layers else 0
            prefetch_down_weight_sb(
                weight=expert_down_weights[_li_edn_next],
                expert_idx=0,
                H=expert_down_weights.shape[-1],
                tile_I=nl.tile_size.pmax,
                n_I512_tiles=expert_down_weights.shape[-2],
                tile_offset=0,
                name=f"down_w_xpf_L{i + 1}",
            )
        if _wqkv_prefetch and (i + 1 < num_layers):
            _li_qkv_next = (i + 1) if W_qkv.shape[0] == num_layers else 0
            if _wqkv_pf_late:
                # Defer to the top of layer i+1 (same name => pins/order still bind).
                _wqkv_pf_pending.append((_li_qkv_next, i + 1))
            else:
                prefetch_wqkv_sb(W_qkv[_li_qkv_next], name=f"wqkv_prefetch_L{i + 1}")
        # Prefetch the NEXT layer's first-tile attention mask when it is a FULL-attn layer.
        # In the alternating schedule, layer i+1 is full iff i is even (sliding). Reuses the
        # (cfg, atp) stashed by the most recent full layer; no-ops until one has run (layer 1
        # loads its own). The consuming full layer pops _MASK_PREFETCH_FIFO in _load_mask.
        if _mask_prefetch and _sliding and (i + 1 < num_layers):
            _pf_mask = _mask_full  # full-attn layers use the full mask (parity: i+1 is full)
            if _pf_mask is not None:
                prefetch_attn_first_tile(_pf_mask, name_prefix=f"L{i + 1}", do_mask=True)
    # Clear the scope so it does not leak into the next kernel traced in the same process
    # (a leaked scope makes an unrelated kernel emit names and trip dma_name()'s duplicate guard).
    set_dma_name_scope(None)
    _dma_policy.finish_from_env()
    # KV UPDATE: each layer wrote its token's K/V in-place into K_cache[li_k]/V_cache[li_v]
    # (views of these input tensors), so the full input caches now hold all updates. Returning
    # them makes the compiler emit input<->output aliases (test passes *.must_alias_input), so
    # the golden can compare the post-update caches. Caches MUST be stacked per-layer here.
    if dloc_token_counter is not None:
        nisa.dma_copy(dst=dloc_token_counter, src=dloc_token_counter_sb, name="dloc_token_counter_store")
    if bool(_os.environ.get("VLLM_NEURON_MEGA_KV_UPDATE")):
        if dloc_token_counter is not None:
            return x, K_cache, V_cache, dloc_token_counter
        return x, K_cache, V_cache
    if dloc_token_counter is not None:
        return x, dloc_token_counter
    return x
