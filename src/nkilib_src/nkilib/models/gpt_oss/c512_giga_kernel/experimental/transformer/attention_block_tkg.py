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
Attention Block TKG Kernel

This kernel implements the attention block for token generation (TKG), fusing all stages in SBUF to avoid HBM round-trips.

It performs:
        +-------------------+   +-------------------+   +-------------------+   +-------------------+
        | Input X (HBM)     |-->|   RMSNorm X       |-->| QKV Projection    |-->|  Split QKV → Q,K  |-->
        | [B, S_tkg, H]     |   | (optional)        |   |                   |   |   (transpose)     |
        +-------------------+   +-------------------+   +-------------------+   +-------------------+

        +-------------------+   +-------------------+   +-------------------+   +-------------------+
    --> | RMSNorm Q/K       |-->|   RoPE Embedding  |-->| RMSNorm Q/K       |-->| Quantize K/V      |-->
        | (optional)        |   | (optional)        |   | (optional)        |   | to FP8 (optional) |
        +-------------------+   +-------------------+   +-------------------+   +-------------------+

        +-------------------+   +-----------------------+   +--------------------+   +-------------------+   +-------------------+
    --> | KVDP Input Gather |-->| Attention TKG         |-->| KVDP Output Gather |-->| KV-Cache Update   |-->| Output Projection |
        | (optional)        |   | (softmax(Q·Kᵀ/√d) @ V)|   | (optional)         |   | (optional)        |   | (optional)        |
        +-------------------+   +-----------------------+   +--------------------+   +-------------------+   +-------------------+

Features:
- Supports grouped-query attention (GQA) with a single key/value head
- LNC-2 sharding support
- KV data parallelism (KVDP) for multi-rank inference with sharded KV cache
- Operates with or without output projection
- Optimized for small batch_size * sequence length typical in decoding
- Optional FP8 KV cache quantization for memory-efficient inference
"""

import os as _os
from typing import Any, Dict, Optional, Tuple, Union

import nki
import nki.isa as nisa
import nki.language as nl

try:
    from nki.collectives import ReplicaGroup
except ImportError:
    ReplicaGroup = None  # not available in simulation runtime
from nki.isa.constants import oob_mode

from ...core.attention.attention_tkg import AttnTKGConfig, attention_tkg, prewarm_block_index_tables
from ...core.attention.attention_tkg_utils import (
    is_batch_sharded,
    is_fp8_e4m3,
    is_qk_swapped,
    resize_cache_block_len_for_attention_tkg_kernel,
)
from ...core.embeddings.rope import RoPE_sbuf
from ...core.output_projection.output_projection_tkg import output_projection_tkg
from ...core.qkv.qkv import qkv
from ...core.utils.allocator import SbufManager, create_auto_alloc_manager, sizeinbytes
from ...core.utils.common_types import DtypeMode, NormType, QKVOutputLayout, QuantizationType
from ...core.utils.dma_names import dma_name, inst_name
from ...core.utils.engine_pin import engine_pin_ref, ref_engine
from ...core.utils.kernel_assert import kernel_assert
from ...core.utils.kernel_helpers import (
    div_ceil,
    get_max_positive_value_for_dtype,
    get_verified_program_sharding_info,
    is_hbm_buffer,
    is_trn3_b1,
    resolve_fp8_e4m3_dtype,
    scratch_hbm,
)
from ...core.utils.logging import get_logger
from ...core.utils.rotation_matrix import build_rotation_matrix
from .attention_block_tkg_sharding import (
    CPCollectiveMode,
    KVDPCollectiveMode,
    _CP_attention_input_collectives,
    _CP_attention_output_collectives,
    _KVDP_attention_input_collectives,
    _KVDP_attention_output_collectives,
)

_ABT_FOLD_CACHE: dict = {}

# VLLM_NEURON_MEGA_KV_CONST_CACHE=1: the KV-scatter constants (a ones column and a zero column,
# 4 B/partition each) are layer-invariant; build them once per kernel instead of re-issuing the
# GpSimd iota in every layer. Each per-layer iota sits on the in-order GpSimd queue and carries a
# WAR on whatever last used its bytes (attention matmul operands), delaying the K/V gathers queued
# behind it. Bit-identical output. Cleared per kernel trace by the megakernel entry.
_KV_CONST_CACHE_ENABLED = _os.environ.get("VLLM_NEURON_MEGA_KV_CONST_CACHE") == "1"
_KV_CONST_CACHE: dict = {}
# KVQ_SCALE_ONCE (see _quantize_to_fp8): (name_tag, rows, scale shape) -> (loads so far, last loaded tile).
_KVQ_SCALE_STASH: dict = {}


def _kv_const_column(tile_rows: int, value: int, name: str) -> nl.NkiTensor:
    """(tile_rows, 1) uint32 column filled with `value` via iota; cached for the kernel when enabled."""
    key = (tile_rows, value)
    if _KV_CONST_CACHE_ENABLED and key in _KV_CONST_CACHE:
        return _KV_CONST_CACHE[key]
    t = nl.ndarray((tile_rows, 1), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.iota(t, [[0, 1]], offset=value, name=inst_name(name))
    if _KV_CONST_CACHE_ENABLED:
        _KV_CONST_CACHE[key] = t
    return t


# TODO(NKI-699): Refactor API to use configuration dataclasses for better clarity
# Note: Using keyword-only args (via *) to avoid breaking callers when adding/reordering
# parameters, and to improve readability given the large number of arguments.
@nki.jit
def attention_block_tkg(
    # -- input
    X: nl.NkiTensor,
    X_hidden_dim_actual: Optional[int],
    # -- rmsnorm X
    rmsnorm_X_enabled: bool,
    rmsnorm_X_eps: Optional[float],
    rmsnorm_X_gamma: Optional[nl.NkiTensor],
    # -- qkv projections
    W_qkv: nl.NkiTensor,
    bias_qkv: Optional[nl.NkiTensor],
    quantization_type_qkv: QuantizationType,
    weight_dequant_scale_qkv: Optional[nl.NkiTensor],
    input_dequant_scale_qkv: Optional[nl.NkiTensor],
    # -- Q/K processing: pre-RoPE RMSNorm
    rmsnorm_QK_pre_rope_enabled: bool,
    rmsnorm_QK_pre_rope_eps: float,
    rmsnorm_QK_pre_rope_W_Q: Optional[nl.NkiTensor],
    rmsnorm_QK_pre_rope_W_K: Optional[nl.NkiTensor],
    # -- Q/K processing: RoPE
    cos: Optional[nl.NkiTensor],
    sin: Optional[nl.NkiTensor],
    rope_contiguous_layout: bool,
    # -- Q/K processing: post-RoPE RMSNorm
    rmsnorm_QK_post_rope_enabled: bool,
    rmsnorm_QK_post_rope_eps: float,
    rmsnorm_QK_post_rope_W_Q: Optional[nl.NkiTensor],
    rmsnorm_QK_post_rope_W_K: Optional[nl.NkiTensor],
    # -- attention
    K_cache_transposed: bool,
    active_blocks_table: Optional[nl.NkiTensor],
    K_cache: nl.NkiTensor,
    V_cache: nl.NkiTensor,
    attention_mask: nl.NkiTensor,
    sink: Optional[nl.NkiTensor],
    # -- KV cache update
    update_cache: bool,
    kv_cache_update_idx: Optional[nl.NkiTensor],
    # -- output projection
    W_out: Optional[nl.NkiTensor],
    bias_out: Optional[nl.NkiTensor],
    quantization_type_out: QuantizationType,
    weight_dequant_scale_out: Optional[nl.NkiTensor],
    input_dequant_scale_out: Optional[nl.NkiTensor],
    transposed_out: bool,
    # -- output
    out_in_sb: bool,
    # -- transposed input
    transposed_in: bool = False,
    # -- optional params with defaults
    softmax_scale: Optional[float] = None,
    enable_fa_s_prior_tiling: bool = True,
    fp8_packed: bool = False,
    k_scale: Optional[nl.NkiTensor] = None,
    v_scale: Optional[nl.NkiTensor] = None,
    sbm: Optional[SbufManager] = None,
    skip_attention: bool = False,
    is_h_transposed_by_4: bool = False,
    KVDP: int = 1,
    KVDP_replica_group: Optional[ReplicaGroup] = None,
    KVDP_collective_mode: Optional[KVDPCollectiveMode] = None,
    KVDP_rank: Optional[nl.NkiTensor] = None,
    pos_ids: Optional[nl.NkiTensor] = None,
    swa_start_pos_ids: Optional[nl.NkiTensor] = None,
    S_ctx: Optional[int] = None,
    max_context_len: Optional[nl.NkiTensor] = None,
    dtype_mode: DtypeMode = DtypeMode.NON_OCP,
    # -- Context parallelism (KV cache sharded on sequence dimension)
    CP: int = 1,
    CP_replica_group: Optional[ReplicaGroup] = None,
    CP_collective_mode: Optional[CPCollectiveMode] = None,
    # Extra block table to pre-warm alongside ``active_blocks_table``, for a geometry this layer does
    # NOT itself use. The mega decode alternates SWA (even) / full (odd) attention, so the full
    # table's index chain is first built in layer 1 -- a LATER BIR block than layer 0's MoE. Since
    # order_constraints reorders only within one block (its topo sort walks a single BB_ and skips
    # predecessors whose getParent() differs), no DMA-order JSON entry can pull that chain back
    # across the boundary into layer 0. Passing the full table here on a sliding layer emits the
    # chain in THIS layer's block instead, where the JSON can then place it. Same flags as the
    # primary pre-warm; ignored without them.
    prewarm_extra_blk_table: Optional[nl.NkiTensor] = None,
):
    """
    Fused Attention Block for Token Generation (TKG).

    Performs end-to-end attention block computation optimized for autoregressive
    decoding with all stages fused in SBUF to avoid HBM round-trips. Intended for
    small batch sizes (B ≤ 16) and short sequence lengths (S_tkg ≤ 8) typical in
    token generation workloads.

    Dimensions:
        B: Batch size (≤ 16 recommended)
        B_attn: Batch size for attention = B/KVDP when KV data parallelism enabled, otherwise B
        S_tkg: Number of new tokens to generate (≤ 8 required)
        S_ctx: KV cache sequence length in current bucket
        S_max_ctx: Maximum KV cache capacity of current bucket
        H: Hidden dimension (must be multiple of 128)
        d_head: Head dimension (must be even)
        q_heads: Number of query heads
        kv_heads: Number of key/value heads
        q_heads_attn: Number of Q heads attention sees per rank = q_heads * KVDP (= kv_heads * q_per_group)
        q_per_group: Q heads per KV head = q_heads_attn / kv_heads
        num_blocks: Number of blocks in block KV cache
        block_len: Block length for block KV cache

    Args:
        X (nl.NkiTensor): Input hidden states
            Shape:
                [B, S_tkg, H]                                       when in HBM (default)
                [H0=pmax, BxS, H1] where H1=lnc x (H//lnc//pmax)  when in SBUF
                [H0=pmax, n_prgs, H1_shard, BxS]                    when transposed_in=True (HBM)

            When in SBUF, the layout is obtained by rearranging HBM data:
                HBM: (BxS, lnc, H0, H1//lnc) -> SBUF: (H0, BxS, (lnc, H1//lnc))
            This interleaves H1//lnc values from each lnc chunk along the H dimension,
            matching qkv_tkg() kernel's expected SBUF input format.

            When transposed_in=True, X is in the transposed HBM layout produced by
            transposed_out from a preceding layer. The kernel loads only the per-NC
            shard (contiguous DMA), permutes to [H0, BxS, H1_shard] in SBUF, applies
            shard_on_h RMSNorm if enabled, and passes the result to QKV.
        X_hidden_dim_actual (Optional[int]): Actual hidden dim if X is padded

        rmsnorm_X_enabled (bool): Apply RMSNorm to X before QKV projection
        rmsnorm_X_eps (Optional[float]): RMSNorm epsilon (default 1e-3)
        rmsnorm_X_gamma (Optional[nl.NkiTensor]): [1, H] @ HBM, RMSNorm weights

        W_qkv (nl.NkiTensor): [H, d_head*(q_heads + 2*kv_heads)] @ HBM, QKV projection weights.
            Packs Q (q_heads heads), K (kv_heads heads), V (kv_heads heads) per token.
        bias_qkv (Optional[nl.NkiTensor]): [1, d_head*(q_heads + 2*kv_heads)] @ HBM, QKV bias.
        quantization_type_qkv (QuantizationType): Type of quantization for QKV projection (NONE, STATIC, ROW).
        weight_dequant_scale_qkv (Optional[nl.NkiTensor]): Weight dequantization scale for QKV projection.
            Shape: [PMAX, 3] @ HBM when quantization_type_qkv is STATIC.
            Shape: [PMAX, I] @ HBM when quantization_type_qkv is ROW.
        input_dequant_scale_qkv (Optional[nl.NkiTensor]): Input dequantization scale for QKV projection.
            Shape: [PMAX, 1] @ HBM when quantization_type_qkv is STATIC.

        rmsnorm_QK_pre_rope_enabled (bool): Apply RMSNorm to Q/K before RoPE
        rmsnorm_QK_pre_rope_eps (float): Pre-RoPE RMSNorm epsilon
        rmsnorm_QK_pre_rope_W_Q (Optional[nl.NkiTensor]): [1, d_head] @ HBM, Pre-RoPE Q gamma weights
        rmsnorm_QK_pre_rope_W_K (Optional[nl.NkiTensor]): [1, d_head] @ HBM, Pre-RoPE K gamma weights
        cos (Optional[nl.NkiTensor]): [d_head//2, B, S_tkg] @ HBM, RoPE cosine embeddings (None = skip RoPE)
        sin (Optional[nl.NkiTensor]): [d_head//2, B, S_tkg] @ HBM, RoPE sine embeddings (None = skip RoPE)
        rope_contiguous_layout (bool): True for contiguous halves, False for interleaved
        rmsnorm_QK_post_rope_enabled (bool): Apply RMSNorm to Q/K after RoPE
        rmsnorm_QK_post_rope_eps (float): Post-RoPE RMSNorm epsilon
        rmsnorm_QK_post_rope_W_Q (Optional[nl.NkiTensor]): [1, d_head] @ HBM, Post-RoPE Q weights
        rmsnorm_QK_post_rope_W_K (Optional[nl.NkiTensor]): [1, d_head] @ HBM, Post-RoPE K weights

        K_cache_transposed (bool): Whether K cache is stored transposed in HBM.
            If True: K cache is [B, d_head, S_max_ctx]. If False: K cache is [B, S_max_ctx, d_head].
            Must be False for block KV cache.
        active_blocks_table (Optional[nl.NkiTensor]): @ HBM, Block indices for block KV cache.
            kv_heads == 1: [B, num_blocks].
            kv_heads >  1: [B, kv_heads, num_blocks] (per-head block tables; each (batch, head)
                           pair owns its own slot range so writes never collide).
            Block indices must use ``num_blocks * kv_heads`` addressing.
        K_cache (nl.NkiTensor): Key cache @ HBM.
            Flat KV: [B, kv_heads, d_head, S_max_ctx] if K_cache_transposed else [B, kv_heads, S_max_ctx, d_head].
            Block KV:
                kv_heads == 1: [num_blocks, block_len, d_head] or [num_blocks, 1, block_len, d_head].
                kv_heads >  1: [num_blocks, kv_heads, block_len, d_head].
            Block KV with fp8_packed:
                kv_heads == 1: [num_blocks, block_len // 2, d_head, 2] or [num_blocks, 1, block_len // 2, d_head, 2].
                kv_heads >  1: [num_blocks, kv_heads, block_len // 2, d_head, 2].
        V_cache (nl.NkiTensor): Value cache @ HBM.
            Flat KV: [B, kv_heads, S_max_ctx, d_head].
            Block KV:
                kv_heads == 1: [num_blocks, block_len, d_head] or [num_blocks, 1, block_len, d_head].
                kv_heads >  1: [num_blocks, kv_heads, block_len, d_head].
        attention_mask (nl.NkiTensor): Attention mask @ HBM.
            When pos_ids is provided: [S_tkg, B, q_heads_attn, S_tkg], active-only portion of the mask
            (the prior mask is generated in-kernel; layout is the same for swap and default).
            When pos_ids is None (full pre-generated mask): the layout MUST match the QK-swap decision.
            Determine it with is_qk_swapped(...) first (see attention_tkg / attention_tkg_utils for the
            full mask-shape guidance), then supply the matching layout:
              - default (K-stationary): [S_ctx, B, q_heads_attn, S_tkg]
              - QK-swap (Q-stationary): [B, q_heads_attn, S_tkg, S_ctx]
            gen_mask_tkg_hbm produces the correct layout when given the same transposed_out flag.
        sink (Optional[nl.NkiTensor]): [q_heads_attn, 1] @ HBM, one value per attention (Q) head.
            ``q_heads_attn = q_heads * KVDP`` (= ``kv_heads * q_per_group``).
        softmax_scale (Optional[float]): Scaling factor for attention scores. If None, defaults to (1/√D) / k_scale.
            When using FP8 KV cache (k_scale/v_scale provided) and softmax_scale is None, the kernel automatically
            divides by k_scale to dequantize the KV cache values in the QK matmul, effectively setting
            ``softmax_scale = (1/√D) / k_scale``. When softmax_scale is explicitly provided, the caller is
            responsible for incorporating k_scale (e.g., ``softmax_scale = scaling / k_scale``).
        enable_fa_s_prior_tiling: bool: Whether to enable flash attention (FA) for attention computation.
            When enabled, the attention computation is tiled along the context (s_prior) to reduce peak memory usage.
        fp8_packed (bool): When True with block KV, K_cache is fp8 [num_blocks, block_len // 2, d_head, 2]
            where the last dimension packs two consecutive sequence positions. Enables DMA transpose
            for FP8 block KV, avoiding the slower PE transpose fallback.

        k_scale (Optional[nl.NkiTensor]): Scale for K quantization to FP8. Shape (PMAX, 1) or (1, 1) @ HBM.
            Must contain a single scalar value (replicated or scalar). When provided with v_scale,
            enables FP8 KV cache quantization. Supported dtypes: float32, float16, bfloat16.
        v_scale (Optional[nl.NkiTensor]): Scale for V quantization to FP8. Shape (PMAX, 1) or (1, 1) @ HBM.
            Must contain a single scalar value (replicated or scalar). When provided with k_scale,
            enables FP8 KV cache quantization. Supported dtypes: float32, float16, bfloat16.

        update_cache (bool): Update KV cache with new tokens
        kv_cache_update_idx (Optional[nl.NkiTensor]): Cache write positions (uint32_max = skip).
            Flat KV: [B, 1] — the shared start position; consecutive tokens are assumed.
            Block KV: per-token physical slots.
                kv_heads == 1: [B, S_tkg].
                kv_heads >  1: [B, kv_heads, S_tkg].
            IMPORTANT: When update_cache=True, kv_cache_update_idx values must NOT overlap with
            the prior cache read range (as determined by mask) used by attention. Overlapping
            read/write positions can cause a data race between cores in the current implementation.

        W_out (Optional[nl.NkiTensor]): [q_heads*d_head, H] @ HBM, Output projection weights.
            When using FP8 KV cache (k_scale/v_scale provided), the attention output has
            magnitude scaled by v_scale. The caller must absorb v_scale into W_out or its
            dequant scale to compensate: ``W_out = W_out_original / v_scale`` (for NONE
            quantization) or ``weight_dequant_scale_out = scale / v_scale`` (for ROW/STATIC).
        bias_out (Optional[nl.NkiTensor]): [1, H] @ HBM, Output projection bias
        quantization_type_out (QuantizationType): Type of quantization for output projection (NONE, STATIC, ROW).
        weight_dequant_scale_out (Optional[nl.NkiTensor]): Weight dequantization scale for output projection.
            Shape: [PMAX, 1] @ HBM when quantization_type_out is STATIC.
            Shape: [PMAX, H] @ HBM when quantization_type_out is ROW.
            When using FP8 KV cache, this scale should incorporate v_scale (see W_out above).
        input_dequant_scale_out (Optional[nl.NkiTensor]): Input dequantization scale for output projection.
            Shape: [PMAX, 1] @ HBM when quantization_type_out is STATIC.
        transposed_out (bool): Transpose output layout (requires W_out)
        out_in_sb (bool): Return output in SBUF instead of HBM
        transposed_in (bool): When True, X is in transposed HBM layout
            [H0=pmax, n_prgs, H1_shard, BxS] from a preceding layer's transposed_out.
            (Note that using [H0, n_prgs, BxS, H1_shard] instead would require an extra tensor_copy upstream
            so all-in-all it doesn't save us from doing the equivalent in attention.)
            Requires B*S_tkg <= pmax (small batch path). Default: False.
        sbm (Optional[SbufManager]): SBUF memory manager (otherwise auto-allocated)
        skip_attention (bool): Skip attention computation (for testing)
        is_h_transposed_by_4 (bool): Whether input X and RMSNorm gamma have been pre-shuffled
            along the H dimension for MXFP quantization. Required to be True when
            quantization_type_qkv is MX, STATIC_MX, or ROW_MX. The pre-shuffle reorders
            [B, S, H//512, 128, 4] → [B, S, 4, H//512, 128] so the data matches the layout
            expected by the hardware quantize_mx instruction. Default: False.
        KVDP (int): KV cache data parallelism degree - number of ranks that shard the KV cache
            across the batch dimension (1 = disabled). Each rank processes B/KVDP batches.
        KVDP_replica_group (Optional[ReplicaGroup]): Replica group for collective ops
        KVDP_rank (Optional[nl.NkiTensor]): [1] @ HBM, uint32. This rank's position within
            its KVDP replica group (0 to KVDP-1). Used for batch/head slicing.
            Required when KVDP > 1.
            TODO: replace with get_rank_id_in_replica_group() when available (see NKI-1964).

        pos_ids (Optional[nl.NkiTensor]): [B, S_tkg] @ HBM, Absolute sequence position of each
            active token. When provided, the kernel generates the prior causal mask on-chip
            (attending to KV positions < pos_id) instead of loading a full pre-generated mask
            from HBM. In this mode, attention_mask carries only the active portion.
        swa_start_pos_ids (Optional[nl.NkiTensor]): [B, S_tkg] @ HBM, Per-query SWA window start positions.
            When provided together with pos_ids, generates a banded sliding window attention mask
            where each token attends to positions in [start_pos, pos_id). When None, standard
            causal attention mask is generated (token attends to all positions < pos_id).

        S_ctx (Optional[int]): Explicit context length for flat KV with pos_ids. Required when
            pos_ids is provided and block KV is not used, since S_ctx cannot be derived from
            the attention mask. Must be None otherwise.

        max_context_len (Optional[nl.NkiTensor]): [1] @ HBM, int32 scalar for dynamic FA early exit.
            When provided, the FA loop exits early after processing ceil(max_context_len / tile_size)
            tiles. Requires block KV cache and pos_ids.

        dtype_mode (DtypeMode): Quantization dtype policy forwarded to all
            FP8-aware subkernels and to the FP8 KV cache when ``K_cache`` /
            ``V_cache`` are allocated with the opaque ``"float8e4"`` sentinel.
            Concrete dtypes are honored as-is.
            - ``DtypeMode.NON_OCP`` (default): ``nl.float8_e4m3`` (max=240).
            - ``DtypeMode.OCP``: ``nl.float8_e4m3fn`` (max=448). TRN3 only.
            - ``DtypeMode.AUTO``: ``nl.float8_e4m3fn`` on TRN3, else ``nl.float8_e4m3``.

        CP (int): Context parallelism degree - number of ranks that shard the KV cache
            along the sequence (context) dimension (1 = disabled). Each rank holds an
            S_ctx/CP slice of the prior KV cache and runs local flash attention; the
            distributed softmax results are combined across ranks by the CP collectives.
        CP_replica_group (Optional[ReplicaGroup]): Replica group for CP collective ops.
            Required when CP > 1.
        CP_collective_mode (Optional[CPCollectiveMode]): Collective mode for CP output
            redistribution (ALL_TO_ALL or REDUCE_SCATTER). Defaults to ALL_TO_ALL when None.

    KV Data Parallelism (KVDP > 1):
        KV-DP partitions the KV cache across ranks along the batch dimension. Each rank holds
        B/KVDP batches of the KV cache. Before attention: all_gather Q heads, slice Q/K/V batch.
        After attention: all_gather output batch, slice heads.

        When KV data parallelism is enabled, input/output shapes change:
        - B_attn = B / KVDP (batches per rank for attention)
        - q_heads_attn = q_heads * KVDP (query heads per rank after gather)

        Input shape changes:
        - K_cache, V_cache: [B_attn, ...] instead of [B, ...]
        - attention_mask: [S_ctx, B_attn, q_heads_attn, S_tkg]
        - pos_ids: [B_attn, S_tkg] instead of [B, S_tkg]
        - swa_start_pos_ids: [B_attn, S_tkg] instead of [B, S_tkg]
        - kv_cache_update_idx: [B_attn, 1] (caller must slice per rank)

        Output shape changes (when update_cache=False):
        - K_out:
            kv_heads == 1: [d_head, B_attn, S_tkg]
            kv_heads >  1: [d_head, B_attn, kv_heads, S_tkg]
        - V_out: [B_attn, kv_heads, S_tkg, d_head]

    Context Parallelism (CP > 1):
        CP partitions the prior KV cache across ranks along the sequence (context) dimension.
        Each rank holds an S_ctx/CP slice and runs local flash attention, returning unnormalized
        output plus per-rank softmax stats (running max/sum). Before attention: all_gather Q heads
        (q_heads -> q_heads*CP, no K/V slicing since each rank owns its context shard). After
        attention: distributed-softmax correction + reduce_scatter/all_to_all to combine the
        partial results and slice heads back down (q_heads*CP -> q_heads). The KV cache update
        uses oob_mode.skip so only the owning rank writes new tokens.

        CP composes with KVDP: head reduction is q_heads*KVDP*CP -> q_heads*KVDP (CP reduce)
        -> q_heads (KVDP reduce). Combined KVDP+CP works with either KVDP collective mode.

    Returns:
        out (nl.NkiTensor): Output tensor with shape depending on projection and output location:
            - Without projection (W_out=None):
                - out_in_sb=False: [B, q_heads, d_head, S_tkg] @ HBM
                - out_in_sb=True: [d_head, B*q_heads*S_tkg] @ SBUF
            - With projection (W_out provided):
                - transposed_out=False, out_in_sb=False: [B*S_tkg, H] @ HBM
                - transposed_out=False, out_in_sb=True: [B*S_tkg, H//lnc] @ SBUF
                - transposed_out=True, out_in_sb=False: [128, lnc, H//lnc//128, B*S_tkg] @ HBM
                - transposed_out=True, out_in_sb=True: [128, H//lnc//128, B*S_tkg] @ SBUF
        K_out (nl.NkiTensor):
            - If update_cache=True: Updated K cache (shape matches K_cache input)
            - If update_cache=False: New K tokens @ HBM with shape:
                kv_heads == 1: [d_head, B_attn, S_tkg]
                kv_heads >  1: [d_head, B_attn, kv_heads, S_tkg]
        V_out (nl.NkiTensor):
            - If update_cache=True: Updated V cache (shape matches V_cache input)
            - If update_cache=False: New V tokens [B_attn, kv_heads, S_tkg, d_head] @ HBM

    Notes:
        - Requires NeuronCore v3+
        - d_head must be even
        - H must be multiple of pmax
        - Supports grouped-query attention (GQA) with kv_heads >= 1
        - LNC-2 sharding support for KV cache updates

    Pseudocode:
        # Stage 1: QKV Projection
        if rmsnorm_X_enabled:
            X_norm = rms_norm(X, rmsnorm_X_gamma, rmsnorm_X_eps)
        QKV = matmul(X_norm, W_qkv) + bias_qkv

        # Stage 2: Q/K Processing
        Q, K = split_and_transpose(QKV)
        if rmsnorm_QK_pre_rope_enabled:
            Q = rms_norm(Q, rmsnorm_QK_pre_rope_W_Q)
            K = rms_norm(K, rmsnorm_QK_pre_rope_W_K)
        if cos != None and sin != None:
            Q, K = rope(Q, cos, sin), rope(K, cos, sin)
        if rmsnorm_QK_post_rope_enabled:
            Q = rms_norm(Q, rmsnorm_QK_post_rope_W_Q)
            K = rms_norm(K, rmsnorm_QK_post_rope_W_K)
        V = extract_V(QKV)

        # Stage 3: Attention
        Q_scaled = Q / sqrt(d_head)
        attn_out = attention_tkg(Q_scaled, K, V, K_cache, V_cache, attention_mask)

        # Stage 4: KV Cache Update
        if update_cache:
            update_kv_cache(K_cache, V_cache, K, V, kv_cache_update_idx)
            K_out, V_out = K_cache, V_cache  # Return updated caches
        else:
            K_out, V_out = K, V  # Return new tokens

        # Stage 5: Output Projection
        if W_out is not None:
            output = matmul(attn_out, W_out) + bias_out
        else:
            output = attn_out

        return output, K_out, V_out
    """

    # ========== Validation and Setup ==========
    config = _validate_and_extract_config(
        X,
        W_qkv,
        K_cache,
        V_cache,
        attention_mask,
        cos,
        sin,
        rmsnorm_X_gamma,
        K_cache_transposed,
        active_blocks_table,
        W_out,
        k_scale,
        v_scale,
        KVDP,
        KVDP_replica_group,
        KVDP_rank,
        out_in_sb,
        skip_attention,
        transposed_in,
        pos_ids,
        swa_start_pos_ids,
        S_ctx,
        fp8_packed,
        quantization_type_qkv,
        is_h_transposed_by_4,
        dtype_mode,
        CP,
    )

    B, S_tkg = config['B'], config['S_tkg']
    if not transposed_in and B * S_tkg <= nl.tile_size.pmax:
        print(
            f"WARNING: B*S_tkg={B * S_tkg} <= {nl.tile_size.pmax} and transposed_in=False. "
            f"Consider enabling transposed_in=True for zero-conversion inter-layer data flow."
        )
    d_head, q_heads = config['d_head'], config['q_heads']
    S_ctx, S_max_ctx = config['S_ctx'], config['S_max_ctx']
    is_block_kv, blk_len = config['is_block_kv'], config['blk_len']
    cache_had_head_dim = config['cache_had_head_dim']
    do_out_proj = config['do_out_proj']
    K_cache, V_cache = config['K_cache'], config['V_cache']
    kv_quant = config['kv_quant']
    kv_quant_dtype = config['kv_quant_dtype']
    B, B_attn, q_heads_attn = config['B'], config['B_attn'], config['q_heads_attn']
    is_KVDP = config['is_KVDP']
    use_pos_id = config['use_pos_id']
    transposed_mask = config['transposed_mask']
    n_bxs_tiles = config['n_bxs_tiles']
    bxs_tile = config['bxs_tile']
    kv_heads = config['kv_heads']
    is_CP = config['is_CP']
    if is_CP:
        kernel_assert(CP_replica_group is not None, "CP_replica_group is required when CP > 1")
    I = d_head * (q_heads + 2 * kv_heads)

    # d_head > pmax: in-kernel output projection is not supported (output_projection_tkg requires
    # D <= 128). Callers must pass W_out=None and apply the output projection externally, consuming
    # the returned per-head attention output [B, q_heads, d_head, S]. Attention/QKV/KV for d>128 are
    # supported (see _process_head_group's n_d_tiles > 1 path).
    kernel_assert(
        not do_out_proj or d_head <= nl.tile_size.pmax,
        f"In-kernel output projection (W_out != None) is not supported for d_head > {nl.tile_size.pmax} "
        f"(got d_head={d_head}); pass W_out=None and project externally.",
    )
    # d_head > pmax: the in-kernel block-KV cache update transposes K over the D dim
    # (_update_block_cache_vectorized), which requires D <= 128. Callers must pass update_cache=False
    # and scatter the returned new K/V into the cache externally.
    kernel_assert(
        not update_cache or d_head <= nl.tile_size.pmax,
        f"In-kernel KV cache update (update_cache=True) is not supported for d_head > {nl.tile_size.pmax} "
        f"(got d_head={d_head}); pass update_cache=False and update the cache externally.",
    )

    sbm = sbm if sbm != None else create_auto_alloc_manager(logger=get_logger("attn-block-tkg"))
    sbm.open_scope(name="attn-blk-tkg-scope")

    dynamic_KVDP_rank_sb = None
    if is_KVDP:
        dynamic_KVDP_rank_sb = nl.ndarray(
            (1, 1), dtype=KVDP_rank.dtype, buffer=nl.sbuf, name=sbm.get_name_prefix() + "dynamic_KVDP_rank_sb"
        )
        nisa.dma_copy(dynamic_KVDP_rank_sb, KVDP_rank, name=dma_name(f"{sbm.get_name_prefix()}kvdp_rank_load"))

    # ========== QKV Projection ==========
    # Input:  X [B, S_tkg, H] @ HBM
    # Output: QKV [B*S_tkg, I] @ SBUF (small batch, non-MX) or HBM (large batch or MX)
    # where I = d_head * (q_heads + 2)
    # qkv() routes to qkv_tkg (SBUF output) or qkv_cte (HBM output) based on B*S_tkg
    # ---- PROTOTYPE: build the active-block table BEFORE the QKV projection -------------------
    # The table's reshape/transpose/spread chain is a pure function of the HBM table's contents and
    # the tile geometry, but its only call site is inside attention_tkg's FA-tile loop -- downstream
    # of QKV. Under auto allocation that emission order is what pins it: its `abt_transpose` and
    # QKV's `k_t0_tp_h0` are both nc_transpose into PSUM, the allocator hands them the same bank,
    # and the resulting anti-dependence makes the order unbreakable afterwards. A DMA-order JSON
    # that asks for the K gather earlier therefore fails with
    #   order_constraints: dependency cycle, cannot satisfy requested order ... CYCLE (length 10)
    # Emitting the chain here instead lets the allocator see its live range first.
    #
    # This only populates attention_tkg's identity-keyed caches; the per-layer call sites are
    # unchanged and simply hit. It requires ABT_REUSE (there is no cache to populate otherwise) and
    # asserts loudly on a key mismatch rather than silently leaving the rebuild in place.
    if (
        _os.environ.get("VLLM_NEURON_MEGA_BLK_IDX_PREWARM")
        and _os.environ.get("VLLM_NEURON_MEGA_ABT_REUSE")
        and is_block_kv
        and active_blocks_table is not None
    ):
        _pw_B_folded = B_attn * kv_heads
        # This layer's own table first, then any extra geometry we are warming on its behalf. Order
        # matters: the primary must win the cache so this layer's own lookup is the one that hits
        # without a rebuild.
        _pw_tables = [active_blocks_table]
        if prewarm_extra_blk_table is not None and prewarm_extra_blk_table is not active_blocks_table:
            _pw_tables.append(prewarm_extra_blk_table)
        for _pw_src in _pw_tables:
            # Go through _ABT_FOLD_CACHE with the same key the per-layer path uses, so the object it
            # retrieves later is identical -- attention_tkg's cache key starts with id(table).
            _pw_fold_key = (id(_pw_src), _pw_B_folded, _pw_src.shape[-1])
            _pw_table = _ABT_FOLD_CACHE.get(_pw_fold_key)
            if _pw_table is None:
                _pw_table = _pw_src.reshape((_pw_B_folded, _pw_src.shape[-1]))
                _ABT_FOLD_CACHE[_pw_fold_key] = _pw_table
            # For block KV the prior length is a pure function of the table width (see
            # _validate_and_extract_config: S_ctx = S_max_ctx = num_active_blocks * blk_len), so the
            # extra table's geometry is DERIVED, never hand-rolled. attention_tkg's reuse key is not
            # forgiving: a mismatch here makes the real call miss and trips its kernel_assert.
            _pw_sprior = S_ctx if _pw_src is active_blocks_table else _pw_src.shape[-1] * blk_len
            _pw_full_sprior = S_max_ctx if _pw_src is active_blocks_table else _pw_sprior
            # The emitted names are f"{sbm.get_name_prefix()}abt_..._fa{i}_bt{j}_b{k}". Both warms
            # run in THIS layer's scope and both start at fa0/bt0/b0, so without a distinct prefix
            # the second one collides:
            #   [NCC_INKI016] duplicate DMA instruction name 'L0_attn_L0_abt_reshape_arange_fa0_bt0_b0'
            # Same fix the hoisted mask uses (gen_mask_tkg_hbm's megamask_full_ / megamask_swa_).
            # The prefix is also what the DMA-order JSON binds on, so it must be stable, not derived
            # from a loop counter that could shift.
            _pw_saved_prefix = sbm.get_name_prefix()
            if _pw_src is not active_blocks_table:
                sbm.set_name_prefix(f"{_pw_saved_prefix}xabt_")
            prewarm_block_index_tables(
                _pw_table,
                AttnTKGConfig(
                    bs=_pw_B_folded,
                    q_head=q_heads_attn // kv_heads,
                    s_active=S_tkg,
                    curr_sprior=_pw_sprior,
                    full_sprior=_pw_full_sprior,
                    d_head=d_head,
                    block_len=blk_len,
                    tp_k_prior=not K_cache_transposed,
                    strided_mm1=not is_block_kv,
                    use_pos_id=use_pos_id,
                    fuse_rope=False,
                    use_gpsimd_sb2sb=True,
                    qk_in_sb=True,
                    k_out_in_sb=False,
                    out_in_sb=(do_out_proj or out_in_sb or is_KVDP or is_CP) and (d_head <= nl.tile_size.pmax),
                    enable_fa_s_prior_tiling=enable_fa_s_prior_tiling,
                    fp8_packed=fp8_packed,
                    return_cp_softmax_stats=is_CP,
                ),
                sbm,
                # Block KV passes the caches through unreshaped (see the is_block_kv branch below).
                io_dtype=X.dtype,
                k_prior=K_cache,
                v_prior=V_cache,
                # fp8_packed asserts all four KV tensors are fp8, so k_active/v_active follow the
                # caches' dtype here, not X.dtype.
                k_active_dtype=K_cache.dtype,
                v_active_dtype=V_cache.dtype,
                dtype_mode=dtype_mode,
            )
            sbm.set_name_prefix(_pw_saved_prefix)

    # Packed Q/K RoPE (ported from c128, opt-in VLLM_NEURON_MEGA_PACKED_QK_ROPE=1): RoPE runs once on a
    # [2*d_head, ...] packed layout (K/V slot + four Q-head pairs) with one rotate-half matmul, and the
    # softmax scale (and 1/k_scale) is folded into the Q extraction, so the separate Q-scale pass is skipped.
    enable_rope = cos != None and sin != None
    use_packed_qk_rope = _use_packed_qk_rope(
        B=B,
        S_tkg=S_tkg,
        q_heads=q_heads,
        kv_heads=kv_heads,
        d_head=d_head,
        n_bxs_tiles=n_bxs_tiles,
        enable_rope=enable_rope,
        rope_contiguous_layout=rope_contiguous_layout,
        rmsnorm_pre_enabled=rmsnorm_QK_pre_rope_enabled,
        rmsnorm_post_enabled=rmsnorm_QK_post_rope_enabled,
    )
    fuse_packed_q_scale = use_packed_qk_rope and not skip_attention and not is_KVDP and not is_CP
    row_tile_q_for_attention = fuse_packed_q_scale and _can_attention_consume_row_tiled_q(
        qk_swapped=config['qk_swapped'],
        is_block_kv=is_block_kv,
        K_cache=K_cache,
        V_cache=V_cache,
        active_blocks_table=active_blocks_table,
        B_attn=B_attn,
        q_heads_attn=q_heads_attn,
        kv_heads=kv_heads,
        S_tkg=S_tkg,
        S_max_ctx=S_max_ctx,
        d_head=d_head,
        block_len=blk_len,
        fp8_packed=fp8_packed,
        kv_quant=kv_quant,
        enable_fa_s_prior_tiling=enable_fa_s_prior_tiling,
        sbm=sbm,
    )
    packed_q_scale = softmax_scale if softmax_scale != None else d_head ** (-0.5)
    packed_k_scale_sb = None
    packed_q_scale_sb = None
    if fuse_packed_q_scale and softmax_scale == None and kv_quant and k_scale != None:
        packed_k_scale_sb = nl.ndarray((d_head, 1), dtype=nl.float32, buffer=nl.sbuf)
        packed_q_scale_sb = nl.ndarray((d_head, 1), dtype=nl.float32, buffer=nl.sbuf)
        if k_scale.shape == (nl.tile_size.pmax, 1):
            nisa.dma_copy(
                packed_k_scale_sb,
                k_scale[0:d_head, 0:1],
                name=dma_name(f"{sbm.get_name_prefix()}packed_k_scale_load"),
            )
        else:
            nisa.dma_copy(
                packed_k_scale_sb,
                k_scale.broadcast(dim=0, size=d_head),
                name=dma_name(f"{sbm.get_name_prefix()}packed_k_scale_bcast_load"),
            )
        nisa.reciprocal(
            packed_q_scale_sb, packed_k_scale_sb, name=inst_name(f"{sbm.get_name_prefix()}packed_q_scale_recip")
        )
        nisa.tensor_scalar(
            packed_q_scale_sb,
            packed_q_scale_sb,
            nl.multiply,
            packed_q_scale,
            engine=nisa.scalar_engine,
            name=inst_name(f"{sbm.get_name_prefix()}packed_q_scale_mul"),
        )

    rmsnorm_X_eps = 1e-3 if rmsnorm_X_eps == None else rmsnorm_X_eps
    # MX quantization requires output on HBM (SBUF output not yet supported by qkv_tkg_mx_impl)
    output_in_sbuf = n_bxs_tiles == 1 and not quantization_type_qkv.is_mx()
    QKV_out = qkv(
        input=X,
        fused_qkv_weights=W_qkv,
        output_layout=QKVOutputLayout.BSD,
        bias=bias_qkv,
        fused_norm_type=NormType.RMS_NORM if rmsnorm_X_enabled else NormType.NO_NORM,
        gamma_norm_weights=rmsnorm_X_gamma,
        norm_eps=rmsnorm_X_eps,
        hidden_actual=X_hidden_dim_actual,
        quantization_type=quantization_type_qkv,
        qkv_w_scale=weight_dequant_scale_qkv,
        qkv_in_scale=input_dequant_scale_qkv,
        d_head=d_head,
        num_q_heads=q_heads,
        num_kv_heads=kv_heads,
        store_output_in_sbuf=output_in_sbuf,
        sbm=sbm,
        use_auto_allocation=True,
        transposed_in=transposed_in,
        is_h_dim_4h_transposed=is_h_transposed_by_4,
        dtype_mode=dtype_mode,
    )
    QKV_out = QKV_out.reshape((B * S_tkg, I))

    # ========== Q/K Processing + V extraction: Transpose + RMSNorm pre + RoPE + RMSNorm post, K/V quantization ==========
    # Handles tiling internally: for each tile, loads QKV from HBM → SBUF (large batch)
    # or uses QKV directly from SBUF (small batch), then processes Q/K/V per tile.
    # Input:  QKV_out [B*S_tkg, I] @ SBUF or HBM
    # Output: Q_tkg_sb [d_head, B*q_heads*S_tkg] @ SBUF, K_tkg_sb [d_head, B*S_tkg] @ SBUF,
    #         V_tkg_hbm [B, 1, S_tkg, d_head] @ HBM, V_tkg_sb [B*S_tkg, d_head] @ SBUF (small batch only)
    Q_tkg_sb, K_tkg_sb, V_tkg_hbm, V_tkg_sb = _QKV_processing(
        QKV=QKV_out,
        q_heads=q_heads,
        kv_heads=kv_heads,
        B=B,
        S_tkg=S_tkg,
        d_head=d_head,
        n_bxs_tiles=n_bxs_tiles,
        bxs_tile=bxs_tile,
        rmsnorm_pre_enabled=rmsnorm_QK_pre_rope_enabled,
        rmsnorm_pre_eps=rmsnorm_QK_pre_rope_eps,
        rmsnorm_pre_W_Q=rmsnorm_QK_pre_rope_W_Q,
        rmsnorm_pre_W_K=rmsnorm_QK_pre_rope_W_K,
        cos=cos,
        sin=sin,
        rope_contiguous_layout=rope_contiguous_layout,
        rmsnorm_post_enabled=rmsnorm_QK_post_rope_enabled,
        rmsnorm_post_eps=rmsnorm_QK_post_rope_eps,
        rmsnorm_post_W_Q=rmsnorm_QK_post_rope_W_Q,
        rmsnorm_post_W_K=rmsnorm_QK_post_rope_W_K,
        kv_quant=kv_quant,
        kv_quant_dtype=kv_quant_dtype,
        k_scale=k_scale,
        v_scale=v_scale,
        io_dtype=X.dtype,
        sbm=sbm,
        packed_q_scale=packed_q_scale if fuse_packed_q_scale else None,
        packed_k_scale_sb=packed_k_scale_sb,
        packed_q_scale_sb=packed_q_scale_sb,
        row_tile_q_for_attention=row_tile_q_for_attention,
    )

    # ========== KV Data Parallelism: Input Collectives ==========
    if is_KVDP:
        # Gather Q heads, slice Q/K/V batch
        #   B -> B_attn (B/KVDP)
        #   q_heads -> q_heads_attn (q_heads*KVDP)
        # Q: [d, B*q_heads*S] @ SBUF -> [d, B_attn*q_heads_attn*S] @ SBUF
        # K: [d, B*S] @ SBUF -> [d, B_attn*S] @ SBUF
        # V: [B, 1, S, d] @ HBM -> [B_attn, 1, S, d] @ HBM
        Q_tkg_sb, K_tkg_sb, V_tkg_hbm = _KVDP_attention_input_collectives(
            Q_tkg_sb,
            K_tkg_sb,
            V_tkg_hbm,
            q_heads,
            kv_heads,
            d_head,
            KVDP,
            B,
            B_attn,
            S_tkg,
            KVDP_replica_group,
            sbm,
            collective_mode=KVDP_collective_mode,
            dynamic_KVDP_rank_sb=dynamic_KVDP_rank_sb,
        )

    # ========== Context Parallelism: Input Collectives ==========
    if is_CP:
        # Gather Q heads across CP ranks (no K/V slicing — each rank has local s_prior/CP shard).
        # Consumes the post-KVDP Q layout, so use B_attn and the post-KVDP head count:
        #   q_heads*KVDP -> q_heads*KVDP*CP
        # Q: [d, B_attn*(q_heads*KVDP)*S] @ SBUF -> [d, B_attn*(q_heads*KVDP*CP)*S] @ SBUF
        cp_in_q_heads = q_heads * KVDP if is_KVDP else q_heads
        Q_tkg_sb = _CP_attention_input_collectives(
            Q_tkg_sb,
            cp_in_q_heads,
            d_head,
            CP,
            B_attn,
            S_tkg,
            CP_replica_group,
            sbm,
        )

    # ========== Attention Computation ==========
    # Input:  Q_tkg_sb [d_head, B_attn*q_heads_attn*S_tkg] @ SBUF
    #         K_tkg_sb [d_head, B_attn*S_tkg] @ SBUF
    #         V_tkg_hbm [B_attn, 1, S_tkg, d_head] @ HBM
    # Output: attn_out [d_head, B_attn*q_heads_attn*S_tkg] @ SBUF or [B_attn, q_heads_attn, d_head, S_tkg] @ HBM

    if skip_attention:
        attn_out = Q_tkg_sb
    else:
        # Scale Q by softmax_scale. When softmax_scale is not explicitly provided,
        # default to 1/sqrt(d_head). When using FP8 KV cache (k_scale provided)
        # without explicit softmax_scale, also divide by k_scale to dequantize
        # the KV cache values in the QK matmul.
        _softmax_scale = softmax_scale if softmax_scale != None else d_head ** (-0.5)
        if fuse_packed_q_scale:
            pass  # applied in _process_packed_qk_rope
        elif softmax_scale == None and kv_quant and k_scale != None:
            # Fuse 1/k_scale into the Q scaling to dequantize KV cache in QK matmul.
            # Load k_scale to SBUF, compute reciprocal, apply both scales in one instruction.
            _q_pdim = Q_tkg_sb.shape[0]
            _k_scale_sb = nl.ndarray(shape=(_q_pdim, 1), dtype=nl.float32, buffer=nl.sbuf)
            if k_scale.shape == (nl.tile_size.pmax, 1):
                nisa.dma_copy(
                    _k_scale_sb, k_scale[0:_q_pdim, 0:1], name=dma_name(f"{sbm.get_name_prefix()}softmax_k_scale_load")
                )
            else:
                nisa.dma_copy(
                    _k_scale_sb,
                    k_scale.broadcast(dim=0, size=_q_pdim),
                    name=dma_name(f"{sbm.get_name_prefix()}softmax_k_scale_bcast_load"),
                )
            nisa.reciprocal(_k_scale_sb, _k_scale_sb, name=inst_name(f"{sbm.get_name_prefix()}softmax_k_scale_recip"))
            nisa.tensor_scalar(
                dst=Q_tkg_sb,
                data=Q_tkg_sb,
                op0=nl.multiply,
                operand0=_softmax_scale,
                op1=nl.multiply,
                operand1=_k_scale_sb,
                name=inst_name(f"{sbm.get_name_prefix()}softmax_q_scale_deq"),
            )
        else:
            nisa.tensor_scalar(
                dst=Q_tkg_sb,
                data=Q_tkg_sb,
                op0=nl.multiply,
                operand0=_softmax_scale,
                name=inst_name(f"{sbm.get_name_prefix()}softmax_q_scale"),
            )

        # Fold kv_heads into the batch dimension for attention_tkg (which supports a single KV head).
        # Heads [h*q_per_group : (h+1)*q_per_group] belong to KV head h.
        q_per_group = q_heads_attn // kv_heads
        B_folded = B_attn * kv_heads

        # QK-swap partition banding: the swap mask arrives fully folded (see the shape check in
        # _validate_and_extract_config, which also computed the band factor exported in config).
        swap_band_factor = config['swap_band_factor']

        # Allocate attention output buffer
        allocate_attn_out_on_HBM = not do_out_proj and not out_in_sb and not is_KVDP and not is_CP
        if allocate_attn_out_on_HBM:
            attn_out = nl.ndarray(
                (B_folded, q_per_group, d_head, S_tkg),
                dtype=X.dtype,
                buffer=nl.shared_hbm,
                name=f"{sbm.get_name_prefix()}attn_v_active_hbm",
            )
        else:  # attn_out @ SBUF
            attn_out = sbm.alloc_stack((d_head, B_folded * q_per_group * S_tkg), dtype=X.dtype, buffer=nl.sbuf)

        # Prepare KV cache views for attention (fold kv_heads into batch)
        if is_block_kv:
            k_prior, v_prior = K_cache, V_cache
        else:
            k_shape = (B_folded, 1, d_head, S_max_ctx) if K_cache_transposed else (B_folded, 1, S_max_ctx, d_head)
            k_prior = K_cache.reshape(k_shape)
            v_prior = V_cache.reshape((B_folded, 1, S_max_ctx, d_head))

        # Q/K/V/mask reshapes. d>128: Q_tkg_sb/K_tkg_sb are already the tiled
        # [nl.tile_size.pmax, n_d_tiles*B*H*S] layout attention_tkg's native d>128 path expects; pass through.
        if d_head > nl.tile_size.pmax:
            Q_folded = Q_tkg_sb
            K_folded = K_tkg_sb
        else:
            Q_folded = Q_tkg_sb.reshape((Q_tkg_sb.shape[0], B_folded * q_per_group * S_tkg))
            K_folded = K_tkg_sb.reshape((d_head, B_folded * S_tkg))
        V_folded = V_tkg_hbm.reshape((B_folded, 1, S_tkg, d_head))
        # Swap consumes the mask bqh-major with s_prior last ([B, N, S, S_ctx]); default is s_prior-major
        # ([S_ctx, B, N, S]). attention_tkg's swap _load_mask reshapes from [.., full_s_active_bqh, S_ctx].
        if transposed_mask and swap_band_factor > 1:
            # Partition banding: mask is already the fully-folded banded HBM array
            # [bs_n_prgs * p_max, S_ctx // band_factor]; attention_tkg's banded _load_mask reshapes it to
            # [bs_n_prgs, p_max, banded_sprior]. Pass through unchanged.
            mask_folded = attention_mask
        elif transposed_mask:
            mask_folded = attention_mask.reshape((B_folded, q_per_group, S_tkg, attention_mask.shape[-1]))
        else:
            mask_folded = attention_mask.reshape((attention_mask.shape[0], B_folded, q_per_group, S_tkg))
        if is_block_kv and active_blocks_table is not None:
            # Memoize the fold view per (source table, shape) so the identity-keyed reuse of the
            # derived SBUF index tables downstream (attention_tkg._ABT_CACHE) can hit: a fresh
            # .reshape() object each layer would defeat it, even though the mega decode passes
            # only two distinct source tables across all 36 layers.
            # Gated: this cache is a module global that is NOT cleared between kernel traces, so
            # leaving it always-on leaks views across independent traces in the same process
            # (that regressed the golden gate to cosine 0.887). Only enable it alongside
            # attention_tkg's matching cache, which the same flag gates.
            if _os.environ.get("VLLM_NEURON_MEGA_ABT_REUSE"):
                _abt_fold_key = (id(active_blocks_table), B_folded, active_blocks_table.shape[-1])
                active_blocks_table_folded = _ABT_FOLD_CACHE.get(_abt_fold_key)
                if active_blocks_table_folded is None:
                    active_blocks_table_folded = active_blocks_table.reshape((B_folded, active_blocks_table.shape[-1]))
                    _ABT_FOLD_CACHE[_abt_fold_key] = active_blocks_table_folded
            else:
                active_blocks_table_folded = active_blocks_table.reshape((B_folded, active_blocks_table.shape[-1]))
        else:
            active_blocks_table_folded = active_blocks_table

        # The sink ([q_heads_attn, 1] @ HBM, one scalar per Q head) is consumed as-is
        sink_folded = sink

        # Fold pos_ids / swa_start_pos_ids. These are [B_attn, S_tkg] and head-independent, so each
        # folded batch (b, h) uses real batch b's positions: broadcast across kv_heads -> [B_folded, S_tkg].
        # TODO: can optimize by broadcasting at the consumption site (_load_and_broadcast_pos_ids),
        # Reference in _prep_sink: load as [B_attn, S_tkg], derive kv_heads from the shape,
        # and over-provision + slice for the misaligned (odd-B_attn + sharded) case.
        if kv_heads > 1 and use_pos_id:
            pos_ids_folded = nl.ndarray(
                (B_folded, S_tkg),
                dtype=pos_ids.dtype,
                buffer=nl.shared_hbm,
                name=f"{sbm.get_name_prefix()}pos_ids_folded",
            )
            nisa.dma_copy(
                pos_ids_folded.reshape((B_attn, kv_heads, S_tkg)),
                pos_ids.reshape((B_attn, 1, S_tkg)).broadcast(1, size=kv_heads),
                name=dma_name(f"{sbm.get_name_prefix()}pos_ids_folded_store"),
            )
            if swa_start_pos_ids is not None:
                swa_start_pos_ids_folded = nl.ndarray(
                    (B_folded, S_tkg),
                    dtype=swa_start_pos_ids.dtype,
                    buffer=nl.shared_hbm,
                    name=f"{sbm.get_name_prefix()}swa_start_pos_ids_folded",
                )
                nisa.dma_copy(
                    swa_start_pos_ids_folded.reshape((B_attn, kv_heads, S_tkg)),
                    swa_start_pos_ids.reshape((B_attn, 1, S_tkg)).broadcast(1, size=kv_heads),
                    name=dma_name(f"{sbm.get_name_prefix()}swa_start_pos_ids_folded_store"),
                )
            else:
                swa_start_pos_ids_folded = None
        else:
            pos_ids_folded = pos_ids
            swa_start_pos_ids_folded = swa_start_pos_ids

        attn_cfg = AttnTKGConfig(
            bs=B_folded,
            q_head=q_per_group,
            s_active=S_tkg,
            curr_sprior=S_ctx,
            full_sprior=S_max_ctx,
            d_head=d_head,
            block_len=blk_len,  # already 0 for flat KV (see _validate_and_extract_config)
            # tp_k_prior = "kernel needs to transpose K_prior". K_cache_transposed means
            # K is already transposed in HBM, so the kernel does NOT need to transpose it.
            tp_k_prior=not K_cache_transposed,
            strided_mm1=not is_block_kv,
            use_pos_id=use_pos_id,
            fuse_rope=False,
            use_gpsimd_sb2sb=True,
            qk_in_sb=True,
            k_out_in_sb=False,
            # For d>128, attention_tkg's native d-tiled store only targets HBM (out_in_sb=False),
            # writing the de-tiled [B_folded, q_per_group, d_head, S] layout directly.
            out_in_sb=(do_out_proj or out_in_sb or is_KVDP or is_CP) and (d_head <= nl.tile_size.pmax),
            enable_fa_s_prior_tiling=enable_fa_s_prior_tiling,
            fp8_packed=fp8_packed,
            return_cp_softmax_stats=is_CP,
        )

        # Allocate softmax stats output tensors for CP (compact tile layout, not broadcast)
        cp_softmax_stats_out = None
        if is_CP:
            BQS = B_attn * q_heads_attn * S_tkg
            # Stats are per-NC: with LNC batch sharding, each NC processes B/2 batches
            pmax = nl.tile_size.pmax
            batch_sharded = is_batch_sharded(B_attn, q_heads_attn, S_tkg, S_ctx, pmax)
            bs_n_prgs = 2 if batch_sharded else 1
            BQS_per_nc = BQS // bs_n_prgs
            s_active_bqh_tile = min(BQS_per_nc, pmax)
            n_bsq_tiles = (BQS_per_nc + pmax - 1) // pmax
            stats_shape = (s_active_bqh_tile, n_bsq_tiles)
            cp_softmax_stats_out = {
                "fa_running_max": sbm.alloc_stack(stats_shape, dtype=nl.float32, buffer=nl.sbuf),
                "fa_running_sum": sbm.alloc_stack(stats_shape, dtype=nl.float32, buffer=nl.sbuf),
            }

        # The narrow single-tile swapped-PV path can remap the producer's on-chip active V
        # directly (one stream shuffle per batch) instead of storing/reloading it via HBM.
        # Keep the HBM representation as the canonical input for every other configuration.
        # attention_tkg only consumes this when it selects the swapped block-KV path; the
        # s_active==1 gate matches that path's internal assert.
        V_folded_sbuf = None
        if is_block_kv and V_tkg_sb is not None and kv_heads == 1 and S_tkg == 1 and not is_KVDP and not is_CP:
            V_folded_sbuf = V_tkg_sb.reshape((B_folded * S_tkg, d_head))

        attention_tkg(
            q=Q_folded,
            k_active=K_folded,
            v_active=V_folded,  # Attention_tkg() wants V @ HBM
            k_prior=k_prior,
            v_prior=v_prior,
            mask=mask_folded,
            out=attn_out,  # OUT
            cfg=attn_cfg,
            sbm=sbm,
            rope_pos_ids=pos_ids_folded,  # attention_tkg uses rope_pos_ids for in-kernel causal mask generation
            start_pos_ids=swa_start_pos_ids_folded,
            sink=sink_folded,
            active_blocks_table=active_blocks_table_folded,
            max_context_len=max_context_len,
            dtype_mode=dtype_mode,
            cp_softmax_stats_out=cp_softmax_stats_out,
            v_active_sbuf=V_folded_sbuf,
        )

    # ========== Context Parallelism: Output Collectives ==========
    # CP output runs before KVDP output so that head reduction is:
    #   q_heads * KVDP * CP → q_heads * KVDP (CP reduce) → q_heads (KVDP reduce)
    if is_CP:
        # Distributed softmax correction + reduce_scatter + head slice
        #   q_heads_attn (q_heads*KVDP*CP) -> q_heads*KVDP (or q_heads if no KVDP)
        # attn_out: [d, B_attn*q_heads_attn*S] @ SBUF (unnormalized) -> [d, B_attn*q_heads_kvdp*S] @ SBUF (corrected)
        q_heads_after_cp = q_heads * KVDP if is_KVDP else q_heads
        attn_out = _CP_attention_output_collectives(
            attn_out,
            cp_softmax_stats_out["fa_running_max"],
            cp_softmax_stats_out["fa_running_sum"],
            CP,
            B_attn,
            q_heads_after_cp,
            d_head,
            S_tkg,
            CP_replica_group,
            sbm,
            max_negated=cp_softmax_stats_out["max_negated"],
            atp=cp_softmax_stats_out["atp"],
            TC=cp_softmax_stats_out["TC"],
            collective_mode=CP_collective_mode or CPCollectiveMode.ALL_TO_ALL,
        )

    # ========== KV Data Parallelism: Output Gather ==========
    if is_KVDP:
        # Gather batch, slice heads (restore for output projection):
        #   B_attn (B/KVDP) -> B
        #   q_heads_attn (q_heads*KVDP) -> q_heads
        # attn_out: [d, B_attn*q_heads_attn*S] @ SBUF -> [d, B*q_heads*S] @ SBUF
        # V: [B_attn, 1, S, d] @ HBM -> V_tkg_sb [B_attn*S, d] @ SBUF
        attn_out, V_tkg_sb = _KVDP_attention_output_collectives(
            attn_out,
            V_tkg_hbm,
            KVDP,
            B_attn,
            q_heads,
            d_head,
            S_tkg,
            KVDP_replica_group,
            sbm,
            collective_mode=KVDP_collective_mode,
            dynamic_KVDP_rank_sb=dynamic_KVDP_rank_sb,
        )

    # ========== KV Cache Update ==========
    # Input:  K_tkg_sb [d_head, B_attn*kv_heads*S_tkg] @ SBUF
    #         V_tkg_sb [B_attn*kv_heads*S_tkg, d_head] @ SBUF
    # Output: K_hbm_out, V_hbm_out (updated caches or new tokens) @ HBM
    # When kv_heads > 1, fold kv_heads into the batch dimension for the cache update
    if update_cache:
        # Prepare the (possibly kv_heads-folded) cache-update inputs.
        K_cache_folded, V_cache_folded = K_cache, V_cache
        kv_idx_folded = kv_cache_update_idx
        if kv_heads > 1:
            if is_block_kv:
                # Block KV: the cache pool [num_blocks, block_len, d] is shared (not folded). The
                # per-(batch,head) indices [B_attn, kv_heads, S_tkg] just flatten to [B_folded, S_tkg].
                kv_idx_folded = kv_cache_update_idx.reshape((B_folded, S_tkg))
            else:
                # Flat KV: the cache is already [B_folded, S_max, d] after the head-dim merge;
                # only the per-batch start index [B_attn, 1] needs replicating across kv_heads ->
                # [B_folded, 1]. TODO: drop this HBM replication and broadcast at the consumption
                # site (_kv_cache_update).
                kv_idx_folded = nl.ndarray(
                    (B_folded, 1),
                    dtype=kv_cache_update_idx.dtype,
                    buffer=nl.shared_hbm,
                    name=f"{sbm.get_name_prefix()}kv_idx_expanded",
                )
                kv_idx_folded_view = kv_idx_folded.reshape((B_attn, kv_heads, 1))
                for kv_h in range(kv_heads):
                    nisa.dma_copy(
                        kv_idx_folded_view[:, kv_h, :],
                        kv_cache_update_idx,
                        name=dma_name(f"{sbm.get_name_prefix()}kv_idx_folded_replicate_h{kv_h}"),
                    )

        # V_tkg from SBUF (small batch) or HBM. The reshape is an identity when kv_heads == 1.
        V_tkg_folded = V_tkg_sb if V_tkg_sb is not None else V_tkg_hbm.reshape((B_folded, 1, S_tkg, d_head))

        # In-kernel KV cache update requires d_head <= pmax (asserted above), so this path is
        # only reached for d<=128, where K_tkg_sb is the untiled [d_head, B*kv*S] layout
        # _kv_cache_update expects.
        _kv_cache_update(
            K_cache=K_cache_folded,
            V_cache=V_cache_folded,
            K_tkg=K_tkg_sb,
            V_tkg=V_tkg_folded,
            kv_cache_update_idx=kv_idx_folded,
            B=B_folded,
            d_head=d_head,
            S_tkg=S_tkg,
            S_max_ctx=S_max_ctx,
            K_cache_transposed=K_cache_transposed,
            is_block_kv=is_block_kv,
            fp8_packed=fp8_packed,
            oob_skip=is_CP,
        )
        K_cache, V_cache = __internal_unsqueeze_head_dim(K_cache, V_cache, cache_had_head_dim, kv_heads)
    else:  # No cache update: return new K/V tokens
        if kv_heads > 1:
            K_tkg_hbm = sbm.alloc(
                (d_head, B_attn, kv_heads, S_tkg),
                dtype=K_tkg_sb.dtype,
                buffer=nl.shared_hbm,
                name=sbm.get_name_prefix() + "K_hbm",
            )
        else:
            K_tkg_hbm = sbm.alloc(
                (d_head, B_attn, S_tkg),
                dtype=K_tkg_sb.dtype,
                buffer=nl.shared_hbm,
                name=sbm.get_name_prefix() + "K_hbm",
            )
        # d>128: K_tkg_sb is tiled [nl.tile_size.pmax, n_d_tiles*B*kv*S]; reassemble to [d_head, ...] HBM by
        # placing each d-tile into its d_head partition slice (ref qqdong/qwen3.5). A plain reshape
        # would reinterpret the tiled layout as flat and return garbled K_new. n_d_tiles==1 → identity.
        _n_d_tiles = d_head // nl.tile_size.pmax
        if _n_d_tiles > 1:
            K_hbm_flat = K_tkg_hbm.reshape((d_head, B_attn * kv_heads * S_tkg))
            k_free = K_tkg_sb.shape[1] // _n_d_tiles
            for i_d in range(_n_d_tiles):
                nisa.dma_copy(
                    K_hbm_flat[nl.ds(i_d * nl.tile_size.pmax, nl.tile_size.pmax), :],
                    K_tkg_sb[:, nl.ds(i_d * k_free, k_free)],
                    name=dma_name(f"{sbm.get_name_prefix()}k_new_dtile_store_d{i_d}"),
                )
        else:
            nisa.dma_copy(
                K_tkg_hbm.reshape(K_tkg_sb.shape), K_tkg_sb, name=dma_name(f"{sbm.get_name_prefix()}k_new_store")
            )

    # ========== Output Projection (Optional) ==========
    # Input:  attn_out [d_head, B, q_heads, S_tkg] @ SBUF/HBM
    # Output: kernel_output layout depends on transposed_out and out_in_sb
    if do_out_proj:
        attn_for_proj = attn_out.reshape((d_head, B, q_heads, S_tkg))
        # MX output projection requires attention input on HBM for reshaping over the partition dimension.
        # We cannot output attention directly to HBM earlier because KVDP requires the input in SBUF.
        # We defer the SBUF-to-HBM copy here, preserving the [D, B, N, S] layout.
        if quantization_type_out.is_mx() and attn_for_proj.buffer == nl.sbuf:
            attn_hbm = nl.ndarray(
                attn_for_proj.shape,
                dtype=attn_for_proj.dtype,
                buffer=nl.shared_hbm,
                name=f"{sbm.get_name_prefix()}attn_for_mx_out_proj",
            )
            nisa.dma_copy(attn_hbm, attn_for_proj, name=dma_name(f"{sbm.get_name_prefix()}attn_mx_out_proj_store"))
            attn_for_proj = attn_hbm
        kernel_output = output_projection_tkg(
            attention=attn_for_proj,
            weight=W_out,
            bias=bias_out,
            quantization_type=quantization_type_out,
            weight_scale=weight_dequant_scale_out,
            input_scale=input_dequant_scale_out,
            TRANSPOSE_OUT=transposed_out,
            OUT_IN_SB=out_in_sb,
            sbm=sbm,
            dtype_mode=dtype_mode,
        )
    else:
        kernel_assert(not transposed_out, "transposed_out requires output projection (W_out must be provided)")
        kernel_output = attn_out
        # When kv_heads > 1 and attn_out is the HBM buffer (no out proj, not out_in_sb, not KVDP),
        # it was allocated as (B_folded, q_per_group, d, S); unfold to (B, q_heads, d, S).
        if kv_heads > 1 and len(kernel_output.shape) == 4:
            kernel_output = kernel_output.reshape((B, q_heads, d_head, S_tkg))

    # Copy output to HBM if caller expects it on HBM but it's on SBUF. This is only used for debug when skipping both attention and output-projection.
    if out_in_sb == False and kernel_output.buffer == nl.sbuf:
        kernel_output_hbm = nl.ndarray(
            kernel_output.shape, kernel_output.dtype, nl.shared_hbm, name=f"{sbm.get_name_prefix()}kernel_output_hbm"
        )
        nisa.dma_copy(kernel_output_hbm, kernel_output, name=dma_name(f"{sbm.get_name_prefix()}kernel_output_store"))
        kernel_output = kernel_output_hbm

    # ========== Cleanup and Return ==========
    sbm.close_scope()
    if update_cache:
        return kernel_output, K_cache, V_cache
    else:
        return kernel_output, K_tkg_hbm, V_tkg_hbm


############### Internal ###############


def _validate_and_extract_config(
    X: nl.NkiTensor,
    W_qkv: nl.NkiTensor,
    K_cache: nl.NkiTensor,
    V_cache: nl.NkiTensor,
    attention_mask: nl.NkiTensor,
    cos: Optional[nl.NkiTensor],
    sin: Optional[nl.NkiTensor],
    rmsnorm_X_gamma: Optional[nl.NkiTensor],
    K_cache_transposed: bool,
    active_blocks_table: Optional[nl.NkiTensor],
    W_out: Optional[nl.NkiTensor],
    k_scale: Optional[nl.NkiTensor],
    v_scale: Optional[nl.NkiTensor],
    KVDP: int,
    KVDP_replica_group: Optional[ReplicaGroup],
    KVDP_rank: Optional[nl.NkiTensor],
    out_in_sb: bool,
    skip_attention: bool,
    transposed_in: bool = False,
    pos_ids: Optional[nl.NkiTensor] = None,
    swa_start_pos_ids: Optional[nl.NkiTensor] = None,
    S_ctx_param: Optional[int] = None,
    fp8_packed: bool = False,
    quantization_type_qkv: QuantizationType = QuantizationType.NONE,
    is_h_transposed_by_4: bool = False,
    dtype_mode: DtypeMode = DtypeMode.NON_OCP,
    CP: int = 1,
) -> Dict[str, Any]:
    """
    Validate inputs and extract configuration parameters for attention block.

    Args:
        X (nl.NkiTensor): Input hidden states
        W_qkv (nl.NkiTensor): QKV projection weights
        K_cache (nl.NkiTensor): Key cache
        V_cache (nl.NkiTensor): Value cache
        attention_mask (nl.NkiTensor): Attention mask
        cos (Optional[nl.NkiTensor]): RoPE cosine embeddings
        sin (Optional[nl.NkiTensor]): RoPE sine embeddings
        rmsnorm_X_gamma (Optional[nl.NkiTensor]): RMSNorm weights
        K_cache_transposed (bool): K cache layout flag
        active_blocks_table (Optional[nl.NkiTensor]): Block indices for block KV cache
        W_out (Optional[nl.NkiTensor]): Output projection weights

    Returns:
        Dict[str, Any]: Configuration dictionary with keys: B, S_tkg, H, d_head, half_d,
            q_heads, S_ctx, S_max_ctx, is_block_kv, blk_len, cache_had_head_dim,
            do_out_proj, K_cache, V_cache

    Notes:
        - Validates tensor shapes and dimensions
        - Extracts batch size, sequence lengths, and head dimensions
        - Handles both block and flat KV cache layouts
    """

    kernel_assert(
        nisa.get_nc_version() >= nisa.nc_version.gen3,
        f"Kernel requires nc-version >= gen3, got {nisa.get_nc_version()}",
    )

    kernel_assert(
        not quantization_type_qkv.is_mx() or is_h_transposed_by_4,
        "is_h_transposed_by_4 must be True when using MX quantization for QKV",
    )

    use_pos_id = pos_ids is not None

    is_block_kv = active_blocks_table != None
    if use_pos_id and not is_block_kv:
        kernel_assert(S_ctx_param is not None, "S_ctx is required when using pos_ids with flat KV")
    else:
        kernel_assert(S_ctx_param is None, "S_ctx must be None when not using pos_ids or with block KV")

    if transposed_in:
        # X.shape = (H0, n_prgs, H1_shard, BxS) @ HBM
        kernel_assert(len(X.shape) == 4, "transposed_in X must have 4 dimensions [H0, n_prgs, H1_shard, BxS]")
        kernel_assert(X.shape[0] == nl.tile_size.pmax, f"transposed_in X dim0 must be {nl.tile_size.pmax}")
        kernel_assert(is_hbm_buffer(X), "transposed_in X must be in HBM")
        kernel_assert(X.shape[1] >= 2, f"transposed_in requires LNC>=2, got n_prgs={X.shape[1]}")
        H = X.shape[0] * X.shape[1] * X.shape[2]  # H0 * n_prgs * H1_shard = full H
        BxS = X.shape[3]
        S_tkg = attention_mask.shape[3]  # mask is (_, B_attn, q_heads, S_tkg)
        kernel_assert(BxS % S_tkg == 0, f"transposed_in BxS={BxS} must be divisible by S_tkg={S_tkg}")
        B = BxS // S_tkg
    elif X.buffer == nl.sbuf:
        # X.shape = (pmax, B*S, H // pmax) @ SBUF
        kernel_assert(len(X.shape) == 3, "SBUF input X must have 3 dimensions")
        kernel_assert(X.shape[0] == nl.tile_size.pmax, f"SBUF input X dim0 must be {nl.tile_size.pmax}")
        H = X.shape[2] * nl.tile_size.pmax
        S_tkg = attention_mask.shape[3]  # mask is (_, B_attn, q_heads, S_tkg)
        kernel_assert(X.shape[1] % S_tkg == 0, f"SBUF input X dim1={X.shape[1]} must be divisible by S_tkg={S_tkg}")
        B = X.shape[1] // S_tkg
    else:
        # X.shape = (B,S,H) @ HBM
        kernel_assert(is_hbm_buffer(X), "Input X must be in HBM or SBUF")
        B, S_tkg, H = X.shape

    d_head = V_cache.shape[-1]
    I = W_qkv.shape[1]

    # Infer kv_heads from the explicit kv-head dimension of KV cache tensors.
    # Flat KV always carries the head dimension. Block KV may omit it, but only for kv_heads == 1.
    k_base_ndim = 4 if fp8_packed else 3
    v_base_ndim = 3
    k_ndim_with_head = k_base_ndim + 1
    v_ndim_with_head = v_base_ndim + 1
    k_has_head_dim = len(K_cache.shape) == k_ndim_with_head
    v_has_head_dim = len(V_cache.shape) == v_ndim_with_head
    kernel_assert(
        len(K_cache.shape) in (k_base_ndim, k_ndim_with_head),
        f"K_cache must have {k_base_ndim} (no kv-head dimension) or {k_ndim_with_head} (explicit kv-head dimension) "
        f"dimensions, got {len(K_cache.shape)}",
    )
    kernel_assert(
        len(V_cache.shape) in (v_base_ndim, v_ndim_with_head),
        f"V_cache must have {v_base_ndim} (no kv-head dimension) or {v_ndim_with_head} (explicit kv-head dimension) "
        f"dimensions, got {len(V_cache.shape)}",
    )
    # K and V must agree on whether the kv-head dimension is present.
    kernel_assert(
        k_has_head_dim == v_has_head_dim,
        f"K_cache and V_cache must agree on the kv-head dimension: K dims={len(K_cache.shape)}, V dims={len(V_cache.shape)}",
    )
    # Flat KV requires the explicit kv-head dimension (only block KV may omit it, and only for kv_heads == 1).
    kernel_assert(
        is_block_kv or k_has_head_dim,
        f"Flat KV requires an explicit kv-head dimension: K dims={len(K_cache.shape)}, V dims={len(V_cache.shape)}",
    )
    if k_has_head_dim:
        kernel_assert(
            K_cache.shape[1] == V_cache.shape[1],
            f"K_cache and V_cache kv_heads mismatch: K.shape[1]={K_cache.shape[1]}, V.shape[1]={V_cache.shape[1]}",
        )
        kv_heads = K_cache.shape[1]
    else:
        kv_heads = 1
    kernel_assert(kv_heads >= 1, f"kv_heads must be >= 1, got {kv_heads}")

    # This limitation can be relaxed
    is_KVDP = KVDP > 1
    if is_KVDP:
        kernel_assert(KVDP_replica_group != None, "KVDP_replica_group is required when KVDP > 1")
        kernel_assert(KVDP_rank != None, "KVDP_rank tensor is required when KVDP > 1")
        kernel_assert(
            KVDP_rank.shape == (1,),
            f"KVDP_rank must have shape (1,), got {KVDP_rank.shape}",
        )
        kernel_assert(
            KVDP_rank.dtype == nl.uint32,
            f"KVDP_rank must have dtype uint32, got {KVDP_rank.dtype}",
        )
    is_CP = CP > 1
    # CP + in-kernel mask generation (use_pos_id) is supported, but the CALLER
    # owns the CP semantics — the kernel generates a plain per-rank causal mask:
    #   - prior slots: gen_mask_tkg produces iota < pos_ids. Under CP the cache is
    #     rank-local (each rank stores only its owned tokens, contiguously), so the
    #     caller must pass pos_ids = local_filled (this rank's filled-slot count),
    #     NOT the global position — then iota < local_filled is the correct prior mask.
    #   - active slot: gen_mask_tkg has no per-rank active-token owner gate, so the
    #     caller must supply the active-only `attention_mask` overlay already gated by
    #     ownership (active token zeroed on ranks that do not own it), mirroring the
    #     external path's dcp_active_mask. Without this the active token is counted on
    #     every rank and double-counted in the CP LSE combine.

    # Compute tiling for large batch support (B * S_tkg > pmax)
    pmax = nl.tile_size.pmax
    bxs_tile = min(B * S_tkg, (pmax // S_tkg) * S_tkg)  # multiple of S_tkg to allow tiling on batch dim
    n_bxs_tiles = div_ceil(B * S_tkg, bxs_tile)
    # Guards for unsupported combinations when B * S_tkg > pmax
    if n_bxs_tiles > 1:
        kernel_assert(
            not out_in_sb,
            f"out_in_sb is not supported when B * S_tkg > {pmax}, got B * S_tkg = {B * S_tkg}",
        )
        kernel_assert(
            not skip_attention,
            f"skip_attention is not supported when B * S_tkg > {pmax}, got B * S_tkg = {B * S_tkg}",
        )
        kernel_assert(
            X.buffer != nl.sbuf,
            f"SBUF input is not supported when B * S_tkg > {pmax}, got B * S_tkg = {B * S_tkg}",
        )
    kernel_assert(d_head % 2 == 0, f"d_head must be even, got {d_head}")
    kernel_assert(
        d_head > 0 and I % d_head == 0,
        f"QKV weights must be packed as (q_heads + 2) * d_head, got I={I}, d_head={d_head}",
    )

    q_heads = I // d_head - 2 * kv_heads
    half_d = d_head // 2

    # Compute KV data parallelism dimensions early for use in validation
    if is_KVDP:
        B_attn = B // KVDP
        q_heads_attn = q_heads * KVDP
        kernel_assert(B % KVDP == 0, f"B must be divisible by KVDP, got B={B}, KVDP={KVDP}")
    else:
        B_attn = B
        q_heads_attn = q_heads
    if is_CP:
        q_heads_attn = q_heads_attn * CP

    kernel_assert(
        q_heads_attn % kv_heads == 0,
        f"q_heads_attn must be divisible by kv_heads, got q_heads_attn={q_heads_attn}, kv_heads={kv_heads}",
    )
    # Process KV cache — squeeze kv head dim (dim 1) if present
    K_cache, V_cache, cache_had_head_dim = __internal_squeeze_head_dim(K_cache, V_cache, kv_heads, fp8_packed)

    if is_block_kv:
        blk_len = V_cache.shape[1]
        # active_blocks_table: [B_attn, num_blocks] (kv_heads==1) or [B_attn, kv_heads, num_blocks] (kv_heads>1).
        num_active_blocks = active_blocks_table.shape[-1]
        S_ctx = S_max_ctx = num_active_blocks * blk_len
        if kv_heads > 1:
            kernel_assert(
                len(active_blocks_table.shape) == 3
                and active_blocks_table.shape[0] == B_attn
                and active_blocks_table.shape[1] == kv_heads,
                f"Block KV active_blocks_table must be [B_attn, kv_heads, num_blocks]="
                f"({B_attn}, {kv_heads}, *), got {active_blocks_table.shape}",
            )
        if fp8_packed:
            kernel_assert(
                K_cache.shape == (V_cache.shape[0], blk_len // 2, V_cache.shape[2], 2),
                f"Block KV fp8_packed shape mismatch: K={K_cache.shape}, "
                f"expected ({V_cache.shape[0]}, {blk_len // 2}, {V_cache.shape[2]}, 2)",
            )
            kernel_assert(
                is_fp8_e4m3(K_cache.dtype),
                f"Block KV fp8_packed requires float8_e4m3 K_cache, got {K_cache.dtype}",
            )
        else:
            kernel_assert(
                V_cache.shape == K_cache.shape,
                f"Block KV cache shape mismatch: K={K_cache.shape} vs V={V_cache.shape}",
            )
    else:
        S_ctx = attention_mask.shape[0] if not use_pos_id else S_ctx_param
        blk_len = 0
        # After the head-dim merge, flat KV is uniformly [B_folded, S_max, d] (B_folded = B_attn * kv_heads)
        # transposed K is [B_folded, d, S_max]. kv_heads == 1 gives B_folded == B_attn.
        B_folded = B_attn * kv_heads
        S_max_ctx = V_cache.shape[1]
        expected_V_shape = (B_folded, S_max_ctx, d_head)
        kernel_assert(
            tuple(V_cache.shape) == expected_V_shape,
            f"V_cache shape mismatch: expected {expected_V_shape} (B_folded={B_folded} = B_attn={B_attn} * kv_heads={kv_heads}), got {V_cache.shape}",
        )
        expected_K_shape = (B_folded, d_head, S_max_ctx) if K_cache_transposed else (B_folded, S_max_ctx, d_head)
        kernel_assert(
            tuple(K_cache.shape) == expected_K_shape,
            f"K_cache shape mismatch: expected {expected_K_shape}, got {K_cache.shape}",
        )

    # Validate attention mask and pos_ids
    if use_pos_id:
        kernel_assert(
            tuple(pos_ids.shape) == (B_attn, S_tkg),
            f"pos_ids shape mismatch: expected ({B_attn}, {S_tkg}), got {pos_ids.shape}",
        )
    qk_swapped = is_qk_swapped(
        bs=B_attn,
        q_head=q_heads_attn,
        d_head=d_head,
        s_active=S_tkg,
        curr_sprior=S_ctx,
        lnc=nl.num_programs(0),
        p_max=nl.tile_size.pmax,
        block_len=blk_len,  # already 0 for flat KV (see _validate_and_extract_config)
        is_2byte_kv=sizeinbytes(K_cache.dtype) == 2,
        fp8_packed=fp8_packed,
        fuse_rope=False,
        kv_heads=kv_heads,
    )
    transposed_mask = qk_swapped and not use_pos_id
    # Partition banding (small per-NC batch): the swap mask arrives fully folded as
    # [bs_n_prgs * p_max, S_ctx // band_factor] instead of the logical [B, N, S, S_ctx]. Detect it the
    # same way attention_tkg does (bs_per_nc < batches_per_psum) so the shape check + fold below accept it.
    swap_band_factor = 1
    if transposed_mask:
        lnc_ = nl.num_programs(0)
        pmax_ = nl.tile_size.pmax
        s_active_qh = S_tkg * (q_heads_attn // kv_heads)
        batches_per_psum = pmax_ // s_active_qh
        bs_folded_ = B_attn * kv_heads
        _bshard = lnc_ > 1 and is_batch_sharded(bs_folded_, q_heads_attn // kv_heads, S_tkg, S_ctx, pmax_)
        bs_per_nc_ = bs_folded_ // (lnc_ if _bshard else 1)
        swap_band_factor = batches_per_psum // min(bs_per_nc_, batches_per_psum)
        _bs_n_prgs = lnc_ if _bshard else 1
    if transposed_mask and swap_band_factor > 1:
        expected_mask_shape = (_bs_n_prgs * nl.tile_size.pmax, S_ctx // swap_band_factor)
    elif transposed_mask:
        expected_mask_shape = (B_attn, q_heads_attn, S_tkg, S_ctx)
    else:
        expected_mask_dim0 = S_tkg if use_pos_id else S_ctx
        expected_mask_shape = (expected_mask_dim0, B_attn, q_heads_attn, S_tkg)
    mask_layout = "transposed (QK-swap)" if transposed_mask else "default"
    kernel_assert(
        tuple(attention_mask.shape) == expected_mask_shape,
        f"attention_mask shape mismatch for {mask_layout} layout: expected {expected_mask_shape}, "
        f"got {attention_mask.shape}. QK-swap (pre-generated mask) expects the transposed "
        f"[B, N, S, S_ctx] mask; the default path expects [S_ctx, B, N, S] (or [S_tkg, B, N, S] with pos_ids).",
    )
    if swa_start_pos_ids is not None:
        kernel_assert(
            use_pos_id,
            "pos_ids is required when swa_start_pos_ids is provided",
        )
        kernel_assert(
            tuple(swa_start_pos_ids.shape) == (B_attn, S_tkg),
            f"swa_start_pos_ids shape mismatch: expected ({B_attn}, {S_tkg}), got {swa_start_pos_ids.shape}",
        )

    # Validate RMSNorm weights
    if rmsnorm_X_gamma != None:
        kernel_assert(
            tuple(rmsnorm_X_gamma.shape) == (1, H),
            f"rmsnorm_X_gamma must be (1, {H}), got {rmsnorm_X_gamma.shape}",
        )

    # Validate RoPE embeddings. Partial rotary (rotary_dim < d_head) carries rotary_half =
    # rotary_dim//2 <= half_d entries, so accept any rotary_half in [1, half_d]; rotary_dim
    # is derived from cos.shape[0] * 2.
    if cos != None and sin != None:
        rotary_half = cos.shape[0]
        kernel_assert(
            tuple(cos.shape) == (rotary_half, B, S_tkg) and 0 < rotary_half <= half_d,
            f"cos shape mismatch: expected (rotary_half<={half_d}, {B}, {S_tkg}), got {cos.shape}",
        )
        kernel_assert(
            tuple(sin.shape) == (rotary_half, B, S_tkg) and 0 < rotary_half <= half_d,
            f"sin shape mismatch: expected (rotary_half<={half_d}, {B}, {S_tkg}), got {sin.shape}",
        )

    # KV Quantization
    if k_scale != None and v_scale != None:
        kernel_assert(is_fp8_e4m3(K_cache.dtype), f'KV quantization requires float8_e4m3 K_cache, got {K_cache.dtype}')
        kernel_assert(is_fp8_e4m3(V_cache.dtype), f'KV quantization requires float8_e4m3 V_cache, got {V_cache.dtype}')
        kv_quant = True
        # Use the caller's concrete K_cache dtype when explicit; resolve from
        # dtype_mode only for the opaque "float8e4" sentinel.
        if str(K_cache.dtype) == "float8e4":
            kv_quant_dtype = resolve_fp8_e4m3_dtype(dtype_mode)
        else:
            kv_quant_dtype = K_cache.dtype
    else:
        kv_quant = False
        kv_quant_dtype = None

    return {
        'B': B,
        'S_tkg': S_tkg,
        'H': H,
        'd_head': d_head,
        'half_d': half_d,
        'q_heads': q_heads,
        'S_ctx': S_ctx,
        'S_max_ctx': S_max_ctx,
        'is_block_kv': is_block_kv,
        'blk_len': blk_len,
        'cache_had_head_dim': cache_had_head_dim,
        'do_out_proj': W_out != None,
        'K_cache': K_cache,
        'V_cache': V_cache,
        'kv_quant': kv_quant,
        'kv_quant_dtype': kv_quant_dtype,
        'B': B,
        'B_attn': B_attn,
        'q_heads_attn': q_heads_attn,
        'kv_heads': kv_heads,
        'is_KVDP': is_KVDP,
        'use_pos_id': use_pos_id,
        'transposed_mask': transposed_mask,
        'swap_band_factor': swap_band_factor,
        'qk_swapped': qk_swapped,
        'n_bxs_tiles': n_bxs_tiles,
        'bxs_tile': bxs_tile,
        'is_CP': is_CP,
    }


def __internal_squeeze_head_dim(
    K_cache: nl.NkiTensor, V_cache: nl.NkiTensor, kv_heads: int, fp8_packed: bool = False
) -> Tuple[nl.NkiTensor, nl.NkiTensor, bool]:
    """
    Normalize an explicit kv-head dimension (dim 1) out of the cache tensors by merging it into dim 0.

    Args:
        K_cache (nl.NkiTensor): Key cache
        V_cache (nl.NkiTensor): Value cache
        kv_heads (int): Number of KV heads (size of the head dimension when present)
        fp8_packed (bool): Whether K_cache uses fp8_packed layout (base is 4D not 3D)

    Returns:
        Tuple[nl.NkiTensor, nl.NkiTensor, bool]: (K, V, cache_had_head_dim). cache_had_head_dim records
        whether a head dimension was merged, restored by __internal_unsqueeze_head_dim.

    Notes:
        - A kv-head dimension is "present" when the caller passes it at dim 1, making K one rank above
          its base (base K is 3D, or 4D for fp8_packed) and V 3D:
            Flat KV:            [B, kv_heads, S, d]
            Block KV:           [num_blocks, kv_heads, block_len, d_head]
            Block + fp8_packed: [num_blocks, kv_heads, block_len // 2, d_head, 2]
          When present, dims 0 and 1 are merged (head-inner): [s0, kv_heads, ...] -> [s0*kv_heads, ...].
        - When absent (K already at its base rank), the tensors are returned unchanged.
    """
    base_ndim = 4 if fp8_packed else 3
    if len(K_cache.shape) == base_ndim:
        return K_cache, V_cache, False

    head_dim = 1
    K_cache = K_cache.reshape((K_cache.shape[0] * kv_heads,) + tuple(K_cache.shape[head_dim + 1 :]))
    V_cache = V_cache.reshape((V_cache.shape[0] * kv_heads,) + tuple(V_cache.shape[head_dim + 1 :]))
    return K_cache, V_cache, True


def __internal_unsqueeze_head_dim(
    K_cache: nl.NkiTensor, V_cache: nl.NkiTensor, cache_had_head_dim: bool, kv_heads: int
) -> Tuple[nl.NkiTensor, nl.NkiTensor]:
    """
    Restore the kv-head dimension merged by __internal_squeeze_head_dim.

    Args:
        K_cache (nl.NkiTensor): Key cache
        V_cache (nl.NkiTensor): Value cache
        cache_had_head_dim (bool): Whether the cache originally had a head dimension
          (valid only for kv_heads == 1)
        kv_heads (int): Number of KV heads (split factor)

    Returns:
        Tuple[nl.NkiTensor, nl.NkiTensor]: (K_cache, V_cache) with the head dimension restored

    Notes:
        - Inverse operation of __internal_squeeze_head_dim
        - Returns original tensors if cache_had_head_dim is False
    """
    if not cache_had_head_dim:
        return K_cache, V_cache

    head_dim = 1
    K_shape = (K_cache.shape[0] // kv_heads, kv_heads) + tuple(K_cache.shape[head_dim:])
    V_shape = (V_cache.shape[0] // kv_heads, kv_heads) + tuple(V_cache.shape[head_dim:])
    return K_cache.reshape(K_shape), V_cache.reshape(V_shape)


def _to_sbuf(buf: nl.NkiTensor, sbm: SbufManager, name_tag: str = "") -> nl.NkiTensor:
    """
    Ensure buffer is in SBUF; copy from HBM if needed.

    Args:
        buf (nl.NkiTensor): Input buffer (HBM or SBUF)
        sbm (SbufManager): SBUF memory manager

    Returns:
        nl.NkiTensor: Buffer in SBUF

    Notes:
        - Returns original buffer if already in SBUF
        - Allocates and copies if buffer is in HBM
    """
    if buf.buffer == nl.sbuf:
        return buf
    else:
        sb = sbm.alloc_stack(buf.shape, dtype=buf.dtype, buffer=nl.sbuf)
        # Staging copy on GpSimd, which also issues the KV gather-transposes.
        _eng = _os.environ.get("VLLM_NEURON_MEGA_STAGE_DMA_ENGINE", "")
        if _eng:
            nisa.dma_copy(
                sb,
                buf,
                engine=getattr(nisa.engine, _eng),
                dge_mode=nisa.dge_mode.hwdge,
                name=dma_name(f"to_sbuf_{name_tag}"),
            )
        else:
            nisa.dma_copy(sb, buf, name=dma_name(f"to_sbuf_{name_tag}"))
        return sb


def _rope_d_tiled_spanning(
    out: nl.NkiTensor,
    sb_cos: nl.NkiTensor,
    sb_sin: nl.NkiTensor,
    rotary_half: int,
    B: int,
    n_heads: int,
    S: int,
    sbm: SbufManager,
    name_tag: str = "",
) -> None:
    """
    Apply RoPE in-place when the rotary channels span more than one d-tile of the tiled Q/K
    buffer (e.g. Gemma d_head=256 with full rotary_dim=256).

    out is [pmax, n_d_tiles*B*n_heads*S] with d-tile outermost, so d-tile t occupies free columns
    [t*BnS : (t+1)*BnS] (BnS = B*n_heads*S). RoPE pairs channel c ("even" half [0:rotary_half])
    with channel c+rotary_half ("odd" half). With rotary_half == pmax the even half is exactly
    d-tile 0 and the odd half is exactly d-tile 1, each [pmax, BnS]; RoPE_sbuf's partition-dim
    split does not apply, so we compute the rotation directly on the two tiles:

        out_even = even*cos - odd*sin
        out_odd  = odd*cos + even*sin

    cos/sin are [rotary_half, B, S], broadcast across n_heads.
    """
    kernel_assert(
        rotary_half == nl.tile_size.pmax,
        f"_rope_d_tiled_spanning expects rotary_half == pmax (got {rotary_half}); "
        "rotary spanning a partial second d-tile is not supported",
    )
    BnS = B * n_heads * S
    even = out[:, nl.ds(0, BnS)].reshape((rotary_half, B, n_heads, S))
    odd = out[:, nl.ds(BnS, BnS)].reshape((rotary_half, B, n_heads, S))

    # Snapshot the odd half before overwriting even (in-place safety).
    sb_odd = sbm.alloc_stack((rotary_half, B, n_heads, S), dtype=out.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=sb_odd, src=odd, name=inst_name(f"rope_span_odd_snapshot_{name_tag}"))

    cos_b = sb_cos.expand_dim(2).broadcast(2, n_heads)
    sin_b = sb_sin.expand_dim(2).broadcast(2, n_heads)

    even_cos = sbm.alloc_stack((rotary_half, B, n_heads, S), dtype=out.dtype, buffer=nl.sbuf)
    odd_cos = sbm.alloc_stack((rotary_half, B, n_heads, S), dtype=out.dtype, buffer=nl.sbuf)
    even_sin = sbm.alloc_stack((rotary_half, B, n_heads, S), dtype=out.dtype, buffer=nl.sbuf)
    odd_sin = sbm.alloc_stack((rotary_half, B, n_heads, S), dtype=out.dtype, buffer=nl.sbuf)

    nisa.tensor_tensor(even_cos, even, cos_b, nl.multiply, name=inst_name(f"rope_span_even_cos_{name_tag}"))
    nisa.tensor_tensor(odd_cos, sb_odd, cos_b, nl.multiply, name=inst_name(f"rope_span_odd_cos_{name_tag}"))
    nisa.tensor_tensor(even_sin, even, sin_b, nl.multiply, name=inst_name(f"rope_span_even_sin_{name_tag}"))
    nisa.tensor_tensor(odd_sin, sb_odd, sin_b, nl.multiply, name=inst_name(f"rope_span_odd_sin_{name_tag}"))

    nisa.tensor_tensor(even, even_cos, odd_sin, nl.subtract, name=inst_name(f"rope_span_even_out_{name_tag}"))
    nisa.tensor_tensor(odd, odd_cos, even_sin, nl.add, name=inst_name(f"rope_span_odd_out_{name_tag}"))


def _process_head_group(
    dst_4d: nl.NkiTensor,
    QKV: nl.NkiTensor,
    qkv_offset: int,
    rmsnorm_pre_enabled: bool,
    rmsnorm_pre_eps: float,
    rmsnorm_pre_W: Optional[nl.NkiTensor],
    enable_rope: bool,
    sb_cos: Optional[Union[nl.NkiTensor, nl.NkiTensor]],
    sb_sin: Optional[Union[nl.NkiTensor, nl.NkiTensor]],
    rope_contiguous_layout: bool,
    rmsnorm_post_enabled: bool,
    rmsnorm_post_eps: float,
    rmsnorm_post_W: Optional[nl.NkiTensor],
    sbm: SbufManager,
    n_d_tiles: int = 1,
    d_tiled_out: Optional[nl.NkiTensor] = None,
    n_heads: Optional[int] = None,
    d: Optional[int] = None,
    B: Optional[int] = None,
    S: Optional[int] = None,
    name_tag: str = "",
) -> None:
    """
    Process Q or K for a single tile: transpose heads, apply optional RMSNorm pre/post and RoPE
    in-place. For Q: n_heads=q_heads, qkv_offset=0. For K: n_heads=1, qkv_offset=d*q_heads.

    Two head-dim layouts, selected by n_d_tiles (= d_head // pmax):
    - n_d_tiles == 1 (d_head <= pmax): keep d_head in the partition dim; write dst_4d
      [d, B, n_heads, S].
    - n_d_tiles > 1 (d_head > pmax): tile d_head into n_d_tiles pmax-wide chunks laid out in
      the free dim (d-tile outermost), writing d_tiled_out [pmax, n_d_tiles*B*n_heads*S] — the
      layout attention_tkg's native d>128 path consumes.

    Partial rotary is driven by the cos/sin shape (rotary_dim = sb_cos.shape[0]*2): RoPE rotates
    only the first rotary_dim channels; dims [rotary_dim:] pass through untouched. When rotary_dim
    == d_head this is full rotary.

    Args:
        dst_4d: [d, B, n_heads, S] @ SBUF output buffer for the n_d_tiles==1 path (in-place).
            Must be contiguous along (B, n_heads, S). Ignored when n_d_tiles > 1.
        d_tiled_out: [pmax, n_d_tiles*B*n_heads*S] @ SBUF output buffer for the n_d_tiles > 1 path
            (in-place); each d-tile occupies [pmax, B*n_heads*S] at offset i_d*B*n_heads*S.
            n_heads/d/B/S must be supplied in this mode.
        QKV: [B*S, I] @ SBUF where B*S <= pmax.
    """
    if n_d_tiles > 1:
        out = d_tiled_out
        # Transpose heads from [B*S, n_heads*d] into out, tiling d into n_d_tiles free-dim chunks.
        for head_idx in range(n_heads):
            for i_d in range(n_d_tiles):
                psum = nl.ndarray((nl.tile_size.pmax, B * S), dtype=QKV.dtype, buffer=nl.psum)
                nisa.nc_transpose(
                    psum,
                    QKV[:, nl.ds(qkv_offset + head_idx * d + i_d * nl.tile_size.pmax, nl.tile_size.pmax)],
                    name=inst_name(f"{name_tag}_tp_h{head_idx}_d{i_d}"),
                )
                dst_offset = i_d * (B * n_heads * S) + head_idx * (B * S)
                nisa.tensor_copy(
                    out[:, nl.ds(dst_offset, B * S)], psum, name=inst_name(f"{name_tag}_tp_copy_h{head_idx}_d{i_d}")
                )
        out_2d = out  # already [pmax, n_d_tiles*B*n_heads*S]
    else:
        d, B, n_heads, S = dst_4d.shape
        # Interleaved RoPE internally reshapes its input to (d, B*n_heads*S) for an nc_matmul,
        # which fails BIR partition-step verification when dst_4d is a sliced view of a larger
        # buffer. In that case, stage RoPE through a fresh contiguous buffer.
        needs_rope_staging = enable_rope and not rope_contiguous_layout

        if needs_rope_staging:
            out = sbm.alloc_stack(shape=(d, B, n_heads, S), dtype=QKV.dtype, buffer=nl.sbuf)
            out_tv = out
        else:
            out = dst_4d
            out_tv = dst_4d

        # Transpose heads from [B*S, n_heads*d] into out[:, :, head_idx, :]
        for head_idx in range(n_heads):
            psum = nl.ndarray((d, B * S), dtype=QKV.dtype, buffer=nl.psum)
            nisa.nc_transpose(
                psum, QKV[:, nl.ds(qkv_offset + head_idx * d, d)], name=inst_name(f"{name_tag}_tp_h{head_idx}")
            )
            nisa.tensor_copy(
                out[:, :, head_idx, :], psum.reshape((d, B, S)), name=inst_name(f"{name_tag}_tp_copy_h{head_idx}")
            )

        # 2D view for RMSNorm. nl.NkiTensor.reshape preserves parent strides,
        # generating correct ap patterns even when dst is a slice of a larger buffer.
        out_2d = out_tv.reshape((d, B * n_heads * S))

    # Pre-RoPE RMSNorm (variance spans all n_d_tiles per position; n_d_tiles=1 is the plain case).
    if rmsnorm_pre_enabled:
        _rms_norm_inplace(
            out_2d, rmsnorm_pre_eps, n_d_tiles=n_d_tiles, w=rmsnorm_pre_W, sbm=sbm, name_tag=f"{name_tag}_pre"
        )

    # RoPE (in-place). rotary_dim = cos.shape[0]*2. RoPE pairs channel c (first "even" half
    # [0:rotary_dim/2]) with channel c+rotary_dim/2 (second "odd" half); channels [rotary_dim:]
    # pass through. rotary_dim == d_head is full rotary; rotary_dim < d_head is partial.
    if enable_rope:
        rotary_half = sb_cos.shape[0]
        rotary_dim = rotary_half * 2
        pmax = nl.tile_size.pmax
        if n_d_tiles == 1:
            # d_head <= pmax: rotary channels are contiguous in the partition dim.
            if rotary_dim < out_2d.shape[0]:
                rope_view = out_2d[:rotary_dim, :].reshape((rotary_dim, B, n_heads, S))
                RoPE_sbuf(
                    rope_view,
                    sb_cos,
                    sb_sin,
                    rope_view,
                    convert_from_interleaved=not rope_contiguous_layout,
                    name_tag=name_tag,
                )
            else:
                RoPE_sbuf(
                    out, sb_cos, sb_sin, out, convert_from_interleaved=not rope_contiguous_layout, name_tag=name_tag
                )
        elif rotary_dim <= pmax:
            # d_head > pmax but rotary confined to d-tile 0 (e.g. Qwen3.5 rotary_dim=64): d-tile 0
            # occupies the first B*n_heads*S free columns and the rotary channels are its first
            # rotary_dim partitions.
            rope_view = out[:rotary_dim, : B * n_heads * S].reshape((rotary_dim, B, n_heads, S))
            RoPE_sbuf(
                rope_view,
                sb_cos,
                sb_sin,
                rope_view,
                convert_from_interleaved=not rope_contiguous_layout,
                name_tag=name_tag,
            )
        else:
            # d_head > pmax with rotary spanning d-tiles (e.g. Gemma d_head=256, full rotary_dim=256):
            # the even half [0:rotary_half] and odd half [rotary_half:rotary_dim] land in different
            # d-tiles laid out along the free dim, so RoPE_sbuf's partition-dim split does not apply.
            # Rotate the affected tiles directly (contiguous layout only; the tiled Q/K producer
            # always emits contiguous halves).
            kernel_assert(
                rope_contiguous_layout,
                "d_head>pmax rotary spanning d-tiles requires rope_contiguous_layout=True",
            )
            kernel_assert(
                rotary_dim <= 2 * pmax,
                f"rotary_dim={rotary_dim} > 2*pmax not supported (rotary may span at most 2 d-tiles)",
            )
            _rope_d_tiled_spanning(out, sb_cos, sb_sin, rotary_half, B, n_heads, S, sbm, name_tag=name_tag)

    # Post-RoPE RMSNorm
    if rmsnorm_post_enabled:
        _rms_norm_inplace(
            out_2d, rmsnorm_post_eps, n_d_tiles=n_d_tiles, w=rmsnorm_post_W, sbm=sbm, name_tag=f"{name_tag}_post"
        )

    if n_d_tiles == 1 and enable_rope and not rope_contiguous_layout:
        nisa.tensor_copy(dst_4d, out, name=inst_name(f"{name_tag}_rope_stage_copy"))


def _use_packed_qk_rope(
    B: int,
    S_tkg: int,
    q_heads: int,
    kv_heads: int,
    d_head: int,
    n_bxs_tiles: int,
    enable_rope: bool,
    rope_contiguous_layout: bool,
    rmsnorm_pre_enabled: bool,
    rmsnorm_post_enabled: bool,
) -> bool:
    """Use the GPT-OSS single-tile layout that packs Q-head pairs before RoPE (ported from c128).

    Opt-in: VLLM_NEURON_MEGA_PACKED_QK_ROPE=1 (it changes the instruction stream the DMA-order JSONs bind to).
    """
    return (
        _os.environ.get("VLLM_NEURON_MEGA_PACKED_QK_ROPE") == "1"
        and is_trn3_b1()
        and (B == 1 or S_tkg == 1)
        and q_heads == 8
        and kv_heads == 1
        and d_head == 64
        and n_bxs_tiles == 1
        and enable_rope
        and rope_contiguous_layout
        and not rmsnorm_pre_enabled
        and not rmsnorm_post_enabled
    )


def _can_attention_consume_row_tiled_q(
    *,
    qk_swapped: bool,
    is_block_kv: bool,
    K_cache: nl.NkiTensor,
    V_cache: nl.NkiTensor,
    active_blocks_table: Optional[nl.NkiTensor],
    B_attn: int,
    q_heads_attn: int,
    kv_heads: int,
    S_tkg: int,
    S_max_ctx: int,
    d_head: int,
    block_len: int,
    fp8_packed: bool,
    kv_quant: bool,
    enable_fa_s_prior_tiling: bool,
    sbm: SbufManager,
) -> bool:
    """Match attention_tkg's row-tiling decision before producing a duplicated Q.

    Mirrors atp.use_dma_transpose (_compute_tile_params) and atp.qk_row_tile_factor
    (_setup_block_kv_cache) in core/attention/attention_tkg.py; keep the three in step.
    """
    if not qk_swapped or not is_block_kv:
        return False

    bs = B_attn * kv_heads
    q_head = q_heads_attn // kv_heads
    resized_block_len, _ = resize_cache_block_len_for_attention_tkg_kernel(
        num_blocks_per_batch=active_blocks_table.shape[-1],
        block_len=block_len,
        lnc=nl.num_programs(0),
        p_max=nl.tile_size.pmax,
        bs=bs,
        q_head=q_head,
        s_active=S_tkg,
        full_sprior=S_max_ctx,
        enable_fa_s_prior_tiling=enable_fa_s_prior_tiling,
        fuse_rope=False,
    )

    is_fp8_kv = kv_quant and is_fp8_e4m3(K_cache.dtype) and is_fp8_e4m3(V_cache.dtype)
    k_prior_load_size = 2 if is_fp8_kv else sizeinbytes(K_cache.dtype)
    use_dma_transpose = k_prior_load_size == 2 and (not is_fp8_kv or fp8_packed) and d_head <= nl.tile_size.pmax
    if not fp8_packed and (
        resized_block_len < 8 or (resized_block_len <= 16 and d_head <= 16 and bs < 4 and nl.num_programs(0) == 2)
    ):
        use_dma_transpose = False

    min_block_len = 4 if fp8_packed else 2
    return sbm.is_auto_alloc() and d_head == 64 and resized_block_len >= min_block_len and use_dma_transpose


def _process_packed_qk_rope(
    QKV: nl.NkiTensor,
    Q_out: nl.NkiTensor,
    K_out: nl.NkiTensor,
    trig_packed: nl.NkiTensor,
    B: int,
    S: int,
    q_heads: int,
    d_head: int,
    sbm: SbufManager,
    quantize_k: bool,
    k_scale: Optional[nl.NkiTensor],
    kv_quant_dtype,
    q_scale: Optional[float],
    k_scale_sb: Optional[nl.NkiTensor],
    q_scale_sb: Optional[nl.NkiTensor],
) -> Optional[nl.NkiTensor]:
    """Extract Q/K pairs, apply RoPE in the packed layout, and write scaled Q (ported from c128)."""
    pfx = sbm.get_name_prefix()
    q_pair_count = q_heads // 2
    packed_slot_count = q_pair_count + 1
    tile_size = B * S

    # Slot 0 contains K/V; slots 1..4 each contain two adjacent Q heads.
    packed = sbm.alloc_stack(
        (2 * d_head, B, packed_slot_count, S),
        dtype=QKV.dtype,
        buffer=nl.sbuf,
    )
    for pair_idx in range(q_pair_count):
        pair_psum = nl.ndarray((2 * d_head, tile_size), dtype=QKV.dtype, buffer=nl.psum)
        nisa.nc_transpose(
            pair_psum,
            QKV[:, nl.ds(pair_idx * 2 * d_head, 2 * d_head)],
            name=inst_name(f"{pfx}packed_rope_q_tp_p{pair_idx}"),
        )
        nisa.tensor_copy(
            packed[:, :, pair_idx + 1, :],
            pair_psum.reshape((2 * d_head, B, S)),
            engine=nisa.vector_engine if pair_idx % 2 == 0 else nisa.scalar_engine,
            name=inst_name(f"{pfx}packed_rope_q_copy_p{pair_idx}"),
        )

    kv_psum = nl.ndarray((2 * d_head, tile_size), dtype=QKV.dtype, buffer=nl.psum)
    nisa.nc_transpose(kv_psum, QKV[:, nl.ds(q_heads * d_head, 2 * d_head)], name=inst_name(f"{pfx}packed_rope_kv_tp"))
    nisa.tensor_copy(
        packed[:, :, 0, :],
        kv_psum.reshape((2 * d_head, B, S)),
        engine=ref_engine(nisa.engine.vector),
        name=inst_name(f"{pfx}packed_rope_kv_copy"),
    )

    rotate = build_rotation_matrix(
        block_size=d_head,
        num_blocks=2,
        shifts=d_head // 2,
        dtype=QKV.dtype,
        negate=True,
        engine=nisa.scalar_engine,
        name_tag=f"{pfx}packed_rope_",
    )
    half_d = d_head // 2
    identity_shuffle = list(range(half_d))
    trig_source = trig_packed[:half_d, :, :, :]
    for block_idx in range(1, 4):
        block = nl.ds(block_idx * half_d, half_d)
        nisa.nc_stream_shuffle(
            trig_packed[block, :, :, :].reshape((half_d, 2 * tile_size)),
            trig_source.reshape((half_d, 2 * tile_size)),
            identity_shuffle,
            name=inst_name(f"{pfx}packed_rope_trig_bcast_k{block_idx}"),
        )

    packed_flat = packed.reshape((2 * d_head, packed_slot_count * tile_size))
    rotated_psum = nl.ndarray(packed_flat.shape, dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(rotated_psum, rotate, packed_flat, name=inst_name(f"{pfx}packed_rope_rotate_mm"))

    cos_packed = trig_packed[:, 0, :, :]
    sin_packed = trig_packed[:, 1, :, :]
    cos_broadcast = cos_packed.expand_dim(2).broadcast(2, packed_slot_count)
    sin_broadcast = sin_packed.expand_dim(2).broadcast(2, packed_slot_count)
    x_cos = sbm.alloc_stack(packed.shape, dtype=QKV.dtype, buffer=nl.sbuf)
    rotated_sin = sbm.alloc_stack(packed.shape, dtype=QKV.dtype, buffer=nl.sbuf)
    nisa.tensor_tensor(x_cos, packed, cos_broadcast, nl.multiply, name=inst_name(f"{pfx}packed_rope_cos_mul"))
    nisa.tensor_tensor(
        rotated_sin,
        rotated_psum.reshape(packed.shape),
        sin_broadcast,
        nl.multiply,
        name=inst_name(f"{pfx}packed_rope_sin_mul"),
    )
    nisa.tensor_tensor(packed, x_cos, rotated_sin, nl.add, name=inst_name(f"{pfx}packed_rope_add"))

    q_even = Q_out.slice(2, start=0, end=q_heads, step=2)
    q_odd = Q_out.slice(2, start=1, end=q_heads, step=2)
    q_even_src = packed[:d_head, :, 1:packed_slot_count, :]
    q_odd_src = packed[d_head : 2 * d_head, :, 1:packed_slot_count, :]
    if q_scale is None:
        nisa.tensor_copy(q_even, q_even_src, engine=nisa.vector_engine, name=inst_name(f"{pfx}packed_rope_q_even"))
        nisa.tensor_copy(q_odd, q_odd_src, engine=nisa.scalar_engine, name=inst_name(f"{pfx}packed_rope_q_odd"))
    else:
        operand = q_scale if q_scale_sb is None else q_scale_sb
        nisa.tensor_scalar(
            q_even,
            q_even_src,
            nl.multiply,
            operand,
            engine=nisa.vector_engine,
            name=inst_name(f"{pfx}packed_rope_q_even_scale"),
        )
        nisa.tensor_scalar(
            q_odd,
            q_odd_src,
            nl.multiply,
            operand,
            engine=nisa.scalar_engine,
            name=inst_name(f"{pfx}packed_rope_q_odd_scale"),
        )

    if quantize_k:
        k_view = packed[:d_head, :, 0:1, :].reshape((d_head, B * S))
        return _quantize_to_fp8(k_view, k_scale, sbm, kv_quant_dtype, scale_sb=k_scale_sb, name_tag="k_pre")
    nisa.tensor_copy(K_out, packed[:d_head, :, 0:1, :], name=inst_name(f"{pfx}packed_rope_k_out"))
    return None


def _QKV_processing(
    QKV: nl.NkiTensor,
    q_heads: int,
    kv_heads: int,
    B: int,
    S_tkg: int,
    d_head: int,
    n_bxs_tiles: int,
    bxs_tile: int,
    rmsnorm_pre_enabled: bool,
    rmsnorm_pre_eps: float,
    rmsnorm_pre_W_Q: Optional[nl.NkiTensor],
    rmsnorm_pre_W_K: Optional[nl.NkiTensor],
    cos: Optional[nl.NkiTensor],
    sin: Optional[nl.NkiTensor],
    rope_contiguous_layout: bool,
    rmsnorm_post_enabled: bool,
    rmsnorm_post_eps: float,
    rmsnorm_post_W_Q: Optional[nl.NkiTensor],
    rmsnorm_post_W_K: Optional[nl.NkiTensor],
    kv_quant: bool,
    kv_quant_dtype: Optional[str],
    k_scale: Optional[nl.NkiTensor],
    v_scale: Optional[nl.NkiTensor],
    io_dtype,
    sbm: SbufManager,
    packed_q_scale: Optional[float] = None,
    packed_k_scale_sb: Optional[nl.NkiTensor] = None,
    packed_q_scale_sb: Optional[nl.NkiTensor] = None,
    row_tile_q_for_attention: bool = False,
) -> Tuple[nl.NkiTensor, nl.NkiTensor, nl.NkiTensor, Optional[nl.NkiTensor]]:
    """
    Unified Q/K/V processing with tiling. For each tile:
      1. Load QKV tile to SBUF (from HBM for large batch, or use QKV directly if already in SBUF)
      2. Process Q and K via _process_head_group (transpose, optional pre-RoPE RMSNorm, optional RoPE, optional post-RoPE RMSNorm)
      3. Extract V and copy to HBM

    Args:
        QKV: [B*S, I] @ SBUF or HBM - concatenated Q/K/V projections where I = d*(q_heads+2)
        q_heads: number of query heads
        kv_heads: number of key/value heads
        B: batch size
        S_tkg: sequence length (tokens per batch)
        d_head: head dimension
        n_bxs_tiles: number of tiles for B*S dimension (1 = small batch, >1 = large batch)
        bxs_tile: tile size for B*S dimension
        rmsnorm_pre_enabled: Apply RMSNorm before RoPE
        rmsnorm_pre_eps: Pre-RoPE RMSNorm epsilon
        rmsnorm_pre_W_Q: Pre-RoPE Q gamma weights (optional)
        rmsnorm_pre_W_K: Pre-RoPE K gamma weights (optional)
        cos: RoPE cosine embeddings (None = skip RoPE)
        sin: RoPE sine embeddings (None = skip RoPE)
        rope_contiguous_layout: True for contiguous halves, False for interleaved
        rmsnorm_post_enabled: Apply RMSNorm after RoPE
        rmsnorm_post_eps: Post-RoPE RMSNorm epsilon
        rmsnorm_post_W_Q: Post-RoPE Q weights (optional)
        rmsnorm_post_W_K: Post-RoPE K weights (optional)
        kv_quant: whether to quantize K/V to FP8
        kv_quant_dtype: target dtype for quantized KV cache
        k_scale: scale for K quantization (optional)
        v_scale: scale for V quantization (optional)
        io_dtype: input/output dtype
        sbm: SBUF memory manager

    Returns:
        Q_sb: [d_head, B*q_heads*S_tkg] @ SBUF
        K_sb: [d_head, B*kv_heads*S_tkg] @ SBUF (fp8 if kv_quant)
        V_hbm: [B, kv_heads, S_tkg, d_head] @ HBM (fp8 if kv_quant)
        V_sb: [B*kv_heads*S_tkg, d_head] @ SBUF for small batch KV cache update, None for large batch
    """
    I = d_head * (q_heads + 2 * kv_heads)
    enable_rope = cos != None and sin != None
    use_packed_qk_rope = _use_packed_qk_rope(
        B=B,
        S_tkg=S_tkg,
        q_heads=q_heads,
        kv_heads=kv_heads,
        d_head=d_head,
        n_bxs_tiles=n_bxs_tiles,
        enable_rope=enable_rope,
        rope_contiguous_layout=rope_contiguous_layout,
        rmsnorm_pre_enabled=rmsnorm_pre_enabled,
        rmsnorm_post_enabled=rmsnorm_post_enabled,
    )
    # A row-tiled (2*d_head) Q lets attention_tkg skip its own replication copy.
    produce_row_tiled_q = use_packed_qk_rope and packed_q_scale is not None and row_tile_q_for_attention

    # d_head > 128: Q/K are produced in the tiled [nl.tile_size.pmax, n_d_tiles*B*H*S] layout that
    # mainline attention_tkg's native d>128 path consumes (d-tile outermost). The tiled
    # producer fills the FULL-batch buffer in one shot, so it requires a single BxS tile.
    n_d_tiles = d_head // nl.tile_size.pmax
    is_d_tiled = n_d_tiles > 1
    if is_d_tiled:
        kernel_assert(
            n_bxs_tiles == 1,
            f"d_head>128 tiled Q/K path requires B*S_tkg <= pmax (single tile), got n_bxs_tiles={n_bxs_tiles}",
        )
        Q_sb = sbm.alloc_stack((nl.tile_size.pmax, n_d_tiles * B * q_heads * S_tkg), dtype=io_dtype, buffer=nl.sbuf)
        K_sb = sbm.alloc_stack((nl.tile_size.pmax, n_d_tiles * B * kv_heads * S_tkg), dtype=io_dtype, buffer=nl.sbuf)
    else:
        # Allocate full output buffers
        q_pdim = 2 * d_head if produce_row_tiled_q else d_head
        Q_sb = sbm.alloc_stack((q_pdim, B * q_heads * S_tkg), dtype=io_dtype, buffer=nl.sbuf)
        K_sb = sbm.alloc_stack((d_head, B * kv_heads * S_tkg), dtype=io_dtype, buffer=nl.sbuf)
    V_hbm = nl.ndarray(
        (B, kv_heads, S_tkg, d_head),
        dtype=kv_quant_dtype if kv_quant else io_dtype,
        buffer=scratch_hbm(),
        name=f"{sbm.get_name_prefix()}v_attention_hbm",
    )

    # Load RoPE embeddings to SBUF if needed
    sb_cos, sb_sin, packed_trig = None, None, None
    if enable_rope:
        if use_packed_qk_rope:
            # [2*d_head, cos|sin, B, S]: rows [:d_head/2] loaded here, replicated to all four
            # d_head/2 blocks inside _process_packed_qk_rope.
            half_d = d_head // 2
            packed_trig = sbm.alloc_stack((2 * d_head, 2, B, S_tkg), dtype=cos.dtype, buffer=nl.sbuf)
            for trig_idx, (trig, trig_tag) in enumerate(((cos, "cos"), (sin, "sin"))):
                if trig.buffer == nl.sbuf:
                    nisa.tensor_copy(
                        packed_trig[:half_d, trig_idx, :, :],
                        trig,
                        engine=nisa.vector_engine,
                        name=inst_name(f"{sbm.get_name_prefix()}packed_rope_{trig_tag}_copy"),
                    )
                else:
                    nisa.dma_copy(
                        packed_trig[:half_d, trig_idx, :, :],
                        trig,
                        name=dma_name(f"{sbm.get_name_prefix()}packed_rope_{trig_tag}_load"),
                    )
        else:
            sb_cos = _to_sbuf(cos, sbm, name_tag="rope_cos")
            sb_sin = _to_sbuf(sin, sbm, name_tag="rope_sin")

    # Q_4d/K_4d are only used by the d<=128 (non-d-tiled) _process_head_group path below.
    if not is_d_tiled:
        Q_4d = Q_sb[:d_head].reshape((d_head, B, q_heads, S_tkg))
        K_4d = K_sb.reshape((d_head, B, kv_heads, S_tkg))

    packed_K_quantized = None

    for tile_idx in range(n_bxs_tiles):
        tile_start = tile_idx * bxs_tile
        tile_size = min(bxs_tile, B * S_tkg - tile_start)
        tile_B = tile_size // S_tkg
        tile_b_start = tile_start // S_tkg

        # Load QKV tile to SBUF if QKV is on HBM, otherwise use directly
        if QKV.buffer != nl.sbuf:
            qkv_sb = sbm.alloc_stack((tile_size, I), dtype=io_dtype, buffer=nl.sbuf)
            qkv_tile = QKV.slice(0, start=tile_start, end=tile_start + tile_size)
            nisa.dma_copy(qkv_sb, qkv_tile, name=dma_name(f"qkv_tile_load_t{tile_start}"))
        else:
            qkv_sb = QKV

        # Slice cos/sin for this tile. Use nl.NkiTensor so the slice's parent strides survive
        # the rewrap inside RoPE_sbuf; a bare ndarray slice would lose its parent strides.
        tile_cos, tile_sin = None, None
        if enable_rope and not use_packed_qk_rope:
            tile_cos = sb_cos.slice(1, start=tile_b_start, end=tile_b_start + tile_B)
            tile_sin = sb_sin.slice(1, start=tile_b_start, end=tile_b_start + tile_B)

        # Process Q. d>128 uses the tiled producer (writes full-batch tiled Q_sb); else the
        # mainline per-tile head group.
        if is_d_tiled:
            _process_head_group(
                dst_4d=None,
                QKV=qkv_sb,
                qkv_offset=0,
                rmsnorm_pre_enabled=rmsnorm_pre_enabled,
                rmsnorm_pre_eps=rmsnorm_pre_eps,
                rmsnorm_pre_W=rmsnorm_pre_W_Q,
                enable_rope=enable_rope,
                sb_cos=tile_cos,
                sb_sin=tile_sin,
                rope_contiguous_layout=rope_contiguous_layout,
                rmsnorm_post_enabled=rmsnorm_post_enabled,
                rmsnorm_post_eps=rmsnorm_post_eps,
                rmsnorm_post_W=rmsnorm_post_W_Q,
                sbm=sbm,
                n_d_tiles=n_d_tiles,
                d_tiled_out=Q_sb,
                n_heads=q_heads,
                d=d_head,
                B=B,
                S=S_tkg,
                name_tag=f"q_t{tile_start}",
            )
            _process_head_group(
                dst_4d=None,
                QKV=qkv_sb,
                qkv_offset=d_head * q_heads,
                rmsnorm_pre_enabled=rmsnorm_pre_enabled,
                rmsnorm_pre_eps=rmsnorm_pre_eps,
                rmsnorm_pre_W=rmsnorm_pre_W_K,
                enable_rope=enable_rope,
                sb_cos=tile_cos,
                sb_sin=tile_sin,
                rope_contiguous_layout=rope_contiguous_layout,
                rmsnorm_post_enabled=rmsnorm_post_enabled,
                rmsnorm_post_eps=rmsnorm_post_eps,
                rmsnorm_post_W=rmsnorm_post_W_K,
                sbm=sbm,
                n_d_tiles=n_d_tiles,
                d_tiled_out=K_sb,
                n_heads=kv_heads,
                d=d_head,
                B=B,
                S=S_tkg,
                name_tag=f"k_t{tile_start}",
            )
        elif use_packed_qk_rope:
            packed_K_quantized = _process_packed_qk_rope(
                QKV=qkv_sb,
                Q_out=Q_4d,
                K_out=K_4d,
                trig_packed=packed_trig,
                B=B,
                S=S_tkg,
                q_heads=q_heads,
                d_head=d_head,
                sbm=sbm,
                quantize_k=kv_quant,
                k_scale=k_scale,
                kv_quant_dtype=kv_quant_dtype,
                q_scale=packed_q_scale,
                k_scale_sb=packed_k_scale_sb,
                q_scale_sb=packed_q_scale_sb,
            )
            if produce_row_tiled_q:
                nisa.tensor_copy(
                    Q_sb[d_head : 2 * d_head],
                    Q_sb[:d_head],
                    engine=nisa.scalar_engine,
                    name=inst_name(f"{sbm.get_name_prefix()}packed_q_row_tile_copy"),
                )
        else:
            # Process Q tile directly into Q_sb's [:, tile_b_start:tile_b_start+tile_B, :, :] slice
            _process_head_group(
                dst_4d=Q_4d.slice(1, start=tile_b_start, end=tile_b_start + tile_B),
                QKV=qkv_sb,
                qkv_offset=0,
                rmsnorm_pre_enabled=rmsnorm_pre_enabled,
                rmsnorm_pre_eps=rmsnorm_pre_eps,
                rmsnorm_pre_W=rmsnorm_pre_W_Q,
                enable_rope=enable_rope,
                sb_cos=tile_cos,
                sb_sin=tile_sin,
                rope_contiguous_layout=rope_contiguous_layout,
                rmsnorm_post_enabled=rmsnorm_post_enabled,
                rmsnorm_post_eps=rmsnorm_post_eps,
                rmsnorm_post_W=rmsnorm_post_W_Q,
                sbm=sbm,
                name_tag=f"q_t{tile_start}",
            )

            # Process K tile directly into K_sb's [:, tile_b_start:tile_b_start+tile_B, :, :] slice
            _process_head_group(
                dst_4d=K_4d.slice(1, start=tile_b_start, end=tile_b_start + tile_B),
                QKV=qkv_sb,
                qkv_offset=d_head * q_heads,
                rmsnorm_pre_enabled=rmsnorm_pre_enabled,
                rmsnorm_pre_eps=rmsnorm_pre_eps,
                rmsnorm_pre_W=rmsnorm_pre_W_K,
                enable_rope=enable_rope,
                sb_cos=tile_cos,
                sb_sin=tile_sin,
                rope_contiguous_layout=rope_contiguous_layout,
                rmsnorm_post_enabled=rmsnorm_post_enabled,
                rmsnorm_post_eps=rmsnorm_post_eps,
                rmsnorm_post_W=rmsnorm_post_W_K,
                sbm=sbm,
                name_tag=f"k_t{tile_start}",
            )

        # Extract V from QKV to SBUF, then copy to HBM for attention_tkg.
        if kv_heads == 1:
            V_tile_sb = sbm.alloc_stack((tile_size, d_head), dtype=io_dtype, buffer=nl.sbuf)
            nisa.tensor_copy(
                V_tile_sb,
                qkv_sb[:, nl.ds(d_head * (q_heads + kv_heads), d_head)],
                name=inst_name(f"qkv_v_extract_t{tile_start}"),
            )
            if kv_quant:
                V_tile_sb = _quantize_to_fp8(V_tile_sb, v_scale, sbm, kv_quant_dtype, name_tag=f"v_t{tile_start}")
            V_hbm_view = (V_hbm.reshape((B * S_tkg, d_head))).slice(0, start=tile_start, end=tile_start + tile_size)
            # KV_V_STORE_ENGINE=sync|scalar: issue the new-token V store from that HWDGE queue. Left to the
            # compiler it lands on the Scalar queue, where on SWA layers it sits behind the gate/up weight
            # stream and holds the active-V loads that read it back. Same bytes, same order.
            _kv_v_eng = _os.environ.get("VLLM_NEURON_MEGA_KV_V_STORE_ENGINE", "")
            _kv_v_kw = dict(engine=getattr(nisa.engine, _kv_v_eng), dge_mode=nisa.dge_mode.hwdge) if _kv_v_eng else {}
            nisa.dma_copy(V_hbm_view, V_tile_sb, name=dma_name(f"kv_v_new_store_t{tile_start}"), **_kv_v_kw)
        else:
            # Multi-KV-head V extraction. QKV packs V as [tile_B*S, kv_heads*d_head] (token-major);
            # V_hbm is [B, kv_heads, S_tkg, d_head])
            v_all_sb = sbm.alloc_stack((tile_size, kv_heads * d_head), dtype=io_dtype, buffer=nl.sbuf)
            nisa.tensor_copy(
                v_all_sb,
                qkv_sb[:, nl.ds(d_head * (q_heads + kv_heads), kv_heads * d_head)],
                name=inst_name(f"qkv_v_extract_multi_t{tile_start}"),
            )
            if kv_quant:
                v_all_sb = _quantize_to_fp8(v_all_sb, v_scale, sbm, kv_quant_dtype, name_tag=f"v_t{tile_start}")
            V_hbm_flat = V_hbm.reshape((B * kv_heads * S_tkg, d_head))
            for batch_idx in range(tile_B):
                src_start = batch_idx * S_tkg
                flat_dst = (tile_b_start + batch_idx) * kv_heads * S_tkg
                for kv_head_idx in range(kv_heads):
                    nisa.dma_copy(
                        V_hbm_flat[nl.ds(flat_dst + kv_head_idx * S_tkg, S_tkg), :],
                        v_all_sb[nl.ds(src_start, S_tkg), nl.ds(kv_head_idx * d_head, d_head)],
                        name=dma_name(f"kv_v_new_store_multi_b{tile_b_start + batch_idx}_h{kv_head_idx}"),
                    )

    # Quantize K to FP8 for attention when kv_quant=True
    if packed_K_quantized is not None:
        K_sb = packed_K_quantized
    elif kv_quant:
        K_sb = _quantize_to_fp8(K_sb, k_scale, sbm, kv_quant_dtype, name_tag="k")

    # For small batch (single tile), keep V in SBUF for KV cache update.
    V_sb = V_tile_sb if kv_heads == 1 and n_bxs_tiles == 1 else None

    return Q_sb, K_sb, V_hbm, V_sb


def _rms_norm_inplace(
    x: nl.NkiTensor,
    eps: float,
    n_d_tiles: int = 1,
    w: Optional[nl.NkiTensor] = None,
    sbm: Optional[SbufManager] = None,
    name_tag: str = "",
) -> None:
    """
    RMS normalization in-place: x / sqrt(mean(x^2) + eps), optionally scaled by w.
    Computed in fp32, result written back to x in original dtype.

    Supports d_head > pmax via d-tiling: x is (nl.tile_size.pmax, n_d_tiles * BnS) where
    each d-tile's BnS elements are contiguous. The variance is computed across
    all d-tiles for each (batch, head, seq) position. For d_head <= pmax the caller
    leaves n_d_tiles=1 and this is the plain [d_head, BnS] normalization.

    Args:
        x: [nl.tile_size.pmax, n_d_tiles * BnS] @ SBUF - input tensor, modified in-place.
            For d_head <= pmax, n_d_tiles=1 and this is [d_head, BnS].
        eps: epsilon for numerical stability
        n_d_tiles: number of d-tiles = d_head // pmax (1 for d_head <= pmax).
        w: [d_head, 1] @ HBM - optional scale gamma weights (d_head = n_d_tiles * pmax).
        sbm: SBUF memory manager
    """
    p_dim, total_free = x.shape
    kernel_assert(p_dim == nl.tile_size.pmax, f"partition dim must be {nl.tile_size.pmax}, got {p_dim}")

    d_head = n_d_tiles * nl.tile_size.pmax
    BnS = total_free // n_d_tiles

    # Setup constants
    ones_sb = sbm.alloc_stack((nl.tile_size.pmax, nl.tile_size.pmax), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(ones_sb, 1.0, name=inst_name(f"rmsnorm_ones_{name_tag}"))
    eps_sb = sbm.alloc_stack((nl.tile_size.pmax, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(eps_sb, eps, name=inst_name(f"rmsnorm_eps_{name_tag}"))

    fmax = nl.tile_size.gemm_moving_fmax

    # Compute x^2 in fp32 (elementwise, no cross-position/tile dependency, so done in one shot
    # over the full [pmax, n_d_tiles * BnS] input).
    x_squared = sbm.alloc_stack((nl.tile_size.pmax, total_free), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(x_squared, x, x, nl.multiply, name=inst_name(f"rmsnorm_xsq_{name_tag}"))

    rsqrt_sb = sbm.alloc_stack((nl.tile_size.pmax, BnS), dtype=nl.float32, buffer=nl.sbuf)
    for t_start in range(0, BnS, fmax):
        t_size = min(fmax, BnS - t_start)
        # Compute sum(x^2) via matmul with all-ones matrix. For n_d_tiles>1 the d channels span
        # n_d_tiles free-dim tiles, so accumulate their partial sums in PSUM (n_d_tiles==1 is a
        # single matmul, identical to the non-tiled path).
        psum_sb = nl.ndarray((nl.tile_size.pmax, t_size), dtype=nl.float32, buffer=nl.psum)
        for i_d in range(n_d_tiles):
            # Repeated matmuls into the same PSUM auto-accumulate; leave the accumulate flag
            # unset (let the compiler decide) so it is consistent across all d-tile matmuls
            # (mixing set/unset flags into one PSUM is rejected by NCC_ILMM003).
            nisa.nc_matmul(
                psum_sb,
                stationary=ones_sb,
                moving=x_squared[:, nl.ds(i_d * BnS + t_start, t_size)],
                name=inst_name(f"rmsnorm_sumsq_mm_{name_tag}_t{t_start}_d{i_d}"),
            )

        # Compute rsqrt(mean(x^2) + eps); mean divides by d_head (across all d-tiles).
        nisa.activation(
            dst=rsqrt_sb[:, nl.ds(t_start, t_size)],
            op=nl.rsqrt,
            data=psum_sb,
            bias=eps_sb,
            scale=1.0 / d_head,
            name=inst_name(f"rmsnorm_rsqrt_{name_tag}_t{t_start}"),
        )

    # Normalize each d-tile: x * rsqrt, optionally scaled by w
    for i_d in range(n_d_tiles):
        x_tile_view = x[:, nl.ds(i_d * BnS, BnS)]
        out_sb = sbm.alloc_stack((nl.tile_size.pmax, BnS), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(
            out_sb, x_tile_view, rsqrt_sb, nl.multiply, name=inst_name(f"rmsnorm_norm_{name_tag}_d{i_d}")
        )

        # Optional scaling by weights (this d-tile's pmax-wide slice of the [d_head, 1] gamma)
        if w is not None:
            w_sb = sbm.alloc_stack((nl.tile_size.pmax, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(
                w_sb,
                w.reshape((d_head, 1))[nl.ds(i_d * nl.tile_size.pmax, nl.tile_size.pmax), :],
                name=dma_name(f"rmsnorm_gamma_load_{name_tag}_d{i_d}"),
            )
            nisa.tensor_scalar(
                dst=out_sb,
                data=out_sb,
                op0=nl.multiply,
                operand0=w_sb,
                name=inst_name(f"rmsnorm_gamma_scale_{name_tag}_d{i_d}"),
            )

        # Copy result back to x with original dtype
        nisa.tensor_copy(dst=x_tile_view, src=out_sb, name=inst_name(f"rmsnorm_writeback_{name_tag}_d{i_d}"))


############################# KV cache update logic #############################


def _kv_cache_update(
    K_cache: nl.NkiTensor,
    V_cache: nl.NkiTensor,
    K_tkg: nl.NkiTensor,
    V_tkg: nl.NkiTensor,
    kv_cache_update_idx: nl.NkiTensor,
    B: int,
    d_head: int,
    S_tkg: int,
    S_max_ctx: int,
    K_cache_transposed: bool,
    is_block_kv: bool,
    fp8_packed: bool = False,
    oob_skip: bool = False,
) -> Tuple[nl.NkiTensor, nl.NkiTensor]:
    """
    Update KV cache with new tokens for token generation.

    Args:
        K_cache: K cache @ HBM
            - Block KV: [num_blocks, block_len, d_head] (or [num_blocks, block_len // 2, d_head, 2] fp8 when fp8_packed)
            - Flat transposed: [B, d_head, S_max_ctx]
            - Flat: [B, S_max_ctx, d_head]
        V_cache: V cache @ HBM
            - Block KV: [num_blocks, block_len, d_head]
            - Flat: [B, S_max_ctx, d_head]
        K_tkg: [d_head, B*S_tkg] @ SBUF
        V_tkg: [B*S_tkg, d_head] @ SBUF or [B, 1, S_tkg, d_head] @ HBM
        kv_cache_update_idx: per-token cache write positions
            - Block KV: [B, S_tkg]
            - Flat KV: [B / kv_heads, 1],
              broadcast across the kv-fold at the consumption site)
        B: cache batch size (= caller's batch * kv_heads when folded)
        d_head: head dimension
        S_tkg: number of new tokens
        S_max_ctx: max cache sequence length
        K_cache_transposed: K cache layout flag
        is_block_kv: block KV cache flag
        fp8_packed: when True with block KV, K_cache is fp8 [num_blocks, block_len // 2, d_head, 2];
            uses parity-split load-modify-store DMA.
        oob_skip: when True, flat-cache write DMAs use oob_mode.skip so out-of-bounds update
            indices drop the write instead of erroring. Set by CP. Defaults to oob_mode.error.

    Returns:
        Updated (K_cache, V_cache) - modified in-place
    """

    if is_block_kv:
        kernel_assert(
            kv_cache_update_idx.shape == (B, S_tkg),
            f"kv_cache_update_idx shape mismatch: expected {(B, S_tkg)}, got {kv_cache_update_idx.shape}",
        )
    else:
        kernel_assert(
            kv_cache_update_idx.shape == (B, 1),
            f"kv_cache_update_idx shape mismatch for flat KV: expected {(B, 1)}, got {kv_cache_update_idx.shape}",
        )

    if is_block_kv:
        _update_block_cache(K_cache, V_cache, K_tkg, V_tkg, kv_cache_update_idx, S_tkg, B, fp8_packed=fp8_packed)
    elif S_tkg == 1 and B > 1 and (not K_cache_transposed or B > 16):
        # vector DMA with indirect addressing, tiled over batch dim. Bug for S_tkg > 1.
        _update_flat_cache_batched(
            K_cache,
            V_cache,
            K_tkg,
            V_tkg,
            kv_cache_update_idx,
            S_tkg,
            S_max_ctx,
            B,
            d_head,
            K_cache_transposed=K_cache_transposed,
            oob_skip=oob_skip,
        )
    else:
        # per-batch scalar DMA
        _update_flat_cache(
            K_cache,
            V_cache,
            K_tkg,
            V_tkg,
            K_cache_transposed,
            kv_cache_update_idx,
            S_tkg,
            S_max_ctx,
            B,
            d_head,
            oob_skip=oob_skip,
        )


def _update_flat_cache_batched(
    K_cache: nl.NkiTensor,
    V_cache: nl.NkiTensor,
    K_tkg: nl.NkiTensor,
    V_tkg: nl.NkiTensor,
    kv_cache_update_idx: nl.NkiTensor,
    S_tkg: int,
    S_max_ctx: int,
    B: int,
    d_head: int,
    K_cache_transposed: bool = False,
    oob_skip: bool = False,
) -> None:
    """
    Update flat (non-block) KV cache with new tokens using batched DMA operations.

    This optimized version writes batches in vector DMA operations using vector_offset
    for indirect addressing.
    Tiles over the batch dimension in chunks of pmax to support B > pmax.
    Currently assuming consecutive tokens due to NKILIB-693

    Args:
        K_cache: [B, S_max_ctx, d_head] or [B, d_head, S_max_ctx] K cache in HBM
        V_cache: [B, S_max_ctx, d_head] V cache in HBM
        K_tkg: [d_head, B*S_tkg] new K tokens in SBUF
        V_tkg: [B*S_tkg, d_head] @ SBUF or [B, 1, S_tkg, d_head] @ HBM
        kv_cache_update_idx: [B, 1] start write position per batch (consecutive tokens assumed)
        S_tkg: number of new tokens per batch (must be 1)
        S_max_ctx: maximum cache sequence length
        B: batch size
        d_head: head dimension
        oob_skip: when True, write DMAs use oob_mode.skip so out-of-bounds indices
            (CP non-owning ranks) silently drop the write. Defaults to oob_mode.error.
    """
    dma_oob_mode = oob_mode.skip if oob_skip else oob_mode.error

    # Validate sharding configuration
    _, n_prgs, prg_id = get_verified_program_sharding_info("kv_cache update", (0, 1), 2)
    kernel_assert(n_prgs <= 2, f"Expected lnc in [1,2], got {n_prgs}")
    kernel_assert(S_tkg == 1, f"_update_flat_cache_batched() only supports S_tkg=1, got {S_tkg}")

    # Validate tensor shapes
    if K_cache_transposed:
        kernel_assert(
            K_cache.shape == (B, d_head, S_max_ctx),
            f"K_cache shape mismatch: expected {(B, d_head, S_max_ctx)}, got {K_cache.shape}",
        )
    else:
        kernel_assert(
            K_cache.shape == (B, S_max_ctx, d_head),
            f"K_cache shape mismatch: expected {(B, S_max_ctx, d_head)}, got {K_cache.shape}",
        )
    kernel_assert(
        V_cache.shape == (B, S_max_ctx, d_head),
        f"V_cache shape mismatch: expected {(B, S_max_ctx, d_head)}, got {V_cache.shape}",
    )
    kernel_assert(
        K_tkg.shape == (d_head, B * S_tkg),
        f"K_tkg shape mismatch: expected {(d_head, B * S_tkg)}, got {K_tkg.shape}",
    )

    tile_sz = nl.tile_size.pmax
    v_on_hbm = V_tkg.buffer != nl.sbuf

    # token_indices are used by V update and non-transposed K update.
    # When K_cache_transposed=True and lnc=2, lnc=1 computes its own k_token_indices,
    # so token_indices would be unused on lnc=1, causing a compiler error.
    needs_token_indices = n_prgs == 1 or prg_id == 0 or not K_cache_transposed

    for b_start in range(0, B, tile_sz):
        tile_B = min(tile_sz, B - b_start)

        # Compute absolute token indices for this tile:
        #   token_indices[b] = kv_cache_update_idx[b] + b * S_max_ctx
        if needs_token_indices:
            token_indices = nl.ndarray((tile_B, 1), dtype=nl.uint32, buffer=nl.sbuf)
            nisa.dma_copy(
                token_indices,
                kv_cache_update_idx[nl.ds(b_start, tile_B), 0],
                name=dma_name(f"flat_batched_token_idx_load_b{b_start}"),
            )
            batch_offset = nl.ndarray((tile_B, 1), dtype=nl.uint32, buffer=nl.sbuf)
            nisa.iota(
                batch_offset,
                [[0, 1]],
                offset=b_start * S_max_ctx,
                channel_multiplier=S_max_ctx,
                name=inst_name(f"flat_batched_batch_offset_b{b_start}"),
            )
            nisa.tensor_tensor(
                token_indices,
                token_indices,
                batch_offset,
                nl.add,
                name=inst_name(f"flat_batched_token_idx_add_b{b_start}"),
            )

        # V tile: Vector DGE requires source in SBUF, so load from HBM if needed
        if v_on_hbm:
            v_tile = nl.ndarray((tile_B, d_head), dtype=V_tkg.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                v_tile,
                V_tkg.reshape((B * S_tkg, d_head))[nl.ds(b_start, tile_B), :],
                name=dma_name(f"flat_batched_v_load_b{b_start}"),
            )
        else:
            v_tile = V_tkg  # single tile

        # Vector DMA with indirect addressing:
        # - Reshape cache to (B*S_max_ctx, d_head) so each row has stride d_head
        # - vector_offset provides per-batch row indices: token_indices[b]
        # - DMA engine scales token_indices[b] by d_head (stride of indirect_dim=0)

        # Update V_cache on lnc=0
        if n_prgs == 1 or prg_id == 0:
            nisa.dma_copy(
                dst=V_cache.reshape((B * S_max_ctx, d_head)).ap(
                    pattern=[[1, tile_B], [d_head, S_tkg], [1, d_head]],
                    offset=0,
                    vector_offset=token_indices,
                    indirect_dim=0,
                ),
                src=v_tile.ap(pattern=[[S_tkg * d_head, tile_B], [d_head, S_tkg], [1, d_head]]),
                oob_mode=dma_oob_mode,
                name=dma_name(f"flat_batched_v_cache_scatter_b{b_start}"),
            )

        # Update K_cache on lnc=1
        if n_prgs == 1 or prg_id == 1:
            # Transpose K tile: (d_head, tile_B) → (tile_B, d_head)
            K_tile_sb = nl.ndarray((tile_B * S_tkg, d_head), dtype=K_tkg.dtype, buffer=nl.sbuf)
            _transpose_sbuf(
                K_tkg[:, nl.ds(b_start * S_tkg, tile_B * S_tkg)], K_tile_sb, name_tag=f"flat_batched_b{b_start}"
            )

            if K_cache_transposed:
                # K_cache [B, d_head, S_max_ctx] — strided scatter
                # k_token_indices[b] = b * d_head * S_max_ctx + idx[b]
                k_token_indices = nl.ndarray((tile_B, 1), dtype=nl.uint32, buffer=nl.sbuf)
                k_batch_offset = nl.ndarray((tile_B, 1), dtype=nl.uint32, buffer=nl.sbuf)
                nisa.iota(
                    k_batch_offset,
                    [[0, 1]],
                    offset=b_start * d_head * S_max_ctx,
                    channel_multiplier=d_head * S_max_ctx,
                    name=inst_name(f"flat_batched_k_batch_offset_b{b_start}"),
                )
                nisa.dma_copy(
                    k_token_indices,
                    kv_cache_update_idx[nl.ds(b_start, tile_B), 0],
                    name=dma_name(f"flat_batched_k_token_idx_load_b{b_start}"),
                )
                nisa.tensor_tensor(
                    k_token_indices,
                    k_token_indices,
                    k_batch_offset,
                    nl.add,
                    name=inst_name(f"flat_batched_k_token_idx_add_b{b_start}"),
                )

                nisa.dma_copy(
                    dst=K_cache.reshape((B * d_head * S_max_ctx,)).ap(
                        pattern=[[1, tile_B], [S_max_ctx, d_head], [1, S_tkg]],
                        offset=0,
                        vector_offset=k_token_indices,
                        indirect_dim=0,
                    ),
                    src=K_tile_sb.ap(pattern=[[d_head, tile_B], [1, d_head], [1, S_tkg]]),
                    oob_mode=dma_oob_mode,
                    name=dma_name(f"flat_batched_k_cache_scatter_tp_b{b_start}"),
                )
            else:
                # K_cache [B, S_max_ctx, d_head] — same pattern as V
                nisa.dma_copy(
                    dst=K_cache.reshape((B * S_max_ctx, d_head)).ap(
                        pattern=[[1, tile_B], [d_head, S_tkg], [1, d_head]],
                        offset=0,
                        vector_offset=token_indices,
                        indirect_dim=0,
                    ),
                    src=K_tile_sb.ap(pattern=[[S_tkg * d_head, tile_B], [d_head, S_tkg], [1, d_head]]),
                    oob_mode=dma_oob_mode,
                    name=dma_name(f"flat_batched_k_cache_scatter_b{b_start}"),
                )


def _update_flat_cache(
    K_cache: nl.NkiTensor,
    V_cache: nl.NkiTensor,
    K_tkg: nl.NkiTensor,
    V_tkg: nl.NkiTensor,
    K_cache_transposed: bool,
    kv_cache_update_idx: nl.NkiTensor,
    S_tkg: int,
    S_max_ctx: int,
    B: int,
    d_head: int,
    oob_skip: bool = False,
) -> None:
    """
    Update flat (non-block) KV cache with new tokens using per-batch scalar_offset.

    This version iterates over batches and uses scalar_offset for indirect addressing.
    Supports any B*S_tkg via tiled K transpose. When V_tkg is on HBM, V is loaded
    per-batch.

    Args:
        K_cache: [B, d_head, S_max_ctx] if transposed else [B, S_max_ctx, d_head] @ HBM
        V_cache: [B, S_max_ctx, d_head] @ HBM
        K_tkg: [d_head, B*S_tkg] @ SBUF
        V_tkg: [B*S_tkg, d_head] @ SBUF or [B, 1, S_tkg, d_head] @ HBM
        K_cache_transposed: K cache layout flag
        kv_cache_update_idx: [B, 1] start write position per batch (consecutive tokens assumed)
        S_tkg: number of new tokens per batch
        S_max_ctx: maximum cache sequence length
        B: batch size
        d_head: head dimension
        oob_skip: when True, write DMAs use oob_mode.skip so out-of-bounds indices
            (CP non-owning ranks) silently drop the write. Defaults to oob_mode.error.
    """
    dma_oob_mode = oob_mode.skip if oob_skip else oob_mode.error

    _, n_prgs, prg_id = get_verified_program_sharding_info("kv_cache update", (0, 1), 2)
    kernel_assert(n_prgs <= 2, f"Expected lnc in [1,2], got {n_prgs}")

    v_on_hbm = V_tkg.buffer != nl.sbuf

    # Validate tensor shapes
    kernel_assert(
        V_cache.shape == (B, S_max_ctx, d_head),
        f"V_cache shape mismatch: expected {(B, S_max_ctx, d_head)}, got {V_cache.shape}",
    )
    kernel_assert(
        K_tkg.shape == (d_head, B * S_tkg),
        f"K_tkg shape mismatch: expected {(d_head, B * S_tkg)}, got {K_tkg.shape}",
    )

    # Tiled K transpose for non-transposed K cache
    if not K_cache_transposed and (n_prgs == 1 or prg_id == 1):
        K_transposed_sb, tile_sz = _tiled_k_transpose(K_tkg, B, S_tkg)

    # Update V_cache on lnc=0
    if n_prgs == 1 or prg_id == 0:
        start_position = nl.ndarray((1, 1), dtype=nl.uint32, buffer=nl.sbuf)
        for batch_idx in range(B):
            nisa.dma_copy(
                start_position,
                kv_cache_update_idx[batch_idx, 0],
                name=dma_name(f"flat_v_start_pos_load_b{batch_idx}"),
            )
            if v_on_hbm:
                v_src = V_tkg.reshape((B * S_tkg, d_head))[nl.ds(batch_idx * S_tkg, S_tkg), :]
            else:
                v_src = V_tkg[nl.ds(batch_idx * S_tkg, S_tkg), :]
            nisa.dma_copy(
                dst=V_cache.ap(
                    pattern=[[d_head, S_tkg], [1, d_head]],
                    offset=batch_idx * S_max_ctx * d_head,
                    scalar_offset=start_position,
                    indirect_dim=1,
                ),
                src=v_src,
                oob_mode=dma_oob_mode,
                name=dma_name(f"flat_v_cache_scatter_b{batch_idx}"),
            )

    # Update K_cache on lnc=1
    if n_prgs == 1 or prg_id == 1:
        if K_cache_transposed:
            kernel_assert(
                K_cache.shape == (B, d_head, S_max_ctx),
                f"K_cache shape mismatch: expected {(B, d_head, S_max_ctx)}, got {K_cache.shape}",
            )
            # K_tkg is already in correct layout [d_head, B*S_tkg]
            start_position = nl.ndarray((1, 1), dtype=nl.uint32, buffer=nl.sbuf)
            for batch_idx in range(B):
                nisa.dma_copy(
                    start_position,
                    kv_cache_update_idx[batch_idx, 0],
                    name=dma_name(f"flat_k_start_pos_load_b{batch_idx}"),
                )
                nisa.dma_copy(
                    dst=K_cache.ap(
                        pattern=[[S_max_ctx, d_head], [1, S_tkg]],
                        offset=batch_idx * d_head * S_max_ctx,
                        scalar_offset=start_position,
                        indirect_dim=2,
                    ),
                    src=K_tkg[:, nl.ds(batch_idx * S_tkg, S_tkg)],
                    oob_mode=dma_oob_mode,
                    name=dma_name(f"flat_k_cache_scatter_tp_b{batch_idx}"),
                )
        else:
            kernel_assert(
                K_cache.shape == (B, S_max_ctx, d_head),
                f"K_cache shape mismatch: expected {(B, S_max_ctx, d_head)}, got {K_cache.shape}",
            )
            # Write transposed K to cache — index into tiled K_transposed_sb
            start_position = nl.ndarray((1, 1), dtype=nl.uint32, buffer=nl.sbuf)
            for batch_idx in range(B):
                nisa.dma_copy(
                    start_position,
                    kv_cache_update_idx[batch_idx, 0],
                    name=dma_name(f"flat_k_start_pos_load_b{batch_idx}"),
                )
                k_src = _get_k_transposed_slice(K_transposed_sb, tile_sz, batch_idx, S_tkg)
                nisa.dma_copy(
                    dst=K_cache.ap(
                        pattern=[[d_head, S_tkg], [1, d_head]],
                        offset=batch_idx * S_max_ctx * d_head,
                        scalar_offset=start_position,
                        indirect_dim=1,
                    ),
                    src=k_src,
                    oob_mode=dma_oob_mode,
                    name=dma_name(f"flat_k_cache_scatter_b{batch_idx}"),
                )


def _update_block_cache(
    K_cache: nl.NkiTensor,
    V_cache: nl.NkiTensor,
    K_tkg: nl.NkiTensor,
    V_tkg: nl.NkiTensor,
    kv_cache_update_idx: nl.NkiTensor,
    S_tkg: int,
    B: int,
    fp8_packed: bool = False,
) -> None:
    """
    Update block KV cache with new tokens.

    Delegates to vectorized scatter DMA implementation.

    Args:
        K_cache: [num_blocks, block_len, d_head] (or [num_blocks, block_len // 2, d_head, 2] fp8 when fp8_packed)
        V_cache: [num_blocks, block_len, d_head]
        K_tkg: [d_head, B*S_tkg]
        V_tkg: [B*S_tkg, d_head]
        kv_cache_update_idx: [B, S_tkg] per-token slot indices for cache update (uint32 max = skip)
        S_tkg: number of new tokens
        B: batch size
        fp8_packed: when True, K_cache packs two fp8 rows into one bf16 row using parity-split scatter DMA.
    """
    _update_block_cache_vectorized(K_cache, V_cache, K_tkg, V_tkg, kv_cache_update_idx, S_tkg, B, fp8_packed=fp8_packed)


def _update_block_cache_vectorized(
    K_cache: nl.NkiTensor,
    V_cache: nl.NkiTensor,
    K_tkg: nl.NkiTensor,
    V_tkg: nl.NkiTensor,
    kv_cache_update_idx: nl.NkiTensor,
    S_tkg: int,
    B: int,
    fp8_packed: bool = False,
) -> None:
    """Update block KV cache with new tokens using vectorized scatter DMA.

    When fp8_packed=False, K and V are both scattered directly.
    When fp8_packed=True, K does load-modify-store on full packed rows (two fp8 slots per row):
      - S_tkg == 1: parity-split, even then odd pass (_k_update_fp8_packed). A sequence's
        blocks are private to it, so with one new token per sequence no packed row is written
        by two tokens of the call and the passes never touch the same row.
      - S_tkg > 1: one pass that writes both bytes of every row it touches
        (_k_update_fp8_packed_merged). Two tokens of a sequence can share a packed row, and
        hardware does not order a gather after an earlier scatter to the same row, so a second
        pass over that row could read it stale and drop the first pass's byte.

    Args:
        K_cache: [num_blocks, block_len, d_head] or [num_blocks, block_len//2, d_head, 2] fp8 when fp8_packed
        V_cache: [num_blocks, block_len, d_head]
        K_tkg: [d_head, B*S_tkg]
        V_tkg: [B*S_tkg, d_head] @ SBUF or [B, 1, S_tkg, d_head] @ HBM
        kv_cache_update_idx: [B, S_tkg] per-token slot indices for cache update (uint32 max = skip)
        S_tkg: number of new tokens
        B: batch size
        fp8_packed: when True, K_cache is fp8 packed layout
    """
    _, n_prgs, prg_id = get_verified_program_sharding_info("kv_cache update", (0, 1), 2)
    kernel_assert(n_prgs <= 2, f"Expected lnc in [1,2], got {n_prgs}")

    v_on_hbm = V_tkg.buffer != nl.sbuf

    num_blocks = V_cache.shape[0]
    blk_len = V_cache.shape[1]
    d_head = V_cache.shape[2]
    BxS = B * S_tkg

    if not fp8_packed:
        kernel_assert(
            K_cache.shape == V_cache.shape,
            f"K/V cache shape mismatch: K={K_cache.shape} vs V={V_cache.shape}",
        )
    kernel_assert(
        K_tkg.shape == (d_head, BxS),
        f"K_tkg shape mismatch: expected {(d_head, BxS)}, got {K_tkg.shape}",
    )

    tile_sz = nl.tile_size.pmax

    # Flatten positions: (B, S_tkg) -> (B*S_tkg, 1) for per-token scatter
    idx_flat = kv_cache_update_idx.reshape((BxS, 1))

    # fp8_packed: reinterpret K_cache as bf16 for DMA
    if fp8_packed:
        num_packed_rows = K_cache.shape[0] * K_cache.shape[1]
        K_cache_bf16 = (K_cache.reshape((num_packed_rows, d_head * 2))).view(nl.bfloat16)

    # LNC2 sharding strategy for the scatter:
    #   - Batch sharding (preferred): split the BxS tokens evenly across the cores so that BOTH
    #     cores run the *identical* K+V scatter sequence, each over its own token range. This keeps
    #     the two cores symmetric (same op stream), unlike the K/V work split below.
    #   - K/V work split (fallback): when the token count can't be split evenly across cores, core 0
    #     scatters all V and core 1 scatters all K. The two cores are asymmetric in this case.
    # K_tkg / V_tkg are replicated full-batch on both cores (qkv/_QKV_processing produce identical
    # results per core), so either core may write any batch's K/V.
    batch_sharded = n_prgs > 1 and (BxS % n_prgs == 0)
    if batch_sharded:
        bxs_per_prg = BxS // n_prgs
        prg_start = prg_id * bxs_per_prg
        prg_end = prg_start + bxs_per_prg
    else:
        prg_start, prg_end = 0, BxS

    # Each core updates both K and V over its token range when batch-sharded; otherwise the
    # work-type split is used (V on core 0, K on core 1).
    do_v_update = batch_sharded or n_prgs == 1 or prg_id == 0
    do_k_update = batch_sharded or n_prgs == 1 or prg_id == 1

    for b_start in range(prg_start, prg_end, tile_sz):
        tile_B = min(tile_sz, prg_end - b_start)

        idx_tile = nl.ndarray((tile_B, 1), dtype=kv_cache_update_idx.dtype, buffer=nl.sbuf)
        nisa.dma_copy(idx_tile, idx_flat[nl.ds(b_start, tile_B)], name=dma_name(f"kv_update_idx_load_b{b_start}"))

        if v_on_hbm:
            v_tile = nl.ndarray((tile_B, d_head), dtype=V_tkg.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                v_tile,
                V_tkg.reshape((BxS, d_head))[nl.ds(b_start, tile_B), :],
                name=dma_name(f"kv_v_tkg_load_b{b_start}"),
            )
        else:
            v_tile = V_tkg[nl.ds(b_start, tile_B), :]

        # V update
        if do_v_update:
            nisa.dma_copy(
                dst=V_cache.reshape((num_blocks * blk_len, d_head)).ap(
                    pattern=[[d_head, tile_B], [1, d_head]],
                    offset=0,
                    vector_offset=idx_tile,
                    indirect_dim=0,
                ),
                src=v_tile,
                oob_mode=oob_mode.skip,
                name=dma_name(f"kv_v_cache_scatter_b{b_start}"),
            )

        # K update
        if do_k_update:
            K_tile_sb = nl.ndarray((tile_B, d_head), dtype=K_tkg.dtype, buffer=nl.sbuf)
            _transpose_sbuf(K_tkg[:, nl.ds(b_start, tile_B)], K_tile_sb, name_tag=f"kv_block_b{b_start}")

            if fp8_packed and S_tkg > 1:
                _k_update_fp8_packed_merged(
                    K_cache_bf16,
                    K_tile_sb,
                    idx_tile,
                    tile_B,
                    b_start,
                    K_tkg,
                    kv_cache_update_idx,
                    BxS,
                    d_head,
                    name_tag=f"b{b_start}",
                )
            elif fp8_packed:
                _k_update_fp8_packed(
                    K_cache_bf16,
                    K_tile_sb,
                    idx_tile,
                    tile_B,
                    d_head,
                    name_tag=f"b{b_start}",
                    single_token=(S_tkg == 1),
                )
            else:
                nisa.dma_copy(
                    dst=K_cache.reshape((num_blocks * blk_len, d_head)).ap(
                        pattern=[[d_head, tile_B], [1, d_head]],
                        offset=0,
                        vector_offset=idx_tile,
                        indirect_dim=0,
                    ),
                    src=K_tile_sb,
                    oob_mode=oob_mode.skip,
                    name=dma_name(f"kv_k_cache_scatter_b{b_start}"),
                )


def _k_update_fp8_packed(
    K_cache_bf16: nl.NkiTensor,
    K_tile_sb: nl.NkiTensor,
    idx_tile: nl.NkiTensor,
    tile_B: int,
    d_head: int,
    name_tag: str = "",
    single_token: bool = False,
) -> None:
    """Parity-split load-modify-store for fp8_packed K cache update."""
    if single_token and _os.environ.get("VLLM_NEURON_MEGA_KV_SINGLE_PASS") == "1":
        # perf knob: with one new token per sequence and sequence-private cache blocks (paged attention
        # never places two sequences' slots in one block), no packed row is touched by two tokens, so the
        # even/odd passes need not be serialized through HBM. Gather every row once, write the new fp8
        # byte into the low or the high half in place -- predicated per partition on slot parity -- and
        # scatter once. Halves the read-modify-write chain latency. Requires S_tkg == 1 (single_token);
        # two tokens sharing a packed row would need the two-pass form, where the second pass must
        # observe the first pass's store through HBM.
        # Shared by the gather and the scatter below: a read-modify-write whose two access patterns
        # disagreed would corrupt the cache, so both DMAs take this one pattern.
        row_pattern = [[d_head, tile_B], [1, d_head]]
        # Free bit reinterpret to signed: the bitvec ops below require dst and src to share a dtype, and
        # in int32 the all-ones OOB sentinel is just -1, so no unsigned underflow is needed to build it.
        # The caller's uint32_max "skip this slot" sentinel reinterprets to -1, and -1 >> 1 sign-extends
        # back to -1, so it stays out of bounds with no separate fixup.
        idx_tile_i32 = idx_tile.view(nl.int32)

        packed_row_idx = nl.ndarray((tile_B, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_scalar(
            packed_row_idx, idx_tile_i32, nl.right_shift, 1, name=inst_name(f"kv_k_packed_row_idx_{name_tag}")
        )
        # Predicate must be uint (uint8/16/32) and match dst's elements-per-partition, so keep parity
        # unsigned and broadcast the column across the d_head bytes each write touches.
        # reverse_pred=True is only legal when src is a scalar, and src here is the K tile, so the
        # complement is materialised as its own predicate.
        parity_u32 = nl.ndarray((tile_B, 1), dtype=nl.uint32, buffer=nl.sbuf)
        nisa.tensor_scalar(parity_u32, idx_tile, nl.bitwise_and, 1, name=inst_name(f"kv_k_packed_parity_{name_tag}"))
        parity_inv = nl.ndarray((tile_B, 1), dtype=nl.uint32, buffer=nl.sbuf)
        nisa.tensor_scalar(
            parity_inv, parity_u32, nl.bitwise_xor, 1, name=inst_name(f"kv_k_packed_parity_inv_{name_tag}")
        )
        parity_bcast = parity_u32.broadcast(1, d_head)
        parity_inv_bcast = parity_inv.broadcast(1, d_head)
        row_buf = nl.ndarray((tile_B, d_head), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=row_buf,
            src=K_cache_bf16.ap(pattern=row_pattern, offset=0, vector_offset=packed_row_idx, indirect_dim=0),
            oob_mode=oob_mode.skip,
            name=dma_name(f"kv_k_packed_gather_{name_tag}"),
        )
        # Write the new fp8 K straight into the gathered row, predicated on slot parity: high byte where
        # parity == 1, low byte where parity == 0 (same predicate, reversed). No candidate rows and no
        # bitmask select are needed, so the row is modified in place and scattered back.
        # tensor_copy_predicated asserts src.dtype == dst.dtype, and the quantized K may be e4m3fn
        # rather than e4m3, so take the byte view's dtype from the source rather than naming one.
        row_buf_fp8 = row_buf.view(K_tile_sb.dtype)
        nisa.tensor_copy_predicated(
            dst=row_buf_fp8.slice(1, start=1, end=d_head * 2, step=2),
            src=K_tile_sb,
            predicate=parity_bcast,
            name=inst_name(f"kv_k_packed_odd_write_{name_tag}"),
        )
        nisa.tensor_copy_predicated(
            dst=row_buf_fp8.slice(1, start=0, end=d_head * 2, step=2),
            src=K_tile_sb,
            predicate=parity_inv_bcast,
            name=inst_name(f"kv_k_packed_even_write_{name_tag}"),
        )
        nisa.dma_copy(
            dst=K_cache_bf16.ap(pattern=row_pattern, offset=0, vector_offset=packed_row_idx, indirect_dim=0),
            src=row_buf,
            oob_mode=oob_mode.skip,
            name=dma_name(f"kv_k_packed_scatter_{name_tag}"),
        )
        return

    # Free bit reinterpret to signed: the bitvec ops below require dst and src to share a dtype, and
    # in int32 the all-ones OOB sentinel is just -1, so no unsigned underflow is needed to build it.
    # The caller's uint32_max "skip this slot" sentinel reinterprets to -1, which stays out of bounds.
    idx_tile_i32 = idx_tile.view(nl.int32)

    # Packed row index: slot_idx >> 1
    packed_row_idx = nl.ndarray((tile_B, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        packed_row_idx,
        idx_tile_i32,
        nl.right_shift,
        1,
        engine=nisa.engine.vector,
        name=inst_name(f"kv_k_packed_row_idx_{name_tag}"),
    )

    # Parity: slot_idx & 1 (0=even/low byte, 1=odd/high byte)
    parity_mask = nl.ndarray((tile_B, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        parity_mask,
        idx_tile_i32,
        nl.bitwise_and,
        1,
        engine=nisa.engine.vector,
        name=inst_name(f"kv_k_packed_parity_{name_tag}"),
    )

    # Both masks come from scalar immediates, so every value stays in {-1, 0, 1}: in range for int32
    # and exactly representable. The previous uint32 form built the all-ones mask by underflowing
    # 0 - 1, which only wraps on some engines -- Vector computes integers in float32 and saturates
    # 0 - 1 to 0, leaving both masks zero so every row passed BOTH scatters and its fp8 K landed in
    # both bytes of its packed pair. That required pinning the subtracts to GpSimd; nothing here
    # depends on wrap behaviour. The explicit Scalar placement below is only a scheduling choice.

    # Even-parity row indices (odd partitions get -1 = 0xFFFFFFFF -> OOB skip)
    even_oob_mask = nl.ndarray((tile_B, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        even_oob_mask,
        parity_mask,
        nl.subtract,
        0,
        reverse0=True,
        engine=nisa.engine.scalar if nisa.get_nc_version() == nisa.nc_version.gen4 else nisa.engine.vector,
        name=inst_name(f"kv_k_packed_even_oob_{name_tag}"),
    )
    packed_rows_even = nl.ndarray((tile_B, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_tensor(
        packed_rows_even,
        packed_row_idx,
        even_oob_mask,
        nl.bitwise_or,
        name=inst_name(f"kv_k_packed_rows_even_{name_tag}"),
    )

    # Odd-parity row indices (even partitions get -1 = 0xFFFFFFFF -> OOB skip)
    odd_oob_mask = nl.ndarray((tile_B, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        odd_oob_mask,
        parity_mask,
        nl.subtract,
        1,
        engine=nisa.engine.scalar if nisa.get_nc_version() == nisa.nc_version.gen4 else nisa.engine.vector,
        name=inst_name(f"kv_k_packed_odd_oob_{name_tag}"),
    )
    packed_rows_odd = nl.ndarray((tile_B, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_tensor(
        packed_rows_odd, packed_row_idx, odd_oob_mask, nl.bitwise_or, name=inst_name(f"kv_k_packed_rows_odd_{name_tag}")
    )

    # Pass 1 (even): gather packed rows, write fp8 into low bytes, scatter back
    row_buf_even = nl.ndarray((tile_B, d_head), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=row_buf_even,
        src=K_cache_bf16.ap(
            pattern=[[d_head, tile_B], [1, d_head]],
            offset=0,
            vector_offset=packed_rows_even,
            indirect_dim=0,
        ),
        oob_mode=oob_mode.skip,
        name=dma_name(f"kv_k_packed_gather_even_{name_tag}"),
    )
    row_buf_even_fp8 = row_buf_even.view(nl.float8_e4m3)
    nisa.tensor_copy(
        dst=row_buf_even_fp8.slice(1, start=0, end=d_head * 2, step=2),
        src=K_tile_sb,
        name=inst_name(f"kv_k_packed_even_write_{name_tag}"),
    )
    nisa.dma_copy(
        dst=K_cache_bf16.ap(
            pattern=[[d_head, tile_B], [1, d_head]],
            offset=0,
            vector_offset=packed_rows_even,
            indirect_dim=0,
        ),
        src=row_buf_even,
        oob_mode=oob_mode.skip,
        name=dma_name(f"kv_k_packed_scatter_even_{name_tag}"),
    )

    # Pass 2 (odd): gather packed rows (with updated even bytes), write fp8 into high bytes, scatter back
    row_buf_odd = nl.ndarray((tile_B, d_head), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=row_buf_odd,
        src=K_cache_bf16.ap(
            pattern=[[d_head, tile_B], [1, d_head]],
            offset=0,
            vector_offset=packed_rows_odd,
            indirect_dim=0,
        ),
        oob_mode=oob_mode.skip,
        name=dma_name(f"kv_k_packed_gather_odd_{name_tag}"),
    )
    row_buf_odd_fp8 = row_buf_odd.view(nl.float8_e4m3)
    nisa.tensor_copy(
        dst=row_buf_odd_fp8.slice(1, start=1, end=d_head * 2, step=2),
        src=K_tile_sb,
        name=inst_name(f"kv_k_packed_odd_write_{name_tag}"),
    )
    nisa.dma_copy(
        dst=K_cache_bf16.ap(
            pattern=[[d_head, tile_B], [1, d_head]],
            offset=0,
            vector_offset=packed_rows_odd,
            indirect_dim=0,
        ),
        src=row_buf_odd,
        oob_mode=oob_mode.skip,
        name=dma_name(f"kv_k_packed_scatter_odd_{name_tag}"),
    )


def _k_update_fp8_packed_merged(
    K_cache_bf16: nl.NkiTensor,
    K_tile_sb: nl.NkiTensor,
    idx_tile: nl.NkiTensor,
    tile_B: int,
    tile_start: int,
    K_tkg: nl.NkiTensor,
    kv_cache_update_idx: nl.NkiTensor,
    BxS: int,
    d_head: int,
    name_tag: str = "",
) -> None:
    """Single-pass load-modify-store for fp8_packed K when one call writes several tokens per sequence.

    Each token of the tile gathers its packed row, writes its own fp8 K into its byte (slot & 1),
    and, when the other slot of the row (slot ^ 1) is written by any token of the call, that
    token's fp8 K into the other byte. Tokens that share a row therefore scatter identical rows,
    so the order of their scatters, and which tile or core issues them, does not matter, and no
    gather depends on a scatter of this call. Rows with one token in the call keep the other
    byte from the gather.

    The partner's K is selected with a one-hot matmul over all BxS tokens of the call:
    M[j, i] = ((slot[j] ^ slot[i]) == 1), and M.T @ [bytes(K) | 1] gives each token i its
    partner's fp8 K bytes and a partner count (0 or 1). Slots are compared with integer
    bitwise ops, and the bytes travel as integers 0..255, so the selection is exact. The
    partner can be any token of the call, in any order and on either core.

    Args:
        K_cache_bf16: [num_packed_rows, d_head] bf16 view of the packed fp8 K cache @ HBM
        K_tile_sb: [tile_B, d_head] new K of the tile's tokens @ SBUF
        idx_tile: [tile_B, 1] slot indices of the tile's tokens @ SBUF (uint32 max = skip)
        tile_B: number of tokens in the tile
        tile_start: index of the tile's first token among the BxS tokens
        K_tkg: [d_head, BxS] new K of all tokens of the call @ SBUF
        kv_cache_update_idx: [B, S_tkg] slot indices of all tokens of the call @ HBM
        BxS: number of tokens in the call
        d_head: head dimension
        name_tag: suffix of the DMA instruction names
    """
    kernel_assert(
        kv_cache_update_idx.buffer != nl.sbuf and kv_cache_update_idx.buffer != nl.psum,
        "fp8_packed multi-token K update requires kv_cache_update_idx in HBM",
    )
    tile_sz = nl.tile_size.pmax
    idx_col_hbm = kv_cache_update_idx.reshape((BxS, 1)).view(nl.int32)
    idx_row_hbm = kv_cache_update_idx.reshape((1, BxS)).view(nl.int32)
    idx_tile_i32 = idx_tile.view(nl.int32)

    # Partner K and partner count of every tile token: psum[i, :d_head] = K of the token in slot
    # (slot[i] ^ 1), psum[i, d_head] = 1 if that token is in the call, else 0.
    partner_psum = nl.ndarray((tile_B, d_head + 1), dtype=nl.float32, buffer=nl.psum)
    # Slots of the tile tokens, replicated on every partition: one row per contraction token j.
    idx_i_rows = nl.ndarray((tile_sz, tile_B), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=idx_i_rows,
        src=idx_row_hbm[:, nl.ds(tile_start, tile_B)].broadcast(dim=0, size=tile_sz),
        name=dma_name(f"kv_k_packed_merged_idx_rows_{name_tag}"),
    )
    for j_tile, j_start in enumerate(range(0, BxS, tile_sz)):
        tile_j = min(tile_sz, BxS - j_start)
        idx_j = nl.ndarray((tile_j, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=idx_j,
            src=idx_col_hbm[nl.ds(j_start, tile_j)],
            name=dma_name(f"kv_k_packed_merged_idx_j{j_start}_{name_tag}"),
        )
        slot_xor = nl.ndarray((tile_j, tile_B), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_tensor(slot_xor, idx_i_rows[nl.ds(0, tile_j), :], idx_j.broadcast(1, tile_B), nl.bitwise_xor)
        is_partner = nl.ndarray((tile_j, tile_B), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_scalar(is_partner, slot_xor, nl.equal, 1)

        # [bytes(K_j) | 1] in bf16: K_j rounded to fp8 as the token's own write rounds it, then
        # its raw bytes as integers 0..255, which bf16 and fp32 hold exactly. Selecting bytes
        # rather than fp8 values keeps -0.0 (a sum of -0.0 and +0.0 is +0.0) and NaN encodings.
        k_j = nl.ndarray((tile_j, d_head), dtype=K_tkg.dtype, buffer=nl.sbuf)
        _transpose_sbuf(K_tkg[:, nl.ds(j_start, tile_j)], k_j)
        k_j_bytes = nl.ndarray((tile_j, d_head), dtype=nl.uint8, buffer=nl.sbuf)
        nisa.tensor_copy(dst=k_j_bytes.view(nl.float8_e4m3), src=k_j)
        k_j_ext = nl.ndarray((tile_j, d_head + 1), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=k_j_ext[:, nl.ds(0, d_head)], src=k_j_bytes)
        nisa.memset(dst=k_j_ext[:, nl.ds(d_head, 1)], value=1.0)
        nisa.nc_matmul(partner_psum, stationary=is_partner, moving=k_j_ext, accumulate=j_tile > 0)

    partner_bytes = nl.ndarray((tile_B, d_head), dtype=nl.uint8, buffer=nl.sbuf)
    nisa.tensor_copy(dst=partner_bytes, src=partner_psum[:, nl.ds(0, d_head)])
    partner_fp8 = partner_bytes.view(nl.float8_e4m3)
    has_partner = nl.ndarray((tile_B, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=has_partner, src=partner_psum[:, nl.ds(d_head, 1)])

    # Per-token byte masks as float32 columns: own byte low (even slot) or high (odd slot), and
    # the partner byte opposite to the own byte when a partner is present.
    parity_i32 = nl.ndarray((tile_B, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(parity_i32, idx_tile_i32, nl.bitwise_and, 1)
    is_odd = nl.ndarray((tile_B, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=is_odd, src=parity_i32)
    is_even = nl.ndarray((tile_B, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(is_even, is_odd, nl.subtract, 1.0, reverse0=True)
    partner_high = nl.ndarray((tile_B, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(partner_high, is_even, has_partner, nl.multiply)
    partner_low = nl.ndarray((tile_B, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(partner_low, is_odd, has_partner, nl.multiply)

    # Predicates must match the destination's elements per partition: broadcast each column
    # across d_head with a float32 add (the per-partition operand of tensor_scalar is float32).
    zeros = nl.ndarray((tile_B, d_head), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=zeros, value=0.0)

    def _byte_predicate(mask_col):
        pred = nl.ndarray((tile_B, d_head), dtype=nl.uint32, buffer=nl.sbuf)
        nisa.tensor_scalar(pred, zeros, nl.add, mask_col)
        return pred

    own_low, own_high = _byte_predicate(is_even), _byte_predicate(is_odd)
    other_high, other_low = _byte_predicate(partner_high), _byte_predicate(partner_low)

    own_fp8 = nl.ndarray((tile_B, d_head), dtype=nl.uint8, buffer=nl.sbuf).view(nl.float8_e4m3)
    nisa.tensor_copy(dst=own_fp8, src=K_tile_sb)

    # Pad tokens (slot uint32 max -> -1) shift to row -1, which the OOB-skip DMAs drop.
    packed_row_idx = nl.ndarray((tile_B, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(packed_row_idx, idx_tile_i32, nl.right_shift, 1)
    row_pattern = [[d_head, tile_B], [1, d_head]]
    row_buf = nl.ndarray((tile_B, d_head), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.memset(dst=row_buf, value=0.0)
    nisa.dma_copy(
        dst=row_buf,
        src=K_cache_bf16.ap(pattern=row_pattern, offset=0, vector_offset=packed_row_idx, indirect_dim=0),
        oob_mode=oob_mode.skip,
        name=dma_name(f"kv_k_packed_gather_merged_{name_tag}"),
    )
    row_fp8 = row_buf.view(nl.float8_e4m3)
    low_bytes = row_fp8.slice(1, start=0, end=d_head * 2, step=2)
    high_bytes = row_fp8.slice(1, start=1, end=d_head * 2, step=2)
    nisa.tensor_copy_predicated(dst=low_bytes, src=own_fp8, predicate=own_low)
    nisa.tensor_copy_predicated(dst=high_bytes, src=own_fp8, predicate=own_high)
    nisa.tensor_copy_predicated(dst=high_bytes, src=partner_fp8, predicate=other_high)
    nisa.tensor_copy_predicated(dst=low_bytes, src=partner_fp8, predicate=other_low)
    nisa.dma_copy(
        dst=K_cache_bf16.ap(pattern=row_pattern, offset=0, vector_offset=packed_row_idx, indirect_dim=0),
        src=row_buf,
        oob_mode=oob_mode.skip,
        name=dma_name(f"kv_k_packed_scatter_merged_{name_tag}"),
    )


############################# FP8 Quantization Helpers #############################


def _quantize_to_fp8(tensor, scale, sbm, dtype, scale_sb=None, name_tag=""):
    """
    Quantize a tensor to FP8 E4M3 format using a single scalar scale.

    Computes: output = cast_to_fp8(clip(tensor * scale, [-max, max]))

    The scale must represent a single scalar value. Two shapes are supported for
    compatibility with different APIs:
    - (1, 1): scalar, broadcast to partition dim
    - (PMAX, 1): assumed to contain identical values, copied directly

    Args:
        tensor: Input tensor in SBUF, shape (P, F), dtype bf16 or f32
        scale: Scale tensor in HBM, shape (PMAX, 1) or (1, 1).
               Must contain a single scalar value (broadcast or replicated).
               Supported dtypes: float32, float16, bfloat16.
        sbm: SbufManager for allocations
        dtype: Target quantized dtype (e.g. nl.float8_e4m3)
        scale_sb: Optional preloaded FP32 scale in SBUF, shape (P, 1); skips the scale load.

    Returns:
        FP8 E4M3 quantized tensor in SBUF, same shape as input
    """
    kernel_assert(tensor.buffer == nl.sbuf, "quantize_to_fp8 requires tensor in SBUF")
    kernel_assert(not is_fp8_e4m3(tensor.dtype), f"quantize_to_fp8 input already FP8: {tensor.dtype}")

    fp8_max = get_max_positive_value_for_dtype(dtype)
    fp8_min = -fp8_max

    partition_dim = tensor.shape[0]

    # VLLM_NEURON_MEGA_KVQ_SCALE_ONCE=1: the KV scales are layer-invariant kernel inputs. Layers 0 and 1 load
    # them as before; every later layer reads layer 1's tile instead of reloading it (the same tiles the
    # compiler keeps when it folds those loads after allocation). Read at trace time.
    kvq_once = scale_sb is None and _os.environ.get("VLLM_NEURON_MEGA_KVQ_SCALE_ONCE") == "1"
    kvq_key = (name_tag, partition_dim, tuple(scale.shape))
    kvq_prev = _KVQ_SCALE_STASH.get(kvq_key) if kvq_once else None
    if kvq_prev is not None and kvq_prev[0] >= 2:
        scale_sb = kvq_prev[1]
    elif scale_sb is None:
        # Copy scale to SBUF
        # ndarray avoids anti-dependency with other stack values
        scale_sb = nl.ndarray(shape=(partition_dim, 1), dtype=nl.float32, buffer=nl.sbuf)
        if scale.shape == (nl.tile_size.pmax, 1):
            nisa.dma_copy(dst=scale_sb, src=scale[0:partition_dim, :], name=dma_name(f"kv_quant_scale_load_{name_tag}"))
        else:
            kernel_assert(scale.shape == (1, 1), f"scale must be (pmax, 1) or (1, 1), got {scale.shape}")
            nisa.dma_copy(
                dst=scale_sb,
                src=scale.broadcast(dim=0, size=partition_dim),
                name=dma_name(f"kv_quant_scale_bcast_load_{name_tag}"),
            )
        if kvq_once:
            _KVQ_SCALE_STASH[kvq_key] = ((kvq_prev[0] if kvq_prev else 0) + 1, scale_sb)
    else:
        kernel_assert(scale_sb.buffer == nl.sbuf, "preloaded quantization scale must be in SBUF")
        kernel_assert(
            scale_sb.shape == (partition_dim, 1),
            f"preloaded quantization scale must be ({partition_dim}, 1), got {scale_sb.shape}",
        )

    # Scale: multiply by scale
    tensor_scaled = sbm.alloc_stack(tensor.shape, dtype=nl.float32, buffer=nl.sbuf)
    if engine_pin_ref():
        # Same fp32 multiply as the tensor_scalar below, issued on the Scalar engine as a scale.
        nisa.activation(
            tensor_scaled, nl.copy, tensor, scale=scale_sb, name=inst_name(f"kv_quant_scale_mul_{name_tag}")
        )
    else:
        nisa.tensor_scalar(
            tensor_scaled, tensor, nl.multiply, scale_sb, name=inst_name(f"kv_quant_scale_mul_{name_tag}")
        )

    # Clip to FP8 range and cast
    tensor_fp8 = sbm.alloc_stack(tensor.shape, dtype=dtype, buffer=nl.sbuf)
    nisa.tensor_scalar(
        tensor_fp8,
        tensor_scaled,
        nl.minimum,
        fp8_max,
        op1=nl.maximum,
        operand1=fp8_min,
        name=inst_name(f"kv_quant_clip_cast_{name_tag}"),
    )

    return tensor_fp8


def _transpose_sbuf(src, dst, name_tag: str = ""):
    """
    Transpose tensor from SBUF to SBUF via PSUM.

    For FP8: nc_transpose doesn't support FP8, so we cast to bf16, transpose, cast back.

    Args:
        src: Source tensor in SBUF (P, F)
        dst: Destination tensor in SBUF (F, P) - must be pre-allocated
    """
    if is_fp8_e4m3(src.dtype):
        # FP8 workaround: cast to bf16, transpose, cast back
        src_bf16 = nl.ndarray(src.shape, dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(
            src_bf16,
            src,
            engine=ref_engine(nisa.engine.vector),
            name=inst_name(f"transpose_sbuf_fp8_cast_in_{name_tag}"),
        )
        psum = nl.ndarray(dst.shape, dtype=nl.bfloat16, buffer=nl.psum)
        nisa.nc_transpose(dst=psum, data=src_bf16, name=inst_name(f"transpose_sbuf_fp8_tp_{name_tag}"))
        nisa.tensor_copy(
            dst=dst,
            src=psum,
            engine=ref_engine(nisa.engine.vector),
            name=inst_name(f"transpose_sbuf_fp8_cast_out_{name_tag}"),
        )
    else:
        kernel_assert(
            src.dtype in (nl.bfloat16, nl.float16),
            f"_transpose_sbuf only supports bf16, fp16, or fp8, got {src.dtype}",
        )
        psum = nl.ndarray(dst.shape, dtype=src.dtype, buffer=nl.psum)
        nisa.nc_transpose(dst=psum, data=src, name=inst_name(f"transpose_sbuf_tp_{name_tag}"))
        nisa.tensor_copy(dst=dst, src=psum, name=inst_name(f"transpose_sbuf_copy_{name_tag}"))


def _tiled_k_transpose(K_tkg: nl.NkiTensor, B: int, S_tkg: int) -> Tuple[nl.NkiTensor, int]:
    """
    Transpose K_tkg from (d_head, B*S_tkg) to tiled (tile_sz, n_tiles, d_head) in SBUF.

    Tiles in chunks of tile_sz (multiple of S_tkg, <= pmax) so batch boundaries
    align with tile boundaries. Index result as in _get_k_transposed_slice.

    Args:
        K_tkg: [d_head, B*S_tkg] @ SBUF
        B: batch size
        S_tkg: tokens per batch

    Returns:
        K_transposed_sb: [tile_sz, n_tiles, d_head] @ SBUF
        tile_sz: tile size used (multiple of S_tkg)
    """
    total_bxs = B * S_tkg
    tile_sz = min(total_bxs, (nl.tile_size.pmax // S_tkg) * S_tkg)
    n_k_tiles = div_ceil(total_bxs, tile_sz)
    d_head = K_tkg.shape[0]
    K_transposed_sb = nl.ndarray((tile_sz, n_k_tiles, d_head), K_tkg.dtype, nl.sbuf)
    for t_idx in range(n_k_tiles):
        t_start = t_idx * tile_sz
        t_size = min(tile_sz, total_bxs - t_start)
        k_dst = K_transposed_sb.select(1, t_idx).slice(0, start=0, end=t_size)
        _transpose_sbuf(K_tkg[:, nl.ds(t_start, t_size)], k_dst, name_tag=f"tiled_k_t{t_idx}")
    return K_transposed_sb, tile_sz


def _get_k_transposed_slice(K_transposed_sb: nl.NkiTensor, tile_sz: int, batch_idx: int, S_tkg: int):
    """Index into tiled K transpose buffer for a given batch.

    Args:
        K_transposed_sb: [tile_sz, n_tiles, d_head] from _tiled_k_transpose
        tile_sz: tile size used (returned by _tiled_k_transpose)
        batch_idx: batch index
        S_tkg: tokens per batch

    Returns:
        View of (S_tkg, d_head) for this batch's K data
    """
    flat_idx = batch_idx * S_tkg
    tile_idx = flat_idx // tile_sz
    tile_off = flat_idx % tile_sz
    return K_transposed_sb.select(1, tile_idx).slice(0, start=tile_off, end=tile_off + S_tkg)
