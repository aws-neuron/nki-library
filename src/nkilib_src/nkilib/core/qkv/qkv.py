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
QKV kernel.

"""

# Standard Library

# Neuron Kernel Interface
import nki
import nki.isa as nisa
import nki.language as nl

from ..lora.lora_parameters import LoRAProjection, LoRAWeights
from ..lora.lora_routing import _lora_per_token_delta_blocks
from ..utils.allocator import SbufManager

# NKI Library
from ..utils.common_types import (
    DtypeMode,
    NormType,
    QKNormConfig,
    QKVOutputLayout,
    QKVWeightLayout,
    QuantizationType,
    SkipMode,
    StridedInputConfig,
)
from ..utils.kernel_assert import kernel_assert
from ..utils.kernel_helpers import get_verified_program_sharding_info
from ..utils.tiled_range import TiledRange

# QKV
from .qkv_cte import qkv_cte
from .qkv_tkg import qkv_tkg

# Sequence length threshold for CTE dispatch.
# Note: This should be updated, and be based on BxS.
SEQLEN_THRESHOLD_FOR_QKV_CTE = 96


@nki.jit
def qkv(
    input: nl.NkiTensor,
    fused_qkv_weights: nl.NkiTensor,
    output_layout: QKVOutputLayout = QKVOutputLayout.BSD,
    # -- Bias
    bias: nl.NkiTensor | None = None,
    # -- Quantization
    quantization_type: QuantizationType = QuantizationType.NONE,
    qkv_w_scale: nl.NkiTensor | None = None,
    qkv_in_scale: nl.NkiTensor | None = None,
    # -- Fused Residual Add
    fused_residual_add: bool | None = False,
    mlp_prev: nl.NkiTensor | None = None,
    attention_prev: nl.NkiTensor | None = None,
    # --- Fused Norm Related
    fused_norm_type: NormType = NormType.NO_NORM,
    gamma_norm_weights: nl.NkiTensor | None = None,
    layer_norm_bias: nl.NkiTensor | None = None,
    norm_eps: float = 1e-6,
    hidden_actual: int | None = None,
    # --- Fused RoPE Related
    fused_rope: bool | None = False,
    cos_cache: nl.NkiTensor | None = None,
    sin_cache: nl.NkiTensor | None = None,
    # Fused RoPE + QK-norm: K-specific gamma-fused caches
    k_cos_cache: nl.NkiTensor | None = None,
    k_sin_cache: nl.NkiTensor | None = None,
    d_head: int | None = None,
    num_q_heads: int | None = None,
    num_kv_heads: int | None = None,
    # --- FP8 KV Cache Quantization Related
    k_cache: nl.NkiTensor | None = None,
    v_cache: nl.NkiTensor | None = None,
    k_scale: nl.NkiTensor | None = None,
    v_scale: nl.NkiTensor | None = None,
    fp8_max: float | None = None,
    fp8_min: float | None = None,
    kv_dtype: nl.DType | None = None,
    # --- Block KV Cache Related
    use_block_kv: bool = False,
    transpose_k_cache: bool = False,
    fp8_packed: bool = False,
    block_size: int | None = None,
    slot_mapping: nl.NkiTensor | None = None,
    # -----------------------------------------
    store_output_in_sbuf: bool = False,
    # -----------------------------------------
    # User can optionally PASS Sbuf manager
    # -----------------------------------------
    sbm: SbufManager | None = None,
    use_auto_allocation: bool = False,
    # ----------------------------------------
    load_input_with_DMA_transpose: bool = True,
    # ----------------------------------------
    is_h_dim_4h_transposed: bool = False,
    weight_layout: QKVWeightLayout = QKVWeightLayout.CONTIGUOUS,
    # --- Transposed Input
    transposed_in: bool = False,
    # --- QK-Norm Related
    qk_norm_pre_rope: QKNormConfig | None = None,
    qk_norm_post_rope: QKNormConfig | None = None,
    qk_norm_pre_rope_q_gamma: nl.NkiTensor | None = None,
    qk_norm_pre_rope_k_gamma: nl.NkiTensor | None = None,
    qk_norm_post_rope_q_gamma: nl.NkiTensor | None = None,
    qk_norm_post_rope_k_gamma: nl.NkiTensor | None = None,
    qk_norm_pre_rope_q_beta: nl.NkiTensor | None = None,
    qk_norm_pre_rope_k_beta: nl.NkiTensor | None = None,
    qk_norm_post_rope_q_beta: nl.NkiTensor | None = None,
    qk_norm_post_rope_k_beta: nl.NkiTensor | None = None,
    # --- Strided Input
    strided_input_config: StridedInputConfig | None = None,
    # --- Output
    output_hbm: nl.NkiTensor | None = None,
    dtype_mode: DtypeMode = DtypeMode.NON_OCP,
    # --- Optional per-segment sum-of-squares outputs (each [B, S, 1]); qkv_cte only
    q_squared_sum_out: nl.NkiTensor | None = None,
    k_squared_sum_out: nl.NkiTensor | None = None,
    v_squared_sum_out: nl.NkiTensor | None = None,
    # -- LoRA (multi-LoRA serving); forwarded to qkv_cte or qkv_tkg
    lora_q_A: nl.NkiTensor | None = None,
    lora_k_A: nl.NkiTensor | None = None,
    lora_v_A: nl.NkiTensor | None = None,
    lora_qkv_B: nl.NkiTensor | None = None,
    adapter_ids: nl.NkiTensor | None = None,
    # --- Block KV Cache Related. Appended last so existing positional arguments keep their positions.
    head_split_kv_cache: bool = False,
    # --- Block KV scatter skip (block KV; head_split_kv_cache only with one KV head). See qkv_cte.
    skip_dma: SkipMode | None = None,
) -> nl.NkiTensor:
    """
    QKV (Query, Key, Value) projection kernel with multiple (optional) fused operations.

    Performs matrix multiplication between hidden states (input) and fused QKV weights matrix,
    with optional fused operations including:
    - Residual addition (input + mlp_prev + attention_prev)
    - Layer normalization (LayerNorm) or RMS normalization
    - Bias addition to QKV projection output
    - RoPE (Rotary Position Embedding) rotation applied to Query and Key heads

    Routes to the TKG implementation (qkv_tkg) when S <= 96 and B * S <= 128 and no CTE-only feature is used
    (fused RoPE, strided input, in-kernel KV cache update, BNSd output layout). Otherwise it routes to the CTE
    implementation (qkv_cte). Input already in SBUF is supported only with B * S <= 96.

    Core operation:
    1. Optional residual addition: input = input + mlp_prev + attention_prev
    2. Optional normalization: input = norm(input)
    3. QKV projection: qkv = input @ fused_qkv_weights + bias
    4. Optional RoPE: apply rotary position embedding to Q and K heads in qkv

    Formulas for fused operators:
    -----------------------------
    RMS Norm:
        RMSNorm(x) = x * gamma / sqrt(mean(x²) + eps)

    Layer Norm:
        LayerNorm(x) = (x - mean(x)) / sqrt(var(x) + eps) * gamma + beta
        where var(x) = mean((x - mean(x))²)

    Both normalizations operate along the hidden dimension for each sequence position.

    RoPE (Rotary Position Embedding):
        For each Query/Key head X = [X1, X2] (where X1, X2 are first/second half of head):
            RoPE(X) = [X1, X2] * cos_cache + [-X2, X1] * sin_cache


    Dimensions:
        B: Batch size
        S: Sequence length
        H: Hidden dimension
        I: Fused QKV dimension = (num_q_heads + 2*num_kv_heads) * d_head
        d_head: Dimension per attention head
        num_q_heads: Number of query heads
        num_kv_heads: Number of key/value heads
        num_heads: Total number of heads = num_q_heads + 2*num_kv_heads
        kv_dim: Key/value dimension = num_kv_heads * d_head
        num_blocks: Number of blocks in the block KV cache
        block_size: Number of tokens per block in the block KV cache
        max_seq_len: Maximum sequence length of the flat KV cache

    Args:
        input (nl.NkiTensor): [B, S, H] in HBM, or [128, B*S, H//128] in SBUF (qkv_tkg only), or
            [128, n_prgs, H1_shard, B*S] in HBM when transposed_in=True. Input hidden states tensor where B=batch, S=sequence_length, H=hidden_dim.
            We name it 'input' and not 'hidden' to avoid ambiguity with the size of "hidden dimension".
        fused_qkv_weights (nl.NkiTensor): [H, I] or [H//4, I, 4] for MX, Fused QKV weight matrix where I=fused_qkv_dim=(num_q_heads + 2*num_kv_heads)*d_head
        output_layout (QKVOutputLayout, default=QKVOutputLayout.BSD): Output tensor layout: QKVOutputLayout.BSD=[B, S, I] or QKVOutputLayout.NBSd=[num_heads, B, S, d_head],
            or QKVOutputLayout.BNSd=[B, num_q_heads, S, d_head] (Q tensor only, requires k_cache/v_cache, qkv_cte only)
        bias (Optional[nl.NkiTensor], default=None): [1, I], or [128, I] (qkv_cte only), Bias tensor to add to QKV projection output
        quantization_type (QuantizationType): Type of quantization to apply (NONE, ROW, STATIC, MX). Default: QuantizationType.NONE.
            Note: For MX quantization, is only supported in QKV CTE kernel.
        qkv_w_scale (nl.NkiTensor, optional): QKV weight scale tensor in HBM for QKV projection.
            Shape:    [1, I] or [128, I] if row quantization, [1, 3] or [128, 3] if static quantization, [H//32, I] if MX quantization
        qkv_in_scale (nl.NkiTensor, optional): QKV input scale tensor in HBM for QKV projection. Only required for static quantization.
            Shape:    [1, 1] or [128, 1]
        fused_residual_add (Optional[bool], default=False): Whether to perform residual addition: input = input + mlp_prev + attention_prev
        mlp_prev (Optional[nl.NkiTensor], default=None): [B, S, H], Previous MLP output tensor for residual addition
        attention_prev (Optional[nl.NkiTensor], default=None): [B, S, H], Previous attention output tensor for residual addition
        fused_norm_type (NormType, default=NormType.NO_NORM): Type of normalization: NormType.NO_NORM, NormType.RMS_NORM, NormType.RMS_NORM_SKIP_GAMMA (qkv_cte only), or NormType.LAYER_NORM
            NormType.RMS_NORM_SKIP_GAMMA assumes fused_qkv_weights have been pre-multiplied with gamma vector, so its skipped here.
        gamma_norm_weights (Optional[nl.NkiTensor], default=None): [1, H], Normalization gamma/scale weights (required for NormType.RMS_NORM and NormType.LAYER_NORM)
        layer_norm_bias (Optional[nl.NkiTensor], default=None): [1, H], Layer normalization beta/bias weights (used with NormType.LAYER_NORM, and qkv_cte also accepts it with NormType.RMS_NORM
            as rms_norm(x) * gamma + beta, which qkv_tkg does not support)
            Using layer norm bias is optional.
        norm_eps (float, default=1e-6): Epsilon value for numerical stability in normalization
        hidden_actual (Optional[int], default=None): Actual hidden dimension for padded tensors (if H contains padding)
        fused_rope (Optional[bool], default=False): Whether to apply RoPE rotation to Query and Key heads after QKV projection
        cos_cache (Optional[nl.NkiTensor], default=None): [B, S, d_head], Cosine cache for RoPE (required if fused_rope=True)
        sin_cache (Optional[nl.NkiTensor], default=None): [B, S, d_head], Sine cache for RoPE (required if fused_rope=True)
        k_cos_cache (Optional[nl.NkiTensor], default=None): Cosine cache for RoPE applied to K heads only, used when the QK-norm gamma
            is pre-multiplied into the RoPE caches (QKNormConfig.gamma_fused_in_rope_caches on qk_norm_pre_rope).
            Same layout as cos_cache. Used only on the MX quantization path of qkv_cte and ignored on the non-MX path.
        k_sin_cache (Optional[nl.NkiTensor], default=None): Sine cache for RoPE applied to K heads only (see k_cos_cache).
            Same layout as sin_cache. Forwarded to qkv_cte only.
        d_head (Optional[int], default=None): Dimension per attention head. Several options require it, including QKVOutputLayout.NBSd (qkv_cte requires 128), the KV cache path and QK-norm. When it is not given, qkv_cte infers it from I if num_q_heads and num_kv_heads are given.
        num_q_heads (Optional[int], default=None): Number of query heads (required for RoPE)
        num_kv_heads (Optional[int], default=None): Number of key/value heads (required for RoPE)
        k_cache (Optional[nl.NkiTensor], default=None): K cache in HBM that the kernel writes K into (in-kernel KV cache update).
            Layout depends on the cache mode: [num_blocks, block_size, kv_dim] for block KV,
            [num_blocks, num_kv_heads, block_size, d_head] if head_split_kv_cache, [B, max_seq_len, kv_dim] for flat KV
            (see transpose_k_cache and fp8_packed for the other layouts). Providing k_cache or v_cache selects qkv_cte.
        v_cache (Optional[nl.NkiTensor], default=None): V cache in HBM that the kernel writes V into. Layout as k_cache but
            never transposed or packed: [num_blocks, block_size, kv_dim] for block KV,
            [num_blocks, num_kv_heads, block_size, d_head] for block KV if head_split_kv_cache or fp8_packed, [B, max_seq_len, kv_dim] for flat KV.
        k_scale (Optional[nl.NkiTensor], default=None): [128, 1], Static per-tensor K quantization scale in HBM, the same scalar
            replicated in all 128 rows (not checked). K is divided by it and clamped to fp8 before the cache write.
            Required for FP8 KV cache quantization.
        v_scale (Optional[nl.NkiTensor], default=None): [128, 1], Static per-tensor V quantization scale in HBM (see k_scale).
        fp8_max (Optional[float], default=None): Upper clamp bound applied to quantized K/V values before the FP8 cache write.
        fp8_min (Optional[float], default=None): Lower clamp bound applied to quantized K/V values before the FP8 cache write.
        kv_dtype (nl.DType | None, default=None): Dtype K and V are cast to before the cache write when FP8 quantization is active (k_scale and v_scale given),
            defaults to input.dtype. Should match the cache dtype (not checked).
            See dtype_mode for the opaque "float8e4" sentinel.
        use_block_kv (bool, default=False): Whether the K/V caches use the block (paged) layout, addressed through slot_mapping.
        transpose_k_cache (bool, default=False): Whether to store K in transposed layout [num_blocks*num_kv_heads, d_head, block_size]
            in the block KV cache or [B, kv_dim, max_seq_len] for flat KV cache.
        fp8_packed (bool, default=False): Enable packed FP8 K cache layout for block KV. Packs 2 consecutive FP8 sequence
            positions into one row: k_cache shape [num_blocks, num_kv_heads, block_size // 2, d_head, 2] fp8,
            where dim 4 index 0 = even positions and index 1 = odd positions. Enables DMA
            transpose on decode. Requires block KV, FP8 quantization, even block_size, and
            d_head <= 128. Mutually exclusive with transpose_k_cache.
        block_size (Optional[int], default=None): Number of tokens per block in the block KV cache. Required when use_block_kv=True.
        slot_mapping (Optional[nl.NkiTensor], default=None): [B*S] or [B, S], Block KV slot mapping giving each token's destination
            slot in the paged cache, slot = block * block_size + position in block. Required when use_block_kv=True.
        head_split_kv_cache (bool, default=False): Store the block K and V caches head-major as [num_blocks, num_kv_heads, block_size, d_head]
            instead of [num_blocks, block_size, kv_dim]. qkv_cte only. Requires use_block_kv;
            mutually exclusive with fp8_packed and transpose_k_cache.
        skip_dma (Optional[SkipMode], default=None): With skip_dma.skip_token=True, the block KV cache write skips any
            slot outside [0, num_blocks * block_size), such as -1, instead of raising. The bound is the storage of the
            tensor the cache view belongs to: if an NKI caller slices K and V from one NKI tensor, a non-negative slot
            past num_blocks * block_size but inside that tensor is not skipped. A negative slot such as -1 is always
            skipped. qkv_cte only; see qkv_cte for the cache layouts that support it. None means SkipMode().
        store_output_in_sbuf (bool, default=False): Whether to store output in SBUF. Supported only on the qkv_tkg path (must be True when input is in SBUF), qkv_cte requires False
        sbm (Optional[SbufManager], default=None): Optional SBUF manager for memory allocation control, with pre-specified bounds for SBUF usage.
            If sbm is not provided, kernel will by default be allocated and use all of the available SBUF space.
        use_auto_allocation (bool, default=False): qkv_cte only. Whether to use automatic SBUF allocation, by default kernel is manually allocated and it creates its own SbufManager.
            qkv_tkg ignores it and auto-allocates when sbm is None.
            If 'sbm' is provided by user, user has the responsibility to set use_auto_allocation=True in the provided SbufManager.
        load_input_with_DMA_transpose (bool, default=True): qkv_cte only. Requests DMA transpose input load, applied only on trn2+ with NO_NORM, no fused residual add and bf16/fp16 (or FP8 MX) input, otherwise PE transpose is used.
        is_h_dim_4h_transposed (bool, default=False): Whether the H-dim (in input and gamma) has been pre-transposed by 4 (only applicable with MX Quantization).
            If is_h_dim_4h_transposed = False,
                * input has typical shape [B, S, H], viewed as [B, S, H//512, 128_H, 4_H].
            If is_h_dim_4h_transposed = True,
                * input has shape [B, S, H] but is pre-shuffled from
                  [B, S, H//512, 128_H, 4_H] -> [B, S, 4_H, H//512, 128_H] and flattened to [B, S, H].
                * IMPORTANT: H-dim in both input and gamma weights (for RMSNorm) must be pre-shuffled.
                    * For input, this is achieved by offline pre-shuffling weights of upstream projection (in real model).
                    * For gamma, this is achieved by offline pre-shuffling of gamma tensor.
                Purpose: More efficent for obtaining the required swizzled layout for quantize_mx instruction.
        weight_layout (QKVWeightLayout, default=QKVWeightLayout.CONTIGUOUS): Layout of fused_qkv_weights. See QKVWeightLayout docstring for packing instructions.
        transposed_in (bool, default=False): When True, input is in transposed HBM layout [H0, n_prgs, H1_shard, BxS] instead of [B, S, H].
            Used for zero-conversion inter-layer data flow in the transformer megakernel.
            Only supported with qkv_tkg (small batch, B*S <= pmax). Requires LNC >= 2.
        qk_norm_pre_rope (Optional[QKNormConfig], default=None): Per-head QK-norm configuration applied to Q and K before RoPE.
            The four qk_norm_pre_rope_*_gamma/beta tensors are attached to this config. Forwarded to qkv_cte only.
        qk_norm_post_rope (Optional[QKNormConfig], default=None): Per-head QK-norm configuration applied to Q and K after RoPE.
            The four qk_norm_post_rope_*_gamma/beta tensors are attached to this config. Forwarded to qkv_cte only.
        qk_norm_pre_rope_q_gamma (Optional[nl.NkiTensor], default=None): [1, d_head], Gamma weights for Q heads, stored as
            q_gamma_norm_weights on qk_norm_pre_rope. Ignored if qk_norm_pre_rope is None.
        qk_norm_pre_rope_k_gamma (Optional[nl.NkiTensor], default=None): [1, d_head], Gamma weights for K heads, stored as
            k_gamma_norm_weights on qk_norm_pre_rope. Ignored if qk_norm_pre_rope is None.
        qk_norm_post_rope_q_gamma (Optional[nl.NkiTensor], default=None): [1, d_head], Gamma weights for Q heads, stored as
            q_gamma_norm_weights on qk_norm_post_rope. Ignored if qk_norm_post_rope is None.
        qk_norm_post_rope_k_gamma (Optional[nl.NkiTensor], default=None): [1, d_head], Gamma weights for K heads, stored as
            k_gamma_norm_weights on qk_norm_post_rope. Ignored if qk_norm_post_rope is None.
        qk_norm_pre_rope_q_beta (Optional[nl.NkiTensor], default=None): [1, d_head], Beta weights for Q heads (LayerNorm only, not yet
            implemented), stored as q_beta_norm_weights on qk_norm_pre_rope. Ignored if qk_norm_pre_rope is None.
        qk_norm_pre_rope_k_beta (Optional[nl.NkiTensor], default=None): [1, d_head], Beta weights for K heads (LayerNorm only, not yet
            implemented), stored as k_beta_norm_weights on qk_norm_pre_rope. Ignored if qk_norm_pre_rope is None.
        qk_norm_post_rope_q_beta (Optional[nl.NkiTensor], default=None): [1, d_head], Beta weights for Q heads (LayerNorm only, not yet
            implemented), stored as q_beta_norm_weights on qk_norm_post_rope. Ignored if qk_norm_post_rope is None.
        qk_norm_post_rope_k_beta (Optional[nl.NkiTensor], default=None): [1, d_head], Beta weights for K heads (LayerNorm only, not yet
            implemented), stored as k_beta_norm_weights on qk_norm_post_rope. Ignored if qk_norm_post_rope is None.
        strided_input_config (Optional[StridedInputConfig], default=None): Gathers uniformly-spaced blocks of tokens from the input
            sequence dimension (block_len, block_stride, block_offset, num_local_tokens). Output is written contiguously with
            S = num_local_tokens, so output_hbm must be provided unless k_cache/v_cache are given. Forwarded to qkv_cte only.
        output_hbm (Optional[nl.NkiTensor], default=None): Caller-provided output tensor in HBM, expected to match the returned
            tensor's shape (checked only with strided_input_config). If None, the kernel allocates the output. Forwarded to qkv_cte only.
        dtype_mode (DtypeMode, default=DtypeMode.NON_OCP): FP8 e4m3 dtype policy. qkv_cte only. It resolves the opaque
            ``"float8e4"`` sentinel in kv_dtype and, for STATIC quantization, in the weights dtype and the FP8-input transpose dtype.
            - ``DtypeMode.NON_OCP`` (default): ``nl.float8_e4m3`` (max=240).
            - ``DtypeMode.OCP``: ``nl.float8_e4m3fn`` (max=448). TRN3 only.
            - ``DtypeMode.AUTO``: ``nl.float8_e4m3fn`` on TRN3, else ``nl.float8_e4m3``.
        q_squared_sum_out (Optional[nl.NkiTensor], default=None): [B, S, 1], Optional output for the per-token sum of squares
            (sum(x**2) over the full Q segment, num_q_heads*d_head, of the final output).
            Asserts if used with MX or ROW_MX quantization, a BNSd layout, or k_cache/v_cache. With STATIC_MX it is not asserted and the output is not written. qkv_cte only.
        k_squared_sum_out (Optional[nl.NkiTensor], default=None): [B, S, 1], Same as q_squared_sum_out for the K segment. qkv_cte only.
        v_squared_sum_out (Optional[nl.NkiTensor], default=None): [B, S, 1], Same as q_squared_sum_out for the V segment. qkv_cte only.
        lora_q_A (nl.NkiTensor, optional): LoRA A for the Q projection, shape [num_slots, H, rank]. By convention slot 0 holds zeros for no adapter (not enforced).
        lora_k_A (nl.NkiTensor, optional): LoRA A for the K projection, shape [num_slots, H, rank]. Defaults to lora_q_A when omitted.
        lora_v_A (nl.NkiTensor, optional): LoRA A for the V projection, shape [num_slots, H, rank]. Defaults to lora_q_A when omitted.
        lora_qkv_B (nl.NkiTensor, optional): Fused LoRA B for Q/K/V, shape [num_slots, rank, fused_qkv_dim]. Required when lora_q_A is provided, QKV then adds
            the adapter delta X @ {q,k,v}_A[a] @ qkv_B[a] (two low-rank matmuls, never the merged
            A@B), where X is the normalized input. Each token uses its own adapter on the qkv_tkg path, and for a
            decode batch (S <= SEQLEN_THRESHOLD_FOR_QKV_CTE) of more than 128 tokens, where the base projection runs
            in qkv_cte and the per-token delta is added in 128-token blocks (no fused norm, residual add,
            quantization, transposed input or SBUF output). On the other qkv_cte paths all tokens use
            adapter_ids[0] (a prefill batch is one request). See qkv_cte and qkv_tkg for the configurations each
            path supports with LoRA.
        adapter_ids (nl.NkiTensor, optional): Adapter slot id per token, shape [tokens, 1] (tokens == B*S for per-token routing), int32 expected. The prefill qkv_cte path reads only adapter_ids[0].
            The id selects the slot index.

    Returns:
    --------
    nl.NkiTensor
        QKV projection output tensor:
        - If output_layout=QKVOutputLayout.BSD: shape [B, S, I]
        - If output_layout=QKVOutputLayout.NBSd: shape [num_heads, B, S, d_head]

    Constraints:
    ------------
    Tensor Shape Requirements:
    - H must be ≤ 24576 and divisible by 128
    - I > 4096 (CTE) does not support fused RoPE, QK-norm or STATIC_MX quantization
    - For QKVOutputLayout.NBSd output: d_head must be specified and equal to 128

    Dimension Consistency:
    - input.shape[2] must equal fused_qkv_weights.shape[0] (H dimension)
    - If heads are specified: (num_q_heads + 2*num_kv_heads) * d_head must equal I

    Fused Operation Requirements:
    - fused_residual_add=True requires both mlp_prev and attention_prev tensors
    - NormType.RMS_NORM/NormType.LAYER_NORM require gamma_norm_weights and norm_eps
    - fused_rope=True requires cos_cache, sin_cache, num_q_heads, and num_kv_heads

    Hardware Compatibility:
    - Loading input with dma transpose may be ignored internally if current implementation
      or hardware does not allow it.

    Supported Data Types:
    - MXFP8, bf16, fp16, fp32 (fp32 inputs are internally converted to bf16 for computation)
    """
    # Note: Detailed asserts done inside qkv_cte and qkv_tkg kernels.
    # Some features like fused_rope only
    is_input_config_only_available_in_qkv_cte_kernel = False

    # In-kernel KV cache update is only supported by qkv_cte (qkv_tkg has no cache write path).
    in_kernel_cache_update = k_cache is not None or v_cache is not None

    # Extend this variable if future configs become available only in one of the sub-kernels.
    is_input_config_only_available_in_qkv_cte_kernel = (
        fused_rope or (strided_input_config != None) or in_kernel_cache_update or output_layout == QKVOutputLayout.BNSd
    )

    is_input_config_only_available_in_qkv_cte_kernel_besides_size = is_input_config_only_available_in_qkv_cte_kernel
    input_in_sbuf = input.buffer == nl.sbuf
    if transposed_in:
        # Transposed HBM input: [H0, n_prgs, H1_shard, BxS]
        BxS = input.shape[3]
    elif not input_in_sbuf:
        B, S, _ = input.shape
        is_input_config_only_available_in_qkv_cte_kernel = (
            is_input_config_only_available_in_qkv_cte_kernel
            or S > SEQLEN_THRESHOLD_FOR_QKV_CTE
            or B * S > nl.tile_size.pmax  # Large batch: qkv_tkg requires B*S <= pmax for SBUF output
        )
    else:
        _, BxS, _ = input.shape
        # Added a guard here to prevent selection of QKV TKG when BxS is too large. This needs to be updated
        # once we have a threshold based on BxS
        kernel_assert(
            not is_input_config_only_available_in_qkv_cte_kernel and BxS <= SEQLEN_THRESHOLD_FOR_QKV_CTE,
            f"input in sbuf for QKV CTE is not supported yet ({BxS=})",
        )

    # TODO: Once qkv_tkg is merged, uncomment if statement.
    _attach_qk_norm_weights(
        cfg=qk_norm_pre_rope,
        q_gamma=qk_norm_pre_rope_q_gamma,
        k_gamma=qk_norm_pre_rope_k_gamma,
        q_beta=qk_norm_pre_rope_q_beta,
        k_beta=qk_norm_pre_rope_k_beta,
    )
    _attach_qk_norm_weights(
        cfg=qk_norm_post_rope,
        q_gamma=qk_norm_post_rope_q_gamma,
        k_gamma=qk_norm_post_rope_k_gamma,
        q_beta=qk_norm_post_rope_q_beta,
        k_beta=qk_norm_post_rope_k_beta,
    )

    # A decode batch of more than 128 tokens runs the base projection in qkv_cte, whose LoRA applies one adapter,
    # and adds the per-token delta in 128-token blocks.
    lora_in_blocks = (
        lora_q_A != None
        and not transposed_in
        and not input_in_sbuf
        and input.shape[1] <= SEQLEN_THRESHOLD_FOR_QKV_CTE
        and input.shape[0] * input.shape[1] > nl.tile_size.pmax
    )
    if lora_in_blocks:
        # The delta reads the input directly, so it must be the [B, S, H] projection input, and it updates
        # [B * S, I] rows of the HBM output.
        kernel_assert(
            fused_norm_type == NormType.NO_NORM
            and not fused_residual_add
            and quantization_type == QuantizationType.NONE
            and output_layout == QKVOutputLayout.BSD
            and not store_output_in_sbuf
            and not is_input_config_only_available_in_qkv_cte_kernel_besides_size,
            f"Per-token QKV LoRA with B * S > {nl.tile_size.pmax} requires no fused norm, residual add, "
            f"quantization, fused RoPE, KV cache update or strided input, a BSD layout and HBM output, got "
            f"{fused_norm_type=}, {fused_residual_add=}, {quantization_type=}, {output_layout=}, "
            f"{store_output_in_sbuf=}",
        )
        kernel_assert(
            adapter_ids != None and adapter_ids.shape[0] == input.shape[0] * input.shape[1],
            "Per-token QKV LoRA requires adapter_ids with one row per token",
        )

    if is_input_config_only_available_in_qkv_cte_kernel:
        output = qkv_cte(
            input=input,
            fused_qkv_weights=fused_qkv_weights,
            output_layout=output_layout,
            bias=bias,
            fused_residual_add=fused_residual_add,
            mlp_prev=mlp_prev,
            attention_prev=attention_prev,
            fused_norm_type=fused_norm_type,
            gamma_norm_weights=gamma_norm_weights,
            layer_norm_bias=layer_norm_bias,
            norm_eps=norm_eps,
            hidden_actual=hidden_actual,
            fused_rope=fused_rope,
            cos_cache=cos_cache,
            sin_cache=sin_cache,
            k_cos_cache=k_cos_cache,
            k_sin_cache=k_sin_cache,
            d_head=d_head,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            k_cache=k_cache,
            v_cache=v_cache,
            k_scale=k_scale,
            v_scale=v_scale,
            fp8_max=fp8_max,
            fp8_min=fp8_min,
            kv_dtype=kv_dtype,
            use_block_kv=use_block_kv,
            transpose_k_cache=transpose_k_cache,
            fp8_packed=fp8_packed,
            head_split_kv_cache=head_split_kv_cache,
            block_size=block_size,
            slot_mapping=slot_mapping,
            skip_dma=skip_dma,
            store_output_in_sbuf=store_output_in_sbuf,
            sbm=sbm,
            use_auto_allocation=use_auto_allocation,
            load_input_with_DMA_transpose=load_input_with_DMA_transpose,
            quantization_type=quantization_type,
            qkv_w_scale=qkv_w_scale,
            qkv_in_scale=qkv_in_scale,
            is_input_swizzled=is_h_dim_4h_transposed,
            weight_layout=weight_layout,
            qk_norm_pre_rope=qk_norm_pre_rope,
            qk_norm_post_rope=qk_norm_post_rope,
            strided_input_config=strided_input_config,
            output_hbm=output_hbm,
            dtype_mode=dtype_mode,
            q_squared_sum_out=q_squared_sum_out,
            k_squared_sum_out=k_squared_sum_out,
            v_squared_sum_out=v_squared_sum_out,
            lora_q_A=None if lora_in_blocks else lora_q_A,
            lora_k_A=None if lora_in_blocks else lora_k_A,
            lora_v_A=None if lora_in_blocks else lora_v_A,
            lora_qkv_B=None if lora_in_blocks else lora_qkv_B,
            adapter_ids=None if lora_in_blocks else adapter_ids,
        )
        if lora_in_blocks:
            B, S, _ = input.shape
            _add_qkv_lora_delta_blocks(
                qkv_out=output.reshape((B * S, output.shape[2])),
                input=input,
                lora_q_A=lora_q_A,
                lora_k_A=lora_k_A,
                lora_v_A=lora_v_A,
                lora_qkv_B=lora_qkv_B,
                adapter_ids=adapter_ids,
                d_head=d_head,
                num_q_heads=num_q_heads,
                num_kv_heads=num_kv_heads,
            )

    else:
        output = qkv_tkg(
            hidden=input,
            qkv_w=fused_qkv_weights,
            qkv_bias=bias,
            fused_add=fused_residual_add,
            mlp_prev=mlp_prev,
            attn_prev=attention_prev,
            norm_type=fused_norm_type,
            norm_w=gamma_norm_weights,
            norm_bias=layer_norm_bias,
            quantization_type=quantization_type,
            is_h_dim_4h_transposed=is_h_dim_4h_transposed,
            qkv_w_scale=qkv_w_scale,
            qkv_in_scale=qkv_in_scale,
            eps=norm_eps,
            hidden_actual=hidden_actual,
            output_layout=output_layout,
            output_in_sbuf=store_output_in_sbuf,
            d_head=d_head,
            num_kv_heads=num_kv_heads,
            num_q_heads=num_q_heads,
            sbm=sbm,
            transposed_in=transposed_in,
            lora_q_A=lora_q_A,
            lora_k_A=lora_k_A,
            lora_v_A=lora_v_A,
            lora_qkv_B=lora_qkv_B,
            adapter_ids=adapter_ids,
        )

    return output


def _add_qkv_lora_delta_blocks(
    qkv_out: nl.NkiTensor,
    input: nl.NkiTensor,
    lora_q_A: nl.NkiTensor,
    lora_k_A: nl.NkiTensor | None,
    lora_v_A: nl.NkiTensor | None,
    lora_qkv_B: nl.NkiTensor,
    adapter_ids: nl.NkiTensor,
    d_head: int,
    num_q_heads: int,
    num_kv_heads: int,
) -> None:
    """Add the per-token QKV LoRA delta to qkv_out for a batch of more than 128 tokens.

    Each token t adds X[t] @ {q,k,v}_A[a_t] @ qkv_B[a_t] at its q/k/v columns (a_t = adapter_ids[t]), in blocks of
    at most 128 tokens that share each slot's A/B loads. Both LNC programs compute every block's delta (the routing
    exchanges partials between them), and program p updates the blocks with index % n_prgs == p, so no two programs
    write the same rows. A barrier follows the updates.

    Args:
        qkv_out (nl.NkiTensor): [B * S, I] @ HBM, base QKV projection, updated in place.
        input (nl.NkiTensor): [B, S, H] @ HBM, projection input.
        lora_q_A (nl.NkiTensor): [num_slots, H, rank] @ HBM, Q LoRA A.
        lora_k_A (nl.NkiTensor | None): [num_slots, H, rank] @ HBM, K LoRA A (lora_q_A if None).
        lora_v_A (nl.NkiTensor | None): [num_slots, H, rank] @ HBM, V LoRA A (lora_q_A if None).
        lora_qkv_B (nl.NkiTensor): [num_slots, rank, I] @ HBM, fused LoRA B.
        adapter_ids (nl.NkiTensor): [B * S, 1] int32 @ HBM, adapter slot per token.
        d_head (int): Head dimension.
        num_q_heads (int): Query heads of this rank.
        num_kv_heads (int): KV heads of this rank.

    Returns:
        None: qkv_out is updated in place.
    """
    P_MAX = nl.tile_size.pmax
    _, n_prgs, prg_id = get_verified_program_sharding_info("qkv per-token LoRA", (0, 1), 2)
    B, S, H = input.shape
    T, I = qkv_out.shape
    q_out, kv_out = d_head * num_q_heads, d_head * num_kv_heads
    windows = [
        (LoRAWeights(lora_q_A, lora_qkv_B), 0, q_out),
        (LoRAWeights(lora_k_A if lora_k_A != None else lora_q_A, lora_qkv_B), q_out, kv_out),
        (LoRAWeights(lora_v_A if lora_v_A != None else lora_q_A, lora_qkv_B), q_out + kv_out, kv_out),
    ]
    blocks = list(TiledRange(T, P_MAX))
    block_deltas = [
        [nl.ndarray((block.size, width), dtype=nl.float32, buffer=nl.sbuf) for _, _, width in windows]
        for block in blocks
    ]
    # One call for all blocks, so that each slot's A and B are loaded once rather than once per block.
    _lora_per_token_delta_blocks(
        num_tokens=T,
        source=input.reshape((B * S, H)),
        feat_in=H,
        block_projections=[
            [
                LoRAProjection(weights=w, out=d, out_dim=width, b_col_start=col)
                for (w, col, width), d in zip(windows, deltas)
            ]
            for deltas in block_deltas
        ],
        hidden_dtype=input.dtype,
        adapter_ids=adapter_ids,
    )
    for block, deltas in zip(blocks, block_deltas):
        t0, t_size = block.start_offset, block.size
        if block.index % n_prgs == prg_id:
            qkv_sb = nl.ndarray((t_size, I), dtype=qkv_out.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=qkv_sb, src=qkv_out[t0 : t0 + t_size, 0:I])
            for (_, col, width), delta in zip(windows, deltas):
                nisa.tensor_tensor(
                    dst=qkv_sb[0:t_size, col : col + width],
                    data1=qkv_sb[0:t_size, col : col + width],
                    data2=delta[0:t_size, 0:width],
                    op=nl.add,
                )
            nisa.dma_copy(dst=qkv_out[t0 : t0 + t_size, 0:I], src=qkv_sb)
    # Both programs then read rows the other one updated.
    if n_prgs == 2:
        nisa.core_barrier(qkv_out, (0, 1))


def _attach_qk_norm_weights(
    cfg: QKNormConfig | None,
    q_gamma: nl.NkiTensor | None,
    k_gamma: nl.NkiTensor | None,
    q_beta: nl.NkiTensor | None,
    k_beta: nl.NkiTensor | None,
):
    """Attach tensor weights to a QKNormConfig, if the config is not None."""
    if cfg is None:
        return
    cfg.q_gamma_norm_weights = q_gamma
    cfg.k_gamma_norm_weights = k_gamma
    cfg.q_beta_norm_weights = q_beta
    cfg.k_beta_norm_weights = k_beta
