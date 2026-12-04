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
Attention Kernel For Context Encoding (Prefill)

ALGORITHM OVERVIEW:

Base Attention Algorithm:
The kernel computes: Output = softmax(scale * Q @ K^T) @ V

Breaking this down into steps:
  1. Compute attention scores: S = scale * Q @ K^T  (matmul, called MM1)
  2. Apply masking to S (causal, sliding window, etc.)
  3. Compute row-wise softmax: P = softmax(S) = exp(S - max(S)) / sum(exp(S - max(S)))
  4. Compute final output: O = P @ V  (matmul, called MM2)

The transpose flags (tp_q, tp_k, tp_out) control input/output tensor layouts without
changing the mathematical computation.

For a simple PyTorch reference implementation, see attention_cte_torch.py

FEATURES:

1. Causal Masking (causal_mask=True):
   - Masks upper triangle of attention scores: S[i,j] = -inf when i < j
   - Enables compute skipping: skip MM1/MM2 for upper triangle tiles

2. Sliding Window Attention (SWA, when sliding_window > 0):
   - Local attention: each query only attends to nearby keys within a window
   - Masks attention scores: S[i,j] = -inf when |i - j| > sliding_window
   - Currently only works with causal: masks both upper triangle AND positions outside window
   - When used with CP: loads only required KV slice to save memory

3. Context Parallelism (CP, global_cp_deg > 1, cp_offset is not None):
   - Distributes long sequence computation across multiple devices/ranks
   - Each rank (kernel call) processes a slice of Q sequence with full K/V
   - cp_offset indicates which Q slice this rank handles (runtime value)
   - Optionally supports strided Q slicing for better load balancing across CP ranks
   - Requires dynamic masking since offset unknown at compile time
   - Currently only supports causal attention

4. Prefix Caching (k_prior/v_prior provided):
   - K/V split into two parts: prior (cached) and active (current)
   - prior_used_len specifies how much of prior to use (dynamic mask)
   - Causal mask not required for prior portion (although we still apply SWA if applicable)

5. Sink Tokens (sink provided):
   - Add additional sink token to softmax denominator

6. Sequence Packing (bound_min/bound_max provided):
   - Multiple independent sequences are packed into a single tensor
   - Each query position has a [bound_min, bound_max) range defining which KV positions it attends to
   - Positions outside the range are masked with -inf, preventing cross-sequence attention
   - Compatible with causal masking (both masks are applied simultaneously)
   - Not compatible with prefix caching

7. Grouped Query Attention (GQA, batch_size_kv < batch_size):
   - Kernel handles GQA natively without explicit K/V replication

7. Support for training:
   - Kernel can optionally return maximum attention score and softmax denominator (per row) for backpropagation.

8. Position Bias (position_bias provided):
   - Adds a position-bias tensor to QK scores before scaling and masking
   - Supports relative position bias schemes such as T5 and ALiBi
   - Bias is seeded into PSUM by an identity matmul, and the QK matmul accumulates on top of it
   - Masking paths operate on the already-biased scores: final = mask(scale * (QK + bias))
   - Two storage layouts are supported via the bias_layout kwarg:
       * "dense" (default): rectangular (batch, seqlen_q, seqlen_kv) in the kernel's
         padded KV layout (prior_padded | active). Simplest, highest HBM footprint.
       * "banded": compact (batch, seqlen_q, total_band_cols) for locally-banded biases
         (e.g. sliding-window attention). The third axis stacks a rectangular prior
         region, a sheared active band, and zero-fill padding so the shear stays
         in-bounds at segment boundaries. See bias_band_params for the contract.
   - Compatible with causal masking, sliding window, and prefix caching

9. Rank-blocked K (k_blocks > 1):
   - K (and K prior) keep their logical shape (bs_kv, d, seqlen) but are stored as k_blocks
     memory blocks [k_blocks, bs_kv, d, seqlen / k_blocks], key r * (seqlen / k_blocks) + j
     being key j of block r: the layout a context-parallel all-gather of
     (bs_kv, d, seqlen / k_blocks) shards produces, read without permuting it first
   - V keeps the plain layout, in the same key order
10. Token-major V (v_token_major=True):
   - V (and V prior) keep their logical shape (bs_kv, seqlen, d) but are stored token-major,
     [seqlen, bs_kv, d]: the layout a sequence-parallel all-gather of (seqlen / B, bs_kv, d)
     shards produces, read without permuting it first
11. Whole prior (prior_full=True, prefix caching):
   - The caller guarantees that prior_used_len equals the prior's length, so the prior's K tiles
     skip the dynamic prior_used_len mask (range_select, Vector Engine only) and evict like the
     active tiles; with a sliding window the mask stays, as it also applies the window

IMPLEMENTATION DETAILS AND LOOP STRUCTURE:

Level 1: LNC2 Sharding (on Trn2+)
  - Shards computation across 2 NeuronCores (LNC=2)
  - Primary sharding: Divides batch dimension evenly
  - Secondary sharding (for odd batch): Last batch item sharded on seqlen_q
    * Uses unequal split (65%/35%) for causal attention to balance load
    * Falls back to single core for short sequences (< 1024 tokens)

Level 2: Batch Loop
  - Iterates over batch items assigned to this core
  - Each batch item processes independently
  - For GQA: maps Q batch_id to correct KV batch_id

Level 3: Section Loop (Flash Attention for long sequences)
  - For K/V length > 10K tokens: divide into 8K-token sections
  - Process one section at a time to fit in SBUF memory
  - Maintains running statistics (max, sum) across sections
  - Final output computed using flash attention rescaling
  - For short sequences: single section contains all K/V
  - Check https://arxiv.org/abs/2205.14135 and https://arxiv.org/abs/2307.08691
    for more details about flash attention.

Level 4: Group Loop (Q sequence processing)
  - Q sequence divided into groups of 128 tokens (_Q_GROUP_SIZE)
  - Each group processes independently within a section
  - Software pipelining: overlaps operations across groups (i, i+1, i+2)
    * Group i:   PV computation, writeback
    * Group i+1: Exp computation
    * Group i+2: Q load, QK computation
  - Uses modular allocation for efficient buffer reuse

INTENDED USAGE:

The kernel supports sequence lengths up to 36864 and is optimized for q sequence
length larger than ~256 (i.e., prefill/context encoding workloads). The head dimension (d)
can be up to 128. Batch size up to 16 has been tested.

Input dtypes can be bfloat16, float16 or float32. The kernel uses float32 for softmax and
bfloat16 for other operations.

"""

import math
from dataclasses import dataclass
from typing import Any

import nki
import nki.isa as nisa
import nki.language as nl
import nki.language.opcode as _nl_opcode

from ..utils.allocator import align_to
from ..utils.kernel_assert import assert_shape, kernel_assert
from ..utils.kernel_helpers import (
    PSUM_BANK_SIZE,
    _psum_num_banks,
    div_ceil,
    get_verified_program_sharding_info,
    is_sbuf_tensor,
    is_trn3_b1,
)
from ..utils.logging import get_logger
from ..utils.modular_allocator import ModularAllocator
from ..utils.stream_shuffle_broadcast import stream_shuffle_broadcast

logger = get_logger("attention_cte")


# Physical rotation depth of mm1_partial_max; the sink column is initialized once per stage.
_MM1_PARTIAL_MAX_STAGES = 2
_FLOAT32_MIN = -3.4028235e38  # used for initialization and masking

"""
Kernel constraints (based on tested range, values outside range might work in practice)
"""
_MAX_BS = 512  # max tested batch size
_MAX_SEQLEN = 131072  # seqlen above this logs a warning (kernel handles arbitrary seqlen via tiling)
_MAX_BS_TIMES_SEQLEN_QK = 32.0 * 36864 * 36864  # max tested bs*seqlen_q*seqlen_k
_MAX_HEAD_DIM = 512  # max supported head dim (d)
_MIN_GLOBAL_CP_DEGREE = 1  # minimum context parallel degree
_MAX_GLOBAL_CP_DEGREE = 32  # minimum context parallel degree


"""
Sharding, tile size and threshold related constants
"""
_MIN_SEQLEN_FOR_LNC2_SHARDING = 1024  # if odd batch, then shard on sequence if len above this
_SEQLEN_SHARDING_SPLIT_FACTOR_DEFAULT = 0.5  # When sharding LNC2 on seqlen, pass 50% of seqlen to each shard
_SEQLEN_SHARDING_SPLIT_FACTOR_CAUSAL = (
    0.65  # When sharding LNC2 on seqlen, split 65%-35% in causal case to balance compute
)
_Q_GROUP_SIZE = 128
_D_TILE_SIZE = 128  # Head dim tile size for K partition dim and Q loading
_V_D_TILE_SIZE = 512  # Head dim tile size for V free dim (MM2)
_V_TILE_SIZE = 128  # V tile size for loading and MM2 operations
_K_TILE_SIZE = 512  # K tile size for loading and MM1+masking operations
_EXP_TILE_SIZE = 512  # Tile size for exp instructions (must equal _K_TILE_SIZE)
_LARGE_TILE_SIZE = 2048  # Larger tile size for allocations/pipelining (4 x 512 tiles)
_NUM_K_TILES_IN_LARGE_TILE = _LARGE_TILE_SIZE // _K_TILE_SIZE  # 512-key K/exp sub-tiles per large tile
# K / V loads from HBM: up to this many consecutive full tiles of one source tensor share one
# dma_copy (see _kv_load_runs), on trn2 only (see _kv_load_grouping_pays).
_K_LOAD_GROUP_TILES = 4  # 4 x 512 keys per K dma_copy
_V_LOAD_GROUP_TILES = 8  # 8 x 128 keys per V dma_copy
# Causal calls group their K / V loads only up to this many query groups (_Q_GROUP_SIZE = 128 queries
# each, so seqlen_q <= 3072), and above it keep one dma_copy per tile: each head's compute then hides
# its loads, and grouped copies only delay the first tiles the first query groups need (measured on
# trn2, see _kv_load_grouping_pays). Non-causal calls group at any number of query groups, and so do
# causal calls under strided context parallelism with a sliding window.
_KV_LOAD_GROUP_MAX_CAUSAL_Q_GROUPS = 24
# tp_out V loads group only when K is given as (bs, d, seqlen) (tp_k=False), and then only up to this many query
# groups (seqlen_q <= 2048 per rank), except under strided context parallelism with a sliding window; without
# strided context parallelism, only where every query group computes over every K tile. See _v_load_grouped.
_TP_OUT_V_LOAD_GROUP_MAX_Q_GROUPS = 16
# Without strided context parallelism, a head split across the two cores (seqlen sharding) groups its tp_out V
# loads only on a core that computes at least this many of its query groups; see _v_load_grouped.
_TP_OUT_V_LOAD_GROUP_MIN_SHARD_Q_GROUPS = 5
# A call whose K and Q loads are not DMA transposes takes static Q-load and output-write descriptors only when one
# core issues at least this many of those copies for the head (measured on trn2, see _io_dge_mode).
_STATIC_IO_MIN_COPIES = 16

# PSUM banks MM1 rotates through. One [128, 512] fp32 score tile fills one bank exactly, so four
# banks means only four score tiles in flight; because the Vector row-max evict that frees a bank
# is slower per tile than MM1 itself, MM1 stalls once per large tile. Banks 5 and 6 are unused
# when MM2 accumulates in PSUM with a single d-tile, so MM1 can have six.
_MM1_PSUM_BANKS_WIDE = (0, 1, 2, 3, 5, 6)
_BF16_ITEMSIZE = 2
_SBUF_COMPILER_RESERVE = 8 * 1024
_FLASH_ATTENTION_THRESHOLD = 10 * 1024  # Use flash attention above this K/V length
_FLASH_ATTENTION_SECTION_LENGTH = 8 * 1024  # Section size when using flash attention
_SWA_ALLOCATION_STRATEGY_THRESHOLD = (
    128  # for SWA, threshold above which allocate more q tiles and use range_select masking
)


@nki.jit
def attention_cte(
    q: nl.NkiTensor,
    k: nl.NkiTensor,
    v: nl.NkiTensor,
    scale: float = 1.0,
    causal_mask: bool = True,
    k_prior: nl.NkiTensor | None = None,
    v_prior: nl.NkiTensor | None = None,
    prior_used_len: nl.NkiTensor | None = None,
    sink: nl.NkiTensor | None = None,
    sliding_window: int | None = None,
    tp_q: bool = True,
    tp_k: bool = False,
    tp_out: bool = False,
    cache_softmax: bool = False,
    softmax_dtype: nl.DType = nl.float32,
    mm_out_dtype: nl.DType = nl.float32,
    cp_offset: nl.NkiTensor | None = None,
    global_cp_deg: int = None,
    cp_strided_q_slicing: bool = False,
    bound_min: nl.NkiTensor | None = None,
    bound_max: nl.NkiTensor | None = None,
    cp_striped_input: bool = False,
    skip_output_normalization: bool = False,
    position_bias: nl.NkiTensor | None = None,
    bias_layout: str = "dense",
    bias_band_params: dict | None = None,
    allow_vector_exp: bool = True,
    out_dtype: nl.DType | None = None,
    k_blocks: int = 1,
    v_token_major: bool = False,
    prior_full: bool = False,
):
    """Entrypoint NKI kernel that supports multiple attention variants.

    Intended for context encoding (prefill) with batch size ≤ 512 and head dimension d ≤ 512.

    The kernel can be invoked with 1D SPMD grid for LNC2 or without grid.

    Dimensions:
        batch_size: Number of query sequences
        batch_size_kv: Number of key/value sequences (for GQA)
        seqlen_q: Query sequence length
        seqlen_kv: Key/value sequence length
        seqlen_prior: Prior key/value sequence length (prefix caching)
        d: Head dimension size

    Args:
      q (nt.tensor): Query tensor with layout dependent on tp_q parameter. Shape (batch_size, seqlen_q, d)
                     when tp_q is True, (batch_size, d, seqlen_q) when tp_q is False
      k (nt.tensor): Key tensor with layout dependent on tp_k parameter. Shape (batch_size_kv, seqlen_kv, d)
                     when tp_k is True, (batch_size_kv, d, seqlen_kv) when tp_k is False
      v (nt.tensor): Value tensor with shape (batch_size_kv, seqlen, d)
      scale (float, optional): Scaling factor for attention scores. It must be set to 1.0 (default value) when
                     using sliding window, context parallel, or prefix caching. In these cases, q
                     can be scaled before calling the kernel.
      causal_mask (bool, optional): whether to use causal mask (default True)
      k_prior (nt.tensor, optional): (Prefix caching) Prior key tensor with layout dependent on tp_k parameter.
                     Shape (batch_size_kv, seqlen_prior, d) when tp_k is True, (batch_size_kv, d, seqlen_prior)
                     when tp_k is False
      v_prior (nt.tensor, optional): (Prefix caching) Prior value tensor with shape (batch_size_kv, seqlen_prior, d)
      prior_used_len (nt.tensor, optional): (Prefix caching) Actual used length in prior with shape (1,)
      sink (nt.tensor, optional): Sink token tensor with shape (batch_size, 1)
      sliding_window (int, optional): Sliding window size for attention, None or 0 denotes no sliding window mask
      tp_q (bool): Query tensor transpose flag (default True)
      tp_k (bool): Key tensor transpose flag (default False)
      tp_out (bool): Output tensor transpose flag (default False)
      cache_softmax (bool): Whether to cache softmax intermediate values (default False)
      softmax_dtype (nl.dtype): Data type for softmax computations (current implementation tested with float32)
      mm_out_dtype (nl.dtype): Data type of the matmul (PSUM) output. Must be float32, or bfloat16 on gen4+
                     (Trn3+) only (default nl.float32)
      cp_offset (nt.tensor, optional): Context parallel offset tensor with shape (1, 1)
      global_cp_deg (int, optional): Global context parallel degree
      cp_strided_q_slicing (bool, optional): Whether Q is strided for load balancing (default False)
      bound_min (nt.tensor, optional): (Sequence packing) Per-query lower bound (inclusive) of the KV range
                     to attend to, with shape (batch, seqlen_q, 1). Query position i attends only to KV
                     positions j where bound_min[..., i, :] <= j < bound_max[..., i, :]. Must be provided
                     together with bound_max. Not compatible with prefix caching.
      bound_max (nt.tensor, optional): (Sequence packing) Per-query upper bound (exclusive) of the KV range
                     to attend to, with shape (batch, seqlen_q, 1). Must be provided together with bound_min.
      cp_striped_input (bool, optional): Whether the input sequence was distributed across CP ranks
                     in round-robin (striped) order rather than contiguous chunks. When True, the
                     caller must set cp_offset to 0 (include diagonal, q_rank >= kv_rank) or -1
                     (exclude diagonal, q_rank < kv_rank). Requires causal_mask=True. Not compatible
                     with sliding window or prefix caching. Default False.
      skip_output_normalization (bool): When True, skips the final 1/S normalization of the output
                     and returns the raw softmax denominator (exp_running_sum) instead of its
                     reciprocal (exp_sum_reciprocal). This avoids wasted work when the caller
                     (e.g., ring attention) needs unnormalized outputs for cross-step reduction
                     and will normalize once at the very end.
                     IMPORTANT: Must be used together with cache_softmax=True. When enabled:
                       - Output is unnormalized: out = exp(scores - max) @ V (not divided by S)
                       - Third return value is raw sum S (not 1/S)
                       - Caller is responsible for final normalization: final_out = out / S
                     Default False.
      position_bias (nt.tensor, optional): Position bias tensor added to QK scores
                     before scaling and masking. Implements relative position bias as used
                     in T5 and ALiBi. The bias is seeded into PSUM by an identity matmul and
                     the QK matmul accumulates on top, giving:
                         final_scores = mask(scale * (Q @ K^T + position_bias)).
                     Shape depends on ``bias_layout``:
                       - ``"dense"`` (default): ``(batch_size, seqlen_q, seqlen_kv)``, where
                         the third dim covers the kernel's padded KV range. When prefix
                         caching is active that range is
                         ``align_to(seqlen_prior, 512) + seqlen_k_active``.
                       - ``"banded"``: ``(batch_size, seqlen_q, total_band_cols)``. The third
                         axis packs a rectangular prior region and a sheared active band
                         separated by zero padding so the shear stays in-bounds for
                         boundary Q tiles. The exact column layout is given by
                         ``bias_band_params`` (see below).
                     Constraints (both layouts):
                       - seqlen_q must be a multiple of 128
                     Note: the bias is scaled along with QK. For ALiBi-style unscaled bias,
                     pre-divide by scale: ``position_bias = alibi / scale``.
                     Default None (no position bias).
      bias_layout (str, optional): ``"dense"`` or ``"banded"``. Default ``"dense"``.
      bias_band_params (dict, optional): Required when ``bias_layout="banded"``. Describes
                     the column layout along the last axis of ``position_bias``. Keys:
                       - ``prior_band_width`` (int, >= 0): width of the rectangular prior
                         region. Columns ``[0, prior_band_width)`` hold prior bias values
                         (identical across Q rows, i.e. not sheared).
                       - ``active_offset`` (int, >= 0): column at which the sheared active
                         band begins. Must satisfy
                         ``active_offset >= prior_band_width + (_Q_GROUP_SIZE - 1)``. The
                         ``_Q_GROUP_SIZE - 1 = 127`` columns between the prior region and the
                         active band MUST be zero-filled by the caller; they absorb the
                         shear undershoot at the first Q tile of a segment.
                       - ``active_band_width`` (int, >= 0): width of the active band.
                         The mapping into the sheared axis is
                         ``position_bias[b, q, active_offset + j] ==
                          dense_active[b, q, q + j + active_origin]``
                         for ``j`` in ``[0, active_band_width)`` where ``dense_active`` is
                         the equivalent dense (batch, seqlen_q, seqlen_k_active) bias.
                       - ``active_origin`` (int): shift for the active band. For a causal
                         SWA window of radius ``R`` ending at the diagonal, set
                         ``active_origin = -(active_band_width - 1)`` so
                         ``j = active_band_width - 1`` is the diagonal.
                     The third axis must also leave ``>= _K_TILE_SIZE - 1 = 511`` zero-filled
                     padding columns after the active band to absorb shear overshoot on
                     the last Q tile.
      allow_vector_exp (bool): Allow the Vector Engine exp on trn3. False uses the Scalar Engine. Default True.
      out_dtype (nl.DType, optional): Data type of the attention output: q.dtype (default) or nl.float32.
                     The output is normalized in float32 and cast only at the final store, so nl.float32
                     costs no extra compute. Between flash-attention sections the unnormalized running
                     output is kept in a float32 HBM buffer whatever out_dtype is, so the output dtype
                     does not add a rounding per section. Use nl.float32 for training: attention_bwd forms
                     rowsum(dy * o) from this tensor, and a bf16 o corrupts that term for rows with near
                     one-hot attention.
      k_blocks (int, optional): Number of memory blocks K and K prior are stored in. With k_blocks = B > 1,
                     k keeps the shape (batch_size_kv, d, seqlen) but its memory is [B, batch_size_kv, d,
                     seqlen / B], key r * (seqlen / B) + j being key j of block r (likewise k_prior),
                     e.g. the output of an all-gather of (batch_size_kv, d, seqlen / B) shards over B
                     context-parallel ranks; V keeps its plain layout. Requires tp_k=False, d <= 128,
                     seqlen (and the prior's seqlen) divisible by B, K and K prior in HBM, and no
                     runtime K offset (context parallelism with a sliding window). Default 1.
      v_token_major (bool, optional): V and V prior keep the shape (batch_size_kv, seqlen, d) but their memory
                     is token-major, [seqlen, batch_size_kv, d]: key j of head b at (j * batch_size_kv + b) * d,
                     e.g. the output of an all-gather of (seqlen / B, batch_size_kv, d) shards over B
                     sequence-parallel ranks. Requires V and V prior in HBM and no runtime KV offset
                     (context parallelism with a sliding window). Default False.
      prior_full (bool, optional): (Prefix caching) The caller guarantees that prior_used_len equals the
                     prior's sequence length on every call, so the prior's K tiles skip the dynamic
                     prior_used_len mask. A shorter prior_used_len then gives wrong results. With a sliding
                     window the prior keeps its mask, which also applies the window. Default False.

    Returns:
      Output tensor with attention results. Shape depends on tp_out parameter.
      If cache_softmax is True, returns tuple of (output, out_neg_max, out_sum_recip).
      If skip_output_normalization is also True, the output is unnormalized and the
      third element is the raw softmax denominator S (not 1/S).

    IO Shapes:
      - q:
        (batch_size, seqlen_q, d) when tp_q is True
        (batch_size, d, seqlen_q) when tp_q is False
      - k:
        (batch_size_kv, seqlen_kv, d) when tp_k is True
        (batch_size_kv, d, seqlen_kv) when tp_k is False
      - v: (batch_size_kv, seqlen_kv, d)
      - returns output with shape:
        (batch_size, d, seqlen_q) if tp_out is True
        (batch_size, seqlen_q, d) if tp_out is False

      - The math performed is softmax(q @ k) @ v (details described in top-level documentation)

    Prefix Caching:
      If k_prior, v_prior and prior_used_len are specified for prefix caching, the
      computation is equivalent to prepending the prior k/v (up to prior_used_len)
      behind the active k/v and shifting the mask accordingly. The shapes of k_prior
      and v_prior must match the shapes of k and v respectively on the non-seqlen
      dimensions, while the shape of prior_used_len is (1,). By setting prior_used_len,
      the actual prefix length can be chosen dynamically at runtime (up to seqlen_prior).

    MHA and Native GQA Support:
      For MHA attention, the heads can be included as part of the batch dimension.
      For GQA, when batch_size_kv < batch_size, we expect that batch_size % batch_size_kv == 0,
      and the computation is equivalent to first applying torch_interleave on K and V.
      Note that GQA typically applies to nheads dimension but the kernel combines
      batch and nheads dimensions.

    Softmax Caching (useful during training):
      When cache_softmax is True and out_neg_max/out_sum_recip are provided, returns
      the negative max and reciprocal sum in the softmax with shapes:
        padded_seq_groups = ceil(seqlen_q / 128) (_Q_GROUP_SIZE = 128)
        neg_max: (batch_size, 128, padded_seq_groups)
        recip: (batch_size, 128, padded_seq_groups)

    Context Parallel Support:
      Enabled when global_cp_deg is set. Since the Q seqlen offset is usually not
      known at compile time (based on rank ID), it is expected to be a (1, 1) HBM
      input to the kernel. global_cp_deg (a compile time constant int) denotes total
      number of ranks / CP degree.

      When cp_strided_q_slicing is False, this indicates FAL has sharded Q into contiguous chunks.
      In this case, cp_offset should be passed as rank_id * partial_q_seqlen

      When cp_strided_q_slicing is True, this indicates Q has been sharded in row-strided manner
      where stride is global_cp_deg. In this case, cp_offset should be passed as rank_id. Note that
      K & V are still assumed to be contiguous.

      As an example for seqlen_q=4, seqlen_kv=12, global_cp_deg=3, rank_id = 1:
        cp_strided_q_slicing False => q seqlen slice is [4, 5, 6, 7] and cp_offset is 4.
        cp_strided_q_slicing True  => q seqlen slice is [1, 4, 7, 10] and cp_offset is 1.
        In both cases, KV token order is simply [0, 1, 2, ..., 10, 11]

    Pseudocode:
      ```
      # High-level algorithm (see module docstring for detailed implementation)
      for each batch in batch_size:
        for each section in K/V (flash attention sectioning):
          for each Q group (128 tokens):
            # MM1: Compute attention scores
            scores = Q @ K^T * scale

            # Apply masking (causal, sliding window, CP, prefix caching)
            scores = apply_masks(scores)

            # Softmax with running statistics for flash attention
            max_score = max(scores)
            exp_scores = exp(scores - max_score)
            sum_exp = sum(exp_scores)

            # Update running statistics across sections
            update_flash_attention_stats(max_score, sum_exp)

            # MM2: Compute output
            output += exp_scores @ V

          # Normalize output using flash attention correction
          if last_section:
            output = output / sum_exp
      ```

    """
    return _attention_cte(
        q=q,
        k=k,
        v=v,
        scale=scale,
        causal_mask=causal_mask,
        k_prior=k_prior,
        v_prior=v_prior,
        prior_used_len=prior_used_len,
        sink=sink,
        sliding_window=sliding_window,
        tp_q=tp_q,
        tp_k=tp_k,
        tp_out=tp_out,
        cache_softmax=cache_softmax,
        softmax_dtype=softmax_dtype,
        mm_out_dtype=mm_out_dtype,
        cp_offset=cp_offset,
        global_cp_deg=global_cp_deg,
        cp_strided_q_slicing=cp_strided_q_slicing,
        bound_min=bound_min,
        bound_max=bound_max,
        cp_striped_input=cp_striped_input,
        skip_output_normalization=skip_output_normalization,
        position_bias=position_bias,
        bias_layout=bias_layout,
        bias_band_params=bias_band_params,
        allow_vector_exp=allow_vector_exp,
        out_dtype=out_dtype,
        k_blocks=k_blocks,
        v_token_major=v_token_major,
        prior_full=prior_full,
    )


def _sbuf_scratch_budget() -> int:
    """Per-partition SBUF this kernel may claim, net of what the compiler reserves."""
    return nl.tile_size.total_available_sbuf_size - _SBUF_COMPILER_RESERVE


# DMA-to-PE lowering uses shared transpose scratch. Allow the compiler to
# rotate addresses and legalize buffer reuse in this mode.
if _psum_num_banks() == 7:  # pragma: no cover - import-time env-var branch (NKI_DMA_TRANSPOSE_AS_PE_TRANSPOSE)
    attention_cte = attention_cte.enable_address_rotation().enable_non_ssa_legalization()


def _attention_cte(
    q: nl.NkiTensor,
    k: nl.NkiTensor | None = None,
    v: nl.NkiTensor | None = None,
    scale: float = 1.0,
    causal_mask: bool = True,
    k_prior: nl.NkiTensor | None = None,
    v_prior: nl.NkiTensor | None = None,
    prior_used_len: nl.NkiTensor | None = None,
    sink: nl.NkiTensor | None = None,
    sliding_window: int | None = None,
    tp_q: bool = True,
    tp_k: bool = False,
    tp_out: bool = False,
    cache_softmax: bool = False,
    softmax_dtype: nl.DType = nl.float32,
    mm_out_dtype: nl.DType = nl.float32,
    cp_offset: nl.NkiTensor | None = None,
    global_cp_deg: int = None,
    cp_strided_q_slicing: bool = False,
    bound_min: nl.NkiTensor | None = None,
    bound_max: nl.NkiTensor | None = None,
    cp_striped_input: bool = False,
    skip_output_normalization: bool = False,
    k_cache_sbuf: list[list[nl.NkiTensor]] | None = None,
    v_cache_sbuf: list[list[nl.NkiTensor]] | None = None,
    k_prior_sbuf: list[list[nl.NkiTensor]] | None = None,
    v_prior_sbuf: list[list[nl.NkiTensor]] | None = None,
    out_o_hbm: nl.NkiTensor | None = None,
    out_neg_max_hbm: nl.NkiTensor | None = None,
    out_sum_hbm: nl.NkiTensor | None = None,
    out_dtype: nl.DType | None = None,
    init_sbuf_addr: int = 0,
    position_bias: nl.NkiTensor | None = None,
    bias_layout: str = "dense",
    bias_band_params: dict | None = None,
    k_scale_sb: nl.NkiTensor | None = None,
    kv_used_len: nl.NkiTensor | None = None,
    block_size: int = 0,
    kvp_rank_id: nl.NkiTensor | None = None,
    kvp_group_size: int = 0,
    kvp_seg_block_offset: nl.NkiTensor | None = None,
    kvp_cp_offset_int: int = 0,
    kvp_k_threshold_sb: nl.NkiTensor | None = None,
    kvp_seg_block_offset_int: int = 0,
    allow_vector_exp: bool = True,
    k_blocks: int = 1,
    v_token_major: bool = False,
    prior_full: bool = False,
    kvp_range_mask: bool = False,
):
    """Internal attention implementation with full parameter set including SBUF I/O.

    Contains the core attention logic including validation, batch loop, and LNC sharding.
    Called by attention_cte() (public API) and directly by internal callers
    (segmented attention, ring attention) that need SBUF parameters.

    See attention_cte() for documentation of shared parameters.

    Additional internal parameters:
      k_cache_sbuf: list[list[nl.NkiTensor]]: K cache tiles in SBUF, indexed [k tile][d tile], each of shape (d_tile_size, k_tile_size), k_tile_size = 512
      v_cache_sbuf: list[list[nl.NkiTensor]]: V cache tiles in SBUF, indexed [v tile][d tile], each of shape (v_tile_size, d_tile_size), v_tile_size = 128
      k_prior_sbuf: list[list[nl.NkiTensor]]: (Segmented attention) K prior tiles in SBUF, indexed [k tile][d tile], each of shape (d_tile_size, 512)
      v_prior_sbuf: list[list[nl.NkiTensor]]: (Segmented attention) V prior tiles in SBUF, indexed [v tile][d tile], each of shape (128, d_tile_size)
      init_sbuf_addr: the address where the sbuf allocation should start
      k_scale_sb: Optional SBUF tensor (pmax, 1) for delayed fp8 K dequantization. When provided,
                  Q is scaled by k_scale_sb in SBUF instead of scaling all K tiles, avoiding redundant
                  per-tile scaling. Applied as Q = Q * k_scale_sb before QK^T matmul.
      kv_used_len: Optional SBUF tensor (shape (1,) or (1, 1), int32). Lets the
                  kernel perform non-causal attention with the KV cache length
                  as a runtime value. This is needed so a single memory copy of
                  the k_cache_sbuf / v_cache_sbuf tensor can be reused for both
                  the active segment and the prior segment, enabling support
                  for large prior_seg_size in the segmented kernel.
      block_size: int: KV cache block size for round-robin KV distribution.
      kvp_rank_id: Optional[nl.NkiTensor]: (1,1) HBM int32, this rank's index within the KV-parallel group.
      kvp_group_size: int: Number of ranks in the KV-parallel group (0 = disabled).
      kvp_seg_block_offset: Optional[nl.NkiTensor]: (1,1) HBM int32, segment starting local block
          index. Used to compute the runtime offset for static mask bounds adjustment.
      kvp_cp_offset_int: int: Compile-time Q global offset for tile_fully_visible check.
      kvp_k_threshold_sb: Optional SBUF tensor with pre-generated static K-position threshold pattern.
      kvp_seg_block_offset_int: int: Compile-time seg_block_offset for tile_fully_visible check.
      kvp_range_mask: bool: Mask interleaved KV with range_select on local key indices instead of a
          K-threshold pattern, when kvp_group_size and block_size are powers of two.
    """
    if sliding_window is None:
        sliding_window = 0

    # Check if prefix caching is enabled via HBM tensors or SBUF tiles
    use_sbuf_prior = (k_prior_sbuf is not None and len(k_prior_sbuf) > 0) or (
        v_prior_sbuf is not None and len(v_prior_sbuf) > 0
    )

    if k_prior is not None or use_sbuf_prior:
        is_prefix_caching = True
        if use_sbuf_prior:
            # Using SBUF tiles for prior (from segmented attention)
            kernel_assert(
                k_prior_sbuf is not None and len(k_prior_sbuf) > 0,
                "k_prior_sbuf must be provided when using SBUF prior",
            )
            kernel_assert(
                v_prior_sbuf is not None and len(v_prior_sbuf) > 0,
                "v_prior_sbuf must be provided when using SBUF prior",
            )
            kernel_assert(
                prior_used_len is not None and is_sbuf_tensor(prior_used_len),
                "prior_used_len must be an SBUF tensor when using SBUF prior",
            )
            kernel_assert(
                k_prior is None and v_prior is None,
                "Cannot use both HBM (k_prior/v_prior) and SBUF (k_prior_sbuf/v_prior_sbuf) prior",
            )
        else:
            # Using HBM tensors for prior (original behavior)
            kernel_assert(v_prior is not None, "k_prior is not None but v_prior is None for prefix caching")
            kernel_assert(
                prior_used_len is not None,
                "k_prior is not None but prior_used_len is None for prefix caching",
            )
    else:
        is_prefix_caching = False
        kernel_assert(v_prior is None, "k_prior is None but v_prior is not None.")
        kernel_assert(prior_used_len is None, "k_prior is None but prior_used_len is not None.")
        kernel_assert(
            k_prior_sbuf is None or len(k_prior_sbuf) == 0,
            "k_prior_sbuf provided but prefix caching not enabled",
        )
        kernel_assert(
            v_prior_sbuf is None or len(v_prior_sbuf) == 0,
            "v_prior_sbuf provided but prefix caching not enabled",
        )

    kernel_assert(
        (bound_min is None) == (bound_max is None), "bound_min and bound_max must both be set or both be None"
    )
    # Sequence packing is active when per-query KV bounds are provided
    is_sequence_packed = bound_min is not None

    # Validate kv_used_len: dynamic active-KV upper bound. Restricted to the
    # non-APC, non-SWA, non-CP, non-sequence-packed, non-causal path. Shape
    # must be (1,) for HBM or (1, 1) for SBUF (same convention as prior_used_len).
    has_kv_used_len = kv_used_len is not None
    if has_kv_used_len:
        kernel_assert(not causal_mask, "kv_used_len requires causal_mask=False")
        kernel_assert(not is_prefix_caching, "kv_used_len is not compatible with prefix caching")
        kernel_assert(not is_sequence_packed, "kv_used_len is not compatible with sequence packing")
        kernel_assert(global_cp_deg is None, "kv_used_len is not compatible with context parallelism")
        kernel_assert(
            sliding_window is None or sliding_window == 0,
            f"kv_used_len is not compatible with sliding_window ({sliding_window=})",
        )
        expected_shape = (1, 1) if is_sbuf_tensor(kv_used_len) else (1,)
        kernel_assert(
            kv_used_len.shape == expected_shape,
            f"kv_used_len shape must be {expected_shape}, got {kv_used_len.shape}",
        )
    # Validate k/v parameters
    use_sbuf_kv = (k_cache_sbuf is not None and len(k_cache_sbuf) > 0) or (
        v_cache_sbuf is not None and len(v_cache_sbuf) > 0
    )

    # When using sbuf_kv, k and v can be None; otherwise they are required
    if use_sbuf_kv:
        kernel_assert(
            k_cache_sbuf is not None and len(k_cache_sbuf) > 0, "k_cache_sbuf must be provided when using sbuf kv"
        )
        kernel_assert(
            v_cache_sbuf is not None and len(v_cache_sbuf) > 0, "v_cache_sbuf must be provided when using sbuf kv"
        )
    else:
        kernel_assert(k is not None, "k must be provided when not using k_cache_sbuf")
        kernel_assert(v is not None, "v must be provided when not using v_cache_sbuf")

    # Prefix caching WITH sbuf kv is supported when using SBUF prior (from segmented attention)
    # Only disallow when using HBM prior with SBUF active
    if use_sbuf_kv and is_prefix_caching:
        kernel_assert(
            use_sbuf_prior,
            "When using k_cache_sbuf/v_cache_sbuf with prefix caching, must use k_prior_sbuf/v_prior_sbuf (not HBM k_prior/v_prior)",
        )

    seqlen_q, seqlen_k_active, seqlen_k_prior, d, d_v, out_shape, softmax_shape = _check_input_and_return_shape(
        q=q,
        k=k,
        v=v,
        is_prefix_caching=is_prefix_caching,
        k_prior=k_prior,
        v_prior=v_prior,
        prior_used_len=prior_used_len,
        tp_q=tp_q,
        tp_k=tp_k,
        tp_out=tp_out,
        cache_softmax=cache_softmax,
        k_cache_sbuf=k_cache_sbuf,
        v_cache_sbuf=v_cache_sbuf,
        k_prior_sbuf=k_prior_sbuf,
        v_prior_sbuf=v_prior_sbuf,
        skip_output_normalization=skip_output_normalization,
    )
    # Context parallelism with a sliding window loads K and V from a runtime offset (bufs.k_offset_sb_u32, set by
    # _setup_range_select_bounds under the same condition), which k_blocks and v_token_major do not support.
    has_runtime_kv_offset = (
        sliding_window > 0 and global_cp_deg is not None and not cp_strided_q_slicing and kvp_group_size == 0
    )
    if k_blocks > 1:
        kernel_assert(not tp_k, f"k_blocks={k_blocks} needs K as (bs_kv, d, seqlen) (tp_k=False)")
        kernel_assert(d <= _D_TILE_SIZE, f"k_blocks={k_blocks} needs d <= {_D_TILE_SIZE}, got {d=}")
        kernel_assert(
            not has_runtime_kv_offset,
            f"k_blocks={k_blocks} needs static K offsets, got a runtime KV offset (context parallelism with a "
            "sliding window)",
        )
        kernel_assert(
            seqlen_k_active % k_blocks == 0,
            f"k_blocks={k_blocks} must divide the K sequence length, got {seqlen_k_active}",
        )
        kernel_assert(
            not is_prefix_caching or seqlen_k_prior % k_blocks == 0,
            f"k_blocks={k_blocks} must divide the K prior sequence length, got {seqlen_k_prior}",
        )
        kernel_assert(
            not (k_cache_sbuf or k_prior_sbuf),
            f"k_blocks={k_blocks} applies to K and K prior in HBM, not to SBUF-resident K",
        )
    if v_token_major:
        kernel_assert(
            not (v_cache_sbuf or v_prior_sbuf),
            f"v_token_major applies to V and V prior in HBM, not to SBUF-resident V, got "
            f"v_cache_sbuf={bool(v_cache_sbuf)}, v_prior_sbuf={bool(v_prior_sbuf)}",
        )
        kernel_assert(
            not has_runtime_kv_offset,
            "v_token_major needs static V offsets, got a runtime KV offset (context parallelism with a sliding window)",
        )
    if prior_full:
        kernel_assert(
            is_prefix_caching,
            f"prior_full needs prefix caching (k_prior, v_prior and prior_used_len), got {is_prefix_caching=}",
        )
    if out_neg_max_hbm is not None:
        kernel_assert(
            tuple(out_neg_max_hbm.shape) == tuple(softmax_shape),
            f"out_neg_max_hbm shape must be (batch, 128, ceil(seqlen_q / 128))={tuple(softmax_shape)}, "
            f"got {tuple(out_neg_max_hbm.shape)}",
        )
    if out_sum_hbm is not None:
        kernel_assert(
            tuple(out_sum_hbm.shape) == tuple(softmax_shape),
            f"out_sum_hbm shape must be (batch, 128, ceil(seqlen_q / 128))={tuple(softmax_shape)}, "
            f"got {tuple(out_sum_hbm.shape)}",
        )
    if is_sequence_packed:
        batch_size = out_shape[0]
        kernel_assert(
            bound_min.shape == (batch_size, seqlen_q, 1),
            f"bound_min shape must be (batch, seqlen_q, 1)=({batch_size}, {seqlen_q}, 1), got {bound_min.shape}",
        )
        kernel_assert(
            bound_max.shape == (batch_size, seqlen_q, 1),
            f"bound_max shape must be (batch, seqlen_q, 1)=({batch_size}, {seqlen_q}, 1), got {bound_max.shape}",
        )
        kernel_assert(not is_prefix_caching, "is_sequence_packed is not supported with prefix caching")
        if global_cp_deg is not None and global_cp_deg > 1:
            kernel_assert(
                cp_striped_input,
                "is_sequence_packed with CP requires cp_striped_input=True (contiguous CP not supported)",
            )
            kernel_assert(
                not cp_strided_q_slicing,
                "is_sequence_packed with CP does not support cp_strided_q_slicing",
            )
            kernel_assert(
                sliding_window == 0,
                f"is_sequence_packed with CP does not support sliding window attention ({sliding_window=})",
            )

    # Use out_o_hbm if provided, otherwise allocate result in HBM
    if out_dtype is not None:
        kernel_assert(out_o_hbm is None, "out_dtype and out_o_hbm are mutually exclusive")
        kernel_assert(out_dtype in (q.dtype, nl.float32), f"out_dtype must be {q.dtype} or float32, got {out_dtype}")
    if out_o_hbm is not None:
        result = out_o_hbm
    else:
        result = nl.ndarray(shape=out_shape, dtype=out_dtype or q.dtype, buffer=nl.shared_hbm)

    out_sum_recip, out_neg_max = None, None
    if cache_softmax:
        if out_neg_max_hbm is not None:
            out_neg_max = out_neg_max_hbm
        else:
            out_neg_max = nl.ndarray(shape=softmax_shape, dtype=softmax_dtype, buffer=nl.shared_hbm)

        if out_sum_hbm is not None:
            out_sum_recip = out_sum_hbm
        else:
            out_sum_recip = nl.ndarray(shape=softmax_shape, dtype=softmax_dtype, buffer=nl.shared_hbm)

    bs = q.shape[0]
    # When using sbuf_kv, batch_size_kv was already computed in shape checking
    use_sbuf_kv = (k_cache_sbuf is not None and len(k_cache_sbuf) > 0) or (
        v_cache_sbuf is not None and len(v_cache_sbuf) > 0
    )
    if use_sbuf_kv:
        # batch_size_kv was returned from _check_input_and_return_shape as 1
        bs_kv = 1
    else:
        bs_kv = k.shape[0]

    # Batch size checks
    kernel_assert(bs > 0, f"Batch size must be positive, got {bs}")
    kernel_assert(
        bs <= _MAX_BS,
        f"attention_cte kernel is not tested for batch size above {_MAX_BS}, got {bs}.",
    )
    kernel_assert(bs_kv > 0, f"Batch size must be positive, got {bs_kv}")
    kernel_assert(
        bs % bs_kv == 0,
        f"Q batch size must be a multiple of KV batch size, got {bs=}, {bs_kv=}",
    )

    # Sequence length checks (warnings, not assertions — the kernel handles
    # arbitrary seqlen via 8K flash-attention tiling internally)
    seqlen_k_total = seqlen_k_active + seqlen_k_prior if seqlen_k_prior else seqlen_k_active
    if seqlen_q > _MAX_SEQLEN:  # pragma: no branch - defensive guard, absurd shape not in matrix
        logger.warn(
            f"attention_cte kernel is not tested for seqlen above {_MAX_SEQLEN}, got {seqlen_q=}.",
        )
    if seqlen_k_total > _MAX_SEQLEN:  # pragma: no branch - defensive guard, absurd shape not in matrix
        logger.warn(
            f"attention_cte kernel is not tested for seqlen above {_MAX_SEQLEN}, got {seqlen_k_total=}.",
        )
    bs_seqlen_qk_product = float(bs * seqlen_q) * seqlen_k_total  # use float to avoid overflow
    if bs_seqlen_qk_product > _MAX_BS_TIMES_SEQLEN_QK:  # pragma: no branch - absurd-shape guard
        logger.warn(
            f"attention_cte kernel is not tested for batch size x seqlen_q x seqlen_k above {_MAX_BS_TIMES_SEQLEN_QK}, got {bs_seqlen_qk_product=}.",
        )
    if sliding_window > _MAX_SEQLEN:  # pragma: no branch - defensive absurd-value guard
        logger.warn(
            f"attention_cte kernel is not tested for sliding window above {_MAX_SEQLEN}, got {sliding_window=}.",
        )
    kernel_assert(sliding_window >= 0, f"sliding_window must be >= 0, got {sliding_window=}.")

    # head dim
    kernel_assert(d > 0, f"d must be > 0, got {d=}.")
    kernel_assert(
        d <= _MAX_HEAD_DIM,
        f"we do not support head_dim > {_MAX_HEAD_DIM}, got head dim {d}",
    )

    # mm_out_dtype
    kernel_assert(
        (str(mm_out_dtype) == str(nl.float32))
        or (str(mm_out_dtype) == str(nl.bfloat16) and (nisa.get_nc_version() >= nisa.nc_version.gen4)),
        f"mm_out_dtype (psum) should be in [float32, bfloat16], and 2-byte dtype is only allows in gen4+ (Trn3+),"
        f"but got dtype {mm_out_dtype} in hw version {nisa.get_nc_version()}.",
    )

    # Context parallel
    if global_cp_deg:
        kernel_assert(
            _MIN_GLOBAL_CP_DEGREE <= global_cp_deg <= _MAX_GLOBAL_CP_DEGREE,
            f"attention_cte kernel is not tested for global_cp_deg outside [{_MIN_GLOBAL_CP_DEGREE}, {_MAX_GLOBAL_CP_DEGREE}], "
            f"got {global_cp_deg=}.",
        )

    # Detect if using SBUF for KV input
    has_k_sbuf = k_cache_sbuf is not None and len(k_cache_sbuf) > 0
    has_v_sbuf = v_cache_sbuf is not None and len(v_cache_sbuf) > 0

    # K and V SBUF must be provided together
    kernel_assert(
        has_k_sbuf == has_v_sbuf,
        f"k_cache_sbuf and v_cache_sbuf must be provided together. "
        f"Got: k_cache_sbuf={has_k_sbuf}, v_cache_sbuf={has_v_sbuf}",
    )

    # Validate position_bias shape and dtype
    if position_bias is not None:
        _seqlen_k_prior_padded_for_pb = align_to(seqlen_k_prior, _K_TILE_SIZE) if seqlen_k_prior else 0
        seqlen_kv_expected = seqlen_k_active + _seqlen_k_prior_padded_for_pb
        kernel_assert(
            len(position_bias.shape) == 3,
            f"position_bias must be 3D (batch, seqlen_q, ...), got shape {position_bias.shape}",
        )
        kernel_assert(
            position_bias.shape[0] == q.shape[0],
            f"position_bias batch dim must match Q batch dim, got {position_bias.shape[0]} vs {q.shape[0]}",
        )
        kernel_assert(
            position_bias.shape[1] == seqlen_q,
            f"position_bias seqlen_q dim must be {seqlen_q}, got {position_bias.shape[1]}",
        )
        kernel_assert(
            seqlen_q % _Q_GROUP_SIZE == 0,
            f"When using position_bias, seqlen_q must be a multiple of {_Q_GROUP_SIZE}, got {seqlen_q}",
        )
        kernel_assert(
            bias_layout in ("dense", "banded"),
            f"bias_layout must be 'dense' or 'banded', got {bias_layout!r}",
        )
        if bias_layout == "dense":
            kernel_assert(
                position_bias.shape[2] >= seqlen_kv_expected,
                f"dense position_bias seqlen_kv dim must be >= {seqlen_kv_expected}, got {position_bias.shape[2]}",
            )
        else:  # banded
            kernel_assert(
                bias_band_params is not None,
                "bias_band_params is required when bias_layout='banded'",
            )
            for _key in ("prior_band_width", "active_offset", "active_band_width", "active_origin"):
                kernel_assert(
                    _key in bias_band_params,
                    f"bias_band_params missing key {_key!r}",
                )
            _pbw = int(bias_band_params["prior_band_width"])
            _aoff = int(bias_band_params["active_offset"])
            _abw = int(bias_band_params["active_band_width"])
            kernel_assert(
                _pbw >= 0 and _abw >= 0 and _aoff >= _pbw,
                f"band widths must be non-negative and active_offset>=prior_band_width, "
                f"got prior_band_width={_pbw}, active_offset={_aoff}, active_band_width={_abw}",
            )
            # Require left zero-padding so shear undershoot on Q tile 0 is safe.
            kernel_assert(
                _aoff - _pbw >= _Q_GROUP_SIZE - 1,
                f"active_offset - prior_band_width must be >= _Q_GROUP_SIZE-1={_Q_GROUP_SIZE - 1} "
                f"(left zero-padding for shear undershoot), got {_aoff - _pbw}",
            )
            # Require right zero-padding so shear overshoot on the last Q tile is safe.
            _trailing = position_bias.shape[2] - (_aoff + _abw)
            kernel_assert(
                _trailing >= _K_TILE_SIZE - 1,
                f"trailing zero-padding after active band must be >= _K_TILE_SIZE-1={_K_TILE_SIZE - 1}, "
                f"got {_trailing} (position_bias.shape[2]={position_bias.shape[2]}, "
                f"active_offset={_aoff}, active_band_width={_abw})",
            )

    # range_select fuses the row-max reduce but has no scale operand, unlike the
    # tensor_scalar_reduce the unmasked and affine_select paths use. Rather than reject
    # scale != 1.0 there, move the scale onto Q -- softmax(scale * (Q @ K^T)) ==
    # softmax((scale * Q) @ K^T) -- which _load_q_impl absorbs for free as the op1 of the
    # tensor_scalar it already runs for delayed fp8 K dequant.
    #
    # Decided here rather than in _compute_tile_parameters because a single ac is shared by every
    # _attention_cte_impl call below; mutating it per call would zero the scale on the second.
    _uses_range_select = is_prefix_caching or sliding_window > 0 or global_cp_deg is not None or has_kv_used_len

    # The static causal diagonal has a range_select form too (``atp.static_causal_range_sel``),
    # gated on scale == 1.0 for the same reason. Folded only for power-of-two scales so
    # ``q * scale`` is exact in bf16 and the scores stay bit-identical to scaling the fp32 MM1
    # output; the range_select paths above fold unconditionally because there the fold decides
    # whether the call runs at all.
    _plain_causal = (
        causal_mask
        and sliding_window == 0
        and global_cp_deg is None
        and not has_kv_used_len
        and not is_sequence_packed
        and not is_prefix_caching
    )
    # frexp returns (mantissa, exponent) with mantissa in [0.5, 1); exactly 0.5 means a power
    # of two.
    _scale_is_pow2 = scale > 0.0 and math.frexp(scale)[0] == 0.5
    q_prescale = 1.0
    if scale != 1.0 and (_uses_range_select or (_plain_causal and _scale_is_pow2 and position_bias is None)):
        # position_bias is seeded into PSUM, so MM1 accumulates QK + bias and the evict scales
        # the sum: mask(scale * (QK + bias)). Folding into Q gives scale * QK + bias instead, so
        # the caller must pre-divide the bias -- which the position_bias docstring already
        # describes for the ALiBi case.
        kernel_assert(
            position_bias is None,
            "SWA/Prefix Caching/CP/kv_used_len with position_bias only support scale=1.0, "
            f"because the scale is folded into Q and would not reach the bias, but got {scale=}. "
            "Pre-divide position_bias by scale and pass scale=1.0.",
        )
        q_prescale = scale
        scale = 1.0

    # Create AttnConfig with high-level configuration
    ac = AttnConfig(
        k_blocks=k_blocks,
        v_token_major=v_token_major,
        prior_full=prior_full,
        seqlen_q=seqlen_q,
        seqlen_k_active=seqlen_k_active,
        seqlen_k_prior=seqlen_k_prior,
        d=d,
        d_v=d_v,
        tp_q=tp_q,
        tp_k=tp_k,
        tp_out=tp_out,
        is_prefix_caching=is_prefix_caching,
        causal_mask=causal_mask,
        use_swa=sliding_window > 0,
        sliding_window=sliding_window,
        use_cp=global_cp_deg is not None,
        global_cp_deg=global_cp_deg,
        cp_strided_q_slicing=cp_strided_q_slicing,
        cp_striped_input=cp_striped_input,
        scale=scale,
        q_prescale=q_prescale,
        cache_softmax=cache_softmax,
        skip_output_normalization=skip_output_normalization,
        dtype=q.dtype,
        softmax_dtype=softmax_dtype,
        mm_out_dtype=mm_out_dtype,
        is_sequence_packed=is_sequence_packed,
        has_kv_used_len=has_kv_used_len,
        use_position_bias=position_bias is not None,
        bias_layout=bias_layout,
        bias_prior_band_width=(
            int(bias_band_params["prior_band_width"]) if (position_bias is not None and bias_layout == "banded") else 0
        ),
        bias_active_offset=(
            int(bias_band_params["active_offset"]) if (position_bias is not None and bias_layout == "banded") else 0
        ),
        bias_active_band_width=(
            int(bias_band_params["active_band_width"]) if (position_bias is not None and bias_layout == "banded") else 0
        ),
        bias_active_origin=(
            int(bias_band_params["active_origin"]) if (position_bias is not None and bias_layout == "banded") else 0
        ),
        block_size=block_size,
        kvp_rank_id=kvp_rank_id,
        kvp_group_size=kvp_group_size,
        kvp_seg_block_offset=kvp_seg_block_offset,
        kvp_cp_offset_int=kvp_cp_offset_int,
        kvp_seg_block_offset_int=kvp_seg_block_offset_int,
        kvp_k_threshold_sb=kvp_k_threshold_sb,
        allow_vector_exp=allow_vector_exp,
        kvp_range_mask=kvp_range_mask,
    )

    # skip_output_normalization requires cache_softmax so the caller gets the raw sum
    # for normalization. Without cache_softmax, the sum is not returned and the caller
    # cannot normalize.
    kernel_assert(
        not skip_output_normalization or cache_softmax,
        "skip_output_normalization=True requires cache_softmax=True",
    )

    grid_ndim, num_shard, shard_id = get_verified_program_sharding_info("attention_cte", max_sharding=2)

    # When using SBUF KV, disable internal sharding (caller already sharded)
    use_sbuf_kv = has_k_sbuf and has_v_sbuf
    if use_sbuf_kv:
        num_shard = 1
        shard_id = 0

    # With more than one flash-attention section, each Q group's unnormalized running output waits
    # in HBM while the next K/V section is processed (_write_back_impl). Keep it in float32: storing
    # it in the output dtype rounds the running sum once per section, and the error then grows with
    # the number of sections (8K keys each). Only the final, normalized result is stored in `result`.
    o_spill = None
    if _compute_tile_parameters(ac, False).num_sections > 1 and str(result.dtype) != str(nl.float32):
        o_spill = nl.ndarray(shape=result.shape, dtype=nl.float32, buffer=nl.shared_hbm)

    # Shard on batch size while it is divisible (if not sharded, num_shard = 1, shard_id = 0)
    num_bs_per_shard = bs // num_shard
    bs_offset = shard_id * num_bs_per_shard

    for batch_idx in range(num_bs_per_shard):
        # When using SBUF KV (from segmented_cte):
        #   - bs = LOCAL batch size (typically 1)
        #   - b is LOCAL index (0, 1, 2, ...) matching SBUF/HBM indexing
        # When using HBM I/O:
        #   - bs = GLOBAL batch size
        #   - batch_id = b + bs_offset (global index)
        batch_id = batch_idx if use_sbuf_kv else (batch_idx + bs_offset)
        kv_batch_id = _q_to_kv_batch_id(batch_id=batch_id, bs=bs, bs_kv=bs_kv)
        _attention_cte_impl(
            q=q,
            k_active=k,
            v_active=v,
            k_prior=k_prior,
            v_prior=v_prior,
            prior_used_len=prior_used_len,
            o=result,
            batch_id=batch_id,
            batch_id_kv=kv_batch_id,
            ac=ac,
            o_spill=o_spill,
            sink=sink,
            out_neg_max=out_neg_max,
            out_sum_recip=out_sum_recip,
            cp_offset=cp_offset,
            bound_min=bound_min,
            bound_max=bound_max,
            k_cache_sbuf=k_cache_sbuf,
            v_cache_sbuf=v_cache_sbuf,
            k_prior_sbuf=k_prior_sbuf,
            v_prior_sbuf=v_prior_sbuf,
            init_sbuf_addr=init_sbuf_addr,
            position_bias=position_bias,
            k_scale_sb=k_scale_sb,
            kv_used_len=kv_used_len,
        )

    has_remainder = (bs % num_shard) != 0
    last_batch = bs - 1

    # shard on seqlen_q for the remainder bs
    if has_remainder:
        last_batch_id = _q_to_kv_batch_id(batch_id=last_batch, bs=bs, bs_kv=bs_kv)
        if seqlen_q >= _MIN_SEQLEN_FOR_LNC2_SHARDING:
            # shard unequally on seqlen_q when causal mask and not sliding window/CP
            # For CP we shard unequally when we have strided Q slicing.
            use_causal_divide_factor = (
                causal_mask and (cp_offset is None or cp_strided_q_slicing) and (sliding_window == 0)
            )
            divide_factor = (
                _SEQLEN_SHARDING_SPLIT_FACTOR_CAUSAL
                if use_causal_divide_factor
                else _SEQLEN_SHARDING_SPLIT_FACTOR_DEFAULT
            )
            if is_prefix_caching and use_causal_divide_factor:
                s_active, s_prior = v.shape[1], v_prior.shape[1]
                divide_factor = (
                    _SEQLEN_SHARDING_SPLIT_FACTOR_CAUSAL * s_active + _SEQLEN_SHARDING_SPLIT_FACTOR_DEFAULT * s_prior
                ) / (s_active + s_prior)

            total_groups = div_ceil(seqlen_q, _Q_GROUP_SIZE)
            shard0_q_group_count = int(total_groups * divide_factor)
            shard1_q_group_count = total_groups - shard0_q_group_count

            shard_q_group_count = (
                shard_id * shard1_q_group_count + (1 - shard_id) * shard0_q_group_count
            )  # shard_id is 0 or 1
            _attention_cte_impl(
                q=q,
                k_active=k,
                v_active=v,
                k_prior=k_prior,
                v_prior=v_prior,
                prior_used_len=prior_used_len,
                o=result,
                batch_id=last_batch,
                batch_id_kv=last_batch_id,
                ac=ac,
                o_spill=o_spill,
                sink=sink,
                out_neg_max=out_neg_max,
                out_sum_recip=out_sum_recip,
                shard_seqlen_q_start=shard_id * shard0_q_group_count,
                shard_seqlen_q_length=shard_q_group_count,
                cp_offset=cp_offset,
                bound_min=bound_min,
                bound_max=bound_max,
                k_prior_sbuf=k_prior_sbuf,
                v_prior_sbuf=v_prior_sbuf,
                kv_used_len=kv_used_len,
                position_bias=position_bias,
            )
        else:
            # Have core 0 do all the work
            if shard_id == 0:
                _attention_cte_impl(
                    q=q,
                    k_active=k,
                    v_active=v,
                    k_prior=k_prior,
                    v_prior=v_prior,
                    prior_used_len=prior_used_len,
                    o=result,
                    batch_id=last_batch,
                    batch_id_kv=last_batch_id,
                    ac=ac,
                    o_spill=o_spill,
                    sink=sink,
                    out_neg_max=out_neg_max,
                    out_sum_recip=out_sum_recip,
                    cp_offset=cp_offset,
                    bound_min=bound_min,
                    bound_max=bound_max,
                    k_prior_sbuf=k_prior_sbuf,
                    v_prior_sbuf=v_prior_sbuf,
                    kv_used_len=kv_used_len,
                    position_bias=position_bias,
                )

    if cache_softmax:
        return result, out_neg_max, out_sum_recip
    else:
        return result


@dataclass
class AttnConfig(nl.NKIObject):
    """High-level attention configuration set at kernel entry point.

    Contains user-facing parameters and computed configuration flags.
    """

    # Sequence dimensions
    seqlen_q: int = None
    seqlen_k_active: int = None
    seqlen_k_prior: int = None
    d: int = None
    d_v: int = None  # V head dimension, may differ from d (e.g. DeepSeek V3 MLA)

    # Transpose flags
    tp_q: bool = None
    tp_k: bool = None
    tp_out: bool = None

    # Masking configuration
    is_prefix_caching: bool = None
    causal_mask: bool = None

    # Sliding window attention
    use_swa: bool = None
    sliding_window: int = None

    # Context parallelism
    use_cp: bool = None
    global_cp_deg: int = None
    cp_strided_q_slicing: bool = None
    cp_striped_input: bool = None  # Input was distributed across CP ranks in round-robin (striped) order.
    # When True, cp_offset encodes diagonal inclusion (0) or exclusion (-1) instead of a position offset.

    # Other
    scale: float = None
    # Softmax scale folded into Q up front instead of applied on the MM1 evict. Normally
    # 1.0, because the evict applies the scale; the range_select masking paths have no
    # scale operand, so on those paths the scale moves here instead.
    q_prescale: float = 1.0
    cache_softmax: bool = None
    skip_output_normalization: bool = None  # Skip 1/S normalization; return unnormalized output + raw sum
    dtype: Any = None
    softmax_dtype: Any = None
    mm_out_dtype: Any = None

    # sequence packing
    is_sequence_packed: bool = None

    # Dynamic active-KV masking: when True, query positions attend only to
    # active-K positions [0, kv_used_len). Restricted to causal_mask=False
    # and incompatible with SWA/CP/sequence packing/prefix caching.
    has_kv_used_len: bool = None

    # Position bias: a per-(batch, seqlen_q, col) tensor added into the MM1
    # PSUM before masking so the final score is mask(scale * (QK + bias)). The
    # tensor is seeded into PSUM by an identity matmul and the QK matmul accumulates on top of it.
    use_position_bias: bool = None
    bias_layout: str = None  # "dense" or "banded"
    # Banded-layout column geometry (unused when bias_layout == "dense").
    # See public attention_cte docstring for semantics.
    bias_prior_band_width: int = None  # columns [0, prior_band_width) hold rectangular prior bias
    bias_active_offset: int = None  # active band starts at this column (>= prior_band_width + _Q_GROUP_SIZE - 1)
    bias_active_band_width: int = None
    bias_active_origin: int = None  # banded[b,q,active_offset+j] = dense_active[b,q, q+j+active_origin]

    # round-robin KV distribution
    block_size: int = 0  # KV cache block size
    kvp_rank_id: Any = None  # (1,1) HBM int32, this rank's index within the KV-parallel group
    kvp_group_size: int = 0  # Number of ranks in the KV-parallel group (0 = disabled)
    kvp_seg_block_offset: Any = None  # (1,1) HBM int32, segment starting local block index
    kvp_cp_offset_int: int = 0  # Compile-time cp_offset for interleaved (= global_q_offset)
    kvp_seg_block_offset_int: int = 0  # Compile-time seg_block_offset for tile_fully_visible check
    kvp_k_threshold_sb: Any = None  # Pre-generated static k_threshold pattern in SBUF
    kvp_all_tiles_visible: bool = False  # Compile-time: all tiles in this segment are fully visible
    allow_vector_exp: bool = True
    k_blocks: int = 1  # K and K prior memory in k_blocks rank blocks (see attention_cte)
    v_token_major: bool = False  # V and V prior memory is [seqlen, bs_kv, d] (see attention_cte)
    prior_full: bool = False  # prior_used_len is the whole prior: no prior mask (see attention_cte)
    # Interleaved KV: bounds on a = cp_offset - (kvp_seg_block_offset * kvp_group_size + kvp_rank_id) * block_size,
    # the first Q row's global position minus that of this rank's first key. One value serves every rank, so
    # each bound must hold on all of them; attention_kv_parallel_plan derives the walk's values.
    kvp_skip_adj: int | None = None  # Upper bound on a: skip K tiles after the first that no row of a Q group sees
    kvp_vis_adj: int | None = None  # Lower bound on a: do not mask K tiles that every row of a Q group sees
    kvp_range_mask: bool = False  # Interleaved KV: mask with range_select (see _setup_kvp_interleaved_mask)


def _attention_cte_impl(
    q: nl.NkiTensor,
    k_active: nl.NkiTensor | None,
    v_active: nl.NkiTensor | None,
    k_prior: nl.NkiTensor | None,
    v_prior: nl.NkiTensor | None,
    prior_used_len: nl.NkiTensor | None,
    o: nl.NkiTensor,
    batch_id: int,
    batch_id_kv: int,
    ac: AttnConfig,
    sink: nl.NkiTensor | None = None,
    out_neg_max: nl.NkiTensor | None = None,
    out_sum_recip: nl.NkiTensor | None = None,
    shard_seqlen_q_start: int = -1,
    shard_seqlen_q_length: int = -1,
    cp_offset: Any = None,
    bound_min: Any = None,
    bound_max: Any = None,
    k_cache_sbuf: list[list[nl.NkiTensor]] | None = None,
    v_cache_sbuf: list[list[nl.NkiTensor]] | None = None,
    k_prior_sbuf: list[list[nl.NkiTensor]] | None = None,
    v_prior_sbuf: list[list[nl.NkiTensor]] | None = None,
    init_sbuf_addr: int = 0,
    position_bias: nl.NkiTensor | None = None,
    bias_layout: str = "dense",
    bias_band_params: dict | None = None,
    k_scale_sb: nl.NkiTensor | None = None,
    kv_used_len: nl.NkiTensor | None = None,
    o_spill: nl.NkiTensor | None = None,
):
    """
    Internal implementation function for attention computation.

    This function processes a single batch and handles the core attention computation
    with flash attention optimization, sectioning, and various masking strategies.

    Args:
      q, k_active, v_active: Input tensors
      k_prior, v_prior, prior_used_len: Prefix caching tensors
      o: Output tensor
      batch_id, batch_id_kv: Batch indices
      ac: High-level attention configuration
      sink: Optional sink token tensor
      out_neg_max, out_sum_recip: Optional softmax cache outputs
      shard_seqlen_q_start, shard_seqlen_q_length: Seqlen sharding parameters
      cp_offset: Context parallel offset tensor
      bound_min, bound_max: Optional bound tensors for sequence packing
      k_cache_sbuf, v_cache_sbuf: Optional pre-loaded K/V cache tiles in SBUF
      k_prior_sbuf, v_prior_sbuf: Optional pre-loaded K/V prior tiles in SBUF
      init_sbuf_addr: Initial SBUF address for allocation
      k_scale_sb: Optional SBUF tensor (pmax, 1) for delayed fp8 K dequantization
      o_spill: Optional float32 HBM tensor shaped like o that holds the unnormalized running
        output between sections; None keeps it in o itself

    High-level logic:
    For large enough K/V length, we divide the K/V into sections of 8k.

    For each section:
      a. Load K and V to SBUF
      b. Loop over Q (groups) - each group has seqlen 128 (_Q_GROUP_SIZE)
      c. Within each group:
        i.   Load Q
        ii.  Compute QK^T (MM1) and max
        iii. Compute exponential and transpose
        iv.  Compute PV (MM2)
        v.   Write to output

    Handling multiple sections:
      We keep running max, sum, etc. buffers that we keep updating as we go through
      sections and use these to update the output using flash attention.

    Pipelining:
      To maximize utilization of the hw engines, we use software pipelining to
      inform scheduler decisions. This means we manually interleave iterations of
      the group loop to make sure certain operations of group i+2 should start even
      as group i is being processed. In addition we use modulo allocation for tensors
      to enable pipelining across Q groups and K/V tiles within a section.
    """
    is_seqlen_sharded = shard_seqlen_q_start >= 0

    # Compute all tile parameters including section length and number of sections
    atp = _compute_tile_parameters(ac, is_seqlen_sharded)

    # Update shard length if not sharded
    if not is_seqlen_sharded:
        shard_seqlen_q_start = 0
        shard_seqlen_q_length = atp.num_grps
    atp.shard_grp_start = shard_seqlen_q_start
    atp.shard_grp_count = shard_seqlen_q_length

    # Initialize allocator and buffer container
    allocator = ModularAllocator(initial_address=init_sbuf_addr)
    bufs = AttnInternalBuffers()
    bufs.k_scale_sb = k_scale_sb
    bufs.o_spill = o_spill

    # Write softmax intermediates

    # Allocate shared utilities (zero bias, sink)
    bufs.zero_bias_tensor = allocator.alloc_sbuf_tensor(shape=(atp.sb_p, 1), dtype=nl.float32)
    nisa.memset(bufs.zero_bias_tensor, 0.0)

    if sink is not None:
        bufs.sink_sb = allocator.alloc_sbuf_tensor(shape=(atp.sb_p, 1), dtype=nl.float32)
        nisa.dma_copy(dst=bufs.sink_sb[0, 0], src=sink[batch_id, 0])
        stream_shuffle_broadcast(src=bufs.sink_sb, dst=bufs.sink_sb)

    # Setup range select bounds for dynamic masking (used in CP/SWA/Prefix caching/kv_used_len)
    _setup_range_select_bounds(
        ac=ac,
        atp=atp,
        bufs=bufs,
        allocator=allocator,
        cp_offset=cp_offset,
        prior_used_len=prior_used_len,
        bound_min=bound_min,
        bound_max=bound_max,
        batch_id=batch_id,
        kv_used_len=kv_used_len,
    )

    # Setup static mask for interleaved KV (round-robin block distribution across ranks)
    if ac.kvp_group_size > 0:
        _setup_kvp_interleaved_mask(ac=ac, atp=atp, bufs=bufs, allocator=allocator)

    # Allocate running statistics (persistent across sections)
    bufs.mm1_running_max = allocator.alloc_sbuf_tensor(shape=(atp.sb_p, atp.num_grps), dtype=nl.float32)
    # nisa.exponential (Vector, B1 only) subtracts max_value, whereas the nisa.activation fallback
    # adds a bias, so the Vector exp path needs the max un-negated. It is allocated here, beside the
    # running max it mirrors, because it must be indexed per Q group and persist across sections: a
    # local nl.ndarray inside _exp_impl aliases across software-pipeline stages, which corrupts the
    # multi-section prior>0 path. prior=0 has one section and cannot expose it.
    bufs.mm1_running_max_pos = (
        allocator.alloc_sbuf_tensor(shape=(atp.sb_p, atp.num_grps), dtype=nl.float32)
        if (ac.allow_vector_exp and is_trn3_b1())
        else None
    )
    bufs.exp_running_sum = allocator.alloc_sbuf_tensor(shape=(atp.sb_p, atp.num_grps), dtype=nl.float32)
    bufs.exp_sum_reciprocal = allocator.alloc_sbuf_tensor(shape=(atp.sb_p, atp.num_grps), dtype=nl.float32)

    # Mark allocator checkpoint for section-level reset
    sbuf_addr_outer = allocator.get_current_address()

    # Loop over k/v sections
    for section_idx in range(atp.num_sections):
        # Compute some quantities for this section such as offset and whether section contains active/prior KV
        section_offset = atp.section_len * section_idx
        section_offset_active, section_contains_prefix = _compute_section_offset_active(
            k_section_offset=section_offset,
            is_prefix_caching=ac.is_prefix_caching,
            seqlen_k_prior_padded=atp.seqlen_k_prior_padded,
        )
        next_section_offset = atp.section_len * (section_idx + 1)
        next_section_offset_active, next_section_contains_prefix = _compute_section_offset_active(
            k_section_offset=next_section_offset,
            is_prefix_caching=ac.is_prefix_caching,
            seqlen_k_prior_padded=atp.seqlen_k_prior_padded,
        )
        sp = SectionParams(
            section_idx=section_idx,
            section_offset=section_offset,
            section_offset_active=section_offset_active,
            next_section_offset_active=next_section_offset_active,
            section_contains_prefix=section_contains_prefix,
            next_section_contains_prefix=next_section_contains_prefix,
        )

        # Allocate the internal buffers
        allocator.set_current_address(sbuf_addr_outer)
        _allocate_attention_buffers(
            allocator=allocator,
            ac=ac,
            atp=atp,
            bufs=bufs,
            sink=sink,
            k_cache_sbuf=k_cache_sbuf,
            v_cache_sbuf=v_cache_sbuf,
        )
        sbuf_addr = allocator.get_current_address()

        # Store HBM position bias reference in bufs for use by _qk_and_max_large_tile_impl
        bufs.position_bias_hbm = position_bias

        # Store prior SBUF tiles if provided (for SBUF-based prefix caching)
        if k_prior_sbuf is not None and len(k_prior_sbuf) > 0:
            bufs.k_sb_prior = k_prior_sbuf
        if v_prior_sbuf is not None and len(v_prior_sbuf) > 0:
            bufs.v_sb_prior = v_prior_sbuf

        if not (k_cache_sbuf is not None and len(k_cache_sbuf) > 0):
            # Load K and V for the section from HBM
            sbuf_addr = _load_k_tile(
                k_active=k_active,
                k_prior=k_prior,
                out=bufs.k_sb,
                batch_id=batch_id_kv,
                sp=sp,
                load_dtype=nl.bfloat16,
                tp_k=ac.tp_k,
                num_tiles=atp.num_k_tiles_per_section,
                sbuf_addr=sbuf_addr,
                load_offset_active=bufs.k_offset_sb_u32,
                out_section=bufs.k_sb_section,
                k_blocks=ac.k_blocks,
                seqlen_k_prior_padded=atp.seqlen_k_prior_padded or 0,
            )
            sbuf_addr = _load_v_tile(
                v_active=v_active,
                v_prior=v_prior,
                out=bufs.v_sb,
                batch_id=batch_id_kv,
                sp=sp,
                load_dtype=nl.bfloat16,
                num_tiles=atp.num_v_tiles_per_section,
                sbuf_addr=sbuf_addr,
                load_offset_active=bufs.k_offset_sb_u32,
                out_section=bufs.v_sb_section,
                token_major=ac.v_token_major,
            )

        # Start with Q load and actual compute
        if shard_seqlen_q_length <= 1:
            # no pipelining when there's only 1 group
            _load_q_impl(
                group_i=shard_seqlen_q_start,
                ac=ac,
                atp=atp,
                sp=sp,
                bufs=bufs,
                q=q,
                batch_id=batch_id,
                sbuf_addr=sbuf_addr,
            )
            _qk_and_max_impl(group_i=shard_seqlen_q_start, ac=ac, atp=atp, sp=sp, bufs=bufs, batch_id=batch_id)
            _update_max_impl(group_i=shard_seqlen_q_start, ac=ac, atp=atp, sp=sp, bufs=bufs, sink=sink)
            _exp_impl(group_i=shard_seqlen_q_start, ac=ac, atp=atp, sp=sp, bufs=bufs, sink=sink)
            _pv_impl(group_i=shard_seqlen_q_start, ac=ac, atp=atp, sp=sp, bufs=bufs)
            _write_back_impl(group_i=shard_seqlen_q_start, ac=ac, atp=atp, sp=sp, bufs=bufs, o=o, batch_id=batch_id)

        else:
            # Do software pipelining. We have a group loop and some initial/final calls
            # outside the loop.
            _load_q_impl(
                group_i=shard_seqlen_q_start,
                ac=ac,
                atp=atp,
                sp=sp,
                bufs=bufs,
                q=q,
                batch_id=batch_id,
                sbuf_addr=sbuf_addr,
            )
            _qk_and_max_impl(group_i=shard_seqlen_q_start, ac=ac, atp=atp, sp=sp, bufs=bufs, batch_id=batch_id)
            _update_max_impl(group_i=shard_seqlen_q_start, ac=ac, atp=atp, sp=sp, bufs=bufs, sink=sink)
            _exp_impl(group_i=shard_seqlen_q_start, ac=ac, atp=atp, sp=sp, bufs=bufs, sink=sink)

            _load_q_impl(
                group_i=shard_seqlen_q_start + 1,
                ac=ac,
                atp=atp,
                sp=sp,
                bufs=bufs,
                q=q,
                batch_id=batch_id,
                sbuf_addr=sbuf_addr,
            )
            _qk_and_max_impl(group_i=shard_seqlen_q_start + 1, ac=ac, atp=atp, sp=sp, bufs=bufs, batch_id=batch_id)
            _update_max_impl(group_i=shard_seqlen_q_start + 1, ac=ac, atp=atp, sp=sp, bufs=bufs, sink=sink)
            shard_seqlen_q_end = shard_seqlen_q_start + shard_seqlen_q_length

            for group_i in range(shard_seqlen_q_start, shard_seqlen_q_end - 2):  # for each block of seq_q
                if ac.use_swa and atp.is_causal:
                    for _d_tile in range(atp.num_d_tiles_v if ac.tp_out else atp.num_d_tiles_free_dim):
                        nisa.memset(
                            bufs.mm2_sb[group_i][_d_tile][...], value=0.0
                        )  # when use_swa, mm_i == 0 is not the initial tile

                # We try to perform software pipelining where the following operations are overlapped:
                # group_i   :  PV, write_back
                # group_i+1 :  EXP
                # group_i+2 :  Load Q, QK+Max (with position bias if present)
                _load_q_impl(
                    group_i=group_i + 2, ac=ac, atp=atp, sp=sp, bufs=bufs, q=q, batch_id=batch_id, sbuf_addr=sbuf_addr
                )
                _exp_impl(group_i=group_i + 1, ac=ac, atp=atp, sp=sp, bufs=bufs, sink=sink)
                _fused_qkmax_and_pv_impl(group_i=group_i, ac=ac, atp=atp, sp=sp, bufs=bufs, batch_id=batch_id)
                _write_back_impl(group_i=group_i, ac=ac, atp=atp, sp=sp, bufs=bufs, o=o, batch_id=batch_id)
                _update_max_impl(group_i=group_i + 2, ac=ac, atp=atp, sp=sp, bufs=bufs, sink=sink)

            _pv_impl(group_i=shard_seqlen_q_end - 2, ac=ac, atp=atp, sp=sp, bufs=bufs)

            _write_back_impl(group_i=shard_seqlen_q_end - 2, ac=ac, atp=atp, sp=sp, bufs=bufs, o=o, batch_id=batch_id)
            _exp_impl(group_i=shard_seqlen_q_end - 1, ac=ac, atp=atp, sp=sp, bufs=bufs, sink=sink)
            _pv_impl(group_i=shard_seqlen_q_end - 1, ac=ac, atp=atp, sp=sp, bufs=bufs)
            _write_back_impl(group_i=shard_seqlen_q_end - 1, ac=ac, atp=atp, sp=sp, bufs=bufs, o=o, batch_id=batch_id)

    # If used with training, we need to also return the softmax intermediates
    # num_groups is total number of groups, shard_seqlen_q_length is current shard
    # write from [0:128, shard_seqlen_q_start:shard_seqlen_q_start+shard_seqlen_q_length]
    # to [batch_id, 0:128, shard_seqlen_q_start:shard_seqlen_q_start+shard_seqlen_q_length]
    src_ap = [[atp.num_grps, atp.sb_p], [1, shard_seqlen_q_length]]
    src_offset = shard_seqlen_q_start
    shard_slice = slice(shard_seqlen_q_start, shard_seqlen_q_start + shard_seqlen_q_length)
    if out_neg_max is not None:
        nisa.dma_copy(
            out_neg_max[batch_id, 0 : atp.sb_p, shard_slice],
            src=bufs.mm1_running_max.ap(pattern=src_ap, offset=src_offset),
        )
    if out_sum_recip is not None:
        if ac.skip_output_normalization:
            # Return raw sum S instead of 1/S
            nisa.dma_copy(
                out_sum_recip[batch_id, 0 : atp.sb_p, shard_slice],
                src=bufs.exp_running_sum.ap(pattern=src_ap, offset=src_offset),
            )
        else:
            nisa.dma_copy(
                out_sum_recip[batch_id, 0 : atp.sb_p, shard_slice],
                src=bufs.exp_sum_reciprocal.ap(pattern=src_ap, offset=src_offset),
            )


@dataclass
class AttnInternalBuffers(nl.NKIObject):
    """Container for all SBUF and PSUM tensor buffers used in attention computation."""

    # SBUF tensors to load q/k/v into
    q_sb = None
    k_sb = None
    v_sb = None
    # With grouped K / V loads (and for K also with k_blocks > 1), all K or V tiles of the section live
    # in one SBUF tensor, and k_sb / v_sb hold views into it.
    k_sb_section = None
    v_sb_section = None
    k_sb_prior = None  # Prior K tiles (for SBUF-based prefix caching)
    v_sb_prior = None  # Prior V tiles (for SBUF-based prefix caching)

    # Scale factor for delayed fp8 K dequant (applied to Q instead of K), SBUF tensor
    k_scale_sb = None

    # SBUF/PSUM tensors for computation

    # QK and max
    mm1_psum = None  # output of MM1 on PSUM
    mm1_copy_sb = None  # Copy mm1_psum to SBUF for using affine select (Pool engine input needs to be SBUF)
    mm1_affine_select_output = None  # Output of affine select, goes via TSCR to produce mm1_masked
    mm1_masked = None  # Masked and scaled (if scale != 1.0) output after MM1 (in SBUF) - produced via affine_select+TSCR or range select
    mm1_partial_max = None  # tile-wise max after MM1
    mm1_section_max = None  # max for section after MM1
    mm1_running_max = None  # (persistent across sections) Running max across sections for output after MM1
    mm1_running_max_pos = None  # (persistent across sections) mm1_running_max un-negated, for the Vector-Engine exp
    prev_mm1_running_max = None  # Previous running max across sections for output after MM1 (used to hold value temporarily before section update)
    flash_attn_correction_factor = None  # Correction factor for flash attn (exp(prev_max-curr_max))

    # Exp
    exp_sb = None  # Output of exp
    exp_partial_sum = None  # Exp-sum per tile
    exp_section_sum = None  # Exp-sum for section
    exp_tp_sb = None  # Transposed output of Exp (input to MM2)
    exp_running_sum = None  # (persistent across sections) Running sum across sections after exp
    prev_exp_running_sum = (
        None  # Previous running max across sections after exp (used to hold value temporarily before section update)
    )
    exp_sum_reciprocal = None  # (persistent across sections) Reciprocal of exp-sum, calculated in the last section

    # PV
    mm2_psum = None  # output of MM2 on PSUM
    mm2_sb = None  # accumulate output of MM2 (mm2_psum) into SBUF
    mm2_prev_output = None  # output from previous section, loaded from HBM to SBUF
    mm2_accum_flash_attn = None  # Accumulated and scaled by flash_attn_correction_factor output of MM2 across sections
    mm2_final = None  # Output in final section, scaled by exp_sum_reciprocal
    o_spill = None  # float32 HBM home of the unnormalized running output between sections, else o
    # Caller-owned SBUF output accumulator (one slot per Q group); the caller writes o.
    o_acc_sb = None

    # Optional buffers (for tp_out=True)
    tp_flash_attn_correction_factor_psum = None  # nc_transpose of flash_attn_correction_factor on PSUM
    tp_flash_attn_correction_factor_sb = None  # transpose of flash_attn_correction_factor copied to SBUF
    tp_exp_sum_reciprocal_psum = None  # nc_transpose of exp_sum_reciprocal on PSUM
    tp_exp_sum_reciprocal_sb = None  # transpose of exp_sum_reciprocal copied to SBUF
    mm2_prev_output_scaled = None  # Scaled version of prev_output before accumulating

    # Shared/utility tensors
    zero_bias_tensor = None  # zeros, used for initialization/fallback in multiple places
    sink_sb = None  # sink loaded to SBUF
    range_sel_lbs = None  # lower bound for range_select for CP/SWA/Sequence Packing/Prefix caching
    range_sel_ubs = None  # upper bound for range_select for CP/SWA/Sequence Packing/Prefix caching
    range_sel_lbs_prior = None  # lower bound for range_select for Prefix caching
    range_sel_ubs_prior = None  # upper bound for range_select for Prefix caching
    k_offset_sb_u32 = None  # used for dynamic load for only required k/v for CP+SWA
    k_threshold_sb = None  # static interleaved K-position threshold for masking

    # Position bias
    position_bias_sb = None  # SBUF tile used to stage [sb_p, _K_TILE_SIZE] bias slices for the PSUM seed matmul
    position_bias_hbm = None  # Reference to the HBM position bias tensor (dense or banded)


@dataclass
class SectionParams(nl.NKIObject):
    section_idx = None  # Index of section (controls flash attention accumulation)
    section_offset = None  # Offset of section
    section_offset_active = None  # Offset of active K (adjusted by subtracting prior)
    next_section_offset_active = None  # Offset of active K for next section
    section_contains_prefix = None  # Whether current section contains prefix
    next_section_contains_prefix = None  # Whether next section contains prefix
    kv_section_idx = None  # K/V tile indexing section idx (defaults to section_idx if None)


@dataclass
class AttnTileParams(nl.NKIObject):
    """Tile and buffer sizing parameters computed during implementation.

    Contains derived parameters specific to buffer allocation and tiling.
    """

    seqlen_k_active_updated: int = None  # use updated value based on CP/SWA
    seqlen_k_prior_padded: int = None  # k_prior len padded to multiple of _K_TILE_SIZE (512)
    is_causal: bool = None  # generally same as causal_mask, but can be modified for CP.
    # Used to determine whether compute is eliminated.

    # Partition/tile sizes
    sb_p: int = None  # SBUF partition size (128)

    # Group parameters
    num_grps: int = None
    shard_grp_start: int = 0  # first Q group this shard owns (seqlen sharding shifts it off 0)
    shard_grp_count: int = None  # Q groups this shard owns; set to num_grps unless seqlen sharded
    num_q_grps_per_load: int = None  # load multiple q groups for better DMA efficiency
    can_pack_q_load: bool = None  # whether Q loads can be packed into num_q_groups_per_load

    # Tile counts per section
    num_large_tiles_per_section: int = None
    num_k_tiles_per_section: int = None
    num_v_tiles_per_section: int = None

    # Exp parameters
    exp_inst_elems: int = None  # exp tile size
    num_exp_insts_per_large_tile: int = None

    # Transpose and MM2 parameters
    # After transpose the scores are laid out as (128,4,128) which effectively stores 4 KxQ tiles
    # of 128x128 (recall K tile size is 512)
    num_tps_in_mm2_grp: int = None  # Number of transpose/MM2 per MM2 group (4)
    mm2_grp_sz: int = None  # Total free dim for MM2 group (4*128 = 512)

    # Use optimized allocation for SWA where more Q groups are allocated since each group
    # only handles relatively small few K tiles
    use_swa_optimized_allocation: bool = None

    # Dynamic masking - whether to use range select for masking instead of affine select.
    # Required when we need runtime-determined masking (e.g., CP/prefix caching),
    # or for performance reasons (e.g., SWA to avoid multiple copies with affine select)
    dynamic_sel_mask: bool = None
    static_causal_range_sel: bool = None  # static causal diagonal mask via range_select, not affine_select
    mm2_accum_in_psum: bool = None  # accumulate MM2 across large tiles in PSUM, not SBUF
    # PSUM banks MM1 rotates its score tiles through. (0, 1, 2, 3) is the original
    # behaviour; six banks let MM1 run further ahead of the Vector evict.
    mm1_psum_banks: tuple = None

    # Section
    section_len: int = None  # Length of section, typically 8k if multiple sections, else same as k seqlen
    num_sections: int = None  # Number of sections


def _compute_tile_parameters(
    ac: AttnConfig,
    is_seqlen_sharded: bool,
) -> AttnTileParams:
    """
    Compute all tile and partition parameters for attention computation.

    Args:
      ac: High-level attention configuration
      is_seqlen_sharded: Whether Q sequence is sharded

    Returns:
      AttnTileParams: Complete tile parameter configuration
    """
    atp = AttnTileParams()

    # When we use CP, tiles are dynamically masked (mask unknown at compile time), so we turn off causal
    # to disable compute-skipping. For strided Q slicing, we do not turn off causal masking since
    # compute can be eliminated from the region that is masked in all ranks.
    atp.is_causal = ac.causal_mask
    kernel_assert(ac.causal_mask or not ac.use_cp, "CP currently only supports causal attn")
    kernel_assert(ac.causal_mask or not ac.use_swa, "SWA currently only supports causal attn")
    atp.dynamic_sel_mask = False
    if ac.use_cp:
        if not ac.cp_strided_q_slicing and not ac.cp_striped_input:
            atp.is_causal = False
        atp.dynamic_sel_mask = True
    if ac.is_sequence_packed:
        atp.dynamic_sel_mask = True
    if ac.has_kv_used_len:
        # kv_used_len produces a dynamic upper bound on the active-K segment.
        # Enforce the restricted compatibility set: causal_mask=False, no SWA,
        # no CP, no sequence packing, no prefix caching.
        kernel_assert(not ac.causal_mask, "kv_used_len requires causal_mask=False")
        kernel_assert(not ac.use_swa, "kv_used_len is not compatible with sliding_window")
        kernel_assert(not ac.use_cp, "kv_used_len is not compatible with context parallelism")
        kernel_assert(not ac.is_sequence_packed, "kv_used_len is not compatible with sequence packing")
        kernel_assert(not ac.is_prefix_caching, "kv_used_len is not compatible with prefix caching")
        atp.dynamic_sel_mask = True
    if ac.cp_striped_input:
        kernel_assert(ac.use_cp, "cp_striped_input requires CP mode (global_cp_deg must be set)")
        kernel_assert(ac.causal_mask, "Striped CP requires causal_mask=True")
        kernel_assert(not ac.use_swa, "Striped CP does not yet support SWA")
        kernel_assert(not ac.is_prefix_caching, "Striped CP does not yet support prefix caching")
        atp.is_causal = True
        atp.dynamic_sel_mask = True
    atp.seqlen_k_active_updated = ac.seqlen_k_active
    atp.use_swa_optimized_allocation = (
        False  # whether to allocate more q groups and fewer k tiles for exp and transpose
    )

    # Handle sliding window attention, in which case only at most (seqlen_q + sliding_window - 1)
    # KV slice is loaded (when CP)
    if ac.use_swa:
        # When using SWA+CP (dynamic sbuf CP offsets), we (1) do dynamic masking with range_selects and (2) load reduced KV
        # When not using CP, we apply both upper (causal) and lower (sliding window) triangular compute skipping;
        # Note that the reduced KV load for CP+SWA only applies to (active) K not to K_prior.
        # For K_prior, caller can choose to pass only the required KV since it not always possible
        # to determine the required seqlen a priori on due to dynamic prior_used_len.
        # When using strided Q slicing, we need to load entire KV due to masking pattern.
        if ac.use_cp and not ac.cp_strided_q_slicing:
            atp.seqlen_k_active_updated = min(ac.seqlen_k_active, ac.seqlen_q + ac.sliding_window - 1)
            atp.seqlen_k_active_updated = min(ac.seqlen_k_active, align_to(atp.seqlen_k_active_updated, 512))
        else:
            if ac.sliding_window <= _SWA_ALLOCATION_STRATEGY_THRESHOLD:
                # use range select to save on excess copy instructions on DVE
                atp.dynamic_sel_mask = True
                # We only use 1 or 2 tile per group so want to overlap the groups more.
                if not ac.is_prefix_caching:
                    # When prefix caching is enabled, we use static_range which means
                    # that cannot reduce number of 2048 tiles too much without causing
                    # data race. So we only use this optimization without prefix caching
                    atp.use_swa_optimized_allocation = True

    # The static causal diagonal mask can be one range_select instead of tensor_copy +
    # affine_select + a separate row-max evict. affine_select runs on GpSimd and cannot read
    # PSUM, which is the only reason the PSUM->SBUF tensor_copy exists; range_select reads PSUM
    # directly and fuses the row-max, so the three-instruction diagonal path collapses to one.
    # Restricted to non-SWA causal: SWA needs a second (lower) per-row bound, and range_select
    # has no scale operand, so scale != 1.0 keeps the affine_select path. Set here rather than
    # beside is_causal because the SWA block above can still flip dynamic_sel_mask.
    atp.static_causal_range_sel = atp.is_causal and not atp.dynamic_sel_mask and not ac.use_swa and ac.scale == 1.0

    # Partition size
    atp.sb_p = nl.tile_size.pmax
    # assert that _Q_GROUP_SIZE = _V_TILE_SIZE = atp.sb_p (= 128) since that is an implict assumption in the code
    # and updating it requires careful updates.
    kernel_assert(
        _Q_GROUP_SIZE == atp.sb_p,
        f"Internal error: expect Q group size to match SBUF partition dimension, got {_Q_GROUP_SIZE=}, {atp.sb_p=}",
    )
    kernel_assert(
        _V_TILE_SIZE == atp.sb_p,
        f"Internal error: expect V tile size to match SBUF partition dimension, got {_V_TILE_SIZE=}, {atp.sb_p=}",
    )

    # Group configuration
    atp.num_grps = div_ceil(ac.seqlen_q, atp.sb_p)
    # Whole range by default; the seqlen-sharded path narrows these to the shard it is tracing.
    atp.shard_grp_start = 0
    atp.shard_grp_count = atp.num_grps
    atp.can_pack_q_load = not is_seqlen_sharded

    num_q_groups_per_load_dtype = 4 if ac.dtype == nl.float32 else 8  # fewer groups for float32 for SBUF memory
    atp.num_q_grps_per_load = min(num_q_groups_per_load_dtype if atp.can_pack_q_load else 1, atp.num_grps)
    kernel_assert(
        atp.num_q_grps_per_load > 0,
        f"num_q_groups_per_load must be positive, got {atp.num_q_grps_per_load}. "
        f"This occurs when num_grps={atp.num_grps} is 0 or negative. "
        f"Please check that batch_size, num_heads, and sequence length parameters are positive integers.",
    )

    atp.seqlen_k_prior_padded = None
    if ac.is_prefix_caching:
        # Pad k_prior length to 512 because that is the loading and masking tile size
        # and we don't want to mix prior/active into a single tile.
        atp.seqlen_k_prior_padded = align_to(ac.seqlen_k_prior, _K_TILE_SIZE)

    if ac.is_prefix_caching:
        # With prefix caching we ensure every _K_TILE_SIZE (512) tile is either full prior or
        # fully active. Note that a section can still contain a mix of prior and
        # active. The different lengths are as shown below:
        #
        # +------------------+---------+----+-------------------------------------+
        # |                  |         |    |                                     |
        # +------------------+---------+----+-------------------------------------+
        #  <----------------->
        #   prior_used_len
        #   (dynamic mask)
        #  <--------------------------->
        #         seqlen_k_prior
        #  <--------------------------------><------------------------------------>
        #        seqlen_k_prior_padded                  seqlen_k_active
        #        (multiple of 512)
        total_seqlen_k = atp.seqlen_k_prior_padded + atp.seqlen_k_active_updated
    else:
        total_seqlen_k = atp.seqlen_k_active_updated

    # Resolve d_v: fallback to d when d_v is not explicitly set (d_v == d case)
    if ac.d_v is None:
        ac.d_v = ac.d
    d_v = ac.d_v

    # head dim D tile size (must be computed before section_len for SBUF scaling)
    atp.num_d_tiles = div_ceil(ac.d, _D_TILE_SIZE)
    atp.d_tile_size_par_dim = min(ac.d, _D_TILE_SIZE)
    atp.d_tile_size_free_dim = min(d_v, _V_D_TILE_SIZE)
    atp.num_d_tiles_free_dim = div_ceil(d_v, _V_D_TILE_SIZE)
    # V/output tile params when tp_out=True (d_v in partition dim)
    atp.num_d_tiles_v = div_ceil(d_v, _D_TILE_SIZE)
    atp.d_tile_size_par_dim_v = min(d_v, _D_TILE_SIZE)

    use_flash_attn = total_seqlen_k > (_FLASH_ATTENTION_THRESHOLD // atp.num_d_tiles)
    if use_flash_attn:
        scaled_section_len = _FLASH_ATTENTION_SECTION_LENGTH // atp.num_d_tiles
        # QK and exp/PV address sections in K tiles, so section boundaries must be K-tile aligned.
        scaled_section_len = (scaled_section_len // _K_TILE_SIZE) * _K_TILE_SIZE
        atp.section_len = min(total_seqlen_k, scaled_section_len)
    else:
        atp.section_len = total_seqlen_k

    kernel_assert(atp.section_len > 0, f"section_len must be positive, got {atp.section_len}")
    atp.num_sections = div_ceil(total_seqlen_k, atp.section_len)

    if not use_flash_attn:
        kernel_assert(
            atp.num_sections == 1,
            f"Logic fault, must only have 1 section if not using flash_attn ({atp.num_sections=})",
        )

    # Tile counts per section
    atp.num_large_tiles_per_section = div_ceil(atp.section_len, _LARGE_TILE_SIZE)
    atp.num_k_tiles_per_section = div_ceil(atp.section_len, _K_TILE_SIZE)
    atp.num_v_tiles_per_section = div_ceil(atp.section_len, _V_TILE_SIZE)

    # K/V tile sizes for exp and transpose/MM2
    atp.exp_inst_elems = _EXP_TILE_SIZE
    atp.num_exp_insts_per_large_tile = _LARGE_TILE_SIZE // atp.exp_inst_elems
    atp.num_tps_in_mm2_grp = _K_TILE_SIZE // atp.sb_p  # 512 // 128 = 4
    atp.mm2_grp_sz = _K_TILE_SIZE

    # MM2 owns PSUM banks 4..7. Giving each d-tile its own bank -- instead of each large
    # tile -- lets every large tile of a Q group accumulate into the same bank, so the sum
    # over large tiles happens on the PE array and only the final result is evicted to
    # SBUF. Needs one bank per d-tile; anything wider keeps the per-large-tile banks and
    # the SBUF accumulation.
    num_mm2_d_tiles = atp.num_d_tiles_v if ac.tp_out else atp.num_d_tiles_free_dim
    atp.mm2_accum_in_psum = num_mm2_d_tiles <= _psum_num_banks() - 4

    # Hand MM1 six PSUM banks instead of four (see _MM1_PSUM_BANKS_WIDE). Only when MM2
    # confines itself to bank 4 -- it accumulates in PSUM and needs exactly one d-tile bank -- and
    # all eight banks are usable, since with seven the tp_out transposes land on bank 6 and would
    # collide. Every other shape keeps the original four banks and stays bit-identical.
    atp.mm1_psum_banks = (
        _MM1_PSUM_BANKS_WIDE
        if (atp.mm2_accum_in_psum and num_mm2_d_tiles == 1 and _psum_num_banks() == 8)
        else tuple(range(_NUM_K_TILES_IN_LARGE_TILE))
    )

    return atp


def _is_pow2(x: int) -> bool:
    return x > 0 and (x & (x - 1)) == 0


def _kvp_range_mask_enabled(kvp_group_size: int, block_size: int) -> bool:
    """Whether interleaved-KV tiles are masked by range_select (see _kvp_key_index_bounds)."""
    return _is_pow2(kvp_group_size) and _is_pow2(block_size)


def _kvp_key_index_bounds(
    bound: nl.NkiTensor, ac: AttnConfig, atp: AttnTileParams, allocator: ModularAllocator, is_lower: bool
):
    """Map per-row bounds on the interleaved K threshold to inclusive local key-index bounds, in place.

    thr(j) = (j // bs) * stride + j % bs is increasing, so thr(j) <= u iff
    j <= (u // stride) * bs + min(u % stride, bs - 1) (negative for u < 0); a lower bound l maps to J(l - 1) + 1.
    """
    bs = ac.block_size
    stride = ac.kvp_group_size * bs
    shape = (atp.sb_p, atp.num_grps)
    scratch_addr = allocator.get_current_address()
    shifted = allocator.alloc_sbuf_tensor(shape=shape, dtype=nl.float32)
    shifted_i32 = allocator.alloc_sbuf_tensor(shape=shape, dtype=nl.int32)
    group_i32 = allocator.alloc_sbuf_tensor(shape=shape, dtype=nl.int32)
    offset_i32 = allocator.alloc_sbuf_tensor(shape=shape, dtype=nl.int32)
    # v = max(u, -1) + stride >= 0 (u = l - 1 for a lower bound), and J(v - stride) = J(v) - bs.
    nisa.tensor_scalar(
        dst=shifted,
        data=bound,
        op0=nl.maximum,
        operand0=0.0 if is_lower else -1.0,
        op1=nl.add,
        operand1=float(stride - 1 if is_lower else stride),
    )
    nisa.tensor_copy(dst=shifted_i32, src=shifted)
    nisa.tensor_scalar(dst=group_i32, data=shifted_i32, op0=nl.right_shift, operand0=stride.bit_length() - 1)
    nisa.tensor_scalar(dst=offset_i32, data=shifted_i32, op0=nl.bitwise_and, operand0=stride - 1)
    # J = (v // stride - 1) * bs + min(v % stride, bs - 1), plus 1 for a lower bound.
    nisa.tensor_scalar(
        dst=shifted,
        data=group_i32,
        op0=nl.multiply,
        operand0=float(bs),
        op1=nl.add,
        operand1=float(1 - bs if is_lower else -bs),
    )
    nisa.scalar_tensor_tensor(
        dst=bound,
        data=offset_i32,
        op0=nl.minimum,
        operand0=float(bs - 1),
        op1=nl.add,
        operand1=shifted,
    )
    allocator.set_current_address(scratch_addr)


def _setup_range_select_bounds(
    ac: AttnConfig,
    atp: AttnTileParams,
    bufs: AttnInternalBuffers,
    allocator: ModularAllocator,
    cp_offset: Any,
    prior_used_len: Any,
    bound_min: Any,
    bound_max: Any,
    batch_id: int = 0,
    kv_used_len: Any = None,
) -> tuple:
    """
    Set up range select bounds for dynamic masking (CP/SWA/prefix caching).

    For striped CP, the caller pre-computes cp_offset as:
      - 0 when q_rank >= kv_rank (include diagonal)
      - -1 when q_rank < kv_rank (exclude diagonal)
    This allows the standard CP path (iota + cp_offset) to handle striped masking
    without needing a separate kv_rank_id parameter.
    """
    # Populate range select lower and/or upper bounds. NOTE: both bounds are inclusive
    if atp.static_causal_range_sel:
        # Static causal upper bound: keep k <= q_absolute. Same IOTA as the dynamic path's
        # non-CP, non-sequence-packed branch below, minus the CP offset. The lower bound is a
        # constant 0, for which zero_bias_tensor is reused, so no lower-bound tensor is needed.
        # Mutually exclusive with the dynamic branch: static_causal_range_sel requires
        # not dynamic_sel_mask.
        bufs.range_sel_ubs = allocator.alloc_sbuf_tensor(shape=(atp.sb_p, atp.num_grps), dtype=nl.float32)
        nisa.iota(
            bufs.range_sel_ubs[...],
            pattern=[[atp.sb_p, atp.num_grps]],
            channel_multiplier=1,
        )

    if atp.dynamic_sel_mask:
        # Populate CP offset if needed
        cp_offset_sb = None
        if ac.use_cp:
            # Check and load CP offset, then broadcast onto all partitions
            # Note that range_select only supports fp32 bounds, thus all compute for bounds here use fp32
            kernel_assert((cp_offset is not None), "cp_offset missing but global_cp_deg is provided")
            kernel_assert(
                (cp_offset.shape == (1, 1)),
                f"cp_offset shape must be (1, 1) for CP attn ({cp_offset.shape=})",
            )
            cp_offset_sb = allocator.alloc_sbuf_tensor(shape=(atp.sb_p, 1), dtype=nl.float32)

            nisa.dma_copy(
                dst=cp_offset_sb[0, 0],
                src=cp_offset.ap(pattern=[[1, 1], [1, 1]], offset=0),
            )
            stream_shuffle_broadcast(src=cp_offset_sb, dst=cp_offset_sb)

        # Create range select upper bounds with IOTA + CP offset (if exists)
        bufs.range_sel_ubs = allocator.alloc_sbuf_tensor(shape=(atp.sb_p, atp.num_grps), dtype=nl.float32)
        # fill in q positions 0 ... num_groups*_Q_GROUP_SIZE
        # Important: need to set channel_multiplier
        # Note in case of cp_strided_q_slicing we fill in q positions as 0, global_cp_deg, 2*global_cp_deg ...
        if _strided_cp(ac):
            nisa.iota(
                bufs.range_sel_ubs[...],
                pattern=[[ac.global_cp_deg * atp.sb_p, atp.num_grps]],
                channel_multiplier=ac.global_cp_deg,
            )
        else:
            seq_packed_non_causal = ac.is_sequence_packed and not atp.is_causal
            nisa.iota(
                bufs.range_sel_ubs[...],
                pattern=[[atp.sb_p, atp.num_grps]],
                channel_multiplier=0 if seq_packed_non_causal else 1,
                offset=ac.seqlen_k_active if seq_packed_non_causal else 0,
            )

        if ac.use_cp:
            nisa.tensor_scalar(
                bufs.range_sel_ubs[...],
                bufs.range_sel_ubs,
                op0=nl.add,
                operand0=cp_offset_sb,
            )
        if ac.is_sequence_packed:
            bufs.range_sel_lbs = allocator.alloc_sbuf_tensor(
                shape=bufs.range_sel_ubs.shape, dtype=bufs.range_sel_ubs.dtype
            )
            local_allocator = ModularAllocator(allocator._current_address)
            tmp_buffer = local_allocator.alloc_sbuf_tensor(
                shape=bufs.range_sel_ubs.shape, dtype=bufs.range_sel_ubs.dtype
            )
            bound_offset = batch_id * atp.sb_p * atp.num_grps
            nisa.dma_copy(
                dst=bufs.range_sel_lbs[...],
                src=bound_min.ap(pattern=[[1, atp.sb_p], [atp.sb_p, atp.num_grps]], offset=bound_offset),
            )
            nisa.dma_copy(
                dst=tmp_buffer[...],
                src=bound_max.ap(pattern=[[1, atp.sb_p], [atp.sb_p, atp.num_grps]], offset=bound_offset),
            )
            nisa.tensor_tensor(dst=bufs.range_sel_ubs, data1=bufs.range_sel_ubs, data2=tmp_buffer, op=nl.minimum)

        # Create range select lower bounds for sliding window
        if ac.use_swa:
            if ac.is_sequence_packed:
                nisa.scalar_tensor_tensor(
                    dst=bufs.range_sel_lbs,
                    data=bufs.range_sel_ubs,
                    op0=nl.add,
                    operand0=-(ac.sliding_window - 1.0),
                    op1=nl.maximum,
                    operand1=bufs.range_sel_lbs,
                )
            else:
                bufs.range_sel_lbs = allocator.alloc_sbuf_tensor(
                    shape=bufs.range_sel_ubs.shape, dtype=bufs.range_sel_ubs.dtype
                )
                nisa.tensor_scalar(
                    bufs.range_sel_lbs,
                    bufs.range_sel_ubs,
                    op0=nl.add,
                    operand0=-(ac.sliding_window - 1.0),
                )

    # Setup prefix caching bounds
    if ac.is_prefix_caching:
        # with prefix caching, during the prior part:
        # - the ubs are wrt prior_used_len [note we don't need causal mask and/or CP offset here].
        # - the lbs are used when SWA is enabled (in this case also we need to offset the bounds by prior_used_len)
        #   where the cp offset (if any) is already included.
        # Note that we do not need the k_offset subtraction because the prior KV is loaded fully
        prior_used_len_sb = allocator.alloc_sbuf_tensor(shape=(atp.sb_p, 1), dtype=nl.float32)
        if is_sbuf_tensor(prior_used_len):
            # tensor_copy here does the cast from int32 -> fp32
            nisa.tensor_copy(dst=prior_used_len_sb[0, 0], src=prior_used_len)
        else:
            # HBM tensor - allocate SBUF and dma_copy
            nisa.dma_copy(
                dst=prior_used_len_sb[0, 0],
                src=prior_used_len.ap(pattern=[[1, 1], [1, 1]], offset=0),
            )

        stream_shuffle_broadcast(src=prior_used_len_sb, dst=prior_used_len_sb)
        bufs.range_sel_ubs_prior = allocator.alloc_sbuf_tensor(shape=(atp.sb_p, atp.num_grps), dtype=nl.float32)
        # explicit broadcast ap needed
        nisa.tensor_scalar(
            bufs.range_sel_ubs_prior[...],
            bufs.zero_bias_tensor[0 : atp.sb_p, 0:1].broadcast(dim=1, size=atp.num_grps),
            op0=nl.add,
            operand0=prior_used_len_sb,
        )

        if ac.use_swa:
            bufs.range_sel_lbs_prior = allocator.alloc_sbuf_tensor(
                shape=bufs.range_sel_ubs_prior.shape,
                dtype=bufs.range_sel_ubs_prior.dtype,
            )
            if bufs.range_sel_lbs is not None:
                nisa.tensor_scalar(
                    bufs.range_sel_lbs_prior[...],
                    bufs.range_sel_lbs,
                    op0=nl.add,
                    operand0=prior_used_len_sb,
                )
            else:
                kernel_assert(not ac.use_cp, "CP+SWA should have dynamic_sel_mask")
                # in this case the SWA mask != yet incorporated via range_sel_lbs so we
                # add iota and -(sliding_window - 1.) here. This case will happen when
                # sliding window is large and hence we prefer to use affine_select rather
                # than range_select in active region (but still need dynamic mask for prior).
                nisa.iota(
                    bufs.range_sel_lbs_prior[...],
                    pattern=[[atp.sb_p, atp.num_grps]],
                    channel_multiplier=1,
                )
                nisa.tensor_scalar(
                    bufs.range_sel_lbs_prior[...],
                    bufs.range_sel_lbs_prior,
                    op0=nl.add,
                    operand0=prior_used_len_sb,
                    op1=nl.add,
                    operand1=-(ac.sliding_window - 1.0),
                )

    # Setup kv_used_len bounds: dynamic upper bound on the active-K segment.
    # Restricted mode — no CP/SWA/sequence packing/prefix caching — so this
    # branch owns range_sel_ubs entirely. Loads the scalar into SBUF,
    # broadcasts across partitions, then fills range_sel_ubs uniformly.
    # MM1's range_select path (line ~3070) reads range_sel_ubs[:num_p, qkmax_group]
    # and applies `k < kv_used_len` via comp_op1=nl.less_equal (k <= ubs-1) or
    # nl.less (k < ubs) — we use the existing non-prior/non-seq-packed branch
    # with comp_op1=nl.less_equal, so we emit kv_used_len - 1 as the stored
    # upper bound (range_select treats bound as inclusive for <=).
    # Actually: with causal_mask=False and no CP, the current code uses
    # comp_op1=nl.less_equal, so we store `kv_used_len - 1` as the bound to
    # get `k <= kv_used_len - 1` equivalent to `k < kv_used_len`.
    if ac.has_kv_used_len:
        kv_used_len_sb = allocator.alloc_sbuf_tensor(shape=(atp.sb_p, 1), dtype=nl.float32)
        if is_sbuf_tensor(kv_used_len):
            nisa.tensor_copy(dst=kv_used_len_sb[0, 0], src=kv_used_len)
        else:
            nisa.dma_copy(
                dst=kv_used_len_sb[0, 0],
                src=kv_used_len.ap(pattern=[[1, 1], [1, 1]], offset=0),
            )
        stream_shuffle_broadcast(src=kv_used_len_sb, dst=kv_used_len_sb)
        # Fill range_sel_ubs[:, :] = kv_used_len - 1 (inclusive upper bound).
        bufs.range_sel_ubs = allocator.alloc_sbuf_tensor(shape=(atp.sb_p, atp.num_grps), dtype=nl.float32)
        nisa.tensor_scalar(
            bufs.range_sel_ubs[...],
            bufs.zero_bias_tensor[0 : atp.sb_p, 0:1].broadcast(dim=1, size=atp.num_grps),
            op0=nl.add,
            operand0=kv_used_len_sb,
            op1=nl.add,
            operand1=-1.0,
        )

    # If using SWA and CP, compute K load offset = max(0, cp_offset - sliding_window + 1)
    # Also adjust range select bounds because K seqlen now does not start from 0
    if ac.use_swa and ac.use_cp and not ac.cp_strided_q_slicing and ac.kvp_group_size == 0:
        # Find K load offset to fp32 (required dtype as tensor scalar operand)
        k_offset_sb = allocator.alloc_sbuf_tensor(shape=(atp.sb_p, 1), dtype=nl.float32)
        nisa.tensor_scalar(
            k_offset_sb[...],
            cp_offset_sb,
            op0=nl.add,
            operand0=-(atp.seqlen_k_active_updated - ac.seqlen_q),
            op1=nl.maximum,
            operand1=0.0,
        )
        bufs.k_offset_sb_u32 = allocator.alloc_sbuf_tensor(shape=(1, 1), dtype=nl.uint32)
        nisa.tensor_copy(bufs.k_offset_sb_u32[0, 0], k_offset_sb[0, 0])

        # Adjust range select bounds
        nisa.tensor_scalar(
            bufs.range_sel_lbs[...],
            bufs.range_sel_lbs,
            op0=nl.subtract,
            operand0=k_offset_sb,
        )
        nisa.tensor_scalar(
            bufs.range_sel_ubs[...],
            bufs.range_sel_ubs,
            op0=nl.subtract,
            operand0=k_offset_sb,
        )


def _setup_kvp_interleaved_mask(
    ac: AttnConfig, atp: AttnTileParams, bufs: AttnInternalBuffers, allocator: ModularAllocator
):
    """Interleaved-KV mask setup: shift the range-select bounds by the segment and rank offset."""
    stride = ac.kvp_group_size * ac.block_size
    num_blocks_in_section = atp.num_k_tiles_per_section * _K_TILE_SIZE // ac.block_size
    max_k_threshold = (num_blocks_in_section - 1) * stride + ac.block_size - 1 if num_blocks_in_section > 0 else 0
    # Skip static mask setup when all tiles are fully visible OR fully masked
    adjusted_cp = ac.kvp_cp_offset_int - ac.kvp_seg_block_offset_int * stride
    all_tiles_visible = adjusted_cp > max_k_threshold
    # Also skip when all tiles are fully masked (max Q < min K threshold)
    max_q_adjusted = ac.seqlen_q - 1 + adjusted_cp
    all_tiles_masked = max_q_adjusted < 0  # all k_threshold >= 0
    skip_static_mask = all_tiles_visible or all_tiles_masked
    ac.kvp_all_tiles_visible = all_tiles_visible

    if not skip_static_mask:
        # The range-select mask needs no threshold pattern; leaving k_threshold_sb unset routes
        # the tiles to the range_select branch of the MM1 evict (sequence packing has its own).
        use_range_mask = (
            ac.kvp_range_mask
            and _kvp_range_mask_enabled(ac.kvp_group_size, ac.block_size)
            and not ac.is_sequence_packed
        )
        if not use_range_mask:
            if ac.kvp_k_threshold_sb is not None:
                bufs.k_threshold_sb = ac.kvp_k_threshold_sb
            else:
                section_size = atp.num_k_tiles_per_section * _K_TILE_SIZE
                blocks_per_section = section_size // ac.block_size
                bufs.k_threshold_sb = allocator.alloc_sbuf_tensor(shape=(atp.sb_p, section_size), dtype=nl.float32)
                nisa.iota(
                    bufs.k_threshold_sb,
                    pattern=[[stride, blocks_per_section], [1, ac.block_size]],
                    offset=0,
                    channel_multiplier=0,
                )

        # Compute adjusted_ubs by subtracting the runtime offset
        kvp_runtime_offset_sb = allocator.alloc_sbuf_tensor(shape=(atp.sb_p, 1), dtype=nl.float32)
        nisa.dma_copy(
            dst=kvp_runtime_offset_sb[0, 0],
            src=ac.kvp_seg_block_offset.ap(pattern=[[1, 1], [1, 1]], offset=0),
        )
        nisa.tensor_scalar(
            dst=kvp_runtime_offset_sb[nl.ds(0, 1), nl.ds(0, 1)],
            data=kvp_runtime_offset_sb[nl.ds(0, 1), nl.ds(0, 1)],
            op0=nl.multiply,
            operand0=float(stride),
        )
        rank_offset_sb = allocator.alloc_sbuf_tensor(shape=(atp.sb_p, 1), dtype=nl.float32)
        nisa.dma_copy(
            dst=rank_offset_sb[0, 0],
            src=ac.kvp_rank_id.ap(pattern=[[1, 1], [1, 1]], offset=0),
        )
        nisa.tensor_scalar(
            dst=rank_offset_sb[nl.ds(0, 1), nl.ds(0, 1)],
            data=rank_offset_sb[nl.ds(0, 1), nl.ds(0, 1)],
            op0=nl.multiply,
            operand0=float(ac.block_size),
        )
        nisa.tensor_tensor(
            dst=kvp_runtime_offset_sb[nl.ds(0, 1), nl.ds(0, 1)],
            data1=kvp_runtime_offset_sb[nl.ds(0, 1), nl.ds(0, 1)],
            data2=rank_offset_sb[nl.ds(0, 1), nl.ds(0, 1)],
            op=nl.add,
        )
        stream_shuffle_broadcast(src=kvp_runtime_offset_sb, dst=kvp_runtime_offset_sb)

        # adjusted_ubs[q] = range_sel_ubs[q] - runtime_offset
        nisa.tensor_scalar(
            dst=bufs.range_sel_ubs[...],
            data=bufs.range_sel_ubs[...],
            op0=nl.subtract,
            operand0=kvp_runtime_offset_sb,
        )
        if bufs.range_sel_lbs is not None:
            nisa.tensor_scalar(
                dst=bufs.range_sel_lbs[...],
                data=bufs.range_sel_lbs[...],
                op0=nl.subtract,
                operand0=kvp_runtime_offset_sb,
            )
        if use_range_mask:
            _kvp_key_index_bounds(bound=bufs.range_sel_ubs, ac=ac, atp=atp, allocator=allocator, is_lower=False)
            if bufs.range_sel_lbs is not None:
                _kvp_key_index_bounds(bound=bufs.range_sel_lbs, ac=ac, atp=atp, allocator=allocator, is_lower=True)
    else:
        # skip_static_mask=True: either all_tiles_visible or all_tiles_masked.
        # For all_tiles_visible: per-tile tile_fully_visible routes to no-masking path.
        # For all_tiles_masked: range_select with bound=-1 masks everything correctly.
        nisa.memset(bufs.range_sel_ubs[...], value=-1.0)
        if bufs.range_sel_lbs is not None:
            nisa.memset(bufs.range_sel_lbs[...], value=-1.0)


def _allocate_attention_buffers(
    allocator: ModularAllocator,
    ac: AttnConfig,
    atp: AttnTileParams,
    bufs: AttnInternalBuffers,
    sink: Any,
    k_cache_sbuf: list[list[nl.NkiTensor]] | None = None,
    v_cache_sbuf: list[list[nl.NkiTensor]] | None = None,
):
    """
    Allocate all SBUF and PSUM buffers needed for attention computation.

    Modifies bufs in-place by allocating and assigning all computation buffers.

    We use the modular allocator with num_free_tiles chosen in order to achieve
    multi-buffering and avoid anti-dependencies. The degree of multi-buffering
    along the Q group/KV tile axis is chosen based on experimentation.
    """

    # Define the partition and free dimension for the two matmuls
    mm1_p, mm1_n = atp.sb_p, nl.tile_size.psum_bank_fmax
    if ac.tp_out:
        mm2_p, mm2_n = atp.sb_p, atp.d_tile_size_par_dim_v
    else:
        mm2_p, mm2_n = atp.sb_p, atp.d_tile_size_free_dim

    # Use provided K/V cache sbuf if available, otherwise allocate
    # Note: For prefix caching with SBUF, k_cache_sbuf contains ACTIVE tiles
    # and k_prior_sbuf contains PRIOR tiles (passed separately to bufs)
    if k_cache_sbuf is not None and len(k_cache_sbuf) > 0:
        bufs.k_sb = k_cache_sbuf
    else:
        p_k, n_k = atp.d_tile_size_par_dim, _K_TILE_SIZE  # d is reduction dim for MM1
        if _k_load_grouped(ac=ac, atp=atp, bufs=bufs) or ac.k_blocks > 1:
            # One tensor for all K tiles of the section, so that consecutive tiles can be loaded
            # with one dma_copy; the same per-partition footprint as one allocation per tile.
            bufs.k_sb_section = allocator.alloc_sbuf_tensor(
                shape=(p_k, atp.num_k_tiles_per_section * n_k),
                dtype=nl.bfloat16,
                align_to=32,  # align for dma transpose
            )
            bufs.k_sb = [[bufs.k_sb_section[:, nl.ds(tile * n_k, n_k)]] for tile in range(atp.num_k_tiles_per_section)]
        else:
            bufs.k_sb = allocator.alloc_sbuf_tensor(
                shape=(p_k, n_k),
                dtype=nl.bfloat16,
                block_dim=[atp.num_k_tiles_per_section, atp.num_d_tiles],
                num_free_tiles=[atp.num_k_tiles_per_section, atp.num_d_tiles],
                align_to=32,  # align for dma transpose
            )

    if v_cache_sbuf is not None and len(v_cache_sbuf) > 0:
        bufs.v_sb = v_cache_sbuf
    else:
        # Either way a V tile is (_V_TILE_SIZE keys, d_v columns). d_v is tiled by 128 with tp_out, where it
        # becomes the MM2 output's partition dim, and by 512 without, where it is the MM2 output's free dim.
        p_v, n_v = mm2_p, mm2_n
        num_v_d_tiles = atp.num_d_tiles_v if ac.tp_out else atp.num_d_tiles_free_dim
        if _v_load_grouped(ac=ac, atp=atp, bufs=bufs):
            # One tensor for all V tiles of the section (see the K tiles above)
            bufs.v_sb_section = allocator.alloc_sbuf_tensor(
                shape=(p_v, atp.num_v_tiles_per_section * n_v),
                dtype=nl.bfloat16,
            )
            bufs.v_sb = [[bufs.v_sb_section[:, nl.ds(tile * n_v, n_v)]] for tile in range(atp.num_v_tiles_per_section)]
        else:
            bufs.v_sb = allocator.alloc_sbuf_tensor(
                shape=(p_v, n_v),
                dtype=nl.bfloat16,
                block_dim=[atp.num_v_tiles_per_section, num_v_d_tiles],
                num_free_tiles=[atp.num_v_tiles_per_section, num_v_d_tiles],
            )

    bufs.q_sb = allocator.alloc_sbuf_tensor(
        shape=(atp.d_tile_size_par_dim, atp.sb_p * atp.num_q_grps_per_load),
        dtype=nl.bfloat16,
        block_dim=[div_ceil(atp.num_grps, atp.num_q_grps_per_load), atp.num_d_tiles],
        num_free_tiles=[2, atp.num_d_tiles],
        align_to=32,  # align for dma transpose
    )

    bufs.flash_attn_correction_factor = allocator.alloc_sbuf_tensor(
        shape=(atp.sb_p, 1),
        dtype=nl.float32,
        block_dim=[atp.num_grps],
        num_free_tiles=[2],
    )

    # buffer to hold the partial row-wise maximum from mm1, if we have sink, need one more elt from sink tensor
    mm1_partial_max_n_elts = atp.num_k_tiles_per_section + (sink is not None)
    bufs.mm1_partial_max = allocator.alloc_sbuf_tensor(
        shape=(atp.sb_p, mm1_partial_max_n_elts),
        dtype=nl.float32,
        block_dim=[_MM1_PARTIAL_MAX_STAGES],
        num_free_tiles=[_MM1_PARTIAL_MAX_STAGES],
        align_to=4,
    )

    # The sink joins the row max like a K tile, so it gets a permanent home in the last column.
    # The per-section memsets are narrowed to the k-tile columns so it survives. Seeding the shard's
    # own first stages covers its groups: a write only reaches groups this shard actually reads.
    if sink is not None:
        for stage in range(min(_MM1_PARTIAL_MAX_STAGES, atp.shard_grp_count)):
            nisa.tensor_copy(
                bufs.mm1_partial_max[(atp.shard_grp_start + stage) % _MM1_PARTIAL_MAX_STAGES][
                    :, atp.num_k_tiles_per_section
                ],
                bufs.sink_sb,
                engine=nisa.gpsimd_engine,
            )

    bufs.mm1_section_max = allocator.alloc_sbuf_tensor(
        shape=(atp.sb_p, 1),
        dtype=nl.float32,
        block_dim=[atp.num_grps],
        num_free_tiles=[2],
    )

    n_final_reduce_sum_elts = div_ceil(atp.section_len, atp.exp_inst_elems) + (sink is not None)
    bufs.exp_partial_sum = allocator.alloc_sbuf_tensor(
        shape=(atp.sb_p, n_final_reduce_sum_elts),
        dtype=nl.float32,
        block_dim=[atp.num_grps],
        num_free_tiles=[2],
    )

    bufs.exp_section_sum = allocator.alloc_sbuf_tensor(
        shape=(atp.sb_p, 1),
        dtype=nl.float32,
        block_dim=[atp.num_grps],
        num_free_tiles=[2],
    )

    bufs.prev_mm1_running_max = allocator.alloc_sbuf_tensor(
        shape=(atp.sb_p, 1),
        dtype=nl.float32,
        block_dim=[atp.num_grps],
        num_free_tiles=[2],
    )

    bufs.prev_exp_running_sum = allocator.alloc_sbuf_tensor(
        shape=(atp.sb_p, 1),
        dtype=nl.float32,
        block_dim=[atp.num_grps],
        num_free_tiles=[2],
    )

    if ac.tp_out:
        bufs.mm2_prev_output = allocator.alloc_sbuf_tensor(
            shape=(atp.d_tile_size_par_dim_v, atp.sb_p),
            dtype=ac.mm_out_dtype,
            block_dim=[atp.num_grps, atp.num_d_tiles_v],
            num_free_tiles=[2, atp.num_d_tiles_v],
        )
    else:
        bufs.mm2_prev_output = allocator.alloc_sbuf_tensor(
            shape=(atp.sb_p, atp.d_tile_size_free_dim),
            dtype=ac.mm_out_dtype,
            block_dim=[atp.num_grps, atp.num_d_tiles_free_dim],
            num_free_tiles=[2, atp.num_d_tiles_free_dim],
        )

    if ac.tp_out:
        bufs.mm2_accum_flash_attn = allocator.alloc_sbuf_tensor(
            shape=(atp.d_tile_size_par_dim_v, atp.sb_p),
            dtype=nl.float32,
            block_dim=[atp.num_grps, atp.num_d_tiles_v],
            num_free_tiles=[2, atp.num_d_tiles_v],
        )
    else:
        bufs.mm2_accum_flash_attn = allocator.alloc_sbuf_tensor(
            shape=(atp.sb_p, atp.d_tile_size_free_dim),
            dtype=nl.float32,
            block_dim=[atp.num_grps, atp.num_d_tiles_free_dim],
            num_free_tiles=[2, atp.num_d_tiles_free_dim],
        )

    if ac.tp_out:
        bufs.mm2_prev_output_scaled = allocator.alloc_sbuf_tensor(
            shape=(atp.d_tile_size_par_dim_v, atp.sb_p),
            dtype=nl.float32,
            block_dim=[atp.num_grps, atp.num_d_tiles_v],
            num_free_tiles=[2, atp.num_d_tiles_v],
        )

        # PSUM allocations for tp_flash_attn_correction_factor_psum and tp_exp_sum_reciprocal_psum
        bufs.tp_flash_attn_correction_factor_psum = []
        bufs.tp_exp_sum_reciprocal_psum = []
        for group_idx in range(atp.num_grps):
            tmp_flash_attn_correction_factor = []
            tmp_exp_sum_reciprocal = []
            for d_idx in range(atp.num_d_tiles_v):
                tp_flash_attn_correction_factor_psum_tile = nl.ndarray(
                    (atp.d_tile_size_par_dim_v, atp.sb_p),
                    dtype=nl.float32,
                    buffer=nl.psum,
                    address=(0, ((group_idx % 2) * (_psum_num_banks() - 4) + 3) * PSUM_BANK_SIZE),
                )
                tmp_flash_attn_correction_factor.append(tp_flash_attn_correction_factor_psum_tile)
                tp_exp_sum_reciprocal_psum_tile = nl.ndarray(
                    (atp.d_tile_size_par_dim_v, atp.sb_p),
                    dtype=nl.float32,
                    buffer=nl.psum,
                    address=(0, ((group_idx % 2) * (_psum_num_banks() - 4) + 3) * PSUM_BANK_SIZE),
                )
                tmp_exp_sum_reciprocal.append(tp_exp_sum_reciprocal_psum_tile)

            bufs.tp_flash_attn_correction_factor_psum.append(tmp_flash_attn_correction_factor)
            bufs.tp_exp_sum_reciprocal_psum.append(tmp_exp_sum_reciprocal)

        bufs.tp_flash_attn_correction_factor_sb = allocator.alloc_sbuf_tensor(
            shape=(atp.d_tile_size_par_dim_v, atp.sb_p),
            dtype=nl.float32,
            block_dim=[atp.num_grps, atp.num_d_tiles_v],
            num_free_tiles=[4, atp.num_d_tiles_v],
        )

        bufs.tp_exp_sum_reciprocal_sb = allocator.alloc_sbuf_tensor(
            shape=(atp.d_tile_size_par_dim_v, atp.sb_p),
            dtype=nl.float32,
            block_dim=[atp.num_grps, atp.num_d_tiles_v],
            num_free_tiles=[4, atp.num_d_tiles_v],
        )

    if ac.tp_out:
        bufs.mm2_final = allocator.alloc_sbuf_tensor(
            shape=(atp.d_tile_size_par_dim_v, atp.sb_p),
            dtype=ac.mm_out_dtype,
            block_dim=[atp.num_grps, atp.num_d_tiles_v],
            num_free_tiles=[2, atp.num_d_tiles_v],
        )
    else:
        bufs.mm2_final = allocator.alloc_sbuf_tensor(
            shape=(atp.sb_p, atp.d_tile_size_free_dim),
            dtype=ac.mm_out_dtype,
            block_dim=[atp.num_grps, atp.num_d_tiles_free_dim],
            num_free_tiles=[2, atp.num_d_tiles_free_dim],
        )

    if ac.tp_out:
        bufs.mm2_sb = allocator.alloc_sbuf_tensor(
            shape=(atp.d_tile_size_par_dim_v, mm2_p),
            dtype=ac.mm_out_dtype,
            block_dim=[atp.num_grps, atp.num_d_tiles_v],
            num_free_tiles=[2, atp.num_d_tiles_v],
        )
    else:
        bufs.mm2_sb = allocator.alloc_sbuf_tensor(
            shape=(mm2_p, atp.d_tile_size_free_dim),
            dtype=ac.mm_out_dtype,
            block_dim=[atp.num_grps, atp.num_d_tiles_free_dim],
            num_free_tiles=[2, atp.num_d_tiles_free_dim],
        )

    bufs.mm1_masked = allocator.alloc_sbuf_tensor(
        shape=(atp.sb_p, _LARGE_TILE_SIZE),
        dtype=nl.float32,
        block_dim=[atp.num_grps, atp.num_large_tiles_per_section],
        num_free_tiles=[2, atp.num_large_tiles_per_section],
    )

    # mm1_psum PSUM allocation
    bufs.mm1_psum = []
    for group_idx in range(atp.num_grps):
        group_row = []
        for large_tile_idx in range(atp.num_large_tiles_per_section):
            tile_row = []
            for k_tile_idx in range(_NUM_K_TILES_IN_LARGE_TILE):
                mm1_psum_tile = nl.ndarray(
                    (mm1_p, mm1_n),
                    dtype=ac.mm_out_dtype,
                    buffer=nl.psum,
                    # Key the bank off the tile's position in the whole section, not off
                    # k_tile_idx alone, so consecutive large tiles land on different banks and MM1
                    # can run ahead of the evict instead of waiting for bank 0 to be freed.
                    address=(
                        0,
                        atp.mm1_psum_banks[
                            (large_tile_idx * _NUM_K_TILES_IN_LARGE_TILE + k_tile_idx) % len(atp.mm1_psum_banks)
                        ]
                        * PSUM_BANK_SIZE,
                    ),
                )
                tile_row.append(mm1_psum_tile)
            group_row.append(tile_row)
        bufs.mm1_psum.append(group_row)

    # Only the affine_select diagonal path needs these: a PSUM->SBUF landing buffer and the
    # affine_select output. The range_select path writes mm1_masked straight from PSUM, so both
    # are dead there and skipping them frees SBUF.
    if not atp.dynamic_sel_mask and not atp.static_causal_range_sel:
        bufs.mm1_copy_sb = allocator.alloc_sbuf_tensor(
            shape=(mm1_p, mm1_n),
            dtype=ac.mm_out_dtype,
            block_dim=[atp.num_grps, atp.num_large_tiles_per_section, 4],
            num_free_tiles=[1, 1, 2],
        )

        bufs.mm1_affine_select_output = allocator.alloc_sbuf_tensor(
            shape=(mm1_p, mm1_n),
            dtype=ac.mm_out_dtype,
            block_dim=[atp.num_grps, atp.num_large_tiles_per_section, 4],
            num_free_tiles=[1, 1, 2],
        )

    bufs.exp_tp_sb = allocator.alloc_sbuf_tensor(
        shape=(atp.sb_p, atp.mm2_grp_sz),
        dtype=nl.bfloat16,
        block_dim=[
            atp.num_grps,
            atp.num_large_tiles_per_section,
            atp.num_tps_in_mm2_grp,
        ],
        num_free_tiles=[2, atp.num_large_tiles_per_section, atp.num_tps_in_mm2_grp],
        align_to=32,  # align for dma transpose
    )

    # mm2_psum allocation. MM2 uses banks 4.. (MM1 owns 0..3 above).
    #
    # When atp.mm2_accum_in_psum, the bank is chosen by d-tile and every large tile of a Q
    # group is handed the same tiles, so the MM2 matmuls accumulate across large tiles in
    # place and _pv_large_tile_impl evicts once. Otherwise the bank is chosen by large tile and
    # each large tile is accumulated into SBUF on the Vector Engine.
    bufs.mm2_psum = []
    for group_idx in range(atp.num_grps):
        group_row = []
        shared_tiles = None
        for large_tile_idx in range(atp.num_large_tiles_per_section):
            if shared_tiles is not None:
                group_row.append(shared_tiles)
                continue
            tmp = []
            num_mm2_d_tiles = atp.num_d_tiles_v if ac.tp_out else atp.num_d_tiles_free_dim
            for d_idx in range(num_mm2_d_tiles):
                bank_idx = d_idx if atp.mm2_accum_in_psum else large_tile_idx
                mm2_psum_tile = nl.ndarray(
                    (mm2_n, mm2_p) if ac.tp_out else (mm2_p, mm2_n),
                    dtype=ac.mm_out_dtype,
                    buffer=nl.psum,
                    address=(0, ((4 + (bank_idx % (_psum_num_banks() - 4))) * PSUM_BANK_SIZE)),
                )
                tmp.append(mm2_psum_tile)
            group_row.append(tmp)
            if atp.mm2_accum_in_psum:
                shared_tiles = tmp
        bufs.mm2_psum.append(group_row)

    # Position bias SBUF tile — one [sb_p, _K_TILE_SIZE] scratch per Q group.
    # Loaded from HBM before each matmul and seeded into mm1_psum_tile by an identity
    # matmul, so the QK matmul (accumulate=True) gives PSUM = QK + position_bias.
    if ac.use_position_bias:
        bufs.position_bias_sb = allocator.alloc_sbuf_tensor(
            shape=(atp.sb_p, _K_TILE_SIZE),
            dtype=nl.bfloat16,
            block_dim=[atp.num_grps],
            num_free_tiles=[2],
        )

    # Allocated last so the second stage -- the exp run-ahead over the next Q group -- is taken
    # only when the partition has room, since it does not fit a whole non-flash section at d=128.
    exp_sb_stage_bytes = atp.num_large_tiles_per_section * _LARGE_TILE_SIZE * _BF16_ITEMSIZE
    if atp.use_swa_optimized_allocation:
        exp_sb_num_free_tiles = [4, 2]
    else:
        free_bytes = _sbuf_scratch_budget() - allocator.get_current_address()
        exp_sb_group_stages = 2 if free_bytes >= 2 * exp_sb_stage_bytes else 1
        exp_sb_num_free_tiles = [exp_sb_group_stages, atp.num_large_tiles_per_section]
    bufs.exp_sb = allocator.alloc_sbuf_tensor(
        shape=(atp.sb_p, _LARGE_TILE_SIZE),
        dtype=nl.bfloat16,
        block_dim=[atp.num_grps, atp.num_large_tiles_per_section],
        num_free_tiles=exp_sb_num_free_tiles,
    )


def _q_to_kv_batch_id(batch_id: int, bs: int, bs_kv: int) -> int:
    """Map Q batch id to KV batch id for native GQA support.

    Currently we implement native GQA support by simply using the correct KV batch id
    corresponding to the Q batch id but not attempting to optimize the KV loads themselves.
    We still get the benefit of not needing to replicate the KV before calling the kernel.

    Example: bs=6, bs_kv=2: mapping from batch_id_q -> batch_id_kv:
             {0: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1}
    """
    return batch_id // (bs // bs_kv)


def _check_input_and_return_shape(
    q: nl.NkiTensor,
    k: nl.NkiTensor | None,
    v: nl.NkiTensor | None,
    is_prefix_caching: bool,
    k_prior: nl.NkiTensor | None,
    v_prior: nl.NkiTensor | None,
    prior_used_len: nl.NkiTensor | None,
    tp_q: bool,
    tp_k: bool,
    tp_out: bool,
    cache_softmax: bool,
    k_cache_sbuf: list[list[nl.NkiTensor]] | None = None,
    v_cache_sbuf: list[list[nl.NkiTensor]] | None = None,
    k_prior_sbuf: list[list[nl.NkiTensor]] | None = None,
    v_prior_sbuf: list[list[nl.NkiTensor]] | None = None,
    skip_output_normalization: bool = False,
) -> tuple:
    """Validate input tensor shapes and compute output shapes.

    Check the shape of inputs base on kernel_name, and return the tuple,
    (seqlen_q, seqlen_k, seqlen_k_prior, d, out_shape, cache_softmax_shape)

    When k_cache_sbuf/v_cache_sbuf are provided, derives shape info from them.
    """
    use_sbuf_kv = (k_cache_sbuf is not None and len(k_cache_sbuf) > 0) or (
        v_cache_sbuf is not None and len(v_cache_sbuf) > 0
    )
    if is_prefix_caching and prior_used_len is not None:
        expected_shape = (1, 1) if is_sbuf_tensor(prior_used_len) else (1,)
        kernel_assert(
            prior_used_len.shape == expected_shape,
            "Received unexpected shape for prior_used_len. "
            f"Expected {expected_shape}, received {prior_used_len.shape}. "
            "User note: prefix caching expects a single "
            "prior_used_len meaning it cannot be used "
            "if multiple requests (batch) are used with different "
            "prior_used_len values.",
        )

    if tp_q:
        batch_size, seqlen_q, d = q.shape
    else:
        batch_size, d, seqlen_q = q.shape

    # When using sbuf for K/V, derive shape from sbuf instead of k/v tensors
    if use_sbuf_kv:
        # k_cache_sbuf tiles have shape (d, 512), compute total seqlen from number of tiles
        kernel_assert(
            k_cache_sbuf is not None and len(k_cache_sbuf) > 0, "k_cache_sbuf must be provided when using sbuf kv"
        )
        kernel_assert(
            v_cache_sbuf is not None and len(v_cache_sbuf) > 0, "v_cache_sbuf must be provided when using sbuf kv"
        )

        # k_cache_sbuf is a 2D list [seq_tile][d_tile], each tensor shape (d_tile_size, _K_TILE_SIZE)
        d_from_k = len(k_cache_sbuf[0]) * k_cache_sbuf[0][0].shape[0]
        kernel_assert(d <= d_from_k, f"Head dimension mismatch: q has d={d}, but k_cache_sbuf covers d={d_from_k}")

        # Extract d_v from v_cache_sbuf tile shape (128, d_v_tile_size)
        d_v = (
            v_cache_sbuf[0].shape[1]
            if not isinstance(v_cache_sbuf[0], list)
            else len(v_cache_sbuf[0]) * v_cache_sbuf[0][0].shape[1]
        )

        # Compute seqlen_k from number of tiles (each tile is _K_TILE_SIZE elements)
        seqlen_k = len(k_cache_sbuf) * _K_TILE_SIZE

        # batch_size_kv is 1 when using sbuf (tiles are per-batch)
        batch_size_kv = 1

        # Derive seqlen_k_prior from k_prior_sbuf if provided
        if is_prefix_caching and k_prior_sbuf is not None and len(k_prior_sbuf) > 0:
            seqlen_k_prior = len(k_prior_sbuf) * _K_TILE_SIZE
        else:
            seqlen_k_prior = None
    else:
        seqlen_k_dim = 1 if tp_k else 2
        seqlen_k = k.shape[seqlen_k_dim]
        batch_size_kv = k.shape[0]
        if tp_k:
            assert_shape(k, (batch_size_kv, seqlen_k, d), "k")
        else:
            assert_shape(k, (batch_size_kv, d, seqlen_k), "k")
        d_v = v.shape[2]  # V head dim may differ from Q/K head dim (e.g. DeepSeek V3 MLA)
        kernel_assert(
            d_v <= _MAX_HEAD_DIM,
            f"we do not support v head_dim > {_MAX_HEAD_DIM}, got v head dim {d_v}",
        )
        assert_shape(v, (batch_size_kv, seqlen_k, d_v), "v")
        if is_prefix_caching:
            seqlen_k_prior = k_prior.shape[seqlen_k_dim]
            if tp_k:
                assert_shape(k_prior, (batch_size_kv, seqlen_k_prior, d), "k_prior")
            else:
                assert_shape(k_prior, (batch_size_kv, d, seqlen_k_prior), "k_prior")
            assert_shape(v_prior, (batch_size_kv, seqlen_k_prior, d_v), "v_prior")
        else:
            seqlen_k_prior = None

    out_seqlen = seqlen_q

    if tp_out:
        out_shape = (batch_size, d_v, out_seqlen)
    else:
        out_shape = (batch_size, out_seqlen, d_v)

    # compute the shape for cached softmax tensors, negative max and recipriocal sum
    cache_softmax_tile_size = 128
    if cache_softmax and not skip_output_normalization:
        # The normalized softmax-cache path (and its golden) does not account for the
        # padded portion of the final (partial) Q group. The unnormalized path
        # (skip_output_normalization=True, used by ring attention) writes deterministic
        # init values into the padding rows of the stats and the caller ignores them,
        # so arbitrary seqlen_q is safe there.
        kernel_assert(
            seqlen_q % cache_softmax_tile_size == 0,
            f"For cache softmax, attention_cte currently expects seqlen_q multiple of {cache_softmax_tile_size}, got {seqlen_q=}",
        )
    padded_seq_groups = div_ceil(out_seqlen, cache_softmax_tile_size)
    cache_softmax_shape = [batch_size, cache_softmax_tile_size, padded_seq_groups]

    return (seqlen_q, seqlen_k, seqlen_k_prior, d, d_v, out_shape, cache_softmax_shape)


def _load_q_tile(
    q: nl.NkiTensor,
    out: list[list[nl.NkiTensor]],
    tp_q: bool,
    batch_id: int,
    group_i: int,
    seqlen_offset: int,
    load_dtype: nl.DType,
    sbuf_addr: int,
    groups_per_load: int = 1,
    dge_mode: nisa.dge_mode = nisa.dge_mode.unknown,
) -> int:
    """Load Q tile from HBM to SBUF, handling transpose based on tp_q flag.

    When tp_q is True, assumes q = (bs, seqlen, d).

    When tp_q is False, assumes q = (bs, d, seqlen), will perform transpose then save into out.

    out[group_i // groups_per_load][d_tile] has shape (d_tile_size, 128 * groups_per_load)

    dge_mode is the descriptor generation of the Q copies (see _io_dge_mode); the DMA transposes keep
    the default.
    """
    kernel_assert(str(load_dtype) == str(out[0][0].dtype), f"Conflicting dtype ({load_dtype=}, {out[0][0].dtype=})")
    local_allocator = ModularAllocator(initial_address=sbuf_addr)
    if tp_q:
        _, seqlen, actual_d = q.shape
        d_tile_size = out[0][0].shape[0]
        num_d_tiles = len(out[0])

        for d_tile in range(num_d_tiles):
            d = min(d_tile_size, actual_d - d_tile * d_tile_size)
            d_offset = d_tile * d_tile_size
            dst_buf = out[group_i // groups_per_load][d_tile]

            if groups_per_load > 1:
                # Use DMA transpose
                num_p = min(seqlen - seqlen_offset, _Q_GROUP_SIZE * groups_per_load)

                # TODO: fix below check once proper type is available for tensor dtype
                if str(q.dtype) == str(nl.bfloat16):
                    nisa.dma_transpose(
                        dst=dst_buf.ap([[_Q_GROUP_SIZE * groups_per_load, d], [1, 1], [1, 1], [1, num_p]]),
                        src=q.ap(
                            [[actual_d, num_p], [1, 1], [1, 1], [1, d]],
                            offset=batch_id * seqlen * actual_d + seqlen_offset * actual_d + d_offset,
                        ),
                    )
                else:
                    # Need a buffer with same dtype as q as dma_transpose requires same I/O dtype
                    buffer = local_allocator.alloc_sbuf_tensor(
                        shape=(d, _Q_GROUP_SIZE * groups_per_load),
                        dtype=q.dtype,
                        align_to=32,  # align for dma transpose
                    )

                    nisa.dma_transpose(
                        dst=buffer.ap([[_Q_GROUP_SIZE * groups_per_load, d], [1, 1], [1, 1], [1, num_p]]),
                        src=q.ap(
                            [[actual_d, num_p], [1, 1], [1, 1], [1, d]],
                            offset=batch_id * seqlen * actual_d + seqlen_offset * actual_d + d_offset,
                        ),
                    )

                    nisa.tensor_copy(dst_buf[:d, :num_p], buffer[:d, :num_p])
            else:
                # Use NC transpose
                kernel_assert(
                    groups_per_load == 1,
                    f"tp Q on Trn1/shard on seqlen does not yet support packed load ({groups_per_load=})",
                )
                loaded = local_allocator.alloc_sbuf_tensor(shape=(_Q_GROUP_SIZE, d), dtype=load_dtype)
                tp_dt = load_dtype
                psum_buf = nl.ndarray((d, _Q_GROUP_SIZE), dtype=tp_dt, buffer=nl.psum, address=(0, 0))

                num_p = min(seqlen - seqlen_offset, _Q_GROUP_SIZE)
                # q shape: (bs, seqlen, actual_d)
                loaded_dst_pat = loaded.ap(pattern=[[d, num_p], [1, d]], offset=0)
                q_src_pat = q[
                    batch_id,
                    seqlen_offset : seqlen_offset + num_p,
                    d_offset : d_offset + d,
                ]
                nisa.dma_copy(dst=loaded_dst_pat, src=q_src_pat, dge_mode=dge_mode)

                nisa.nc_transpose(psum_buf[:d, :num_p], loaded[:num_p, :d])
                num_f = min(seqlen - seqlen_offset, _Q_GROUP_SIZE)
                nisa.tensor_copy(dst_buf[:d, :num_f], psum_buf[:d, :num_f])
    else:
        _, actual_d, seqlen = q.shape
        d_tile_size = out[0][0].shape[0]
        num_d_tiles = len(out[0])

        num_f = min(seqlen - seqlen_offset, _Q_GROUP_SIZE * groups_per_load)
        for d_tile in range(num_d_tiles):
            d = min(d_tile_size, actual_d - d_tile * d_tile_size)
            d_offset = d_tile * d_tile_size
            dst_buf = out[group_i // groups_per_load][d_tile]

            out_dst_pat = dst_buf.ap(pattern=[[_Q_GROUP_SIZE * groups_per_load, d], [1, num_f]], offset=0)
            # q shape: (bs, actual_d, seqlen)
            q_src_pat = q[
                batch_id,
                d_offset : d_offset + d,
                seqlen_offset : seqlen_offset + num_f,
            ]
            nisa.dma_copy(dst=out_dst_pat, src=q_src_pat, dge_mode=dge_mode)


def _kv_load_grouping_pays(ac: AttnConfig, atp: AttnTileParams) -> bool:
    """Whether grouping the K / V tile loads of this call into fewer copies saves time.

    Grouping pays when issuing the copies is on a head's critical path. It was measured on trn2
    (NeuronCore-v3) only, so other targets keep one copy per tile. In causal attention with many
    query groups each head's compute hides its loads, and grouped copies only delay the first tiles
    its first query groups need. Measured on trn2 (8 heads): grouping saves 10-12% at 16 query groups,
    3% at 20 and 1-2% at 24, and costs 0.5% at 28 and 3-4% at 32, so causal calls with more than
    _KV_LOAD_GROUP_MAX_CAUSAL_Q_GROUPS query groups keep one copy per tile.

    Strided context parallelism with a sliding window groups at any number of query groups: each query
    group then computes over its window only, so its compute never grows enough to hide the loads.
    Without a window, strided context parallelism follows the causal rule above, except that tp_out V
    loads stop at _TP_OUT_V_LOAD_GROUP_MAX_Q_GROUPS query groups (see _v_load_grouped).
    """
    if nisa.get_nc_version() != nisa.nc_version.gen3:
        return False
    if _strided_cp(ac) and ac.use_swa:
        return True
    return not (ac.causal_mask and atp.num_grps > _KV_LOAD_GROUP_MAX_CAUSAL_Q_GROUPS)


def _strided_cp(ac: AttnConfig) -> bool:
    """Context parallelism with strided Q slicing: query p of the shard is at global position
    p * global_cp_deg + rank."""
    return ac.use_cp and ac.cp_strided_q_slicing


def _io_dge_mode(ac: AttnConfig, atp: AttnTileParams) -> nisa.dge_mode:
    """Descriptor generation for the Q loads and the output writes of this call.

    By default GpSimd generates the descriptors of each copy as it issues it (software DGE, about
    0.63 us per copy on trn2). With a sliding window, a query group computes only over the keys its
    rows see: (_Q_GROUP_SIZE - 1) * stride + sliding_window positions, where stride is global_cp_deg with
    strided context parallelism and 1 otherwise. When those fit in two K tiles, issuing the group's Q
    load and output write is a large part of its time, and descriptors the runtime writes to HBM before
    the call (dge_mode none; the addresses here are known at trace time) take that work off GpSimd.
    Measured on trn2 with a 128-key window: such calls ran up to 22% faster, while with 8 and 16 ranks
    (a group spans 1144 and 2160 keys) these descriptors changed the time by -11% to +2.4%, and with a
    1024-key window they did not help. Interleaved KV (kv-parallel) calls were not measured and keep
    the default, as do other targets.

    More calls keep the default, all measured on trn2 with windows of up to 512 keys (K is DMA-transposed
    below when given as (bs, seqlen, d) (tp_k) and loaded without a run-time offset, Q when given as
    (bs, seqlen, d) and loaded in packs of query groups):
    - Calls with a prior (prefix caching), whose query groups also compute every prior K tile under the
      run-time prior_used_len mask: static descriptors changed 43 of them by -18% to +3.8%, 11 slower.
    - Sequence-packed calls: -9.8% to +2.7% over the 9 measured, 3 slower.
    - fp32 calls whose Q loads are DMA transposes, so that only their output writes would change: -1.2% to
      +1.5% over 3 calls, 2 slower, while their bf16 twins ran 8.8% to 9.7% faster.
    - Calls whose K and Q loads are not DMA transposes, unless one core issues at least
      _STATIC_IO_MIN_COPIES Q loads and output writes for the head. The DMA transposes already use static
      descriptors, so in the other calls the Q and output descriptors bring the call's first static HBM
      DMA queue, and the queue costs time at the start of every call (in the calls profiled, the start-up
      DMA the kernel waits on before its first instruction finished 1.4 to 5.5 us later). With 5 to 14
      copies such calls changed by -1.5% to +12.1% (11 of 17 slower), with 16 or more by -26% to -0.2%.
    """
    if (
        nisa.get_nc_version() != nisa.nc_version.gen3
        or not ac.use_swa
        or ac.kvp_group_size > 0
        or ac.is_prefix_caching
        or ac.is_sequence_packed
    ):
        return nisa.dge_mode.unknown
    stride = ac.global_cp_deg if _strided_cp(ac) else 1
    if (_Q_GROUP_SIZE - 1) * stride + ac.sliding_window > 2 * _K_TILE_SIZE:
        return nisa.dge_mode.unknown
    # Context parallelism without strided slicing loads K from a run-time offset (see _setup_range_select_bounds).
    k_transposed = ac.tp_k and not (ac.use_cp and not ac.cp_strided_q_slicing)
    q_transposed = ac.tp_q and atp.num_q_grps_per_load > 1
    if q_transposed and ac.dtype == nl.float32:
        return nisa.dge_mode.unknown
    if not (k_transposed or q_transposed):
        num_groups = atp.shard_grp_count
        q_loads = div_ceil(num_groups, atp.num_q_grps_per_load) * atp.num_d_tiles
        o_writes = num_groups * (atp.num_d_tiles_v if ac.tp_out else atp.num_d_tiles_free_dim)
        if q_loads + o_writes < _STATIC_IO_MIN_COPIES:
            return nisa.dge_mode.unknown
    return nisa.dge_mode.none


def _k_tiles_in_one_tensor(ac: AttnConfig, atp: AttnTileParams, bufs: AttnInternalBuffers) -> bool:
    """Whether the section's K tiles can live in one SBUF tensor loaded by grouped copies: K given as
    (bs, d, seqlen) (tp_k=False), one head-dim tile, no runtime load offset (CP+SWA)."""
    return (not ac.tp_k) and atp.num_d_tiles == 1 and bufs.k_offset_sb_u32 is None


def _k_load_grouped(ac: AttnConfig, atp: AttnTileParams, bufs: AttnInternalBuffers) -> bool:
    """Whether the section's K tiles are loaded from HBM in grouped copies (see _kv_load_runs)."""
    return _k_tiles_in_one_tensor(ac=ac, atp=atp, bufs=bufs) and _kv_load_grouping_pays(ac, atp)


def _v_load_grouped(ac: AttnConfig, atp: AttnTileParams, bufs: AttnInternalBuffers) -> bool:
    """Whether the section's V tiles are loaded from HBM in grouped copies (see _kv_load_runs): one tile of
    d_v, no runtime load offset (CP+SWA), and a call where grouping pays.

    With tp_out (one tile of d_v is d_v <= 128), V loads group only when K is given as (bs, d, seqlen)
    (tp_k=False), and then up to _TP_OUT_V_LOAD_GROUP_MAX_Q_GROUPS query groups, or at any count under strided
    context parallelism with a sliding window. Grouping saves the cost of issuing each copy, which matters when a
    head has little compute to hide its copies behind, but it delays the first tiles, which matters when the first
    query groups need only those tiles: a tp_out V tile is 128 keys, so a grouped copy brings the first one with
    the next seven. Under strided slicing the first query group already needs the first 128 * global_cp_deg keys.
    Without it, V loads group only where every query group computes over every K tile, that is without causal
    compute skipping (atp.is_causal is False without a causal mask, and with contiguous slicing, whose mask is
    applied at run time): causal calls did not gain reliably. A head split across the two cores (seqlen sharding)
    groups only on a core with at least _TP_OUT_V_LOAD_GROUP_MIN_SHARD_Q_GROUPS of its query groups: with 4 the
    grouped loads were slower. With tp_k, each K tile arrives by its own DMA transpose, and grouping the V loads
    alone did not pay reliably either (measured on trn2).
    """
    if ac.tp_out:
        if _strided_cp(ac):
            tp_out_v_groups = ac.use_swa or atp.num_grps <= _TP_OUT_V_LOAD_GROUP_MAX_Q_GROUPS
        else:
            split_head = atp.shard_grp_count < atp.num_grps
            tp_out_v_groups = (
                not atp.is_causal
                and atp.num_grps <= _TP_OUT_V_LOAD_GROUP_MAX_Q_GROUPS
                and (not split_head or atp.shard_grp_count >= _TP_OUT_V_LOAD_GROUP_MIN_SHARD_Q_GROUPS)
            )
        if ac.tp_k or not tp_out_v_groups:
            return False
    num_v_d_tiles = atp.num_d_tiles_v if ac.tp_out else atp.num_d_tiles_free_dim
    return num_v_d_tiles == 1 and bufs.k_offset_sb_u32 is None and _kv_load_grouping_pays(ac, atp)


def _kv_load_runs(tiles: list, max_group: int) -> list:
    """Group the K or V tile loads of a section into dma_copy runs.

    Every dma_copy with software descriptor generation costs GpSimd time whatever its size
    (~0.8 us per copy on trn2), so the per-tile loads of long sections spend more time issuing
    copies than moving data. Consecutive full tiles of one source tensor are contiguous both in
    HBM and in the section's SBUF tensor, so one copy can load several of them.

    Args:
      tiles: one entry per tile: None when the tile has no key to load, else
        (is_prior, offset, num_valid, tile_size), where is_prior says whether the tile's source is
        the prior (else the active keys) and offset is the tile's first key in that source.
      max_group: the largest number of tiles in one run.

    Returns:
      A list of runs, each a list of tile indices in order, covering every entry that is not None.
      A run of more than one tile holds only full tiles (num_valid == tile_size) of one source,
      each starting where the previous one ends.
    """
    runs, cur, prev = [], [], None
    for idx, tile in enumerate(tiles):
        if tile is None:
            if cur:
                runs.append(cur)
            cur, prev = [], None
            continue
        is_prior, offset, num_valid, tile_size = tile
        full = num_valid == tile_size
        if cur and full and prev[3] and prev[0] == is_prior and prev[1] + tile_size == offset and len(cur) < max_group:
            cur.append(idx)
        else:
            if cur:
                runs.append(cur)
            cur = [idx]
        prev = (is_prior, offset, num_valid, full)
    if cur:
        runs.append(cur)
    return runs


def _k_blocks_pieces(seg_start: int, seg_len: int, k_blocks: int, sec_start: int, sec_len: int) -> list:
    """The copies that bring one rank-blocked K segment's keys of one section into SBUF.

    The segment holds the keys [seg_start, seg_start + seg_len) of the kernel's key axis (the
    prior, or the active keys after the 512-aligned prior) in k_blocks memory blocks of
    block_len = seg_len // k_blocks keys each: key seg_start + r * block_len + j is key j of
    block r. The section is the key range [sec_start, sec_start + sec_len), column c of the
    section's SBUF tensor holding key sec_start + c.

    Returns:
      A list of (block, num_blocks, key, length, column): copy keys [key, key + length) of each of
      the num_blocks blocks from block `block` on to the columns from `column` on, consecutive
      blocks landing block_len columns apart. Only whole blocks (key == 0, length == block_len)
      are combined, so a section that starts or ends inside a block takes up to three copies per
      segment.
    """
    block_len = seg_len // k_blocks
    first = max(seg_start, sec_start)
    end = min(seg_start + seg_len, sec_start + sec_len)
    if first >= end:
        return []
    lo, hi = first - seg_start, end - seg_start  # segment-local key range
    block_lo, lo_in_block = divmod(lo, block_len)
    block_hi = (hi - 1) // block_len
    hi_in_block = hi % block_len  # keys of the last block the section reaches, 0 when it reaches the block's end
    if block_lo == block_hi:
        return [(block_lo, 1, lo_in_block, hi - lo, first - sec_start)]
    pieces = []
    if lo_in_block:
        pieces.append((block_lo, 1, lo_in_block, block_len - lo_in_block, first - sec_start))
        block_lo += 1
    full_end = block_hi + 1 if hi_in_block == 0 else block_hi
    if full_end > block_lo:
        pieces.append((block_lo, full_end - block_lo, 0, block_len, seg_start + block_lo * block_len - sec_start))
    if hi_in_block:
        pieces.append((block_hi, 1, 0, hi_in_block, seg_start + block_hi * block_len - sec_start))
    return pieces


def _get_kv_tile_apc(
    is_prefix_caching: bool,
    k_active: nl.NkiTensor | bool,
    k_prior: nl.NkiTensor | bool | None,
    seqlen_active: int,
    seqlen_prior: int | None,
    seqlen_offset: int,
    load_offset_active: nl.NkiTensor | None,
) -> tuple:
    """Determine which KV tensor (active or prior) to use based on sequence offset.

    Get information about KV tile (used for Prefix Caching)
    """
    if not is_prefix_caching:
        return k_active, seqlen_active, seqlen_offset, load_offset_active
    else:
        seqlen_prior_padded = align_to(seqlen_prior, _K_TILE_SIZE)
        if seqlen_offset >= seqlen_prior_padded:
            return (
                k_active,
                seqlen_active,
                seqlen_offset - seqlen_prior_padded,
                load_offset_active,
            )
        else:
            return (
                k_prior,
                seqlen_prior,
                seqlen_offset,
                None,  # no load_offset used for prior
            )


def _load_k_tile(
    k_active: nl.NkiTensor,
    k_prior: nl.NkiTensor | None,
    out: list[list[nl.NkiTensor]],
    batch_id: int,
    sp: SectionParams,
    load_dtype: nl.DType,
    tp_k: bool,
    num_tiles: int,
    sbuf_addr: int,
    load_offset_active: nl.NkiTensor | None = None,
    out_section: nl.NkiTensor | None = None,
    k_blocks: int = 1,
    seqlen_k_prior_padded: int = 0,
) -> int:
    """Load K tiles from HBM to SBUF in _K_TILE_SIZE (512)-element chunks, handling transpose and prefix caching.

    k_source_tensor has shape
     (bs, d, seqlen) when tp_k=False
     (bs, seqlen, d) when tp_k=True, i.e. a transpose is performed
    k_prior (if passed) has shape identical to k_source_tensor except for the seqlen.
    Return shape of out[i] is (d, _K_TILE_SIZE) where i = 0..num_k_tiles_per_section
    out_section (optional): the SBUF tensor holding all K tiles of the section, the tiles of out
    being views of it (_k_load_grouped); then consecutive full tiles are loaded with one dma_copy
    each run (_kv_load_runs).
    k_blocks > 1 (needs out_section, allocated for it even where grouping does not pay): k_source_tensor and k_prior
    memory is in rank blocks, see attention_cte; the
    active keys start at seqlen_k_prior_padded on the kernel's key axis.
    """
    if tp_k:
        _, seqlen_active, actual_d = k_active.shape
    else:
        _, actual_d, seqlen_active = k_active.shape
    seqlen_prior = None
    is_prefix_caching = k_prior is not None
    if is_prefix_caching:
        if tp_k:
            _, seqlen_prior, _ = k_prior.shape
        else:
            _, _, seqlen_prior = k_prior.shape
    if num_tiles > 0:  # pragma: no branch - num_tiles>=1; false arc UnboundLocalError on n
        d_tile_size, n = out[0][0].shape
        num_d_tiles = len(out[0])
    sb_p = nl.tile_size.pmax
    stride_f = _K_TILE_SIZE

    kernel_assert(n == _K_TILE_SIZE, f"expect to load in tile of size {_K_TILE_SIZE=}")
    kernel_assert(str(load_dtype) == str(out[0][0].dtype), f"load dtype mismatch ({load_dtype=}, {out[0][0].dtype=})")
    local_allocator = ModularAllocator(initial_address=sbuf_addr)
    sbuf_addr_max = sbuf_addr
    if tp_k:
        sbuf_addr_outer = local_allocator.get_current_address()
        for tile in range(num_tiles):
            # for APC we need to use either k_source_tensor or k_prior and appropriately adjust sequence length and other quantities
            k_source_tensor, seqlen, seqlen_offset, load_offset = _get_kv_tile_apc(
                is_prefix_caching=is_prefix_caching,
                k_active=k_active,
                k_prior=k_prior,
                seqlen_active=seqlen_active,
                seqlen_prior=seqlen_prior,
                seqlen_offset=sp.section_offset + tile * n,
                load_offset_active=load_offset_active,
            )

            if seqlen_offset >= seqlen:
                # since we always use section_len/512 tiles even for last section
                # we might exit early
                return sbuf_addr_max
            for d_tile in range(num_d_tiles):
                d = min(d_tile_size, actual_d - d_tile * d_tile_size)
                d_offset = d_tile * d_tile_size
                dst_buf = out[tile][d_tile]
                local_allocator.set_current_address(sbuf_addr_outer)

                use_dma_tp = load_offset is None  # cannot use dma tp when using dynamic offset
                if use_dma_tp:
                    num_p = min(seqlen - seqlen_offset, n)
                    # TODO: fix below check once proper type is available for tensor dtype
                    if str(k_source_tensor.dtype) == str(nl.bfloat16):
                        nisa.dma_transpose(
                            dst=dst_buf.ap([[n, d], [1, 1], [1, 1], [1, num_p]]),
                            src=k_source_tensor.ap(
                                [[actual_d, num_p], [1, 1], [1, 1], [1, d]],
                                offset=batch_id * seqlen * actual_d + seqlen_offset * actual_d + d_offset,
                            ),
                        )
                    else:
                        # Need a buffer with same dtype as k_source_tensor as dma_transpose requires same I/O dtype
                        buffer = local_allocator.alloc_sbuf_tensor(
                            shape=(d, n),
                            dtype=k_source_tensor.dtype,
                            align_to=32,  # align for dma transpose
                        )
                        sbuf_addr_max = max(sbuf_addr_max, local_allocator.get_current_address())
                        nisa.dma_transpose(
                            dst=buffer.ap([[n, d], [1, 1], [1, 1], [1, num_p]]),
                            src=k_source_tensor.ap(
                                [[actual_d, num_p], [1, 1], [1, 1], [1, d]],
                                offset=batch_id * seqlen * actual_d + seqlen_offset * actual_d + d_offset,
                            ),
                        )

                        nisa.tensor_copy(dst_buf[:d, :num_p], buffer[:d, :num_p])
                else:  # not use_dma_tp
                    num_pe_tps = _K_TILE_SIZE // sb_p  # number of transposes (4)
                    loaded = local_allocator.alloc_sbuf_tensor(shape=(sb_p, num_pe_tps, d), dtype=load_dtype)
                    sbuf_addr_max = max(sbuf_addr_max, local_allocator.get_current_address())
                    tp_dt = load_dtype
                    psum_buf = nl.ndarray((d, num_pe_tps, sb_p), dtype=tp_dt, buffer=nl.psum, address=(0, 0))

                    if load_offset is not None:
                        # NOTE: NKI is incapable of handling both dynamic and constant offsets in IndirectLoad, also it cannot handle
                        # dynamic offset used with more than one axis, so we must use four DMAs
                        for tp_idx in range(num_pe_tps):
                            num_p = min(seqlen - seqlen_offset - tp_idx * sb_p, sb_p)
                            if num_p > 0:
                                ind_offset = local_allocator.alloc_sbuf_tensor(shape=(1, 1), dtype=nl.uint32)
                                sbuf_addr_max = max(sbuf_addr_max, local_allocator.get_current_address())
                                nisa.tensor_scalar(
                                    ind_offset,
                                    load_offset,
                                    nl.add,
                                    seqlen_offset + tp_idx * sb_p,
                                )
                                loaded_dst_pat = loaded[0:num_p, tp_idx, 0:d]
                                k_src_pat = k_source_tensor.ap(
                                    pattern=[[actual_d, num_p], [1, d]],
                                    scalar_offset=ind_offset,
                                    offset=batch_id * seqlen * actual_d + d_offset,
                                    indirect_dim=1,
                                )
                                nisa.dma_copy(dst=loaded_dst_pat, src=k_src_pat)
                    else:  # pragma: no cover - dead: enclosing not-use_dma_tp implies load_offset is not None
                        # Use strided load to load four tiles of [128, d]
                        if seqlen_offset < seqlen:
                            # case 1: handle rectangular
                            num_inner_f = min(num_pe_tps, (seqlen - seqlen_offset) // sb_p)
                            num_p = sb_p
                            loaded_dst_pat = loaded.ap(
                                pattern=[[num_pe_tps * d, num_p], [d, num_inner_f], [1, d]],
                                offset=0,
                            )

                            k_src_pat = k_source_tensor.ap(
                                pattern=[[actual_d, num_p], [actual_d * sb_p, num_inner_f], [1, d]],
                                offset=batch_id * seqlen * actual_d + seqlen_offset * actual_d + d_offset,
                            )
                            nisa.dma_copy(dst=loaded_dst_pat, src=k_src_pat)
                            # case 2: handle last row
                            if num_inner_f < num_pe_tps and (seqlen - seqlen_offset) % sb_p != 0:
                                num_p = min(
                                    sb_p,
                                    seqlen - seqlen_offset - (seqlen - seqlen_offset) // sb_p * sb_p,
                                )
                                offset = (
                                    batch_id * seqlen * actual_d
                                    + seqlen_offset * actual_d
                                    + d_offset
                                    + num_inner_f * sb_p * actual_d
                                )
                                loaded_dst_pat = loaded.ap(
                                    pattern=[[num_pe_tps * d, num_p], [1, d]],
                                    offset=num_inner_f * d,
                                )
                                k_src_pat = k_source_tensor.ap(pattern=[[actual_d, num_p], [1, d]], offset=offset)
                                nisa.dma_copy(dst=loaded_dst_pat, src=k_src_pat)

                    if seqlen_offset < seqlen:  # pragma: no branch - early return above guarantees True
                        # Transpose loaded[128, 4, d] with four PE transposes
                        for tp_idx in range(num_pe_tps):
                            num_p = min(seqlen - seqlen_offset - tp_idx * sb_p, sb_p)
                            if num_p > 0:
                                nisa.nc_transpose(
                                    psum_buf[:d, tp_idx, :num_p],
                                    loaded[:num_p, tp_idx, :d],
                                )

                        # Copy out transposed results
                        num_f = min(seqlen - seqlen_offset, n)
                        nisa.tensor_copy(
                            dst_buf[:d, :num_f],
                            psum_buf.reshape((d, _K_TILE_SIZE))[:d, :num_f],
                        )
    elif k_blocks > 1:  # no tp k, rank-blocked K memory
        kernel_assert(
            out_section is not None and load_offset_active is None,
            f"k_blocks={k_blocks} needs the section's K tiles in one tensor and static offsets, got "
            f"out_section={out_section is not None}, runtime offset={load_offset_active is not None}",
        )
        cols = int(out_section.shape[1])  # elements per partition of the whole section tensor
        segments = [(k_active, seqlen_active, seqlen_k_prior_padded if is_prefix_caching else 0)]
        if is_prefix_caching:
            segments.insert(0, (k_prior, seqlen_prior, 0))
        for k_source_tensor, seqlen, seg_start in segments:
            block_len = seqlen // k_blocks
            block_stride = k_source_tensor.shape[0] * actual_d * block_len  # elements of one memory block
            for block, num_blocks, key, length, column in _k_blocks_pieces(
                seg_start=seg_start,
                seg_len=seqlen,
                k_blocks=k_blocks,
                sec_start=sp.section_offset,
                sec_len=num_tiles * n,
            ):
                src_offset = block * block_stride + batch_id * actual_d * block_len + key
                if num_blocks == 1:
                    dst = out_section.ap(pattern=[[cols, actual_d], [1, length]], offset=column)
                    src = k_source_tensor.ap(pattern=[[block_len, actual_d], [1, length]], offset=src_offset)
                else:
                    dst = out_section.ap(
                        pattern=[[cols, actual_d], [block_len, num_blocks], [1, length]], offset=column
                    )
                    src = k_source_tensor.ap(
                        pattern=[[block_len, actual_d], [block_stride, num_blocks], [1, length]], offset=src_offset
                    )
                nisa.dma_copy(dst=dst, src=src)
    elif out_section is not None:  # no tp k, grouped loads
        kernel_assert(
            num_d_tiles == 1 and load_offset_active is None,
            f"grouped K loads need one d tile and static offsets, got {num_d_tiles=}, "
            f"runtime offset={load_offset_active is not None}",
        )
        cols = int(out_section.shape[1])  # elements per partition of the whole section tensor
        tiles = []
        for tile in range(num_tiles):
            # False / True in place of the tensors: the first result says whether the tile is the prior's
            is_prior, seqlen, seqlen_offset, _ = _get_kv_tile_apc(
                is_prefix_caching=is_prefix_caching,
                k_active=False,
                k_prior=True,
                seqlen_active=seqlen_active,
                seqlen_prior=seqlen_prior,
                seqlen_offset=sp.section_offset + tile * n,
                load_offset_active=load_offset_active,
            )
            num_f = min(seqlen - seqlen_offset, n)
            tiles.append((is_prior, seqlen_offset, num_f, n) if num_f > 0 else None)
        for run in _kv_load_runs(tiles, _K_LOAD_GROUP_TILES):
            is_prior, seqlen_offset, _, _ = tiles[run[0]]
            k_source_tensor = k_prior if is_prior else k_active
            seqlen = k_source_tensor.shape[2]
            width = sum(tiles[tile][2] for tile in run)
            nisa.dma_copy(
                dst=out_section.ap(pattern=[[cols, actual_d], [1, width]], offset=run[0] * n),
                src=k_source_tensor.ap(
                    pattern=[[seqlen, actual_d], [1, width]],
                    offset=batch_id * actual_d * seqlen + seqlen_offset,
                ),
            )
    else:  # no tp k
        for tile in range(num_tiles):
            # for APC we need to use either k_source_tensor or k_prior and appropriately adjust sequence length and other quantities
            k_source_tensor, seqlen, seqlen_offset, load_offset = _get_kv_tile_apc(
                is_prefix_caching=is_prefix_caching,
                k_active=k_active,
                k_prior=k_prior,
                seqlen_active=seqlen_active,
                seqlen_prior=seqlen_prior,
                seqlen_offset=sp.section_offset + tile * n,
                load_offset_active=load_offset_active,
            )

            num_f = min(seqlen - seqlen_offset, n)
            for d_tile in range(num_d_tiles):
                d = min(d_tile_size, actual_d - d_tile * d_tile_size)
                d_offset = d_tile * d_tile_size
                dst_buf = out[tile][d_tile]
                if num_f > 0:
                    if load_offset is not None:
                        # NOTE: NKI is incapable of handling both dynamic and constant offsets in IndirectLoad
                        ind_offset = local_allocator.alloc_sbuf_tensor(shape=(1, 1), dtype=nl.uint32)
                        sbuf_addr_max = max(sbuf_addr_max, local_allocator.get_current_address())
                        nisa.tensor_scalar(ind_offset, load_offset, nl.add, seqlen_offset)

                        out_dst_pat = dst_buf.ap(pattern=[[stride_f, d], [1, num_f]], offset=0)
                        k_src_pat = k_source_tensor.ap(
                            pattern=[[seqlen, d], [1, num_f]],
                            scalar_offset=ind_offset,
                            offset=batch_id * actual_d * seqlen + d_offset * seqlen,
                            indirect_dim=2,
                        )
                        nisa.dma_copy(dst=out_dst_pat, src=k_src_pat)
                    else:
                        out_dst_pat = dst_buf.ap(pattern=[[stride_f, d], [1, num_f]], offset=0)
                        k_src_pat = k_source_tensor[
                            batch_id,
                            d_offset : d_offset + d,
                            seqlen_offset : seqlen_offset + num_f,
                        ]

                        nisa.dma_copy(dst=out_dst_pat, src=k_src_pat)

    return sbuf_addr_max


def _load_v_tile(
    v_active: nl.NkiTensor,
    v_prior: nl.NkiTensor | None,
    out: list[list[nl.NkiTensor]],
    batch_id: int,
    sp: SectionParams,
    load_dtype: nl.DType,
    num_tiles: int,
    sbuf_addr: int,
    load_offset_active: nl.NkiTensor | None = None,
    out_section: nl.NkiTensor | None = None,
    token_major: bool = False,
) -> int:
    """Load V tiles from HBM to SBUF in _V_TILE_SIZE (128)-element chunks, handling prefix caching.

    - v of shape (bs, seqlen, d); with token_major its memory is [seqlen, bs, d] (v_token_major).
    - out[i] has shape (_V_TILE_SIZE, d) where i = 0..num_v_tiles_per_section
    - v_prior (if passed) has shape identical to v except for the seqlen.
    - out_section (optional): the SBUF tensor holding all V tiles of the section, the tiles of out
      being views of it (_v_load_grouped); then consecutive full tiles are loaded with one dma_copy
      each run (_kv_load_runs).
    """
    local_allocator = ModularAllocator(initial_address=sbuf_addr)
    _, seqlen_active, actual_d = v_active.shape
    seqlen_prior = None
    is_prefix_caching = v_prior is not None
    if is_prefix_caching:
        _, seqlen_prior, _ = v_prior.shape
    if num_tiles > 0:  # pragma: no branch - num_v_tiles_per_section>=1; false arc IndexError
        p, d_tile_size = out[0][0].shape
        num_d_tiles = len(out[0])

    kernel_assert(str(load_dtype) == str(out[0][0].dtype), f"load dtype mismatch ({load_dtype=}, {out[0][0].dtype=})")

    # All tiles share the same dynamic base load_offset_active; hold it in ONE
    # GpSimd register instead of a per-tile scalar_offset tile (which would burn
    # one register per tile and overflow on large context-parallel shapes). The
    # compile-time per-tile seqlen_offset is folded into the DMA static offset
    # below, so this is numerically identical.
    shared_offset_reg = None
    if load_offset_active is not None:
        shared_offset_reg = nisa.register_alloc()
        nisa.register_load(shared_offset_reg, load_offset_active)

    if out_section is not None:
        kernel_assert(
            num_d_tiles == 1 and load_offset_active is None,
            f"grouped V loads need one d tile and static offsets, got {num_d_tiles=}, "
            f"runtime offset={load_offset_active is not None}",
        )
        cols = int(out_section.shape[1])  # elements per partition of the whole section tensor
        tiles = []
        for tile in range(num_tiles):
            # False / True in place of the tensors: the first result says whether the tile is the prior's
            is_prior, seqlen, seqlen_offset, _ = _get_kv_tile_apc(
                is_prefix_caching=is_prefix_caching,
                k_active=False,
                k_prior=True,
                seqlen_active=seqlen_active,
                seqlen_prior=seqlen_prior,
                seqlen_offset=sp.section_offset + p * tile,
                load_offset_active=load_offset_active,
            )
            num_p = min(seqlen - seqlen_offset, p)
            tiles.append((is_prior, seqlen_offset, num_p, p) if num_p > 0 else None)
        for run in _kv_load_runs(tiles, _V_LOAD_GROUP_TILES):
            # partition q of tile t holds key t * p + q: tile t is columns [t * d_tile_size, (t + 1) * d_tile_size)
            is_prior, seqlen_offset, num_p, _ = tiles[run[0]]
            v = v_prior if is_prior else v_active
            row, src_offset = _v_key_rows(
                v_shape=v.shape, batch_id=batch_id, seqlen_offset=seqlen_offset, token_major=token_major
            )
            if len(run) == 1:
                dst = out_section.ap(pattern=[[cols, num_p], [1, actual_d]], offset=run[0] * d_tile_size)
                src = v.ap(pattern=[[row, num_p], [1, actual_d]], offset=src_offset)
            else:
                dst = out_section.ap(
                    pattern=[[cols, p], [d_tile_size, len(run)], [1, actual_d]], offset=run[0] * d_tile_size
                )
                src = v.ap(pattern=[[row, p], [p * row, len(run)], [1, actual_d]], offset=src_offset)
            nisa.dma_copy(dst=dst, src=src)
        return local_allocator.get_current_address()

    for tile in range(num_tiles):
        v, seqlen, seqlen_offset, load_offset = _get_kv_tile_apc(
            is_prefix_caching=is_prefix_caching,
            k_active=v_active,
            k_prior=v_prior,
            seqlen_active=seqlen_active,
            seqlen_prior=seqlen_prior,
            seqlen_offset=sp.section_offset + p * tile,
            load_offset_active=load_offset_active,
        )
        num_p = min(seqlen - seqlen_offset, p)
        if num_p > 0:
            row, src_offset = _v_key_rows(
                v_shape=v.shape, batch_id=batch_id, seqlen_offset=seqlen_offset, token_major=token_major
            )
            for d_tile in range(num_d_tiles):
                d = min(d_tile_size, actual_d - d_tile * d_tile_size)
                d_offset = d_tile * d_tile_size
                out_dst_pat = out[tile][d_tile].ap(pattern=[[d_tile_size, num_p], [1, d]], offset=0)
                if load_offset is not None:
                    v_src_pat = v.ap(
                        pattern=[[row, num_p], [1, d]],
                        scalar_offset=shared_offset_reg,
                        offset=src_offset + d_offset,
                        indirect_dim=1,
                    )
                else:
                    v_src_pat = v.ap(pattern=[[row, num_p], [1, d]], offset=src_offset + d_offset)
                nisa.dma_copy(dst=out_dst_pat, src=v_src_pat)

    return local_allocator.get_current_address()


def _v_key_rows(v_shape: tuple[int, ...], batch_id: int, seqlen_offset: int, token_major: bool) -> tuple[int, int]:
    """(Elements between consecutive keys of one head, element offset of key seqlen_offset of head batch_id)
    in a V tensor of shape v_shape = (bs_kv, seqlen, d): plain memory, or token-major [seqlen, bs_kv, d]
    (v_token_major).
    """
    bs_kv, seqlen, d = v_shape
    if token_major:
        return bs_kv * d, (seqlen_offset * bs_kv + batch_id) * d
    return d, (batch_id * seqlen + seqlen_offset) * d


def _compute_section_offset_active(
    k_section_offset: int, is_prefix_caching: bool, seqlen_k_prior_padded: int | None
) -> tuple[int, bool]:
    """Compute active K offset and determine if section contains prefix data for proper masking."""
    section_contains_prefix = False
    k_section_offset_active = k_section_offset
    if is_prefix_caching:
        # in prefix caching case, for masking we fall back to causal=False case
        # unless we are in prior portion. Even for active portion, we need to
        # adjust the offset.
        if k_section_offset >= seqlen_k_prior_padded:
            k_section_offset_active = k_section_offset - seqlen_k_prior_padded
        else:
            section_contains_prefix = True
    return k_section_offset_active, section_contains_prefix


def _load_q_impl(
    group_i: int,
    ac: AttnConfig,
    atp: AttnTileParams,
    sp: SectionParams,
    bufs: AttnInternalBuffers,
    q: nl.NkiTensor,
    batch_id: int,
    sbuf_addr: int,
):
    """Load Q group from HBM to SBUF if compute is needed for this group."""
    # Only load every num_q_groups_per_load groups
    if group_i % atp.num_q_grps_per_load == 0:
        has_any_compute_pred = (
            _has_any_compute_causal(
                q_group=group_i, k_start_pos=sp.section_offset_active, ac=ac, num_groups=atp.num_q_grps_per_load
            )
            if (atp.is_causal and not sp.section_contains_prefix)
            else True
        )
        if has_any_compute_pred:
            q_seqlen_offset = group_i * _Q_GROUP_SIZE
            _load_q_tile(
                q=q,
                out=bufs.q_sb,
                tp_q=ac.tp_q,
                batch_id=batch_id,
                group_i=group_i,
                seqlen_offset=q_seqlen_offset,
                load_dtype=bufs.q_sb[0][0].dtype,
                sbuf_addr=sbuf_addr,
                groups_per_load=atp.num_q_grps_per_load,
                dge_mode=_io_dge_mode(ac, atp),
            )
            # Two scales can ride on the freshly loaded Q, both as multiplies along the
            # partition dim of q_sb (d_tile_size, 128*groups_per_load):
            #   k_scale_sb -- delayed fp8 K dequant, a (pmax, 1) per-d factor, applied here
            #                 instead of to every K tile.
            #   q_prescale -- the softmax scale, moved off the MM1 evict for the range_select
            #                 masking paths (see _compute_tile_parameters).
            # tensor_scalar evaluates (data op0 operand0) op1 operand1, so when both are live
            # they cost one instruction, not two. Scaling Q is correct exactly once per load
            # because _load_q_tile always refetches from HBM.
            if bufs.k_scale_sb is not None or ac.q_prescale != 1.0:
                num_f = min(ac.seqlen_q - q_seqlen_offset, _Q_GROUP_SIZE * atp.num_q_grps_per_load)
                for d_tile in range(atp.num_d_tiles):
                    d = min(atp.d_tile_size_par_dim, ac.d - d_tile * atp.d_tile_size_par_dim)
                    q_tile = bufs.q_sb[group_i // atp.num_q_grps_per_load][d_tile][:d, :num_f]
                    if bufs.k_scale_sb is None:
                        nisa.tensor_scalar(dst=q_tile, data=q_tile, op0=nl.multiply, operand0=ac.q_prescale)
                    else:
                        nisa.tensor_scalar(
                            dst=q_tile,
                            data=q_tile,
                            op0=nl.multiply,
                            operand0=bufs.k_scale_sb[:d, :],
                            op1=nl.multiply,
                            operand1=ac.q_prescale,
                        )


def _qk_and_max_impl(
    group_i: int,
    ac: AttnConfig,
    atp: AttnTileParams,
    sp: SectionParams,
    bufs: AttnInternalBuffers,
    batch_id: int = 0,
):
    """Compute QK^T matmul (MM1) and find row-wise maximum for this Q group.
    Also apply masking and position bias if relevant.
    """
    has_any_compute_pred = (
        _has_any_compute_causal(q_group=group_i, k_start_pos=sp.section_offset_active, ac=ac)
        if (atp.is_causal and not sp.section_contains_prefix)
        else True
    )
    if has_any_compute_pred:
        nisa.memset(
            bufs.mm1_partial_max[group_i % _MM1_PARTIAL_MAX_STAGES][:, : atp.num_k_tiles_per_section],
            value=_FLOAT32_MIN,
        )

        for large_tile_idx in range(atp.num_large_tiles_per_section):
            _qk_and_max_large_tile_impl(
                qkmax_group=group_i, large_tile_idx=large_tile_idx, ac=ac, atp=atp, sp=sp, bufs=bufs, batch_id=batch_id
            )


def _update_max_impl(
    group_i: int,
    ac: AttnConfig,
    atp: AttnTileParams,
    sp: SectionParams,
    bufs: AttnInternalBuffers,
    sink: nl.NkiTensor | None,
):
    """Update running maximum across sections and compute flash attention correction factor."""
    has_any_compute_pred = (
        _has_any_compute_causal(q_group=group_i, k_start_pos=sp.section_offset_active, ac=ac)
        if (atp.is_causal and not sp.section_contains_prefix)
        else True
    )
    if not has_any_compute_pred:
        return

    # Step 1: Compute section max. The sink lives permanently in the last column of
    # mm1_partial_max (see _allocate_attention_buffers), so it needs no per-section copy.
    #
    # On the first section mm1_section_max and mm1_running_max hold the same value, so reduce
    # straight into the running max and skip a GpSimd copy between this reduce and the exp that
    # consumes the max. Only section_idx > 0 needs the two kept apart, because there the section
    # max is combined with the surviving running max.
    reduce_into_running = sp.section_idx == 0 or atp.num_sections == 1
    nisa.tensor_reduce(
        bufs.mm1_running_max[:, group_i] if reduce_into_running else bufs.mm1_section_max[group_i][:, 0],
        nl.maximum,
        bufs.mm1_partial_max[group_i % _MM1_PARTIAL_MAX_STAGES],
        1,
        negate=True,
    )

    # Step 2: compute and store running max, and flash attention correction factor
    if atp.num_sections != 1:
        if sp.section_idx == 0:
            nisa.memset(bufs.flash_attn_correction_factor[group_i][...], value=0.0)
        if sp.section_idx > 0:
            nisa.activation(
                bufs.prev_mm1_running_max[group_i][...],
                nl.copy,
                bufs.mm1_running_max[:, group_i],
                scale=-1.0,
                bias=bufs.zero_bias_tensor,
            )
            nisa.tensor_tensor(
                bufs.mm1_running_max[:, group_i],
                bufs.mm1_running_max[:, group_i],
                bufs.mm1_section_max[group_i],
                op=nl.minimum,
            )
            nisa.activation(
                bufs.flash_attn_correction_factor[group_i][:, 0],
                nl.exp,
                bufs.prev_mm1_running_max[group_i],
                bias=bufs.mm1_running_max[:, group_i],
                scale=1.0,
            )


@dataclass
class KTileInfo(nl.NKIObject):
    """Trace-time classification + position for one K tile (shared by the QK and exp passes)."""

    is_prior: bool  # tile lies in the prior-KV region (vs active)
    seqlen_k: int  # region length (prior or active)
    k_start_pos: int  # region-local start of the tile
    unmasked: bool  # tile has unmasked, in-range keys
    num_valid_k: int = 0  # valid keys from the tile start to the region end

    def __post_init__(self):
        # Field, not @property: NKI eager/nki_hop lowering does not fold property getters.
        self.num_valid_k = self.seqlen_k - self.k_start_pos


def _classify_and_mask_tile(group: int, seqlen_offset: int, tile_size: int, ac: AttnConfig, atp: AttnTileParams):
    """Classify a K tile as prior / active and decide whether it has unmasked, in-range keys.

    Shared core of ``_k_tile_selection`` and ``_exp_tile_selection``. Resolves the tile against the
    [prior | active] layout via ``_get_kv_tile_apc``, then applies the causal / SWA masks and the
    key-range bound. Returns a ``KTileInfo`` (is_prior, seqlen_k, k_start_pos, unmasked, plus a
    ``num_valid_k`` property): seqlen_k and k_start_pos are the tile's region length and region-local
    start; unmasked is False when the tile is fully masked (causal / SWA) or starts past the region end.

    Args:
        group: Q-group index.
        seqlen_offset: absolute start position of the tile in the [prior | active] KV layout.
        tile_size: tile width in keys (used for the SWA window check).
        ac (AttnConfig): attention config.
        atp (AttnTileParams): derived tiling params.
    """
    is_prior, seqlen_k, k_start_pos, _ = _get_kv_tile_apc(
        is_prefix_caching=ac.is_prefix_caching,
        k_active=False,
        k_prior=True,
        seqlen_active=atp.seqlen_k_active_updated,
        seqlen_prior=ac.seqlen_k_prior,
        seqlen_offset=seqlen_offset,
        load_offset_active=None,
    )
    # Causal/SWA visibility: prior tiles and non-causal configs see all keys; a causal active tile
    # must clear the causal diagonal (and the sliding window too when SWA is enabled).
    if is_prior or not atp.is_causal:
        unmasked = True
    else:
        unmasked = _has_any_compute_causal(q_group=group, k_start_pos=k_start_pos, ac=ac)
        if ac.use_swa:
            unmasked = unmasked and _has_any_compute_swa(
                q_group=group, k_start_pos=k_start_pos, k_tile_size=tile_size, ac=ac
            )
    # Also require the tile to start within its region (else k_start is past the region end -> no keys).
    unmasked = unmasked and (k_start_pos < seqlen_k)
    if unmasked and not is_prior and _kvp_tile_fully_masked(q_group=group, k_start_pos=k_start_pos, ac=ac):
        unmasked = False
    tile_info = KTileInfo(is_prior, seqlen_k, k_start_pos, unmasked)

    # On the causal diagonal, stop at the last visible key instead of running the whole
    # tile and masking the tail away. num_valid_k was purely region-based, so the diagonal tile
    # always ran all _K_TILE_SIZE keys; causality only reached the `unmasked` flag above. Every
    # consumer already sizes itself off num_valid_k -- MM1's nc_matmul free dim, the mask
    # writes, the row-max evict, the exp, and the dma_transpose's num_f_outer/num_f_inner
    # split -- so capping it here removes the work outright. MM2 already skipped these
    # sub-tiles (it sits at the exact causal ideal), which is why the two passes disagreed.
    # Bit-exact: the dropped keys are fully masked, so they contribute exp() == 0 to the
    # softmax sum and can never win the running max.
    #
    # Plain causal only. Round-robin KV has non-monotonic tile positions; SWA also bounds the
    # tile from below, so a top bound alone does not describe its valid range; and
    # cp_strided_q_slicing scales max_q by global_cp_deg, which would stop the cap being a
    # multiple of _Q_GROUP_SIZE -- that 128-multiple is what keeps num_f_inner == 0 downstream.
    if (
        unmasked
        and not is_prior
        and atp.is_causal
        and ac.kvp_group_size == 0
        and not ac.use_swa
        and not ac.cp_strided_q_slicing
    ):
        # Mirrors _has_any_compute_causal's max_q_in_group, as a count rather than an index.
        causal_valid_k = group * _Q_GROUP_SIZE + _Q_GROUP_SIZE - k_start_pos
        if causal_valid_k < tile_info.num_valid_k:
            tile_info.num_valid_k = causal_valid_k
    return tile_info


def _exp_tile_selection(
    group_i: int, large_tile_idx: int, exp_tile_idx: int, ac: AttnConfig, atp: AttnTileParams, sp: SectionParams
):
    """Decide whether one exp tile is processed, and how many valid keys it has.

    Delegates classification + masking to ``_classify_and_mask_tile`` (shared with
    ``_k_tile_selection``); the exp path needs only should_process_tile and the valid-key count.

    Returns (should_process_tile, num_valid_k_remaining):
      - should_process_tile: False when the tile is fully masked (causal / SWA) or out of range
        (tile start past the region end), True otherwise.
      - num_valid_k_remaining: seqlen_k - k_start_pos, the count of valid keys in the tile's region
        from the tile start to the region end. The caller caps it to the exp tile width for num_f.

    Args:
        group_i: Q-group index (which 128-query group).
        large_tile_idx: index of the large tile within the section.
        exp_tile_idx: index of the exp (512-key) tile within the large tile.
        ac (AttnConfig): attention config (prefix caching, causal, SWA, prior K length).
        atp (AttnTileParams): derived tiling params (is_causal, active-K length, exp tile size).
        sp (SectionParams): current section; provides section_offset for absolute positioning.
    """
    seqlen_offset = sp.section_offset + large_tile_idx * _LARGE_TILE_SIZE + exp_tile_idx * atp.exp_inst_elems
    tile_info = _classify_and_mask_tile(
        group=group_i, seqlen_offset=seqlen_offset, tile_size=atp.exp_inst_elems, ac=ac, atp=atp
    )
    exp_tile_idx_in_section = large_tile_idx * atp.num_exp_insts_per_large_tile + exp_tile_idx
    in_section = exp_tile_idx_in_section < atp.num_k_tiles_per_section
    return in_section and tile_info.unmasked, tile_info.num_valid_k


def _exp_impl(
    group_i: int,
    ac: AttnConfig,
    atp: AttnTileParams,
    sp: SectionParams,
    bufs: AttnInternalBuffers,
    sink: nl.NkiTensor | None,
):
    """Compute exp(QK - row max) for one Q group for one k-v section, accumulate the softmax row-sum, and
    transpose the result for MM2 (the PV matmul). Skips fully-masked Q groups; folds in the
    attention sink when present.

    Args:
        group_i: Q-group index (which 128-query block to process).
        ac (AttnConfig): attention config  (shapes, mask modes, scale ...)
        atp (AttnTileParams): derived tiling/sizing parameters (number Q groups , num tiles ...).
        sp (SectionParams): current flash-attention section and its offsets.
        bufs (AttnInternalBuffers): SBUF and PSUM working buffers; reads mm1_masked and
            mm1_running_max, writes exp_sb / exp_tp_sb / exp_partial_sum.
        sink: optional attention-sink logit to include in the softmax, or None.
    """
    has_any_compute_pred = (
        _has_any_compute_causal(q_group=group_i, k_start_pos=sp.section_offset_active, ac=ac)
        if (atp.is_causal and not sp.section_contains_prefix)
        else True
    )
    if not has_any_compute_pred:
        return

    q_seqlen_offset = group_i * atp.sb_p
    num_p = min(ac.seqlen_q - q_seqlen_offset, _Q_GROUP_SIZE)
    nisa.memset(bufs.exp_partial_sum[group_i][...], value=0.0, engine=nisa.gpsimd_engine)

    # Exp tiles must stay the width of the K tiles the masking wrote; prefix caching assumes this too.
    kernel_assert(
        atp.exp_inst_elems == _K_TILE_SIZE,
        f"exp tile size must match the K tile size, got {atp.exp_inst_elems=}, {_K_TILE_SIZE=}",
    )

    # trn3 B1 has the Vector-Engine nisa.exponential, which subtracts max_value directly, whereas
    # nisa.activation on the Scalar Engine adds a bias. mm1_running_max is stored pre-negated
    # (mm1_section_max is reduced with negate=True), so the Scalar path uses it as-is and the Vector
    # path needs it flipped back to a true max. Hoisted out of the tile loop: it is per Q group.
    # The matching Scalar-Engine row-max evict in _qk_and_max_large_tile_impl is gated off
    # (use_scalar_row_max is False), so only the Vector exp side is live.
    use_vector_exp = bufs.mm1_running_max_pos is not None
    if use_vector_exp:
        # Per Q group, not per tile: mm1_running_max[:, group_i] is settled before this group's exp runs.
        exp_max_tile = bufs.mm1_running_max_pos[:num_p, group_i : group_i + 1]
        nisa.tensor_scalar(
            exp_max_tile,
            bufs.mm1_running_max[:num_p, group_i : group_i + 1],
            op0=nl.multiply,
            operand0=-1.0,
        )

    # Precompute each exp tile's selection once (shared by the loop below) and chain the fused
    # sum: reset on the first executed tile, accumulate on the rest, single read-out on the last.
    exp_selections = []
    exp_first_tile = None
    exp_last_tile = None
    for large_tile_idx in range(atp.num_large_tiles_per_section):
        for exp_tile_idx in range(atp.num_exp_insts_per_large_tile):
            should_process_tile, num_valid_k_remaining = _exp_tile_selection(
                group_i=group_i, large_tile_idx=large_tile_idx, exp_tile_idx=exp_tile_idx, ac=ac, atp=atp, sp=sp
            )
            exp_selections.append((should_process_tile, num_valid_k_remaining))
            if should_process_tile:
                current_exp_tile = (large_tile_idx, exp_tile_idx)
                exp_first_tile = exp_first_tile or current_exp_tile
                exp_last_tile = current_exp_tile

    # nisa.exponential only reaches the 2x/4x modes its fused accumulator requires on an even
    # element count, and the Vector and Scalar accumulators are distinct hardware, so the chain
    # cannot switch engines partway: one odd tile sends this whole group to the Scalar fallback.
    if use_vector_exp and any(
        min(num_valid_k, atp.exp_inst_elems) % 2 for selected, num_valid_k in exp_selections if selected
    ):
        use_vector_exp = False

    for large_tile_idx in range(atp.num_large_tiles_per_section):
        for exp_tile_idx in range(atp.num_exp_insts_per_large_tile):
            should_process_tile, num_valid_k_remaining = exp_selections[
                large_tile_idx * atp.num_exp_insts_per_large_tile + exp_tile_idx
            ]

            if not should_process_tile:
                continue
            num_f = min(num_valid_k_remaining, atp.exp_inst_elems)
            # Step 1: Compute exponential — chained Scalar-engine sum (reset on the first executed
            # tile, accumulate on the rest, single read-out on the last).
            is_first_exp = (large_tile_idx, exp_tile_idx) == exp_first_tile
            is_last_exp = (large_tile_idx, exp_tile_idx) == exp_last_tile
            exp_reduce_res = (
                bufs.exp_partial_sum[group_i][
                    :num_p,
                    large_tile_idx * atp.num_exp_insts_per_large_tile + exp_tile_idx,
                ]
                if is_last_exp
                else None
            )
            exp_reduce_cmd = nisa.reduce_cmd.reset_reduce if is_first_exp else nisa.reduce_cmd.reduce
            if use_vector_exp:
                nisa.exponential(
                    dst=bufs.exp_sb[group_i][large_tile_idx][:num_p, nl.ds(exp_tile_idx * atp.exp_inst_elems, num_f)],
                    src=bufs.mm1_masked[group_i][large_tile_idx][
                        :num_p, nl.ds(exp_tile_idx * atp.exp_inst_elems, num_f)
                    ],
                    max_value=exp_max_tile,
                    reduce_res=exp_reduce_res,
                    reduce_cmd=exp_reduce_cmd,
                )
            else:
                nisa.activation(
                    bufs.exp_sb[group_i][large_tile_idx][:num_p, nl.ds(exp_tile_idx * atp.exp_inst_elems, num_f)],
                    op=nl.exp,
                    data=bufs.mm1_masked[group_i][large_tile_idx][
                        :num_p, nl.ds(exp_tile_idx * atp.exp_inst_elems, num_f)
                    ],
                    reduce_op=nl.add,
                    reduce_cmd=exp_reduce_cmd,
                    reduce_res=exp_reduce_res,
                    bias=bufs.mm1_running_max[:num_p, group_i],
                )

            # Step 2: Perform DMA transpose
            num_f_outer, num_f_inner = divmod(num_f, atp.sb_p)
            # split dma_transpose into two parts to satisfy API since we have both Q and K sequence masking
            # Focusing on exp_tp_sb which is arranged as [128, 4, 128] where each of the 4 [128, 128] blocks
            # share the same Q seqlen (on free dim) and cover 4 tiles of K seqlen (partition dim)
            # First region, we have num_f_outer [128, 128] blocks each having full partition dim (K) and each
            # accessing num_p (<128) on the free dim (Q).
            # Second region, we handle the remaining K (num_f_inner) - here we have the (num_f_outer+1)th [128,128]
            # block being utilized with num_f_inner access on partition dim and num_p on the free dim.

            # Example: num_f_outer = 3, num_f_inner = 33, num_p = 100
            # Region 1: AP: [[512, 128], [128, 3], [1, 100]] => a, b, c = np.mgrid[0:128, 0:3, 0:100]
            # Region 2: AP: [[512, 33], [128, 1], [1, 100]]  => a, b, c = np.mgrid[0:33, 0:1, 0:100] with offset 128 * 3

            # NOTE: we add the [1,1] because we need 4 dims for dma_transpose

            # Case 1: handle 0:128x
            if num_f_outer >= 1:
                nisa.dma_transpose(
                    dst=bufs.exp_tp_sb[group_i][large_tile_idx][exp_tile_idx].ap(
                        [
                            [atp.mm2_grp_sz, atp.sb_p],
                            [1, 1],
                            [atp.sb_p, num_f_outer],
                            [1, num_p],
                        ]
                    ),
                    src=bufs.exp_sb[group_i][large_tile_idx].ap(
                        [
                            [_LARGE_TILE_SIZE, num_p],
                            [1, 1],
                            [atp.sb_p, num_f_outer],
                            [1, atp.sb_p],
                        ],
                        offset=exp_tile_idx * atp.mm2_grp_sz,
                    ),
                )

            # Case 2: handle num_f - 128x
            if num_f_inner > 0:
                nisa.dma_transpose(
                    dst=bufs.exp_tp_sb[group_i][large_tile_idx][exp_tile_idx].ap(
                        [
                            [atp.mm2_grp_sz, num_f_inner],
                            [1, 1],
                            [atp.sb_p, 1],
                            [1, num_p],
                        ],
                        offset=num_f_outer * atp.sb_p,
                    ),
                    src=bufs.exp_sb[group_i][large_tile_idx].ap(
                        [
                            [_LARGE_TILE_SIZE, num_p],
                            [1, 1],
                            [atp.sb_p, 1],
                            [1, num_f_inner],
                        ],
                        offset=exp_tile_idx * atp.mm2_grp_sz + num_f_outer * atp.sb_p,
                    ),
                )

    # If there is sink, subtract max from it, then take its exp, then append it to sums
    if (sink is not None) and (sp.section_idx == 0):
        frs_sink_idx = bufs.exp_partial_sum[group_i].shape[-1] - 1
        nisa.activation(
            bufs.exp_partial_sum[group_i][:, frs_sink_idx],
            op=nl.exp,
            data=bufs.sink_sb,
            bias=bufs.mm1_running_max[:, group_i],
        )


def _pv_impl(
    group_i: int,
    ac: AttnConfig,
    atp: AttnTileParams,
    sp: SectionParams,
    bufs: AttnInternalBuffers,
):
    """Compute score@value matmul (P@V, MM2) for this Q group."""
    has_any_compute_pred = (
        _has_any_compute_causal(q_group=group_i, k_start_pos=sp.section_offset_active, ac=ac)
        if (atp.is_causal and not sp.section_contains_prefix)
        else True
    )
    if has_any_compute_pred:
        for _d_tile in range(atp.num_d_tiles_v if ac.tp_out else atp.num_d_tiles_free_dim):
            nisa.memset(bufs.mm2_sb[group_i][_d_tile][...], value=0.0)

        for large_tile_idx in range(atp.num_large_tiles_per_section):
            _pv_large_tile_impl(pv_group=group_i, large_tile_idx=large_tile_idx, ac=ac, atp=atp, sp=sp, bufs=bufs)


def _fused_qkmax_and_pv_impl(
    group_i: int,
    ac: AttnConfig,
    atp: AttnTileParams,
    sp: SectionParams,
    bufs: AttnInternalBuffers,
    batch_id: int = 0,
):
    """Fused implementation computing QK+max for group i+2 while computing PV for group i (software pipelining)."""
    qkmax_group = group_i + 2

    has_any_compute_pred_pv = (
        _has_any_compute_causal(q_group=group_i, k_start_pos=sp.section_offset_active, ac=ac)
        if (atp.is_causal and not sp.section_contains_prefix)
        else True
    )
    has_any_compute_pred_qkmax = (
        _has_any_compute_causal(q_group=qkmax_group, k_start_pos=sp.section_offset_active, ac=ac)
        if (atp.is_causal and not sp.section_contains_prefix)
        else True
    )
    nisa.memset(
        bufs.mm1_partial_max[qkmax_group % _MM1_PARTIAL_MAX_STAGES][:, : atp.num_k_tiles_per_section],
        value=_FLOAT32_MIN,
        engine=nisa.gpsimd_engine,
    )

    for large_tile_idx in range(atp.num_large_tiles_per_section):
        if has_any_compute_pred_pv:
            _pv_large_tile_impl(pv_group=group_i, large_tile_idx=large_tile_idx, ac=ac, atp=atp, sp=sp, bufs=bufs)

        if has_any_compute_pred_qkmax:
            _qk_and_max_large_tile_impl(
                qkmax_group=qkmax_group,
                large_tile_idx=large_tile_idx,
                ac=ac,
                atp=atp,
                sp=sp,
                bufs=bufs,
                batch_id=batch_id,
            )


def _write_back_impl(
    group_i: int,
    ac: AttnConfig,
    atp: AttnTileParams,
    sp: SectionParams,
    bufs: AttnInternalBuffers,
    o: nl.NkiTensor,
    batch_id: int,
):
    """Finalize output using flash attention: accumulate across sections, apply softmax normalization, write to HBM."""
    has_any_compute_pred = (
        _has_any_compute_causal(q_group=group_i, k_start_pos=sp.section_offset_active, ac=ac)
        if (atp.is_causal and not sp.section_contains_prefix)
        else True
    )
    # if we have compute for this section but not the next section,
    # then this is the last section to have compute, and we need to
    # execute the final section logic to write final results
    next_has_compute_pred = (
        _has_any_compute_causal(q_group=group_i, k_start_pos=sp.next_section_offset_active, ac=ac)
        if (atp.is_causal and not sp.next_section_contains_prefix)
        else True
    )
    is_last_section_with_compute = has_any_compute_pred and (not next_has_compute_pred)

    if not has_any_compute_pred:
        return

    # Step 1: Compute/update exp-sum and its reciprocal
    q_seqlen_offset = group_i * atp.sb_p
    # Same aliasing as the running max above: on the first section exp_section_sum and
    # exp_running_sum hold the same value, so reduce straight into the running sum and skip the
    # GpSimd copy. Only section_idx > 0 needs them apart, where the section
    # sum is folded into the running sum through the flash correction factor.
    reduce_into_running = sp.section_idx == 0 or atp.num_sections == 1
    nisa.tensor_reduce(
        bufs.exp_running_sum[:, group_i] if reduce_into_running else bufs.exp_section_sum[group_i][...],
        nl.add,
        bufs.exp_partial_sum[group_i],
        axis=1,
    )
    if atp.num_sections != 1:
        if sp.section_idx > 0:
            nisa.tensor_copy(
                bufs.prev_exp_running_sum[group_i][...],
                bufs.exp_running_sum[:, group_i],
            )
            nisa.tensor_scalar(
                bufs.exp_running_sum[:, group_i],
                bufs.prev_exp_running_sum[group_i][:, 0],
                nl.multiply,
                bufs.flash_attn_correction_factor[group_i],
                op1=nl.add,
                operand1=bufs.exp_section_sum[group_i],
            )
        if not ac.skip_output_normalization:
            if (sp.section_idx == atp.num_sections - 1) or is_last_section_with_compute:
                nisa.reciprocal(
                    bufs.exp_sum_reciprocal[:, group_i],
                    bufs.exp_running_sum[:, group_i],
                )
    else:
        # Single section: the reduce above already landed in exp_running_sum.
        if not ac.skip_output_normalization:
            nisa.reciprocal(bufs.exp_sum_reciprocal[:, group_i], bufs.exp_running_sum[:, group_i])

    num_p = min(ac.seqlen_q - q_seqlen_offset, _Q_GROUP_SIZE)
    num_f = min(ac.seqlen_q - q_seqlen_offset, _Q_GROUP_SIZE)

    """
    Step 2:
    - if first section:
      - if last section with compute:
        - write to HBM after scaling by reciprocal
      - else:
        - write to HBM
    - else:
      - Load previous output and apply flash attention correction and accumulate
      - if last section with compute:
        - write to HBM after scaling by reciprocal
      - write to HBM
    """
    num_d_tiles_iter = atp.num_d_tiles_v if ac.tp_out else atp.num_d_tiles_free_dim
    d_tile_size = atp.d_tile_size_par_dim_v if ac.tp_out else atp.d_tile_size_free_dim
    if bufs.o_acc_sb is not None:
        kernel_assert(not ac.tp_out, "o_acc_sb needs tp_out=False")
        if sp.section_idx > 0:
            for d_tile in range(num_d_tiles_iter):
                d = min(d_tile_size, ac.d_v - d_tile * d_tile_size)
                acc = bufs.o_acc_sb[group_i][d_tile][:num_p, :d]
                nisa.scalar_tensor_tensor(
                    acc,
                    data=acc,
                    op0=nl.multiply,
                    operand0=bufs.flash_attn_correction_factor[group_i][:num_p, 0],
                    op1=nl.add,
                    operand1=bufs.mm2_sb[group_i][d_tile][:num_p, :d],
                )
        return
    # Where the running output waits between sections: the float32 spill if there is one, else o.
    # Only the last section with compute writes o.
    spill = bufs.o_spill if bufs.o_spill is not None else o
    if atp.num_sections != 1:
        if sp.section_idx == 0:
            if is_last_section_with_compute:
                if ac.skip_output_normalization:
                    _write_back_o_impl(
                        src_bufs=bufs.mm2_sb[group_i],
                        group_i=group_i,
                        ac=ac,
                        atp=atp,
                        o=o,
                        batch_id=batch_id,
                        num_p=num_p,
                        num_f=num_f,
                    )
                else:
                    _scale_reciprocal_write_back_impl(
                        src_bufs=bufs.mm2_sb[group_i],
                        group_i=group_i,
                        ac=ac,
                        atp=atp,
                        bufs=bufs,
                        o=o,
                        batch_id=batch_id,
                        num_p=num_p,
                        num_f=num_f,
                    )
            else:
                _write_back_o_impl(
                    src_bufs=bufs.mm2_sb[group_i],
                    group_i=group_i,
                    ac=ac,
                    atp=atp,
                    o=spill,
                    batch_id=batch_id,
                    num_p=num_p,
                    num_f=num_f,
                )

        if sp.section_idx > 0:
            # Load previous output, scale by flash_attn_correction_factor and accumulate
            for d_tile in range(num_d_tiles_iter):
                d = min(d_tile_size, ac.d_v - d_tile * d_tile_size)
                d_offset = d_tile * d_tile_size
                if ac.tp_out:
                    prev_dst_pat = bufs.mm2_prev_output[group_i][d_tile].ap(
                        pattern=[[atp.sb_p, d], [1, num_f]], offset=0
                    )
                    o_src_pat = spill.ap(
                        pattern=[[ac.seqlen_q, d], [1, num_f]],
                        offset=batch_id * ac.d_v * ac.seqlen_q + d_offset * ac.seqlen_q + group_i * atp.sb_p,
                    )
                    nisa.dma_copy(dst=prev_dst_pat, src=o_src_pat)

                    nisa.nc_transpose(
                        bufs.tp_flash_attn_correction_factor_psum[group_i][d_tile].ap(
                            pattern=[[atp.sb_p, d], [1, atp.sb_p]], offset=0
                        ),
                        bufs.flash_attn_correction_factor[group_i][0 : atp.sb_p, 0:1].broadcast(dim=1, size=d),
                    )
                    nisa.tensor_copy(
                        bufs.tp_flash_attn_correction_factor_sb[group_i][d_tile][:d, :num_f],
                        bufs.tp_flash_attn_correction_factor_psum[group_i][d_tile][:d, :num_f],
                    )
                    nisa.tensor_tensor(
                        bufs.mm2_prev_output_scaled[group_i][d_tile][:d, :num_f],
                        bufs.mm2_prev_output[group_i][d_tile][:d, :num_f],
                        bufs.tp_flash_attn_correction_factor_sb[group_i][d_tile][:d, :num_f],
                        nl.multiply,
                    )
                    nisa.tensor_tensor(
                        bufs.mm2_accum_flash_attn[group_i][d_tile][:d, :num_f],
                        bufs.mm2_prev_output_scaled[group_i][d_tile][:d, :num_f],
                        bufs.mm2_sb[group_i][d_tile][:d, :num_f],
                        nl.add,
                    )
                else:
                    prev_dst_pat = bufs.mm2_prev_output[group_i][d_tile].ap(pattern=[[d, num_p], [1, d]], offset=0)
                    o_src_pat = spill.ap(
                        pattern=[[ac.d_v, num_p], [1, d]],
                        offset=batch_id * ac.seqlen_q * ac.d_v + group_i * atp.sb_p * ac.d_v + d_offset,
                    )
                    nisa.dma_copy(dst=prev_dst_pat, src=o_src_pat)
                    nisa.scalar_tensor_tensor(
                        bufs.mm2_accum_flash_attn[group_i][d_tile][:num_p, :d],
                        data=bufs.mm2_prev_output[group_i][d_tile][:num_p, :d],
                        op0=nl.multiply,
                        operand0=bufs.flash_attn_correction_factor[group_i][:num_p, 0],
                        op1=nl.add,
                        operand1=bufs.mm2_sb[group_i][d_tile][:num_p, :d],
                    )
            if sp.section_idx == atp.num_sections - 1 or is_last_section_with_compute:
                if ac.skip_output_normalization:
                    _write_back_o_impl(
                        src_bufs=bufs.mm2_accum_flash_attn[group_i],
                        group_i=group_i,
                        ac=ac,
                        atp=atp,
                        o=o,
                        batch_id=batch_id,
                        num_p=num_p,
                        num_f=num_f,
                    )
                else:
                    _scale_reciprocal_write_back_impl(
                        src_bufs=bufs.mm2_accum_flash_attn[group_i],
                        group_i=group_i,
                        ac=ac,
                        atp=atp,
                        bufs=bufs,
                        o=o,
                        batch_id=batch_id,
                        num_p=num_p,
                        num_f=num_f,
                    )
            else:
                _write_back_o_impl(
                    src_bufs=bufs.mm2_accum_flash_attn[group_i],
                    group_i=group_i,
                    ac=ac,
                    atp=atp,
                    o=spill,
                    batch_id=batch_id,
                    num_p=num_p,
                    num_f=num_f,
                )
    else:
        if ac.skip_output_normalization:
            _write_back_o_impl(
                src_bufs=bufs.mm2_sb[group_i],
                group_i=group_i,
                ac=ac,
                atp=atp,
                o=o,
                batch_id=batch_id,
                num_p=num_p,
                num_f=num_f,
            )
        else:
            _scale_reciprocal_write_back_impl(
                src_bufs=bufs.mm2_sb[group_i],
                group_i=group_i,
                ac=ac,
                atp=atp,
                bufs=bufs,
                o=o,
                batch_id=batch_id,
                num_p=num_p,
                num_f=num_f,
            )


def _scale_reciprocal_write_back_impl(
    src_bufs: list[nl.NkiTensor],
    group_i: int,
    ac: AttnConfig,
    atp: AttnTileParams,
    bufs: AttnInternalBuffers,
    o: nl.NkiTensor,
    batch_id: int,
    num_p: int,
    num_f: int,
):
    """
    Write back o for the final section after multiplication by reciprocal. Transposes reciprocal if tp_out.
    Iterates over d-tiles internally.
    """
    num_d_tiles_iter = atp.num_d_tiles_v if ac.tp_out else atp.num_d_tiles_free_dim
    d_tile_size = atp.d_tile_size_par_dim_v if ac.tp_out else atp.d_tile_size_free_dim
    for d_tile in range(num_d_tiles_iter):
        d = min(d_tile_size, ac.d_v - d_tile * d_tile_size)
        src_buf = src_bufs[d_tile]

        if ac.tp_out:
            nisa.nc_transpose(
                bufs.tp_exp_sum_reciprocal_psum[group_i][d_tile].ap(pattern=[[atp.sb_p, d], [1, atp.sb_p]], offset=0),
                bufs.exp_sum_reciprocal.ap(pattern=[[atp.num_grps, atp.sb_p], [0, d]], offset=group_i),
            )
            nisa.tensor_copy(
                bufs.tp_exp_sum_reciprocal_sb[group_i][d_tile][:d, :num_f],
                bufs.tp_exp_sum_reciprocal_psum[group_i][d_tile][:d, :num_f],
            )
            nisa.tensor_tensor(
                bufs.mm2_final[group_i][d_tile][:d, :num_f],
                src_buf[:d, :num_f],
                bufs.tp_exp_sum_reciprocal_sb[group_i][d_tile][:d, :num_f],
                nl.multiply,
            )
        else:
            nisa.tensor_scalar(
                bufs.mm2_final[group_i][d_tile][:num_p, :d],
                src_buf[:num_p, :d],
                nl.multiply,
                bufs.exp_sum_reciprocal[:num_p, group_i],
                engine=nisa.engine.vector,
            )

    _write_back_o_impl(
        src_bufs=bufs.mm2_final[group_i],
        group_i=group_i,
        ac=ac,
        atp=atp,
        o=o,
        batch_id=batch_id,
        num_p=num_p,
        num_f=num_f,
    )


def _write_back_o_impl(
    src_bufs: list[nl.NkiTensor],
    group_i: int,
    ac: AttnConfig,
    atp: AttnTileParams,
    o: nl.NkiTensor,
    batch_id: int,
    num_p: int,
    num_f: int,
):
    """Write source buffers to output (o) with proper transpose handling, iterating over d-tiles.

    Args:
      src_bufs: List of source buffers in SBUF, one per d-tile (src_bufs[d_tile])
      group_i: Q group index
      ac: Attention configuration
      atp: Tile parameters
      o: Output tensor (HBM)
      batch_id: Batch index
      num_p: Number of partition elements (seqlen_q tile size)
      num_f: Number of free elements (seqlen_q tile size, used for tp_out=True)
    """
    num_d_tiles_iter = atp.num_d_tiles_v if ac.tp_out else atp.num_d_tiles_free_dim
    d_tile_size = atp.d_tile_size_par_dim_v if ac.tp_out else atp.d_tile_size_free_dim
    for d_tile in range(num_d_tiles_iter):
        d = min(d_tile_size, ac.d_v - d_tile * d_tile_size)
        d_offset = d_tile * d_tile_size
        src_buf = src_bufs[d_tile]

        if ac.tp_out:
            o_dst_pat = o[
                batch_id,
                d_offset : d_offset + d,
                group_i * atp.sb_p : group_i * atp.sb_p + num_f,
            ]
            src_pat = src_buf.ap(pattern=[[atp.sb_p, d], [1, num_f]], offset=0)
        else:
            o_dst_pat = o[
                batch_id,
                group_i * atp.sb_p : group_i * atp.sb_p + num_p,
                d_offset : d_offset + d,
            ]
            src_pat = src_buf.ap(pattern=[[d, num_p], [1, d]], offset=0)
        nisa.dma_copy(dst=o_dst_pat, src=src_pat, dge_mode=_io_dge_mode(ac, atp))


def _load_position_bias_tile(
    ac: AttnConfig,
    atp: AttnTileParams,
    bufs: AttnInternalBuffers,
    bias_sb_tile: nl.NkiTensor,
    batch_id: int,
    q_seqlen_offset: int,
    num_p_bias: int,
    abs_k_pos: int,
    num_f: int,
) -> bool:
    """Load a [num_p_bias, num_f] slice of the position-bias tensor from HBM to SBUF.

    The caller selects the layout via ``ac.bias_layout``:

    - ``"dense"``: simple rectangular slice
      ``position_bias[batch_id, q_seqlen_offset:+num_p_bias, abs_k_pos:+num_k_bias]``.
      When the K tile overlaps the end of the bias tensor, the trailing
      columns of ``bias_sb_tile`` are zeroed so the subsequent
      bias seed matmul doesn't pick up stale SBUF values.

    - ``"banded"``: sheared access. Columns ``[0, prior_band_width)`` hold a
      rectangular prior band (identical across Q rows); the sheared active band
      lives at ``[active_offset, active_offset + active_band_width)`` with
      ``banded[b, q, active_offset + j] == dense_active[b, q, q + j + active_origin]``.
      Because the kernel's prior range is 512-aligned, a single K tile of width
      ``_K_TILE_SIZE`` is guaranteed to sit either fully inside the prior range
      (``abs_k_pos + num_f <= seqlen_k_prior_padded``) or fully inside the
      active range (``abs_k_pos >= seqlen_k_prior_padded``). Mixed tiles are
      rejected by the upstream validation.

    Returns True if bias was loaded (the caller seeds PSUM with it and the QK
    matmul uses ``accumulate=True``). Returns False when the requested K range
    is fully outside the bias tensor (no seed needed; the QK matmul overwrites PSUM).
    """
    pb = bufs.position_bias_hbm
    if ac.bias_layout == "dense":
        seqlen_kv_bias = pb.shape[2]
        if abs_k_pos >= seqlen_kv_bias:  # pragma: no branch - dense bias width is validated to cover all keys
            return False
        num_k_bias = min(seqlen_kv_bias - abs_k_pos, num_f)
        # Zero the tail when the DMA covers fewer columns than num_f so the
        # bias seed matmul doesn't sample stale SBUF cells.
        if num_k_bias < num_f:  # pragma: no branch - dense bias width is validated to cover all keys
            nisa.memset(bias_sb_tile[:num_p_bias, num_k_bias:num_f], 0.0)
        nisa.dma_copy(
            dst=bias_sb_tile[:num_p_bias, :num_k_bias],
            src=pb[
                batch_id,
                q_seqlen_offset : q_seqlen_offset + num_p_bias,
                abs_k_pos : abs_k_pos + num_k_bias,
            ],
        )
        return True

    # Banded layout
    prior_w = ac.bias_prior_band_width
    active_offset = ac.bias_active_offset
    active_w = ac.bias_active_band_width
    active_origin = ac.bias_active_origin
    seqlen_k_prior_padded = atp.seqlen_k_prior_padded if ac.is_prefix_caching else 0

    if ac.is_prefix_caching and abs_k_pos < seqlen_k_prior_padded:
        # Prior portion: rectangular slice of columns [0, prior_w).
        # abs_k_pos is relative to the padded prior range [0, seqlen_k_prior_padded).
        if prior_w == 0 or abs_k_pos >= prior_w:
            # Prior band only covers the first prior_w columns; K tiles beyond
            # have zero bias (K tile lies on padded-but-unused prior).
            return False
        num_k_bias = min(prior_w - abs_k_pos, num_f)
        if num_k_bias < num_f:
            nisa.memset(bias_sb_tile[:num_p_bias, :num_f], 0.0)
        nisa.dma_copy(
            dst=bias_sb_tile[:num_p_bias, :num_k_bias],
            src=pb[
                batch_id,
                q_seqlen_offset : q_seqlen_offset + num_p_bias,
                abs_k_pos : abs_k_pos + num_k_bias,
            ],
        )
        return True

    # Active portion: sheared. For query row q = q_seqlen_offset + r (r in
    # [0, num_p_bias)) and column c in [0, num_f), the dense active column is
    # k_active + c, and the banded index is
    #   j_banded = active_offset + (k_active + c) - q - active_origin
    #            = (active_offset + k_active - active_origin) + c - (q_seqlen_offset + r)
    # Affine access pattern: partition stride (over r) = band_width - 1,
    # free stride (over c) = 1. Left/right zero-padding of the banded tensor
    # (enforced by upstream validation) guarantees the DMA stays in-bounds even
    # when r=0 or r=num_p_bias-1 pushes j_banded outside the active band.
    if active_w == 0:
        return False
    k_active = abs_k_pos - seqlen_k_prior_padded
    band_width = pb.shape[2]
    seqlen_q = ac.seqlen_q
    base_col = active_offset + k_active - active_origin - q_seqlen_offset
    batch_offset = batch_id * seqlen_q * band_width
    row_base_offset = q_seqlen_offset * band_width + base_col
    # num_f columns are always safe thanks to the caller's right-padding guard.
    num_k_bias = num_f
    nisa.dma_copy(
        dst=bias_sb_tile[:num_p_bias, :num_k_bias],
        src=pb.ap(
            pattern=[[band_width - 1, num_p_bias], [1, num_k_bias]],
            offset=batch_offset + row_base_offset,
        ),
    )
    return True


def _k_tile_selection(
    qkmax_group: int, large_tile_idx: int, k_tile_idx: int, ac: AttnConfig, atp: AttnTileParams, sp: SectionParams
):
    """Decide whether one K tile is processed by the QK + row-max pass, and return its position.

    Called once per K tile inside ``_qk_and_max_large_tile_impl`` (the QK+max loop): it gates whether
    that tile runs the QK^T matmul + masking + row-max reduce, and supplies the position those steps
    need. Sibling of ``_exp_tile_selection`` (the exp pass); both wrap ``_classify_and_mask_tile`` and
    add their own pass-specific processing check.

    Returns ``(tile_info, should_process)``:
      - tile_info (KTileInfo): is_prior, seqlen_k, k_start_pos (region-local) and num_valid_k, from
        ``_classify_and_mask_tile``.
      - should_process: True if the tile has work; False when it is beyond the section's K tiles,
        fully masked (causal / SWA), or out of range (Q group past seqlen_q, or k_start past region end).
    """
    q_seqlen_offset = qkmax_group * atp.sb_p
    # Resolve the tile's absolute key position: index within the large tile -> within the section ->
    # global K-tile index (context-parallel uses kv_section_idx) -> key offset.
    k_tile_idx_in_section = large_tile_idx * _NUM_K_TILES_IN_LARGE_TILE + k_tile_idx
    kv_section_idx = sp.kv_section_idx if sp.kv_section_idx is not None else sp.section_idx
    k_tile_idx_global = atp.num_k_tiles_per_section * kv_section_idx + k_tile_idx_in_section
    tile_info = _classify_and_mask_tile(
        group=qkmax_group, seqlen_offset=k_tile_idx_global * _K_TILE_SIZE, tile_size=_K_TILE_SIZE, ac=ac, atp=atp
    )
    # Process only if the tile is in-section, has unmasked keys, and the Q group is in range.
    in_section = k_tile_idx_in_section < atp.num_k_tiles_per_section
    should_process_tile = in_section and tile_info.unmasked and q_seqlen_offset < ac.seqlen_q
    return tile_info, should_process_tile


def _strided_cp_tile_fully_visible(qkmax_group: int, tile: KTileInfo, ac: AttnConfig) -> bool:
    """Whether the dynamic causal mask of strided context parallelism keeps every key of this K tile.

    With cp_strided_q_slicing, query row p of Q group qkmax_group is at global position
    (qkmax_group * _Q_GROUP_SIZE + p) * global_cp_deg + cp_offset, where cp_offset is the rank id, and the
    range_select keeps the keys 0 <= k <= that position. A tile whose last key is at or below the group's
    first position on rank 0 is visible to every row on every rank, so it needs no mask. Striped input
    (cp_offset can be -1) and contiguous slicing (ring attention passes negative offsets) keep the mask,
    and so do a sliding window (a lower bound), interleaved KV (its own masking) and prior tiles.

    Calls with two K tiles or fewer (1024 keys) keep the mask on every tile too. Only their first tile can
    be fully visible, and only to the last query groups: measured on trn2, skipping its mask moved those
    calls by -1.2% to +1.1%, slower on two of them (CP 2, 16 heads, d = 128).
    """
    if not _strided_cp(ac) or ac.cp_striped_input:
        return False
    if ac.use_swa or ac.kvp_group_size > 0 or tile.is_prior:
        return False
    if ac.seqlen_k_active <= 2 * _K_TILE_SIZE:
        return False
    last_key = tile.k_start_pos + min(tile.num_valid_k, _K_TILE_SIZE) - 1
    return last_key <= qkmax_group * _Q_GROUP_SIZE * ac.global_cp_deg


def _k_tile_mask_branch(qkmax_group: int, tile: KTileInfo, should_process: bool, ac: AttnConfig, atp: AttnTileParams):
    """Classify Step-3 masking for one k-tile: returns ``(tile_fully_visible, diagonal_sel_mask)``, where
    tile_fully_visible says the dynamic mask (interleaved KV or strided context parallelism) keeps every key
    of the tile, which then evicts like an unmasked tile.

    Trace-time only. Shared by the Step-3 emit loop and by the row-max chain planner so the two always
    agree on which masking branch -- and therefore which engine's reduce accumulator -- a tile lands on.
    """
    num_f = min(tile.num_valid_k, _K_TILE_SIZE)

    # For interleaved KV: skip masking entirely if tile is fully visible
    kvp_tile_fully_visible = False
    if ac.kvp_group_size > 0 and not tile.is_prior:
        if ac.kvp_all_tiles_visible:
            kvp_tile_fully_visible = True
        elif ac.kvp_vis_adj is not None:
            kvp_tile_fully_visible = _kvp_tile_fully_visible(
                q_group=qkmax_group, k_last_pos=tile.k_start_pos + num_f - 1, ac=ac
            )
        elif ac.kvp_cp_offset_int > 0:
            stride = ac.kvp_group_size * ac.block_size
            last_block_in_tile = (tile.k_start_pos + num_f - 1) // ac.block_size
            max_k_threshold_in_tile = last_block_in_tile * stride + ac.block_size - 1
            # Use adjusted coordinates: min_adjusted_ubs = min_q - seg_block_offset*stride (rank=0 best case)
            min_adjusted_ubs = qkmax_group * _Q_GROUP_SIZE + ac.kvp_cp_offset_int - ac.kvp_seg_block_offset_int * stride
            kvp_tile_fully_visible = min_adjusted_ubs > max_k_threshold_in_tile
    tile_fully_visible = kvp_tile_fully_visible or _strided_cp_tile_fully_visible(
        qkmax_group=qkmax_group, tile=tile, ac=ac
    )

    diagonal_sel_mask = (
        should_process and ((qkmax_group * _Q_GROUP_SIZE) < (tile.k_start_pos + _K_TILE_SIZE))
        if (atp.is_causal and not tile.is_prior and not atp.dynamic_sel_mask and not tile_fully_visible)
        else False
    )
    if ac.use_swa and atp.is_causal and not tile.is_prior:
        # When using SWA, above condition for diagonal_sel_mask might miss some
        # conditions where masking needs to be applied since it only checks for
        # causal condition. Therefore we either need dynamic mask or affine select mask.
        diagonal_sel_mask = not atp.dynamic_sel_mask

    return tile_fully_visible, diagonal_sel_mask


def _prior_needs_mask(tile: KTileInfo, ac: AttnConfig) -> bool:
    """A prior K tile needs the dynamic prior_used_len mask unless the whole prior is used (prior_full). With a
    sliding window the same range_select also applies the window's lower bound, so the mask stays."""
    return tile.is_prior and (not ac.prior_full or ac.use_swa)


# Only called when use_scalar_row_max is set, which _qk_and_max_large_tile_impl never does.
def _row_max_on_scalar(
    tile_fully_visible: bool, diagonal_sel_mask: bool, tile: KTileInfo, atp: AttnTileParams, ac: AttnConfig
):  # pragma: no cover
    """Whether this k-tile evicts MM1 with a tensor_scalar-style instruction, which ``activate2`` can run
    on the Scalar Engine. ``range_select`` (the dynamic/prior mask) and the interleaved-KV
    three-instruction path are Vector-only. Branch order mirrors the Step-3 emit loop.
    """
    if diagonal_sel_mask:
        # The range_select form of the diagonal mask is Vector-only, like the dynamic one below.
        return not atp.static_causal_range_sel
    if (atp.dynamic_sel_mask or _prior_needs_mask(tile, ac)) and not tile_fully_visible:
        return False
    return True  # no masking


def _emit_row_max_evict(
    dst: nl.NkiTensor,
    data: nl.NkiTensor,
    scale: float,
    reduce_res: nl.NkiTensor | None,
    reduce_cmd: nisa.reduce_cmd,
    on_scalar: bool,
):
    """Evict MM1 scores scaled, with a fused row-max onto the chosen engine's accumulator.

    ``activate2`` computes ``op(data * imm0 + imm1)`` before reducing, so ``nl.copy`` with ``imm0=scale``
    makes one Scalar-Engine instruction do both the scale and the max; ``tensor_scalar_reduce`` is the
    Vector-Engine equivalent. Mirrors ``_qk`` in
    ``experimental/attention/flash_attention2_trn3/flash_attention_fwd.py``.
    """
    if on_scalar:  # pragma: no branch - use_scalar_row_max is never set, so on_scalar is always False
        nisa.activate2(
            dst=dst,
            op=nl.copy,
            data=data,
            imm0=scale,
            imm1=0.0,
            op0=nl.multiply,
            op1=nl.add,
            reduce_op=nl.maximum,
            reduce_cmd=reduce_cmd,
            reduce_res=reduce_res,
        )
    else:
        nisa.tensor_scalar_reduce(
            dst,
            data=data,
            op0=nl.multiply,
            operand0=scale,
            reduce_op=nl.maximum,
            reduce_res=reduce_res,
            reduce_cmd=reduce_cmd,
        )


def _row_max_chain_endpoints(
    k_tile_selections: list[tuple[KTileInfo, bool]],
    ac: AttnConfig,
    atp: AttnTileParams,
    qkmax_group: int,
    split_by_engine: bool,
):
    """Return ``{on_scalar: (first, last)}``: per reduce accumulator, the first and last executed k-tile
    index in this large tile whose row-max reduces can be chained (reset on first, accumulate on the rest,
    read out once on last), or None to fall back to per-tile reduces (also None when fewer than two tiles
    are executed).

    k_tile_selections is the per-k-tile ``(KTileInfo, should_process)`` list for the large tile (computed
    once by the caller and shared with the emit loop); the executed tiles (should_process) are exactly the
    ones the emit loop processes, so (first, last) bound them. Masking writes SBUF (not the reduce accumulator), so
    chaining across masked/skipped tiles is safe. Chaining covers causal, non-causal, prefix, SWA, and
    context-parallel masking; interleaved-KV (kvp) and sequence packing are excluded (the row-max chain
    is not exact-max validated for them) and fall back to per-tile reduces.

    ACT and DVE hold separate reduce accumulators, so when the evicts are split across both engines
    (``split_by_engine``) each engine gets its own chain and the two never interleave: the Scalar chain
    covers the tensor_scalar-style evicts, the Vector chain the range_select ones. With
    ``split_by_engine`` False every tile evicts on Vector, giving the single chain keyed ``False``.
    """
    # Interleaved-KV (kvp): row-max chain not exact-max validated for it; fall back to per-tile reduces.
    if ac.kvp_group_size != 0:
        return None
    # Sequence packing: not exact-max validated and ~0 chaining gain; fall back to per-tile reduces.
    if ac.is_sequence_packed:
        return None

    chains = {}
    num_executed = 0
    for k_tile_idx in range(_NUM_K_TILES_IN_LARGE_TILE):
        tile_info, should_process = k_tile_selections[k_tile_idx]
        if not should_process:
            continue
        num_executed = num_executed + 1
        on_scalar = False
        if split_by_engine:  # pragma: no branch - use_scalar_row_max is never set
            fully_visible, diagonal = _k_tile_mask_branch(
                qkmax_group=qkmax_group, tile=tile_info, should_process=should_process, ac=ac, atp=atp
            )
            on_scalar = _row_max_on_scalar(
                tile_fully_visible=fully_visible, diagonal_sel_mask=diagonal, tile=tile_info, atp=atp, ac=ac
            )
        first_tile = chains[on_scalar][0] if on_scalar in chains else k_tile_idx
        chains[on_scalar] = (first_tile, k_tile_idx)
    if num_executed < 2:
        return None
    return chains


def _qk_and_max_large_tile_impl(
    qkmax_group: int,
    large_tile_idx: int,
    ac: AttnConfig,
    atp: AttnTileParams,
    sp: SectionParams,
    bufs: AttnInternalBuffers,
    batch_id: int = 0,
):
    """Compute QK^T matmul (MM1) and find row-wise maximum for this Q group and large (2048) K tile.
    Also apply masking and position bias if relevant.

    When position_bias is provided, the bias tile is loaded into SBUF and seeded into PSUM with an
    identity matmul (accumulate=False); the QK matmul then accumulates on top (accumulate=True),
    giving PSUM = QK + bias on the Tensor Engine with no extra Vector/Scalar work. The masking
    paths then operate on the already-biased scores unchanged, giving:
    final = mask(scale * (QK + bias)).
    """

    q_seqlen_offset = qkmax_group * atp.sb_p
    # Valid query rows in this Q group (partition dim); loop-invariant across k-tiles.
    num_p = min(ac.seqlen_q - q_seqlen_offset, _Q_GROUP_SIZE)

    # Whether position bias is active for this invocation. The bias is loaded
    # and seeded into PSUM per K tile in the matmul loop below.
    has_bias = ac.use_position_bias and bufs.position_bias_hbm is not None

    # perform matmul and masking in 512 (_K_TILE_SIZE) tile increment on the seqlen dimension
    # Compute each k-tile's selection once, shared by _row_max_chain_endpoints and the loop below.
    k_tile_selections = []
    for k_tile_idx in range(_NUM_K_TILES_IN_LARGE_TILE):
        k_tile_selections.append(
            _k_tile_selection(
                qkmax_group=qkmax_group, large_tile_idx=large_tile_idx, k_tile_idx=k_tile_idx, ac=ac, atp=atp, sp=sp
            )
        )
    # Row-max chaining: chain this large tile's executed reduces on the Vector accumulator, reading out
    # once (on the last chained tile) instead of per tile. None = fall back to per-tile reduces.
    # The row-max evict stays on Vector on every target. nisa.activate2 is far more expensive per
    # element than nisa.tensor_scalar_reduce for a PSUM read + scale + fused max, so moving the evict
    # to Scalar is slower even where Scalar is otherwise free. The placement logic is retained in
    # _row_max_on_scalar and the chaining below is engine-independent; only the engine choice is off.
    use_scalar_row_max = False
    row_max_chains = _row_max_chain_endpoints(
        k_tile_selections=k_tile_selections, ac=ac, atp=atp, qkmax_group=qkmax_group, split_by_engine=use_scalar_row_max
    )
    for k_tile_idx in range(_NUM_K_TILES_IN_LARGE_TILE):
        tile, should_process = k_tile_selections[k_tile_idx]

        if not should_process:
            continue
        # Extract relevant tensor tiles for convenience
        mm1_psum_tile = bufs.mm1_psum[qkmax_group][large_tile_idx][k_tile_idx]
        # Keyed off the allocation, not off dynamic_sel_mask: the range_select diagonal path
        # leaves both buffers unallocated.
        if bufs.mm1_copy_sb is not None:
            mm1_copy_sb_tile = bufs.mm1_copy_sb[qkmax_group][large_tile_idx][k_tile_idx]
            mm1_affine_select_output_tile = bufs.mm1_affine_select_output[qkmax_group][large_tile_idx][k_tile_idx]
        mm1_masked_tile = bufs.mm1_masked[qkmax_group][large_tile_idx]
        mm1_partial_max_tile = bufs.mm1_partial_max[qkmax_group % _MM1_PARTIAL_MAX_STAGES]

        k_tile_idx_in_section = large_tile_idx * _NUM_K_TILES_IN_LARGE_TILE + k_tile_idx
        num_f = min(tile.num_valid_k, _K_TILE_SIZE)

        # Step 1: Load the position bias tile into SBUF (if present). The DMA can overlap with
        # the Q/K loads; the bias is seeded into PSUM by the identity matmul below.
        bias_loaded = False
        if has_bias:
            abs_k_pos = sp.section_offset + k_tile_idx_in_section * _K_TILE_SIZE
            bias_sb_tile = bufs.position_bias_sb[qkmax_group]
            bias_loaded = _load_position_bias_tile(
                ac=ac,
                atp=atp,
                bufs=bufs,
                bias_sb_tile=bias_sb_tile,
                batch_id=batch_id,
                q_seqlen_offset=q_seqlen_offset,
                num_p_bias=num_p,
                abs_k_pos=abs_k_pos,
                num_f=num_f,
            )

        # Step 2: MM1 matmul. With a bias, seed PSUM with the bias through the Tensor Engine
        # (identity @ bias, accumulate=False) and accumulate QK on top, so PSUM = bias + QK with no
        # extra Vector/Scalar work. The seed must be a matmul: on NeuronCore-v2/v3, accumulating a
        # matmul into PSUM initialized by a non-matmul instruction (tensor_copy, memset) is
        # undefined behavior.
        if tile.is_prior and bufs.k_sb_prior is not None:
            k_tile_to_use = bufs.k_sb_prior[tile.k_start_pos // _K_TILE_SIZE]
        elif bufs.k_sb_prior is not None:
            k_tile_to_use = bufs.k_sb[tile.k_start_pos // _K_TILE_SIZE]
        else:
            k_tile_to_use = bufs.k_sb[k_tile_idx_in_section]

        if bias_loaded:
            nisa.nc_matmul(
                mm1_psum_tile[:num_p, :num_f],
                nl.shared_identity_matrix(_Q_GROUP_SIZE, dtype=bias_sb_tile.dtype)[:num_p, :num_p],
                bias_sb_tile[:num_p, :num_f],
                accumulate=False,
            )

        q_load_idx, q_group_in_load = divmod(qkmax_group, atp.num_q_grps_per_load)
        for d_tile in range(atp.num_d_tiles):
            d_chunk = min(atp.d_tile_size_par_dim, ac.d - d_tile * atp.d_tile_size_par_dim)
            nisa.nc_matmul(
                mm1_psum_tile[:num_p, :num_f],
                bufs.q_sb[q_load_idx][d_tile][
                    :d_chunk,
                    nl.ds(q_group_in_load * _Q_GROUP_SIZE, num_p),
                ],
                k_tile_to_use[d_tile][:d_chunk, :num_f],
                accumulate=True if bias_loaded else None,
            )

        # Step 3: Masking + scale + max reduce (unchanged from no-bias path)
        # PSUM now contains QK + bias (or just QK if no bias)

        tile_fully_visible, diagonal_sel_mask = _k_tile_mask_branch(
            qkmax_group=qkmax_group, tile=tile, should_process=should_process, ac=ac, atp=atp
        )

        # Row-max chain: reset on the first chained tile, accumulate (reduce) on the rest, and read out
        # only on the last; when not chaining, every tile resets and reads out (per-tile reduce). The
        # chain is per engine because ACT and DVE hold separate reduce accumulators.
        row_max_on_scalar = use_scalar_row_max and _row_max_on_scalar(
            tile_fully_visible=tile_fully_visible, diagonal_sel_mask=diagonal_sel_mask, tile=tile, atp=atp, ac=ac
        )
        row_max_chain = row_max_chains.get(row_max_on_scalar) if row_max_chains is not None else None
        row_max_reduce_cmd = (
            nisa.reduce_cmd.reduce
            if (row_max_chain is not None and k_tile_idx != row_max_chain[0])
            else nisa.reduce_cmd.reset_reduce
        )
        row_max_reduce_res = (
            None
            if (row_max_chain is not None and k_tile_idx != row_max_chain[1])
            else mm1_partial_max_tile[:num_p, k_tile_idx_in_section]
        )

        if diagonal_sel_mask and atp.static_causal_range_sel:
            # One instruction for what the affine_select path below needs three of: read PSUM,
            # apply the causal bound 0 <= k <= q_absolute, and fuse the row-max evict. Both
            # bounds are inclusive. dst (mm1_masked) and reduce_res (mm1_partial_max) are both
            # fp32, which is the combination range_select's docs require to keep a fully masked
            # row from turning into NaN in the downstream exp (FP32_MIN - FP32_MIN == 0).
            nisa.range_select(
                mm1_masked_tile[:num_p, nl.ds(k_tile_idx * _K_TILE_SIZE, num_f)],
                on_true_tile=mm1_psum_tile[:num_p, :num_f],
                on_false_value=_FLOAT32_MIN,
                comp_op0=nl.greater_equal,
                comp_op1=nl.less_equal,
                bound0=bufs.zero_bias_tensor[:num_p, :1],
                bound1=bufs.range_sel_ubs[:num_p, qkmax_group : qkmax_group + 1],
                reduce_op=_nl_opcode.maximum,
                reduce_res=row_max_reduce_res,
                reduce_cmd=row_max_reduce_cmd,
                range_start=tile.k_start_pos,
            )

        elif diagonal_sel_mask:  # static diagonal mask
            nisa.tensor_copy(
                mm1_copy_sb_tile[:num_p, :num_f],
                mm1_psum_tile[:num_p, :num_f],
            )
            nisa.affine_select(
                mm1_affine_select_output_tile[:num_p, :num_f],
                pattern=[[-1, num_f]],
                offset=qkmax_group * atp.sb_p - tile.k_start_pos,
                channel_multiplier=1,
                cmp_op=nl.greater_equal,
                on_true_tile=mm1_copy_sb_tile[:num_p, :num_f],
                on_false_value=_FLOAT32_MIN,
            )

            if ac.use_swa:
                nisa.affine_select(
                    mm1_affine_select_output_tile[:num_p, :num_f],
                    pattern=[[1, num_f]],
                    offset=(tile.k_start_pos + ac.sliding_window - 1 - qkmax_group * atp.sb_p),
                    channel_multiplier=-1,
                    cmp_op=nl.greater_equal,
                    on_true_tile=mm1_affine_select_output_tile[:num_p, :num_f],
                    on_false_value=_FLOAT32_MIN,
                )

            _emit_row_max_evict(
                dst=mm1_masked_tile[:num_p, nl.ds(k_tile_idx * _K_TILE_SIZE, num_f)],
                data=mm1_affine_select_output_tile[:num_p, :num_f],
                scale=ac.scale,
                reduce_res=row_max_reduce_res,
                reduce_cmd=row_max_reduce_cmd,
                on_scalar=row_max_on_scalar,
            )

        elif (
            atp.dynamic_sel_mask or _prior_needs_mask(tile, ac)
        ) and not tile_fully_visible:  # dynamic (compile-time unknown) mask
            if ac.kvp_group_size > 0 and not tile.is_prior and bufs.k_threshold_sb is not None:
                # Static mask path for interleaved KV (3 instructions)
                k_threshold_tile = bufs.k_threshold_sb[:num_p, nl.ds(tile.k_start_pos, num_f)]
                adjusted_ub = bufs.range_sel_ubs[:num_p, qkmax_group : qkmax_group + 1]

                # Instruction 1: mask[q,j] = k_threshold[j] > adjusted_ubs[q]
                nisa.tensor_scalar(
                    dst=mm1_masked_tile[:num_p, nl.ds(k_tile_idx * _K_TILE_SIZE, num_f)],
                    data=k_threshold_tile,
                    op0=nl.greater,
                    operand0=adjusted_ub,
                )

                # SWA: also mask positions below lower bound
                if ac.use_swa and bufs.range_sel_lbs is not None:
                    adjusted_lb = bufs.range_sel_lbs[:num_p, qkmax_group : qkmax_group + 1]
                    nisa.scalar_tensor_tensor(
                        dst=mm1_masked_tile[:num_p, nl.ds(k_tile_idx * _K_TILE_SIZE, num_f)],
                        data=k_threshold_tile,
                        op0=nl.less,
                        operand0=adjusted_lb,
                        op1=nl.maximum,
                        operand1=mm1_masked_tile[:num_p, nl.ds(k_tile_idx * _K_TILE_SIZE, num_f)],
                    )

                # Instruction 2: masked_scores = mask * FLOAT32_MIN + scores
                nisa.scalar_tensor_tensor(
                    dst=mm1_masked_tile[:num_p, nl.ds(k_tile_idx * _K_TILE_SIZE, num_f)],
                    data=mm1_masked_tile[:num_p, nl.ds(k_tile_idx * _K_TILE_SIZE, num_f)],
                    op0=nl.multiply,
                    operand0=_FLOAT32_MIN,
                    op1=nl.add,
                    operand1=mm1_psum_tile[:num_p, :num_f],
                )

                # Instruction 3: scale + max reduction
                nisa.tensor_scalar_reduce(
                    dst=mm1_masked_tile[:num_p, nl.ds(k_tile_idx * _K_TILE_SIZE, num_f)],
                    data=mm1_masked_tile[:num_p, nl.ds(k_tile_idx * _K_TILE_SIZE, num_f)],
                    op0=nl.multiply,
                    operand0=ac.scale,
                    reduce_op=nl.maximum,
                    reduce_res=row_max_reduce_res,
                    reduce_cmd=row_max_reduce_cmd,
                )
            elif tile.is_prior:
                bound0 = bufs.range_sel_lbs_prior[:num_p, qkmax_group] if ac.use_swa else bufs.zero_bias_tensor
                bound1 = bufs.range_sel_ubs_prior[:num_p, qkmax_group]
                comp_op1 = nl.less  # k < prior_used_len
                kernel_assert(ac.scale == 1.0, f"range_select path doesn't support scale != 1.0 ({ac.scale=})")
                nisa.range_select(
                    mm1_masked_tile[:num_p, nl.ds(k_tile_idx * _K_TILE_SIZE, num_f)],
                    on_true_tile=mm1_psum_tile[:num_p, :num_f],
                    on_false_value=_FLOAT32_MIN,
                    comp_op0=nl.greater_equal,
                    comp_op1=comp_op1,
                    bound0=bound0[:num_p, :1],
                    bound1=bound1[:num_p, :1],
                    reduce_op=_nl_opcode.maximum,
                    reduce_res=row_max_reduce_res,
                    reduce_cmd=row_max_reduce_cmd,
                    range_start=tile.k_start_pos,
                )
            elif ac.is_sequence_packed:
                bound0 = bufs.range_sel_lbs[:num_p, nl.ds(qkmax_group, 1)]
                bound1 = bufs.range_sel_ubs[:num_p, nl.ds(qkmax_group, 1)]
                comp_op1 = nl.less_equal if atp.is_causal else nl.less
                kernel_assert(ac.scale == 1.0, f"range_select path doesn't support scale != 1.0 ({ac.scale=})")
                nisa.range_select(
                    mm1_masked_tile[:num_p, nl.ds(k_tile_idx * _K_TILE_SIZE, num_f)],
                    on_true_tile=mm1_psum_tile[:num_p, :num_f],
                    on_false_value=_FLOAT32_MIN,
                    comp_op0=nl.greater_equal,
                    comp_op1=comp_op1,
                    bound0=bound0[:num_p, :1],
                    bound1=bound1[:num_p, :1],
                    reduce_op=_nl_opcode.maximum,
                    reduce_res=row_max_reduce_res,
                    reduce_cmd=row_max_reduce_cmd,
                    range_start=tile.k_start_pos,
                )
            else:
                bound0 = bufs.range_sel_lbs[:num_p, qkmax_group] if ac.use_swa else bufs.zero_bias_tensor
                bound1 = bufs.range_sel_ubs[:num_p, qkmax_group]
                comp_op1 = nl.less_equal  # k <= q + cp_offset
                kernel_assert(ac.scale == 1.0, f"range_select path doesn't support scale != 1.0 ({ac.scale=})")
                nisa.range_select(
                    mm1_masked_tile[:num_p, nl.ds(k_tile_idx * _K_TILE_SIZE, num_f)],
                    on_true_tile=mm1_psum_tile[:num_p, :num_f],
                    on_false_value=_FLOAT32_MIN,
                    comp_op0=nl.greater_equal,
                    comp_op1=comp_op1,
                    bound0=bound0[:num_p, :1],
                    bound1=bound1[:num_p, :1],
                    reduce_op=_nl_opcode.maximum,
                    reduce_res=row_max_reduce_res,
                    reduce_cmd=row_max_reduce_cmd,
                    range_start=tile.k_start_pos,
                )

        else:  # no masking
            _emit_row_max_evict(
                dst=mm1_masked_tile[:num_p, nl.ds(k_tile_idx * _K_TILE_SIZE, num_f)],
                data=mm1_psum_tile[:num_p, :num_f],
                scale=ac.scale,
                reduce_res=row_max_reduce_res,
                reduce_cmd=row_max_reduce_cmd,
                on_scalar=row_max_on_scalar,
            )


@dataclass
class Mm2TileInfo(nl.NKIObject):
    """Trace-time position of one MM2 (P@V) matmul within a large tile."""

    mm2_grp_i: int  # index of the K-seqlen group inside the large tile
    mm2_i: int  # index of the V tile inside that group
    v_tile_idx: int  # index of the V tile within the section
    is_prior: bool  # tile lies in the prior-KV region (vs active)
    k_start_pos_512_tile: int  # region-local start of the enclosing K-seqlen group
    num_p: int  # valid keys in this V tile (contraction dim)
    num_f: int  # valid query rows in this Q group


def _pv_mm2_tile_selection(pv_group: int, large_tile_idx: int, ac: AttnConfig, atp: AttnTileParams, sp: SectionParams):
    """Decide which MM2 (P@V) matmuls one (Q group, large tile) pair runs, and where they read from.

    Trace-time only: it emits no instructions. ``_pv_large_tile_impl`` calls it for its own large tile
    to drive the matmul loop, and again for the *later* large tiles so it can tell whether it holds the
    last contribution to the shared MM2 PSUM accumulator and therefore owns the eviction. Sharing the
    selection rather than duplicating the gates is what keeps the two answers in agreement -- the same
    reason ``_k_tile_selection`` is shared by the QK emit loop and the row-max chain planner.

    Returns ``(tiles, psum_valid)``:
      - tiles (list[Mm2TileInfo]): one entry per matmul that survives the causal / SWA / seqlen gates,
        in emission order.
      - psum_valid: True if the accumulator this large tile contributes to is valid to read, i.e. the
        large tile is in range and at least one matmul was selected.
    """
    q_seqlen_offset = pv_group * atp.sb_p
    num_mm2_groups_in_large_tile = _LARGE_TILE_SIZE // atp.mm2_grp_sz
    num_mm2_per_group = atp.mm2_grp_sz // _V_TILE_SIZE
    num_mm2_per_large_tile = num_mm2_per_group * num_mm2_groups_in_large_tile

    is_prior_tile_first, seqlen_k_first, k_start_pos_first, _ = _get_kv_tile_apc(
        is_prefix_caching=ac.is_prefix_caching,
        k_active=False,
        k_prior=True,
        seqlen_active=atp.seqlen_k_active_updated,
        seqlen_prior=ac.seqlen_k_prior,
        seqlen_offset=sp.section_offset + large_tile_idx * _LARGE_TILE_SIZE,
        load_offset_active=None,
    )
    k_seqlen_mask = k_start_pos_first < seqlen_k_first
    if is_prior_tile_first:
        kernel_assert(k_seqlen_mask, "Internal validation failed.")
    loop_reduce_sel = (
        _has_any_compute_causal(q_group=pv_group, k_start_pos=k_start_pos_first, ac=ac)
        if (atp.is_causal and not is_prior_tile_first)
        else True
    )
    if ac.use_swa and atp.is_causal and not is_prior_tile_first:
        loop_reduce_sel = loop_reduce_sel and _has_any_compute_swa(
            q_group=pv_group, k_start_pos=k_start_pos_first, k_tile_size=_LARGE_TILE_SIZE, ac=ac
        )

    tiles = []
    for mm2_group_i in range(num_mm2_groups_in_large_tile):
        is_prior_tile, seqlen_k, k_start_pos_512_tile, _ = _get_kv_tile_apc(
            is_prefix_caching=ac.is_prefix_caching,
            k_active=False,
            k_prior=True,
            seqlen_active=atp.seqlen_k_active_updated,
            seqlen_prior=ac.seqlen_k_prior,
            seqlen_offset=sp.section_offset + large_tile_idx * _LARGE_TILE_SIZE + mm2_group_i * atp.mm2_grp_sz,
            load_offset_active=None,
        )

        for mm2_i in range(num_mm2_per_group):
            v_tile_idx = large_tile_idx * num_mm2_per_large_tile + mm2_group_i * num_mm2_per_group + mm2_i
            k_start_pos = k_start_pos_512_tile + mm2_i * _V_TILE_SIZE

            num_p = min(seqlen_k - k_start_pos, _V_TILE_SIZE)
            num_f = min(ac.seqlen_q - q_seqlen_offset, _Q_GROUP_SIZE)

            mm2_sel_mask = (
                _has_any_compute_causal(q_group=pv_group, k_start_pos=k_start_pos, ac=ac)
                if (atp.is_causal and not is_prior_tile)
                else True
            )
            if ac.use_swa and atp.is_causal and not is_prior_tile:
                mm2_sel_mask = mm2_sel_mask and _has_any_compute_swa(
                    q_group=pv_group, k_start_pos=k_start_pos, k_tile_size=_V_TILE_SIZE, ac=ac
                )
            # Same K-tile granularity as the QK / exp selection, so a kept K tile keeps all its V tiles.
            if not is_prior_tile and _kvp_tile_fully_masked(q_group=pv_group, k_start_pos=k_start_pos_512_tile, ac=ac):
                mm2_sel_mask = False

            if mm2_sel_mask and v_tile_idx < atp.num_v_tiles_per_section and num_p > 0 and num_f > 0:
                tiles.append(
                    Mm2TileInfo(
                        mm2_grp_i=mm2_group_i,
                        mm2_i=mm2_i,
                        v_tile_idx=v_tile_idx,
                        is_prior=is_prior_tile,
                        k_start_pos_512_tile=k_start_pos_512_tile,
                        num_p=num_p,
                        num_f=num_f,
                    )
                )

    return tiles, (loop_reduce_sel and k_seqlen_mask and len(tiles) > 0)


def _pv_large_tile_impl(
    pv_group: int,
    large_tile_idx: int,
    ac: AttnConfig,
    atp: AttnTileParams,
    sp: SectionParams,
    bufs: AttnInternalBuffers,
):
    """Perform MM2 (P@V) matmul for the Q group and large (2048) V tile."""

    q_seqlen_offset = pv_group * atp.sb_p
    mm2_psum_tile = bufs.mm2_psum[pv_group][large_tile_idx]
    mm2_tiles, psum_valid = _pv_mm2_tile_selection(
        pv_group=pv_group, large_tile_idx=large_tile_idx, ac=ac, atp=atp, sp=sp
    )

    if atp.mm2_accum_in_psum:
        # Every large tile of this Q group was handed the same PSUM tiles, so the matmuls below
        # accumulate on top of the earlier large tiles' partial sums on the PE array. Only the last
        # large tile that contributes evicts, and it evicts a complete sum -- so the Vector Engine
        # runs one copy per (Q group, d-tile) instead of one copy plus one add per large tile.
        evict = psum_valid and not any(
            _pv_mm2_tile_selection(pv_group=pv_group, large_tile_idx=later_idx, ac=ac, atp=atp, sp=sp)[1]
            for later_idx in range(large_tile_idx + 1, atp.num_large_tiles_per_section)
        )
        accumulate_into_sb = False
    else:
        evict = psum_valid
        accumulate_into_sb = large_tile_idx > 0

    # Loop over d-tiles as outermost: without mm2_accum_in_psum all d-tiles share one PSUM bank, so
    # each must be evicted before the next is computed.
    num_d_tiles_iter = atp.num_d_tiles_v if ac.tp_out else atp.num_d_tiles_free_dim
    for d_tile in range(num_d_tiles_iter):
        # Step 1: Perform matmul and accumulate in PSUM for each K-seqlen group
        for tile in mm2_tiles:
            exp_tp_sb_tile = bufs.exp_tp_sb[pv_group][large_tile_idx][tile.mm2_grp_i]

            if tile.is_prior and bufs.v_sb_prior is not None:
                v_tile_to_use = bufs.v_sb_prior[tile.k_start_pos_512_tile // _V_TILE_SIZE + tile.mm2_i]
            elif bufs.v_sb_prior is not None:
                v_tile_to_use = bufs.v_sb[tile.k_start_pos_512_tile // _V_TILE_SIZE + tile.mm2_i]
            else:
                v_tile_to_use = bufs.v_sb[tile.v_tile_idx]

            if ac.tp_out:
                nisa.nc_matmul(
                    mm2_psum_tile[d_tile][: atp.d_tile_size_par_dim_v, : tile.num_f],
                    v_tile_to_use[d_tile][: tile.num_p, : atp.d_tile_size_par_dim_v],
                    exp_tp_sb_tile[: tile.num_p, nl.ds(tile.mm2_i * _V_TILE_SIZE, tile.num_f)],
                )
            else:
                nisa.nc_matmul(
                    mm2_psum_tile[d_tile][: tile.num_f, : atp.d_tile_size_free_dim],
                    exp_tp_sb_tile[: tile.num_p, nl.ds(tile.mm2_i * _V_TILE_SIZE, tile.num_f)],
                    v_tile_to_use[d_tile][: tile.num_p, : atp.d_tile_size_free_dim],
                )

        # Step 2: Evict PSUM to SBUF for this d-tile
        if evict:
            if ac.tp_out:
                num_f = min(ac.seqlen_q - q_seqlen_offset, _Q_GROUP_SIZE)
                dst = bufs.mm2_sb[pv_group][d_tile][:, :num_f]
                psum = mm2_psum_tile[d_tile][:, :num_f]
            else:
                num_p = min(ac.seqlen_q - q_seqlen_offset, _Q_GROUP_SIZE)
                dst = bufs.mm2_sb[pv_group][d_tile][:num_p, :]
                psum = mm2_psum_tile[d_tile][:num_p, :]

            if accumulate_into_sb:
                nisa.tensor_tensor(dst, dst, psum, nl.add)
            else:
                nisa.tensor_copy(dst, psum)


def _has_any_compute_causal(q_group: int, k_start_pos: int, ac: AttnConfig, num_groups: int = 1):
    """
    Return true if the given q group has any compute (i.e., we cannot fully mask out)
    for the provided k start position, based on the causal mask.

    :param q_group: q group index
    :param k_start_pos: start pos of k
    """
    # With round-robin KV, k_start_pos is the SBUF position, not the global position.
    # A Q group might be above some blocks but below others within the same tile.
    # With round-robin KV, conservatively assume all tiles have compute.
    if ac.kvp_group_size > 0:
        return True
    # We can completely eliminate compute when even the largest q in the group is
    # less than the smallest k in tile
    max_q_in_group = q_group * _Q_GROUP_SIZE + _Q_GROUP_SIZE * num_groups - 1
    if ac.cp_strided_q_slicing:
        # multiply by stride (global_cp_deg) and add global_cp_deg - 1
        # since we need to account for worst case (rank_id = global_cp_deg - 1)
        max_q_in_group = max_q_in_group * ac.global_cp_deg + ac.global_cp_deg - 1
    min_k_in_tile = k_start_pos
    return max_q_in_group >= min_k_in_tile


def _kvp_tile_fully_masked(q_group: int, k_start_pos: int, ac: AttnConfig):
    """Trace-time: True if the K tile at k_start_pos is in the future of every row of q_group on every rank.

    The first K tile is never skipped, so a row with no visible key keeps finite stats.
    """
    if ac.kvp_skip_adj is None or ac.kvp_group_size == 0 or k_start_pos < _K_TILE_SIZE:
        return False
    stride = ac.kvp_group_size * ac.block_size
    block_idx, offset = divmod(k_start_pos, ac.block_size)
    min_k_threshold = block_idx * stride + offset
    max_adjusted_ub = q_group * _Q_GROUP_SIZE + _Q_GROUP_SIZE - 1 + ac.kvp_skip_adj
    return min_k_threshold > max_adjusted_ub


def _kvp_tile_fully_visible(q_group: int, k_last_pos: int, ac: AttnConfig):
    """Trace-time: True if kvp_vis_adj shows every key up to k_last_pos visible to every row of q_group on every rank."""
    if ac.use_swa:
        return False
    stride = ac.kvp_group_size * ac.block_size
    block_idx, offset = divmod(k_last_pos, ac.block_size)
    max_k_threshold = block_idx * stride + offset
    return max_k_threshold <= q_group * _Q_GROUP_SIZE + ac.kvp_vis_adj


def _has_any_compute_swa(q_group: int, k_start_pos: int, k_tile_size: int, ac: AttnConfig):
    """
    Return true if the given q group has any compute (i.e., we cannot fully mask out)
    for the provided k start position, based on the sliding window mask.

    :param q_group: q group index
    :param k_start_pos: start pos of k
    :param k_tile_size: tile size of k
    :param ac: AttnConfig
    """
    # We can completely eliminate compute when when even the smallest q in tile is
    # >= largest k in tile + sw
    min_q_in_group = q_group * _Q_GROUP_SIZE
    if ac.cp_strided_q_slicing:
        # multiply by stride (global_cp_deg). For min q we can assume rank_id = 0
        min_q_in_group = min_q_in_group * ac.global_cp_deg
    max_k_in_tile = k_start_pos + k_tile_size - 1
    return min_q_in_group < max_k_in_tile + ac.sliding_window
