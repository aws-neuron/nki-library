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
Flash Attention Backward Pass Kernel for NKI.

This module implements the backward pass of Flash Attention algorithm optimized
for NeuronCore. It supports:
- Standard multi-head attention
- Grouped-query attention (GQA)
- Multi-query attention (MQA)
- Causal masking
- Sliding window attention

The implementation uses tiled computation to handle long sequences efficiently.
"""

from dataclasses import dataclass
from typing import Any

import nki
import nki.isa as nisa
import nki.language as nl

from ..utils.kernel_assert import kernel_assert
from ..utils.kernel_helpers import div_ceil

_FLOAT32_MIN: float = -3.4028235e38  # Value for masked attention positions


@nki.jit
def attention_bwd(
    q_ref: nl.NkiTensor,
    k_ref: nl.NkiTensor,
    v_ref: nl.NkiTensor,
    o_ref: nl.NkiTensor,
    dy_ref: nl.NkiTensor,
    lse_ref: nl.NkiTensor,
    sinks_ref: nl.NkiTensor | None = None,
    bound_min: nl.NkiTensor | None = None,
    bound_max: nl.NkiTensor | None = None,
    use_causal_mask: bool = False,
    mixed_precision: bool = False,
    softmax_scale: float | None = None,
    sliding_window: int | None = None,
    transpose_dv: bool = False,
    cp_offset: int = 0,
) -> tuple[nl.NkiTensor, nl.NkiTensor, nl.NkiTensor]:
    """
    Flash Attention backward pass kernel.

    Computes gradients dQ, dK, dV using the memory-efficient Flash Attention
    algorithm, which recomputes attention scores during backprop to avoid
    materializing the full attention matrix.

    Supports asymmetric head dimensions: Q/K may use d_head_qk while V/O/dY
    use d_head_v (e.g., DeepSeek V3 MLA with d_head_qk=192, d_head_v=128).

    Requires seq_len_q to be a multiple of nl.tile_size.pmax (128), and seq_len_q == seq_len_k
    for causal masking unless cp_offset > 0.
    TODO: Specify intended usage range

    Dimensions:
        bs: Batch size
        nheads: Number of query attention heads
        nheads_kv: Number of key/value attention heads
        d_head_qk: Head dimension for Q and K
        d_head_v: Head dimension for V, O, and dY (may differ from d_head_qk)
        seq_len_q (seqlen_q): Query sequence length
        seq_len_k (seqlen_k): Key/value sequence length

    Args:
        q_ref (nl.NkiTensor): [bs, nheads, d_head_qk, seq_len_q], Query tensor in HBM
        k_ref (nl.NkiTensor): [bs, nheads_kv, d_head_qk, seq_len_k], Key tensor in HBM
        v_ref (nl.NkiTensor): [bs, nheads_kv, d_head_v, seq_len_k], Value tensor in HBM
        o_ref (nl.NkiTensor): [bs, nheads, d_head_v, seq_len_q], Forward pass output in HBM.
            Same dtype as q_ref, or float32. D = rowsum(dy * o) is formed from this tensor; with a
            bf16 O its rounding dominates dP - D for the argmax key of any row whose top attention
            probability exceeds ~0.998, so a float32 O is recommended for training.
        dy_ref (nl.NkiTensor): [bs, nheads, d_head_v, seq_len_q], Upstream gradient in HBM
        lse_ref (nl.NkiTensor): [bs, nheads, tile_size, seq_len_q // tile_size],
            Log-sum-exp from forward pass in HBM
        sinks_ref (Optional[nl.NkiTensor]): [bs, nheads] or [bs, nheads, num_sinks], Attention sinks tensor in HBM.
        bound_min (Optional[nl.NkiTensor]): [bs, seq_len_q], float32. For sequence packing: per-batch
            K-index where the sequence containing each Q token starts. Pre-expanded from cu_seqlens
            on CPU. Each batch can have different segment boundaries.
        bound_max (Optional[nl.NkiTensor]): [bs, seq_len_q], float32. For sequence packing: per-batch
            K-index where the sequence containing each Q token ends (exclusive). Must span the full
            packed sequence length to avoid nan in output. For causal masking, clamped to
            min(bound_max[b, i], i+1) on device.

            Example: bs=1, 3 packed sequences of lengths 2, 3, 2 (total_q = 7):
                cu_seqlens = [0, 2, 5, 7]
                bound_min  = [[0, 0, 2, 2, 2, 5, 5]]  # K-start of each token's sequence
                bound_max  = [[2, 2, 5, 5, 5, 7, 7]]  # K-end (exclusive) of each token's sequence
        use_causal_mask (bool): If True, apply causal masking
        mixed_precision (bool): If True, use float32 for intermediate computations
        softmax_scale (Optional[float]): Scaling factor for attention scores. Defaults to 1/sqrt(d_head_qk).
        sliding_window (Optional[int]): Sliding window size for local attention. None to disable.
        transpose_dv (bool): If True, output dV in [bs, seq_len_k, nheads_kv, d_head_v] layout
            instead of the default [bs, nheads_kv, d_head_v, seq_len_k].
        cp_offset (int): Context parallelism offset. When the Q chunk's global sequence
            position doesn't start at 0 (e.g., in sliding window ring attention for CP
            shards 1-N), this shifts the causal and sliding window mask calculations by
            the given offset. Default is 0 (no offset).

    Returns:
        dq (nl.NkiTensor): [bs, nheads, d_head_qk, seq_len_q], Gradient with respect to Q in HBM
        dk (nl.NkiTensor): [bs, nheads_kv, d_head_qk, seq_len_k], Gradient with respect to K in HBM
        dv (nl.NkiTensor): [bs, nheads_kv, d_head_v, seq_len_k] (default) or
            [bs, seq_len_k, nheads_kv, d_head_v] (if transpose_dv=True), Gradient with respect to V in HBM
        dsinks (Optional[nl.NkiTensor]): [bs, nheads] or [bs, nheads, num_sinks], Gradient with respect to sinks in HBM

    Notes:
        - Supports standard multi-head attention, GQA, and MQA
        - Supports asymmetric head dims (d_head_qk != d_head_v)
        - Causal masking requires seq_len_q == seq_len_k
        - Sliding window is only supported with causal masking
        - All input tensors must have the same dtype
        - bound_min and bound_max must both be provided together for sequence packing
        - Sequence packing can be combined with causal masking and/or sliding window

    Pseudocode:
        # Step 1: Compute D = rowsum(dO ◦ O) (pointwise multiply)
        D = rowsum(dy_ref * o_ref)

        # Step 2: Recompute attention scores
        # 2.1: Compute Q^T @ K
        scores = matmul(Q, K.T)
        # 2.2: Scale the QK score
        scores = scores * softmax_scale
        # 2.3: Apply causal mask
        if use_causal_mask:
            scores = apply_mask(scores)
        # 2.4: Apply softmax
        attn_weights = softmax(scores)

        # Step 3: Compute gradients through value projection
        # dL/dV = attn_weights^T @ dY
        dV = matmul(attn_weights.T, dy_ref)

        # Step 4: Compute gradients through softmax
        # dL/d(scores) = attn_weights * (dL/d(attn_weights) - D)
        d_attn = attn_weights * (matmul(dy_ref, V.T) - D)

        # Step 5: Compute gradients through Q^T @ K
        # 5.1: Compute dQ = d_attn @ K * softmax_scale
        dQ = matmul(d_attn, K) * softmax_scale
        # 5.2: Compute dK = Q^T @ d_attn * softmax_scale
        dK = matmul(Q.T, d_attn) * softmax_scale

        return dQ, dK, dV
    """
    bs, nheads, d_head_qk, seqlen_q = q_ref.shape
    _, nheads_kv, _, seqlen_k = k_ref.shape
    d_head_v = v_ref.shape[2]
    sliding_window = sliding_window or 0

    validate_inputs(
        q_ref=q_ref,
        k_ref=k_ref,
        v_ref=v_ref,
        o_ref=o_ref,
        dy_ref=dy_ref,
        lse_ref=lse_ref,
        sinks_ref=sinks_ref,
        bound_min=bound_min,
        bound_max=bound_max,
        use_causal_mask=use_causal_mask,
        sliding_window=sliding_window,
        cp_offset=cp_offset,
    )

    # Softmax scaling factor, applied to QK scores in exp
    softmax_scale = softmax_scale or 1.0 / float(d_head_qk**0.5)
    sliding_window = min(sliding_window, seqlen_k)

    out_dq_ref = nl.ndarray((bs, nheads, d_head_qk, seqlen_q), dtype=q_ref.dtype, buffer=nl.shared_hbm)
    out_dk_ref = nl.ndarray((bs, nheads_kv, d_head_qk, seqlen_k), dtype=k_ref.dtype, buffer=nl.shared_hbm)
    if transpose_dv:
        out_dv_ref = nl.ndarray((bs, seqlen_k, nheads_kv, d_head_v), dtype=v_ref.dtype, buffer=nl.shared_hbm)
    else:
        out_dv_ref = nl.ndarray((bs, nheads_kv, d_head_v, seqlen_k), dtype=v_ref.dtype, buffer=nl.shared_hbm)
    out_dsinks_ref = None

    if sinks_ref is not None:
        out_dsinks_ref = nl.ndarray(tuple(sinks_ref.shape), dtype=sinks_ref.dtype, buffer=nl.shared_hbm)

    flash_attn_bwd(
        out_dq_ref=out_dq_ref,
        out_dk_ref=out_dk_ref,
        out_dv_ref=out_dv_ref,
        out_dsinks_ref=out_dsinks_ref,
        q_ref=q_ref,
        k_ref=k_ref,
        v_ref=v_ref,
        o_ref=o_ref,
        dy_ref=dy_ref,
        lse_ref=lse_ref,
        sinks_ref=sinks_ref,
        bound_min=bound_min,
        bound_max=bound_max,
        use_causal_mask=use_causal_mask,
        mixed_precision=mixed_precision,
        softmax_scale=softmax_scale,
        sliding_window=sliding_window,
        transpose_dv=transpose_dv,
        cp_offset=cp_offset,
    )

    if sinks_ref is not None:
        return out_dq_ref, out_dk_ref, out_dv_ref, out_dsinks_ref
    return out_dq_ref, out_dk_ref, out_dv_ref


def validate_inputs(
    q_ref: nl.NkiTensor,
    k_ref: nl.NkiTensor,
    v_ref: nl.NkiTensor,
    o_ref: nl.NkiTensor,
    dy_ref: nl.NkiTensor,
    lse_ref: nl.NkiTensor,
    sinks_ref: nl.NkiTensor | None,
    bound_min: nl.NkiTensor | None,
    bound_max: nl.NkiTensor | None,
    use_causal_mask: bool,
    sliding_window: int,
    cp_offset: int = 0,
) -> None:
    """
    Validate input tensor shapes for attention backward pass.

    Args:
        q_ref (nl.NkiTensor): Query tensor, shape (bs, nheads, d_head_qk, seqlen_q).
        k_ref (nl.NkiTensor): Key tensor, shape (bs, nheads_kv, d_head_qk, seqlen_k).
        v_ref (nl.NkiTensor): Value tensor, shape (bs, nheads_kv, d_head_v, seqlen_k).
        o_ref (nl.NkiTensor): Forward output tensor, shape (bs, nheads, d_head_v, seqlen_q).
            Same dtype as q_ref, or float32.
        dy_ref (nl.NkiTensor): Gradient tensor, shape (bs, nheads, d_head_v, seqlen_q).
        lse_ref (nl.NkiTensor): Log-sum-exp tensor, shape (bs, nheads, pmax, seqlen_q // pmax).
        sinks_ref (Optional[nl.NkiTensor]): Attention sinks, shape (bs, nheads) or (bs, nheads, num_sinks).
        use_causal_mask (bool): Whether causal masking is enabled.
        sliding_window (int): Sliding window size for local attention.

    Returns:
        None

    Notes:
        - Validates GQA/MQA head compatibility (nheads divisible by nheads_kv)
        - Ensures all tensors have consistent batch size and head dimensions
        - Allows V/O/dY to have a different head dim (d_head_v) than Q/K (d_head_qk)
        - Verifies causal masking constraint (seqlen_q == seqlen_k)
        - Checks dtype consistency across all input tensors
    """
    bs, nheads, d_head_qk, seqlen_q = q_ref.shape
    _, nheads_kv, _, seqlen_k = k_ref.shape
    d_head_v = v_ref.shape[2]
    kernel_assert(
        (nheads == nheads_kv) or (nheads % nheads_kv == 0),
        (f"Query heads {nheads} should be equal to or divisible by key/value heads ({nheads_kv})"),
    )
    kernel_assert(
        tuple(k_ref.shape) == (bs, nheads_kv, d_head_qk, seqlen_k), f"Input K shape mismatch, got {k_ref.shape}"
    )
    kernel_assert(
        tuple(v_ref.shape) == (bs, nheads_kv, d_head_v, seqlen_k), f"Input V shape mismatch, got {v_ref.shape}"
    )
    kernel_assert(tuple(o_ref.shape) == (bs, nheads, d_head_v, seqlen_q), f"Input o shape mismatch, got {o_ref.shape}")
    kernel_assert(
        tuple(dy_ref.shape) == (bs, nheads, d_head_v, seqlen_q), f"Input dy shape mismatch, got {dy_ref.shape}"
    )
    kernel_assert(
        tuple(lse_ref.shape)
        == (
            bs,
            nheads,
            nl.tile_size.pmax,
            seqlen_q // nl.tile_size.pmax,
        ),
        f"Input lse shape mismatch, got {lse_ref.shape}",
    )
    kernel_assert(
        not use_causal_mask or seqlen_q == seqlen_k or cp_offset > 0,
        (f"Causal attention assumes same sequence length for query and key, got {seqlen_q} and {seqlen_k}"),
    )
    kernel_assert(
        q_ref.dtype == k_ref.dtype == v_ref.dtype == dy_ref.dtype,
        f"Got multiple input dtypes {q_ref.dtype} {k_ref.dtype} {v_ref.dtype} {dy_ref.dtype}",
    )
    kernel_assert(
        o_ref.dtype in (q_ref.dtype, nl.float32),
        f"o_ref dtype must be {q_ref.dtype} or float32, got {o_ref.dtype}",
    )
    if sinks_ref is not None:
        sinks_shape = (bs, nheads, sinks_ref.shape[-1]) if len(sinks_ref.shape) == 3 else (bs, nheads)
        kernel_assert(
            tuple(sinks_ref.shape) == sinks_shape,
            f"Attention sinks may need to be replicated along batch dim, required shape {sinks_shape}, got {sinks_ref.shape}",
        )
    kernel_assert(
        sliding_window <= 0 or use_causal_mask,
        f"Sliding window is supported for causal attention only ({sliding_window=})",
    )
    kernel_assert(
        (bound_min is None) == (bound_max is None),
        "bound_min and bound_max must both be provided (for sequence packing) or both be None",
    )
    if bound_min is not None:
        bs, nheads, _, seqlen_q = q_ref.shape
        kernel_assert(
            tuple(bound_min.shape) == (bs, seqlen_q),
            f"bound_min must have shape (bs, seqlen_q)=({bs}, {seqlen_q}), got {bound_min.shape}",
        )
        kernel_assert(
            tuple(bound_max.shape) == (bs, seqlen_q),
            f"bound_max must have shape (bs, seqlen_q)=({bs}, {seqlen_q}), got {bound_max.shape}",
        )
        kernel_assert(bound_min.dtype == nl.float32, f"bound_min must be float32, got {bound_min.dtype}")
        kernel_assert(bound_max.dtype == nl.float32, f"bound_max must be float32, got {bound_max.dtype}")


@dataclass
class AttentionBwdConfig(nl.NKIObject):
    """
    Configuration container for Flash Attention backward pass.

    Holds all configuration parameters, tensor shapes, tile sizes, and
    precomputed offsets needed throughout the backward pass computation.

    Attributes:
        kernel_dtype: Data type for kernel computations.
        mixed_dtype: Data type for accumulations (float32 if mixed_precision).
        bs: Batch size.
        nheads: Number of query attention heads.
        nheads_kv: Number of key/value attention heads.
        nheads_per_kv_head: Query heads per key/value head (nheads // nheads_kv).
        d_head_qk: Head dimension for Q and K tensors.
        d_head_v: Head dimension for V, O, and dY tensors (may differ from d_head_qk).
        seqlen_q: Query sequence length.
        seqlen_k: Key/value sequence length.
        q_seq_tile_size: Tile size for query sequence dimension.
        k_seq_tile_size: Tile size for key sequence dimension.
        k_seq_tile_size_backward: Transposed tile size for key sequence dimension.
        d_head_qk_tile_size: Tile size for Q/K head dimension.
        d_head_v_tile_size: Tile size for V/O/dY head dimension.
        q_tile_group_size: Number of Q tiles processed together.
        d_head_qk_n_tiles: Number of tiles covering Q/K head dimension.
        d_head_v_n_tiles: Number of tiles covering V/O/dY head dimension.
        q_seq_n_tiles: Number of tiles covering query sequence.
        k_seq_n_tiles: Number of tiles covering key sequence.
        k_seq_fwd_bwd_multiplier: Number of transposed tiles in one K tile.
        offset_q_head: Stride to next query head.
        offset_q_bs: Stride to next batch in query tensor.
        offset_k_head: Stride to next key head.
        offset_k_bs: Stride to next batch in key tensor.
        offset_v_head: Stride to next value head.
        offset_v_bs: Stride to next batch in value tensor.
        offset_lse_head: Stride to next head in LSE tensor.
        offset_lse_bs: Stride to next batch in LSE tensor.
    """

    # Data types
    kernel_dtype: Any
    mixed_dtype: Any

    # Tensor shapes
    bs: int
    nheads: int
    nheads_kv: int
    nheads_per_kv_head: int
    d_head_qk: int
    d_head_v: int
    seqlen_q: int
    seqlen_k: int

    # Tile sizes
    q_seq_tile_size: int
    k_seq_tile_size: int
    k_seq_tile_size_backward: int
    d_head_qk_tile_size: int
    d_head_v_tile_size: int
    q_tile_group_size: int

    # Computed tile counts
    d_head_qk_n_tiles: int
    d_head_v_n_tiles: int
    q_seq_n_tiles: int
    k_seq_n_tiles: int
    k_seq_fwd_bwd_multiplier: int

    # Tensor offsets
    offset_q_head: int
    offset_q_bs: int
    offset_k_head: int
    offset_k_bs: int
    offset_v_head: int
    offset_v_bs: int
    offset_lse_head: int
    offset_lse_bs: int

    k_seq_section_len: int

    # Softmax scale
    softmax_scale: float

    # Sinks
    num_sinks: int
    offset_sinks_bs: int
    offset_sinks_head: int

    # sequence packing
    use_sequence_packing: bool


def setup_config(
    q_ref: nl.NkiTensor,
    k_ref: nl.NkiTensor,
    v_ref: nl.NkiTensor,
    sinks_ref: nl.NkiTensor | None,
    mixed_precision: bool,
    softmax_scale: float,
    use_sequence_packing: bool = False,
    q_seq_tile_size: int = nl.tile_size.pmax,
    k_seq_tile_size: int = nl.tile_size.psum_fmax,
    k_seq_tile_size_backward: int = nl.tile_size.pmax,
    d_head_tile_size: int = nl.tile_size.pmax,
    q_tile_group_size: int = 4,
    k_seq_section_len: int = 8192,
) -> AttentionBwdConfig:
    """
    Create configuration for flash attention backward pass.

    Extracts shapes from input tensors and computes all derived values
    needed for the backward pass. Supports asymmetric head dimensions
    where Q/K may have a different head dim than V/O/dY.

    Args:
        q_ref: Query tensor, shape (bs, nheads, d_head_qk, seqlen_q).
        k_ref: Key tensor, shape (bs, nheads_kv, d_head_qk, seqlen_k).
        v_ref: Value tensor, shape (bs, nheads_kv, d_head_v, seqlen_k).
        sinks_ref: Attention sinks, shape (bs, nheads) or (bs, nheads, num_sinks).
        mixed_precision: If True, use float32 for intermediate accumulations.
        q_seq_tile_size: Tile size for query sequence dimension.
        k_seq_tile_size: Max tile size for key sequence dimension. Halved until it divides
            seqlen_k, down to k_seq_tile_size_backward.
        k_seq_tile_size_backward: Transposed tile size for key sequence dimension.
        d_head_tile_size: Tile size for head dimension.
        q_tile_group_size: Number of Q tiles to process together.
        k_seq_section_len: Size for KV sequence sections to process at a time.

    Returns:
        AttentionBwdConfig with all computed configuration values.

    Raises:
        AssertionError: If sequence lengths are not divisible by tile sizes.
    """
    # Extract shapes
    bs, nheads, d_head_qk, seqlen_q = q_ref.shape
    _, nheads_kv, _, seqlen_k = k_ref.shape
    d_head_v = v_ref.shape[2]

    # Data types
    kernel_dtype = q_ref.dtype
    mixed_dtype = nl.float32 if mixed_precision else kernel_dtype

    # Adjust tile sizes: compute independently for QK and V
    required_qk_tiles = div_ceil(d_head_qk, d_head_tile_size)
    d_head_qk_tile_size = div_ceil(d_head_qk, required_qk_tiles)
    required_v_tiles = div_ceil(d_head_v, d_head_tile_size)
    d_head_v_tile_size = div_ceil(d_head_v, required_v_tiles)
    k_seq_tile_size = min(k_seq_tile_size, seqlen_k)
    # Halve the K tile until it divides seqlen_k, e.g. 512 -> 256 for seqlen_k=768.
    while k_seq_tile_size > k_seq_tile_size_backward and seqlen_k % k_seq_tile_size != 0:
        k_seq_tile_size //= 2

    # Max section length based on buffers allocated for k_loaded, v_loaded, dk and dv
    max_d_head_n_tiles = max(div_ceil(d_head_qk, d_head_qk_tile_size), div_ceil(d_head_v, d_head_v_tile_size))
    k_seq_section_len = k_seq_section_len // power_of_2(max_d_head_n_tiles)
    # fp32 KV buffers are 2x bf16; halve the section length again so the double-buffered
    # KV sections leave room for the transpose scratch. Only changes KV blocking, not the math.
    if kernel_dtype == nl.float32:
        k_seq_section_len = max(k_seq_tile_size, k_seq_section_len // 2)

    kernel_assert(
        d_head_qk % d_head_qk_tile_size == 0,
        f"Can not create tiles of equal size for Q/K head dimension {d_head_qk}",
    )
    kernel_assert(
        d_head_v % d_head_v_tile_size == 0,
        f"Can not create tiles of equal size for V head dimension {d_head_v}",
    )
    kernel_assert(
        seqlen_k % k_seq_tile_size == 0, f"Key sequence length should be multiple of {k_seq_tile_size}, got {seqlen_k}"
    )
    kernel_assert(
        k_seq_section_len % k_seq_tile_size == 0,
        f"Key section length should be multiple of {k_seq_tile_size}, got {k_seq_section_len}",
    )
    kernel_assert(
        k_seq_tile_size % k_seq_tile_size_backward == 0,
        f"Key sequence tile size should be multiple of {k_seq_tile_size_backward}, got {k_seq_tile_size}",
    )
    kernel_assert(
        seqlen_q % q_seq_tile_size == 0,
        f"Query sequence length should be multiple of {q_seq_tile_size}, got {seqlen_q}",
    )

    # Compute tile counts
    d_head_qk_n_tiles = d_head_qk // d_head_qk_tile_size
    d_head_v_n_tiles = d_head_v // d_head_v_tile_size
    q_seq_n_tiles = seqlen_q // q_seq_tile_size
    k_seq_n_tiles = seqlen_k // k_seq_tile_size
    k_seq_fwd_bwd_multiplier = k_seq_tile_size // k_seq_tile_size_backward

    if sinks_ref is not None:
        num_sinks = sinks_ref.shape[-1] if len(sinks_ref.shape) == 3 else 1
        offset_sinks_head = num_sinks
        offset_sinks_bs = offset_sinks_head * nheads
    else:
        num_sinks, offset_sinks_bs, offset_sinks_head = 0, 0, 0

    return AttentionBwdConfig(
        # Data types
        kernel_dtype=kernel_dtype,
        mixed_dtype=mixed_dtype,
        # Tensor shapes
        bs=bs,
        nheads=nheads,
        nheads_kv=nheads_kv,
        nheads_per_kv_head=nheads // nheads_kv,
        d_head_qk=d_head_qk,
        d_head_v=d_head_v,
        seqlen_q=seqlen_q,
        seqlen_k=seqlen_k,
        # Tile sizes
        q_seq_tile_size=q_seq_tile_size,
        k_seq_tile_size=k_seq_tile_size,
        k_seq_tile_size_backward=k_seq_tile_size_backward,
        d_head_qk_tile_size=d_head_qk_tile_size,
        d_head_v_tile_size=d_head_v_tile_size,
        q_tile_group_size=q_tile_group_size,
        # Tile counts
        d_head_qk_n_tiles=d_head_qk_n_tiles,
        d_head_v_n_tiles=d_head_v_n_tiles,
        q_seq_n_tiles=q_seq_n_tiles,
        k_seq_n_tiles=k_seq_n_tiles,
        k_seq_fwd_bwd_multiplier=k_seq_fwd_bwd_multiplier,
        # Tensor offsets
        offset_q_head=d_head_qk * seqlen_q,
        offset_q_bs=nheads * d_head_qk * seqlen_q,
        offset_k_head=d_head_qk * seqlen_k,
        offset_k_bs=nheads_kv * d_head_qk * seqlen_k,
        offset_v_head=d_head_v * seqlen_k,
        offset_v_bs=nheads_kv * d_head_v * seqlen_k,
        offset_lse_head=q_seq_tile_size * q_seq_n_tiles,
        offset_lse_bs=nheads * q_seq_tile_size * q_seq_n_tiles,
        # Section length
        k_seq_section_len=k_seq_section_len,
        # Softmax scale
        softmax_scale=softmax_scale,
        # Attention sinks
        num_sinks=num_sinks,
        offset_sinks_bs=offset_sinks_bs,
        offset_sinks_head=offset_sinks_head,
        # Sequence packing
        use_sequence_packing=use_sequence_packing,
    )


def power_of_2(n: int) -> int:
    """
    Round up to nearest power of 2.

    Args:
        n (int): Input integer value.

    Returns:
        int: Smallest power of 2 greater than or equal to n.
    """
    p = 1
    while p < n:
        p *= 2
    return p


def ndarray(
    block_dim: tuple[int, ...],
    tile_shape: tuple[int, int],
    dtype: Any,
    value: float | None = None,
    buffer: Any = nl.sbuf,
) -> list:
    """
    Allocate a nested list of NKI tiles.

    Args:
        block_dim (Tuple[int, ...]): Shape of the nested list structure, e.g., (2, 3) creates
            a 2-element list where each element is a 3-element list.
        tile_shape (Tuple[int, int]): Shape of each individual tile (rows, cols).
        dtype (Any): Data type for tiles.
        value (Optional[float]): If provided, initialize tiles to this value using memset.
        buffer (Any): NKI buffer type (default: nl.sbuf).

    Returns:
        List: Nested list of nl.NkiTensor tiles with structure matching block_dim.

    Notes:
        - Creates a flattened list of tiles then reshapes to nested structure
        - All tiles are allocated with the same shape and dtype

    Example:
        >>> tiles = ndarray((2, 3), (128, 512), nl.float32)
        >>> tiles[0][1]  # Access a 128x512 tile
    """
    # Total number of tiles, used to flatten and unflatten lists.
    num_tiles = 1
    for dim_size in block_dim:
        num_tiles *= dim_size

    # Allocate tiles in a flattened list.
    tiles = []
    for _ in range(num_tiles):
        tiles.append(nl.ndarray(tile_shape, dtype=dtype, buffer=buffer))
        if value is not None:
            nisa.memset(tiles[-1], value=value)

    # Reshape flattened list of tiles to nested nd-list of tiles.
    block_dim_len = len(block_dim)
    for dim_idx in range(block_dim_len):
        dim_size = block_dim[block_dim_len - 1 - dim_idx]

        tiles_reshaped = []
        num_tiles = num_tiles // dim_size
        for tile_idx in range(num_tiles):
            tiles_reshaped.append(tiles[tile_idx * dim_size : (tile_idx + 1) * dim_size])

        tiles = tiles_reshaped

    # Remove extra dimension (due to appending slice of lists earlier)
    return tiles[0]


def transpose_tiles(
    src_tensor: nl.NkiTensor,
    dst_tensor: nl.NkiTensor,
    src_tile_size: int,
    engine: Any | None = None,
) -> None:
    """
    Transpose tiles from source to destination tensor.

    Performs nc_transpose: (P, src_tile_size) -> (src_tile_size, P) for each tile.

    Args:
        src_tensor (nl.NkiTensor): Source tensor, shape (P, src_tile_size * num_tiles).
        dst_tensor (nl.NkiTensor): Destination tensor, shape (src_tile_size, P * num_tiles).
        src_tile_size (int): Size of each tile in source's free dimension.
        engine (Optional[Any]): Optional engine for tensor_copy (e.g., nisa.scalar_engine).

    Returns:
        None
    """
    dst_tile_size = src_tensor.shape[0]
    num_tiles = src_tensor.shape[1] // src_tile_size
    out_row_size = src_tile_size

    step_size = min(nl.tile_size.psum_bank_fmax // dst_tile_size, num_tiles)

    for start_idx in range(0, num_tiles, step_size):
        chunk_size = min(step_size, num_tiles - start_idx)
        end_idx = start_idx + chunk_size

        transposed_psum = nl.ndarray(
            (out_row_size, dst_tile_size * chunk_size),
            dtype=src_tensor.dtype,
            buffer=nl.psum,
        )

        for tile_idx in range(start_idx, end_idx):
            tile_idx_local = tile_idx - start_idx

            nisa.nc_transpose(
                transposed_psum[:, tile_idx_local * dst_tile_size : (tile_idx_local + 1) * dst_tile_size],
                src_tensor[:, tile_idx * src_tile_size : (tile_idx + 1) * src_tile_size],
            )

        if engine is not None:  # pragma: no branch - callers always pass engine (L1443/1452/1784)
            nisa.tensor_copy(
                dst_tensor[:, start_idx * dst_tile_size : end_idx * dst_tile_size],
                transposed_psum,
                engine=engine,
            )
        else:
            nisa.tensor_copy(
                dst_tensor[:, start_idx * dst_tile_size : end_idx * dst_tile_size],
                transposed_psum,
            )


def compute_rowsum_single_tile(
    o_tile: nl.NkiTensor,
    dy_transposed: nl.NkiTensor,
    dy_o_partial: list[nl.NkiTensor],
    i_d_head_tile: int,
    q_seq_tile_size: int,
    d_head_v_tile_size: int,
    num_tiles: int,
) -> None:
    """
    Compute one head tile's contribution to rowsum(dO ⊙ O).

    Transposes O, multiplies element-wise with transposed dY, reduces along
    the head dimension, and stores into dy_o_partial.

    Args:
        o_tile (nl.NkiTensor): O tensor tile, shape (d_head_v_tile_size, q_seq_tile_size * num_tiles).
        dy_transposed (nl.NkiTensor): Transposed dY, shape (q_seq_tile_size, d_head_v_tile_size * num_tiles).
        dy_o_partial (List[nl.NkiTensor]): Output list of tiles, each (q_seq_tile_size, d_head_v_n_tiles).
            Results written to dy_o_partial[i][:, i_d_head_tile].
        i_d_head_tile (int): Column index in dy_o_partial to write results.
        q_seq_tile_size (int): Query sequence tile size.
        d_head_v_tile_size (int): Head dimension tile size for V/O/dY.
        num_tiles (int): Number of tiles to process.

    Returns:
        None
    """
    dy_o_mul = ndarray(block_dim=(num_tiles,), tile_shape=(q_seq_tile_size, d_head_v_tile_size), dtype=nl.float32)

    for tile_idx in range(num_tiles):
        tmp_transpose_psum = nl.ndarray((q_seq_tile_size, d_head_v_tile_size), dtype=o_tile.dtype, buffer=nl.psum)
        nisa.nc_transpose(tmp_transpose_psum, o_tile[:, tile_idx * q_seq_tile_size : (tile_idx + 1) * q_seq_tile_size])
        nisa.tensor_tensor(
            dy_o_mul[tile_idx],
            dy_transposed[:, tile_idx * d_head_v_tile_size : (tile_idx + 1) * d_head_v_tile_size],
            tmp_transpose_psum,
            op=nl.multiply,
        )

    for tile_idx in range(num_tiles):
        nisa.tensor_reduce(dy_o_partial[tile_idx][:, i_d_head_tile], op=nl.add, data=dy_o_mul[tile_idx], axis=1)


def load_kv(  # pragma: no cover - no caller in module (dead helper)
    k_ref_hbm_tile: nl.NkiTensor,
    v_ref_hbm_tile: nl.NkiTensor,
    dtype: Any,
    d_head_qk_n_tiles: int,
    d_head_v_n_tiles: int,
    d_head_qk_tile_size: int,
    d_head_v_tile_size: int,
    k_seq_tile_size: int,
    seqlen_k: int,
    offset_k: int,
    offset_v: int,
) -> tuple[list[nl.NkiTensor], list[nl.NkiTensor]]:
    """
    Load K and V tiles from HBM with potentially different head dimensions.

    Args:
        k_ref_hbm_tile (nl.NkiTensor): HBM reference for K tensor.
        v_ref_hbm_tile (nl.NkiTensor): HBM reference for V tensor.
        dtype (Any): Data type for tiles.
        d_head_qk_n_tiles (int): Number of tiles along K head dimension.
        d_head_v_n_tiles (int): Number of tiles along V head dimension.
        d_head_qk_tile_size (int): Size of each K head tile.
        d_head_v_tile_size (int): Size of each V head tile.
        k_seq_tile_size (int): Key sequence tile size.
        seqlen_k (int): Total key sequence length.
        offset_k (int): HBM byte offset for K.
        offset_v (int): HBM byte offset for V.

    Returns:
        Tuple[List[nl.NkiTensor], List[nl.NkiTensor]]: Tuple of (k_local, v_local).
            k_local has length d_head_qk_n_tiles with tiles of shape (d_head_qk_tile_size, k_seq_tile_size).
            v_local has length d_head_v_n_tiles with tiles of shape (d_head_v_tile_size, k_seq_tile_size).
    """
    k_local = ndarray(block_dim=(d_head_qk_n_tiles,), tile_shape=(d_head_qk_tile_size, k_seq_tile_size), dtype=dtype)
    v_local = ndarray(block_dim=(d_head_v_n_tiles,), tile_shape=(d_head_v_tile_size, k_seq_tile_size), dtype=dtype)

    for d_head_tile_idx in range(d_head_qk_n_tiles):
        nisa.dma_copy(
            dst=k_local[d_head_tile_idx],
            src=k_ref_hbm_tile.ap(
                pattern=[[seqlen_k, d_head_qk_tile_size], [1, k_seq_tile_size]],
                offset=offset_k + d_head_tile_idx * d_head_qk_tile_size * seqlen_k,
            ),
        )

    for d_head_tile_idx in range(d_head_v_n_tiles):
        nisa.dma_copy(
            dst=v_local[d_head_tile_idx],
            src=v_ref_hbm_tile.ap(
                pattern=[[seqlen_k, d_head_v_tile_size], [1, k_seq_tile_size]],
                offset=offset_v + d_head_tile_idx * d_head_v_tile_size * seqlen_k,
            ),
        )

    return k_local, v_local


def load_q_dy(
    q_ref_hbm_tile: nl.NkiTensor,
    dy_ref_hbm_tile: nl.NkiTensor,
    dtype: Any,
    d_head_qk_n_tiles: int,
    d_head_v_n_tiles: int,
    d_head_qk_tile_size: int,
    d_head_v_tile_size: int,
    q_seq_tile_size: int,
    seqlen_q: int,
    offset_q: int,
    offset_dy: int,
) -> tuple[list[nl.NkiTensor], list[nl.NkiTensor]]:
    """
    Load Q and dY tiles from HBM with potentially different head dimensions.

    Args:
        q_ref_hbm_tile (nl.NkiTensor): HBM reference for Q tensor.
        dy_ref_hbm_tile (nl.NkiTensor): HBM reference for dY tensor.
        dtype (Any): Data type for tiles.
        d_head_qk_n_tiles (int): Number of tiles along Q head dimension.
        d_head_v_n_tiles (int): Number of tiles along dY head dimension.
        d_head_qk_tile_size (int): Size of each Q/K head tile.
        d_head_v_tile_size (int): Size of each V/dY head tile.
        q_seq_tile_size (int): Query sequence tile size.
        seqlen_q (int): Total query sequence length.
        offset_q (int): HBM byte offset for Q.
        offset_dy (int): HBM byte offset for dY.

    Returns:
        Tuple[List[nl.NkiTensor], List[nl.NkiTensor]]: Tuple of (q_local, dy_local).
            q_local has length d_head_qk_n_tiles with tiles of shape (d_head_qk_tile_size, q_seq_tile_size).
            dy_local has length d_head_v_n_tiles with tiles of shape (d_head_v_tile_size, q_seq_tile_size).
    """
    q_local = ndarray(block_dim=(d_head_qk_n_tiles,), tile_shape=(d_head_qk_tile_size, q_seq_tile_size), dtype=dtype)
    dy_local = ndarray(block_dim=(d_head_v_n_tiles,), tile_shape=(d_head_v_tile_size, q_seq_tile_size), dtype=dtype)

    for d_head_tile_idx in range(d_head_qk_n_tiles):
        nisa.dma_copy(
            dst=q_local[d_head_tile_idx],
            src=q_ref_hbm_tile.ap(
                pattern=[[seqlen_q, d_head_qk_tile_size], [1, q_seq_tile_size]],
                offset=offset_q + d_head_tile_idx * d_head_qk_tile_size * seqlen_q,
            ),
        )

    for d_head_tile_idx in range(d_head_v_n_tiles):
        nisa.dma_copy(
            dst=dy_local[d_head_tile_idx],
            src=dy_ref_hbm_tile.ap(
                pattern=[[seqlen_q, d_head_v_tile_size], [1, q_seq_tile_size]],
                offset=offset_dy + d_head_tile_idx * d_head_v_tile_size * seqlen_q,
            ),
        )

    return q_local, dy_local


def get_required_tiles_mask(
    q_tile_group_size: int,
    use_causal_mask: bool,
    i_q_seq_tile: int,
    q_seq_tile_size: int,
    k_seq_start: int,
    i_k_seq_tile: int,
    k_seq_tile_size: int,
    sliding_window: int,
    cp_offset: int = 0,
) -> tuple[list[bool], bool]:
    """
    Determine which tiles require computation based on causal and sliding window masks.

    Args:
        q_tile_group_size (int): Number of query tiles in the group.
        use_causal_mask (bool): Whether to apply causal masking.
        i_q_seq_tile (int): Current query sequence tile index.
        q_seq_tile_size (int): Size of each query tile.
        k_seq_start (int): Starting position of key sequence.
        i_k_seq_tile (int): Current key sequence tile index.
        k_seq_tile_size (int): Size of each key tile.
        sliding_window (int): Sliding window size.
        cp_offset (int): Context parallelism offset for Q positions.

    Returns:
        Tuple[List[bool], bool]: Tuple of (tile_required, any_tile_required):
            - tile_required: List of booleans indicating if each tile needs computation.
            - any_tile_required: True if at least one tile requires computation.
    """
    tile_required = []
    any_tile_required = False

    for i_q_tile_group_size in range(q_tile_group_size):
        # Tile-level early exit: Skip tiles where no query token can attend to any key token.
        if use_causal_mask:
            # Causal: max query position >= min key position
            q_tile_max_pos = (i_q_seq_tile + i_q_tile_group_size + 1) * q_seq_tile_size - 1 + cp_offset
            k_tile_min_pos = k_seq_start + i_k_seq_tile * k_seq_tile_size
            _tile_required = q_tile_max_pos >= k_tile_min_pos

            if sliding_window > 0:
                # Sliding window: max key position >= earliest position any query can attend to
                q_tile_min_pos = (i_q_seq_tile + i_q_tile_group_size) * q_seq_tile_size + cp_offset
                k_tile_max_pos = k_seq_start + (i_k_seq_tile + 1) * k_seq_tile_size - 1
                earliest_attendable_pos = q_tile_min_pos - sliding_window + 1
                _tile_required = _tile_required and (k_tile_max_pos >= earliest_attendable_pos)

            tile_required.append(_tile_required)
            any_tile_required = any_tile_required or _tile_required
        else:
            tile_required.append(True)
            any_tile_required = True

    return tile_required, any_tile_required


def _qk_tile_needs_mask(
    use_causal_mask: bool,
    sliding_window: int,
    q_tile_idx: int,
    q_seq_tile_size: int,
    k_tile_start_pos: int,
    k_seq_tile_size: int,
    cp_offset: int,
) -> bool:
    """
    Whether a required [Q tile, K tile] score block masks out any position (causal or sliding window).

    Mirrors the trace-time checks in recompute_qk_softmax: the causal mask is a no-op when the tile's first
    query sees the K tile's last key, and the sliding-window mask is a no-op when the tile's last query
    still sees the K tile's first key.

    Args:
        use_causal_mask (bool): Whether causal masking is enabled.
        sliding_window (int): Sliding window size, 0 to disable.
        q_tile_idx (int): Global index of the Q tile.
        q_seq_tile_size (int): Q tile size.
        k_tile_start_pos (int): Global position of the K tile's first key.
        k_seq_tile_size (int): K tile size.
        cp_offset (int): Context parallelism offset for Q positions.

    Returns:
        bool: True if the block needs a mask.
    """
    if not use_causal_mask:
        return False
    min_q_pos = q_tile_idx * q_seq_tile_size + cp_offset
    max_k_pos = k_tile_start_pos + k_seq_tile_size - 1
    if min_q_pos < max_k_pos:
        return True
    if sliding_window > 0:
        max_q_pos = min_q_pos + q_seq_tile_size - 1
        if k_tile_start_pos < max_q_pos - sliding_window + 1:
            return True
    return False


def recompute_qk_softmax(
    cfg: AttentionBwdConfig,
    q_local: list[nl.NkiTensor],
    k_local: list[nl.NkiTensor],
    softmax_exp_bias: nl.NkiTensor,
    softmax_y: list[nl.NkiTensor],
    use_causal_mask: bool,
    sliding_window: int,
    tile_required: list[bool],
    q_tile_group_size: int,
    local_i_q_seq_tile: int,
    local_i_k_seq_tile: int,
    global_k_seq_offset: int = 0,
    range_select_bounds: tuple[nl.NkiTensor, nl.NkiTensor] | None = None,
    bound_min_sbuf: nl.NkiTensor | None = None,
    bound_max_sbuf: nl.NkiTensor | None = None,
    cp_offset: int = 0,
) -> None:
    """
    Compute Q @ K^T and apply softmax (recomputation for backward pass).

    Implements steps 2.1-2.4 of the backward algorithm:
        2.1: Compute Q @ K^T
        2.2: Scale is applied in the softmax exp
        2.3: Apply causal mask
        2.4: Apply softmax using exp(score - lse)

    Args:
        cfg (AttentionBwdConfig): Attention backward configuration.
        q_local (List[nl.NkiTensor]): List of Q tiles, length d_head_qk_n_tiles.
        k_local (List[nl.NkiTensor]): List of K tiles, length d_head_qk_n_tiles.
        softmax_exp_bias (nl.NkiTensor): Negative LSE values for stable softmax,
            shape (q_seq_tile_size, q_seq_n_tiles).
        softmax_y (List[nl.NkiTensor]): Output list for softmax results, length q_tile_group_size,
            each (q_seq_tile_size, k_seq_tile_size).
        use_causal_mask (bool): Whether to apply causal masking.
        sliding_window (int): Sliding window size.
        tile_required (List[bool]): Boolean mask indicating which tiles to compute.
        q_tile_group_size (int): Number of Q tiles being processed.
        local_i_q_seq_tile (int): Current Q sequence tile index.
        local_i_k_seq_tile (int): Current K sequence tile index.
        global_k_seq_offset (int): Global offset for K sequence (for tiled impl).
        bound_min_sbuf (Optional[nl.NkiTensor]): Sequence packing lower bounds in SBUF,
            shape (q_seq_tile_size, q_seq_n_tiles). None if not using sequence_packing.
        bound_max_sbuf (Optional[nl.NkiTensor]): Sequence packing upper bounds in SBUF (clamped for causal),
            shape (q_seq_tile_size, q_seq_n_tiles). None if not using sequence_packing.

    Returns:
        None
    """
    q_seq_tile_size = cfg.q_seq_tile_size
    k_seq_tile_size = cfg.k_seq_tile_size
    d_head_n_tiles = cfg.d_head_qk_n_tiles
    use_sequence_packing = cfg.use_sequence_packing

    k_tile_start_pos = global_k_seq_offset + local_i_k_seq_tile * k_seq_tile_size
    # Score tiles that need no mask feed the exp straight from PSUM, saving a PSUM -> SBUF copy on Vector. Float32
    # inputs keep the copy: their blocks are PE-bound, and reading PSUM measured up to 1.0% slower on causal ones.
    exp_reads_psum = not use_sequence_packing and range_select_bounds is None and cfg.kernel_dtype != nl.float32

    qk_res_buf = ndarray(
        block_dim=(q_tile_group_size,), tile_shape=(q_seq_tile_size, k_seq_tile_size), dtype=nl.float32
    )
    qk_psum_buf = [None] * q_tile_group_size
    for i_q_tile_group_size in range(q_tile_group_size):
        if not tile_required[i_q_tile_group_size]:
            continue

        qk_psum = nl.ndarray((q_seq_tile_size, k_seq_tile_size), buffer=nl.psum, dtype=nl.float32)

        for i_d_head_tile in range(d_head_n_tiles):
            nisa.nc_matmul(
                stationary=q_local[i_d_head_tile][
                    :, i_q_tile_group_size * q_seq_tile_size : (i_q_tile_group_size + 1) * q_seq_tile_size
                ],
                moving=k_local[i_d_head_tile],
                dst=qk_psum,
            )

        group_idx = local_i_q_seq_tile + i_q_tile_group_size
        if use_sequence_packing:
            # Fuse PSUM->SBUF copy and masking in one range_select instruction.
            # bound_max_sbuf is already clamped to min(bound_max, q+1) for causal (done in flash_attn_bwd).
            nisa.range_select(
                dst=qk_res_buf[i_q_tile_group_size],
                on_true_tile=qk_psum,
                on_false_value=_FLOAT32_MIN,
                comp_op0=nl.greater_equal,  # k_idx >= bound_min[q_idx]
                comp_op1=nl.less,  # k_idx < bound_max[q_idx]
                bound0=bound_min_sbuf[:, group_idx : group_idx + 1],
                bound1=bound_max_sbuf[:, group_idx : group_idx + 1],
                range_start=k_tile_start_pos,
            )
        else:
            unmasked = exp_reads_psum and not _qk_tile_needs_mask(
                use_causal_mask=use_causal_mask,
                sliding_window=sliding_window,
                q_tile_idx=group_idx,
                q_seq_tile_size=q_seq_tile_size,
                k_tile_start_pos=k_tile_start_pos,
                k_seq_tile_size=k_seq_tile_size,
                cp_offset=cp_offset,
            )
            if range_select_bounds is not None or unmasked:
                # Keep PSUM: range_select reads it as on_true_tile, and an unmasked tile's exp reads it directly
                qk_psum_buf[i_q_tile_group_size] = qk_psum
            else:
                nisa.tensor_copy(qk_res_buf[i_q_tile_group_size], qk_psum)

    for i_q_tile_group_size in range(q_tile_group_size):
        if not tile_required[i_q_tile_group_size]:
            continue

        group_idx = local_i_q_seq_tile + i_q_tile_group_size
        exp_src = qk_res_buf[i_q_tile_group_size]
        if exp_reads_psum and not _qk_tile_needs_mask(
            use_causal_mask=use_causal_mask,
            sliding_window=sliding_window,
            q_tile_idx=group_idx,
            q_seq_tile_size=q_seq_tile_size,
            k_tile_start_pos=k_tile_start_pos,
            k_seq_tile_size=k_seq_tile_size,
            cp_offset=cp_offset,
        ):
            exp_src = qk_psum_buf[i_q_tile_group_size]
        elif not use_sequence_packing and use_causal_mask:
            if range_select_bounds is not None:
                # Dynamic offset path: use range_select (PSUM -> SBUF)
                range_select_upper_bound, range_select_lower_bound = range_select_bounds
                k_start = local_i_k_seq_tile * k_seq_tile_size
                reduce_res = nl.ndarray((q_seq_tile_size, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.range_select(
                    qk_res_buf[i_q_tile_group_size],
                    on_true_tile=qk_psum_buf[i_q_tile_group_size],
                    on_false_value=_FLOAT32_MIN,
                    comp_op0=nl.greater_equal,
                    comp_op1=nl.less_equal,
                    bound0=range_select_lower_bound,
                    bound1=range_select_upper_bound[:q_seq_tile_size, (local_i_q_seq_tile + i_q_tile_group_size)],
                    range_start=k_start,
                )
            else:
                min_q_pos = group_idx * q_seq_tile_size + cp_offset
                max_k_pos = k_tile_start_pos + k_seq_tile_size - 1
                if min_q_pos < max_k_pos:
                    nisa.affine_select(
                        qk_res_buf[i_q_tile_group_size],
                        pattern=[[-1, k_seq_tile_size]],
                        offset=group_idx * q_seq_tile_size + cp_offset - k_tile_start_pos,
                        channel_multiplier=1,
                        cmp_op=nl.greater_equal,
                        on_true_tile=qk_res_buf[i_q_tile_group_size],
                        on_false_value=_FLOAT32_MIN,
                    )
                else:
                    nisa.tensor_copy(
                        qk_res_buf[i_q_tile_group_size][:, 0:1],
                        qk_res_buf[i_q_tile_group_size][:, 0:1],
                        engine=nisa.scalar_engine,
                    )

                if sliding_window > 0:
                    # The window's lower edge, q - sliding_window + 1, rises with the query row, so the
                    # mask is a no-op only if the tile's last row still keeps the K tile's first key.
                    min_k_pos = k_tile_start_pos
                    max_q_pos = min_q_pos + q_seq_tile_size - 1
                    earliest_attendable = max_q_pos - sliding_window + 1
                    if min_k_pos < earliest_attendable:
                        nisa.affine_select(
                            qk_res_buf[i_q_tile_group_size],
                            pattern=[[1, k_seq_tile_size]],
                            offset=k_tile_start_pos - (group_idx * q_seq_tile_size + cp_offset - sliding_window + 1),
                            channel_multiplier=-1,
                            cmp_op=nl.greater_equal,
                            on_true_tile=qk_res_buf[i_q_tile_group_size],
                            on_false_value=_FLOAT32_MIN,
                        )
                    else:
                        nisa.tensor_copy(
                            qk_res_buf[i_q_tile_group_size][:, 0:1],
                            qk_res_buf[i_q_tile_group_size][:, 0:1],
                            engine=nisa.scalar_engine,
                        )

        nisa.activation(
            dst=softmax_y[i_q_tile_group_size],
            op=nl.exp,
            data=exp_src,
            bias=softmax_exp_bias[:, (local_i_q_seq_tile + i_q_tile_group_size)],
            scale=cfg.softmax_scale,
        )


def compute_softmax_backward_dx(
    cfg: AttentionBwdConfig,
    dy_local: list[nl.NkiTensor],
    v_local: list[nl.NkiTensor],
    softmax_y: list[nl.NkiTensor],
    dy_o_sum: nl.NkiTensor,
    tile_required: list[bool],
    q_tile_group_size: int,
    softmax_dx_local: list[nl.NkiTensor],
) -> None:
    """
    Compute gradients through softmax for flash attention backward.

    Combines:
        - Step 3.2: dL/d(softmax) = dY @ V^T
        - Step 4: dL/dx = softmax * (dL/d(softmax) - D), where D = rowsum(dO ⊙ O)

    Args:
        cfg (AttentionBwdConfig): Attention backward configuration.
        dy_local (List[nl.NkiTensor]): List of dY tiles, length d_head_v_n_tiles,
            each (d_head_v_tile_size, q_seq_tile_size * q_tile_group_size).
        v_local (List[nl.NkiTensor]): List of V tiles, length d_head_v_n_tiles,
            each (d_head_v_tile_size, k_seq_tile_size).
        softmax_y (List[nl.NkiTensor]): Recomputed attention weights, length q_tile_group_size,
            each (q_seq_tile_size, k_seq_tile_size).
        dy_o_sum (nl.NkiTensor): D = rowsum(dO ⊙ O), shape (q_seq_tile_size, q_tile_group_size).
        tile_required (List[bool]): Boolean mask indicating which tiles to compute.
        q_tile_group_size (int): Number of Q tiles being processed.
        softmax_dx_local (List[nl.NkiTensor]): Output list for gradients, length q_tile_group_size,
            each (q_seq_tile_size, k_seq_tile_size).

    Returns:
        None
    """
    q_seq_tile_size = cfg.q_seq_tile_size
    k_seq_tile_size = cfg.k_seq_tile_size
    d_head_v_n_tiles = cfg.d_head_v_n_tiles

    for i_q_tile_group_size in range(q_tile_group_size):
        if not tile_required[i_q_tile_group_size]:
            continue

        # Step 3.2: Calculate the backward gradients dL/dsoftmax, where y=softmax@V.
        # Computes value projection gradient with matmul(stationary=dy, moving=v).
        softmax_dy_psum = nl.ndarray((q_seq_tile_size, k_seq_tile_size), dtype=nl.float32, buffer=nl.psum)
        for i_d_head_tile in range(d_head_v_n_tiles):
            nisa.nc_matmul(
                stationary=dy_local[i_d_head_tile][
                    :, i_q_tile_group_size * q_seq_tile_size : (i_q_tile_group_size + 1) * q_seq_tile_size
                ],
                moving=v_local[i_d_head_tile],
                dst=softmax_dy_psum,
            )

        # Step 4: Calculate the softmax backward gradients dL/dx, where y=softmax(x).
        # Computes: dL/dx = y * (dL/dy - rowsum(dO_O)), where y = softmax(x)
        nisa.scalar_tensor_tensor(
            dst=softmax_dx_local[i_q_tile_group_size],
            data=softmax_dy_psum,
            op0=nl.subtract,
            operand0=dy_o_sum[:, i_q_tile_group_size],
            op1=nl.multiply,
            operand1=softmax_y[i_q_tile_group_size],
        )


def flash_attn_bwd(
    out_dq_ref: nl.NkiTensor,
    out_dk_ref: nl.NkiTensor,
    out_dv_ref: nl.NkiTensor,
    out_dsinks_ref: nl.NkiTensor | None,
    q_ref: nl.NkiTensor,
    k_ref: nl.NkiTensor,
    v_ref: nl.NkiTensor,
    o_ref: nl.NkiTensor,
    dy_ref: nl.NkiTensor,
    lse_ref: nl.NkiTensor,
    sinks_ref: nl.NkiTensor | None,
    bound_min: nl.NkiTensor | None,
    bound_max: nl.NkiTensor | None,
    use_causal_mask: bool,
    mixed_precision: bool,
    softmax_scale: float,
    sliding_window: int,
    transpose_dv: bool = False,
    cp_offset: int = 0,
) -> None:
    """
    Flash attention backward pass.

    Processes KV sequence in sections of k_seq_section_len (max 8K) to
    manage memory for longer sequence length. Each section computes partial
    query gradients that are accumulated across sections. Also, outer loop on
    query tensor helps manage memory for large Q/KV head ratio.

    Args:
        out_dq_ref: Output dQ tensor in HBM.
        out_dk_ref: Output dK tensor in HBM.
        out_dv_ref: Output dV tensor in HBM.
        out_dsinks_ref: Output attention sinks grad tensor in HBM.
        q_ref: Input Q tensor.
        k_ref: Input K tensor.
        v_ref: Input V tensor.
        o_ref: Forward output O tensor.
        dy_ref: Gradient dO from upstream.
        lse_ref: Log-sum-exp from forward pass.
        sinks_ref: Attention sink tokens in HBM.
        use_causal_mask: Whether to apply causal masking.
        mixed_precision: Whether to use float32 for accumulations.
        softmax_scale: Attention score scaling factor.
        sliding_window: Sliding window size.

    Note:
        Parallelization is across batch * nheads_kv dimension.
        dQ is written incrementally and reloaded for each K section.
    """
    cfg = setup_config(
        q_ref=q_ref,
        k_ref=k_ref,
        v_ref=v_ref,
        sinks_ref=sinks_ref,
        mixed_precision=mixed_precision,
        softmax_scale=softmax_scale,
        use_sequence_packing=bound_min is not None,
    )

    # Common variables
    bs = cfg.bs
    seqlen_k = cfg.seqlen_k
    seqlen_q = cfg.seqlen_q
    nheads_kv = cfg.nheads_kv
    nheads_per_kv_head = cfg.nheads_per_kv_head

    d_head_qk_n_tiles = cfg.d_head_qk_n_tiles
    d_head_v_n_tiles = cfg.d_head_v_n_tiles
    d_head_qk_tile_size = cfg.d_head_qk_tile_size
    d_head_v_tile_size = cfg.d_head_v_tile_size
    k_seq_tile_size = cfg.k_seq_tile_size
    q_seq_tile_size = cfg.q_seq_tile_size
    q_seq_n_tiles = cfg.q_seq_n_tiles

    kernel_dtype = cfg.kernel_dtype
    mixed_dtype = cfg.mixed_dtype

    # Load sequence_packing bound vectors from HBM into SBUF once (shape: (q_seq_tile_size, bs * q_seq_n_tiles))
    # Laid out as [batch0_tile0, batch0_tile1, ..., batch1_tile0, ...] along the free dim.
    # For causal, bound_max is clamped to min(bound_max[q], q+1) so range_select handles both cases uniformly.
    bound_min_sbuf = None
    bound_max_sbuf = None
    if cfg.use_sequence_packing:
        bound_min_sbuf = nl.ndarray((q_seq_tile_size, bs * q_seq_n_tiles), dtype=nl.float32, buffer=nl.sbuf)
        bound_max_sbuf = nl.ndarray((q_seq_tile_size, bs * q_seq_n_tiles), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=bound_min_sbuf,
            src=bound_min.reshape((bs * q_seq_n_tiles, q_seq_tile_size)).permute((1, 0)),
        )
        nisa.dma_copy(
            dst=bound_max_sbuf,
            src=bound_max.reshape((bs * q_seq_n_tiles, q_seq_tile_size)).permute((1, 0)),
        )
        # Causal/SWA clamping: iota pattern repeats per batch, so clamp each batch slice separately
        causal_ub = None
        sliding_window_lower_bound = None
        if use_causal_mask:
            causal_ub = nl.ndarray((q_seq_tile_size, q_seq_n_tiles), dtype=nl.float32, buffer=nl.sbuf)
            nisa.iota(causal_ub, pattern=[[q_seq_tile_size, q_seq_n_tiles]], offset=1 + cp_offset, channel_multiplier=1)
        if sliding_window > 0:
            sliding_window_lower_bound = nl.ndarray((q_seq_tile_size, q_seq_n_tiles), dtype=nl.float32, buffer=nl.sbuf)
            nisa.iota(
                sliding_window_lower_bound,
                pattern=[[q_seq_tile_size, q_seq_n_tiles]],
                offset=-(sliding_window - 1) + cp_offset,
                channel_multiplier=1,
            )
        for b in range(bs):
            b_slice = slice(b * q_seq_n_tiles, (b + 1) * q_seq_n_tiles)
            if causal_ub is not None:
                nisa.tensor_tensor(bound_max_sbuf[:, b_slice], bound_max_sbuf[:, b_slice], causal_ub, op=nl.minimum)
            if sliding_window_lower_bound is not None:
                nisa.tensor_tensor(
                    bound_min_sbuf[:, b_slice], bound_min_sbuf[:, b_slice], sliding_window_lower_bound, op=nl.maximum
                )

    # Calculate start and end indices for sharded input
    if nl.program_ndim() == 0:
        num_shards, shard_id = 1, 0
    else:
        num_shards, shard_id = nl.num_programs(0), nl.program_id(0)

    shard_size = div_ceil(bs * nheads_kv, num_shards)
    start_idx = shard_id * shard_size
    end_idx = min(start_idx + shard_size, bs * nheads_kv)

    for sample_idx in range(start_idx, end_idx):
        batch_id, head_id = divmod(sample_idx, nheads_kv)

        # Extract batch-specific bounds slice
        bound_min_sbuf_slice = None
        bound_max_sbuf_slice = None
        if cfg.use_sequence_packing:
            b_slice = slice(batch_id * q_seq_n_tiles, (batch_id + 1) * q_seq_n_tiles)
            bound_min_sbuf_slice = bound_min_sbuf[:, b_slice]
            bound_max_sbuf_slice = bound_max_sbuf[:, b_slice]

        dy_o_sum = ndarray(
            block_dim=(nheads_per_kv_head,), tile_shape=(q_seq_tile_size, q_seq_n_tiles), dtype=nl.float32, value=0.0
        )

        # Step 2.4 Prefetch exp bias for softmax
        softmax_exp_bias = ndarray(
            block_dim=(nheads_per_kv_head,), tile_shape=(q_seq_tile_size, q_seq_n_tiles), dtype=mixed_dtype
        )
        for i_q_head in range(nheads_per_kv_head):
            offset_lse = batch_id * cfg.offset_lse_bs + (head_id * nheads_per_kv_head + i_q_head) * cfg.offset_lse_head
            nisa.dma_copy(
                dst=softmax_exp_bias[i_q_head],
                src=lse_ref.ap(
                    pattern=[[q_seq_n_tiles, q_seq_tile_size], [1, q_seq_n_tiles]],
                    offset=offset_lse,
                ),
            )
            nisa.tensor_scalar(softmax_exp_bias[i_q_head], softmax_exp_bias[i_q_head], nl.multiply, -1.0)

        # Double buffer K/V: prefetch next section while computing on current section.
        max_section_len = min(cfg.k_seq_section_len, seqlen_k)
        kv_k_buf_0 = ndarray(
            block_dim=(d_head_qk_n_tiles,), tile_shape=(d_head_qk_tile_size, max_section_len), dtype=kernel_dtype
        )
        kv_v_buf_0 = ndarray(
            block_dim=(d_head_v_n_tiles,), tile_shape=(d_head_v_tile_size, max_section_len), dtype=kernel_dtype
        )
        kv_k_buf_1 = ndarray(
            block_dim=(d_head_qk_n_tiles,), tile_shape=(d_head_qk_tile_size, max_section_len), dtype=kernel_dtype
        )
        kv_v_buf_1 = ndarray(
            block_dim=(d_head_v_n_tiles,), tile_shape=(d_head_v_tile_size, max_section_len), dtype=kernel_dtype
        )

        # Prefetch first section into buffer 0
        for i_d_head_tile in range(d_head_qk_n_tiles):
            nisa.dma_copy(
                dst=kv_k_buf_0[i_d_head_tile],
                src=k_ref[
                    batch_id,
                    head_id,
                    i_d_head_tile * d_head_qk_tile_size : (i_d_head_tile + 1) * d_head_qk_tile_size,
                    0:max_section_len,
                ],
            )
        for i_d_head_tile in range(d_head_v_n_tiles):
            nisa.dma_copy(
                dst=kv_v_buf_0[i_d_head_tile],
                src=v_ref[
                    batch_id,
                    head_id,
                    i_d_head_tile * d_head_v_tile_size : (i_d_head_tile + 1) * d_head_v_tile_size,
                    0:max_section_len,
                ],
            )

        # Pre-allocate transposed Q and dY buffers with block dim folded into free dim.
        # When SBUF budget allows (d_head_qk_n_tiles <= 1, i.e. dh <= 128), pin at explicit
        # addresses so the coloring allocator cannot rotate them, preventing anti-dep stalls
        # with dk/dv DMA. For dh=256 (d_head_qk_n_tiles=2) the two pinned buffers would consume
        # 2 * 128 * 256 * dtype_bytes of SBUF address space, causing OOM (NCC_EGCA111).
        trans_q_stride = d_head_qk_tile_size * cfg.q_tile_group_size
        trans_q_f = trans_q_stride * d_head_qk_n_tiles
        trans_dy_stride = d_head_v_tile_size * cfg.q_tile_group_size
        trans_dy_f = trans_dy_stride * d_head_v_n_tiles
        dtype_bytes = 4 if kernel_dtype == nl.float32 else 2
        trans_q_bytes = trans_q_f * dtype_bytes
        if d_head_qk_n_tiles <= 1 and d_head_v_n_tiles <= 1:
            trans_q_pinned = nl.ndarray(
                (q_seq_tile_size, trans_q_f), dtype=kernel_dtype, buffer=nl.sbuf, address=(0, 0)
            )
            dy_trans_pinned = nl.ndarray(
                (q_seq_tile_size, trans_dy_f), dtype=kernel_dtype, buffer=nl.sbuf, address=(0, trans_q_bytes)
            )
        else:
            trans_q_pinned = nl.ndarray((q_seq_tile_size, trans_q_f), dtype=kernel_dtype, buffer=nl.sbuf)
            dy_trans_pinned = nl.ndarray((q_seq_tile_size, trans_dy_f), dtype=kernel_dtype, buffer=nl.sbuf)

        kv_k_bufs = [kv_k_buf_0, kv_k_buf_1]
        kv_v_bufs = [kv_v_buf_0, kv_v_buf_1]

        for k_seq_start in range(0, seqlen_k, cfg.k_seq_section_len):
            section_idx = k_seq_start // cfg.k_seq_section_len
            cur_k_section_len = min(cfg.k_seq_section_len, seqlen_k - k_seq_start)
            cur_k_seq_n_tiles = cur_k_section_len // k_seq_tile_size

            cur = section_idx % 2
            k_loaded = kv_k_bufs[cur]
            v_loaded = kv_v_bufs[cur]

            # Prefetch next section into the other buffer
            next_k_start = k_seq_start + cfg.k_seq_section_len
            if next_k_start < seqlen_k:
                next_section_len = min(cfg.k_seq_section_len, seqlen_k - next_k_start)
                next_buf_idx = 1 - cur
                next_k_buf = kv_k_bufs[next_buf_idx]
                next_v_buf = kv_v_bufs[next_buf_idx]
                for i_d_head_tile in range(d_head_qk_n_tiles):
                    nisa.dma_copy(
                        # Slice dst to the actual transfer width: the final tail section can be
                        # shorter than the full-size buffer (max_section_len) when seqlen_k is not
                        # a multiple of k_seq_section_len, so dst must match src's element count.
                        dst=next_k_buf[i_d_head_tile][:, :next_section_len],
                        src=k_ref[
                            batch_id,
                            head_id,
                            i_d_head_tile * d_head_qk_tile_size : (i_d_head_tile + 1) * d_head_qk_tile_size,
                            next_k_start : next_k_start + next_section_len,
                        ],
                    )
                for i_d_head_tile in range(d_head_v_n_tiles):
                    nisa.dma_copy(
                        dst=next_v_buf[i_d_head_tile][:, :next_section_len],
                        src=v_ref[
                            batch_id,
                            head_id,
                            i_d_head_tile * d_head_v_tile_size : (i_d_head_tile + 1) * d_head_v_tile_size,
                            next_k_start : next_k_start + next_section_len,
                        ],
                    )

            dk_local_reduced = ndarray(
                block_dim=(d_head_qk_n_tiles,), tile_shape=(d_head_qk_tile_size, cur_k_section_len), dtype=mixed_dtype
            )
            dv_local_reduced = ndarray(
                block_dim=(d_head_v_n_tiles,), tile_shape=(d_head_v_tile_size, cur_k_section_len), dtype=mixed_dtype
            )
            memset_chunk = k_seq_tile_size  # 128-element chunks for pipelined memset
            for i_d_head_tile in range(d_head_qk_n_tiles):
                for i_chunk in range(cur_k_section_len // memset_chunk):
                    nisa.memset(
                        dk_local_reduced[i_d_head_tile][:, i_chunk * memset_chunk : (i_chunk + 1) * memset_chunk],
                        value=0.0,
                    )
            for i_d_head_tile in range(d_head_v_n_tiles):
                for i_chunk in range(cur_k_section_len // memset_chunk):
                    nisa.memset(
                        dv_local_reduced[i_d_head_tile][:, i_chunk * memset_chunk : (i_chunk + 1) * memset_chunk],
                        value=0.0,
                    )

            # Blocks of this section: (Q tile group, K tile) pairs that some Q tile reaches, over all Q heads
            n_section_blocks = 0
            for i_q_seq_tile in range(0, q_seq_n_tiles, cfg.q_tile_group_size):
                cur_q_tile_group_size = min(cfg.q_tile_group_size, q_seq_n_tiles - i_q_seq_tile)
                for i_k_seq_tile in range(cur_k_seq_n_tiles):
                    _, any_tile_required = get_required_tiles_mask(
                        q_tile_group_size=cur_q_tile_group_size,
                        use_causal_mask=use_causal_mask,
                        i_q_seq_tile=i_q_seq_tile,
                        q_seq_tile_size=q_seq_tile_size,
                        k_seq_start=k_seq_start,
                        i_k_seq_tile=i_k_seq_tile,
                        k_seq_tile_size=k_seq_tile_size,
                        sliding_window=sliding_window,
                        cp_offset=cp_offset,
                    )
                    if any_tile_required:
                        n_section_blocks += nheads_per_kv_head
            # The memsets above zero the section's dK and dV on Vector, K tile by K tile. In a section with fewer
            # blocks than half its K tiles they make Vector the busiest engine, so the dS^T copies stay on Scalar:
            # with 2 blocks in 5 to 16 K tiles, that measured up to 3.3% faster than alternating them.
            alternate_dst_copy = 2 * n_section_blocks >= cur_k_seq_n_tiles

            for i_q_head in range(nheads_per_kv_head):
                q_head_offset = head_id * nheads_per_kv_head

                # Setup dq tensor (initialize with zero for the first iteration, reload otherwise)
                for i_q_seq_tile in range(0, q_seq_n_tiles, cfg.q_tile_group_size):
                    cur_q_tile_group_size = min(cfg.q_tile_group_size, q_seq_n_tiles - i_q_seq_tile)

                    # Q tiles of the group that some K tile of this section reaches
                    q_has_k = [False] * cur_q_tile_group_size
                    for i_k_seq_tile in range(cur_k_seq_n_tiles):
                        tile_required, _ = get_required_tiles_mask(
                            q_tile_group_size=cur_q_tile_group_size,
                            use_causal_mask=use_causal_mask,
                            i_q_seq_tile=i_q_seq_tile,
                            q_seq_tile_size=q_seq_tile_size,
                            k_seq_start=k_seq_start,
                            i_k_seq_tile=i_k_seq_tile,
                            k_seq_tile_size=k_seq_tile_size,
                            sliding_window=sliding_window,
                            cp_offset=cp_offset,
                        )
                        for i_q_tile_group_size in range(cur_q_tile_group_size):
                            q_has_k[i_q_tile_group_size] = (
                                q_has_k[i_q_tile_group_size] or tile_required[i_q_tile_group_size]
                            )
                    group_has_k = any(q_has_k)
                    if k_seq_start > 0 and not group_has_k:
                        # No K tile of this section reaches the group, so its dQ stays as the earlier sections
                        # wrote it: skip its reload, Q and dY loads and store. The reload otherwise waits behind
                        # the previous section's dK/dV stores, which made 512 queries against 8704 keys slower.
                        continue

                    offset_q = batch_id * cfg.offset_q_bs + (i_q_head + q_head_offset) * cfg.offset_q_head
                    offset_dy = (
                        batch_id * cfg.nheads * cfg.d_head_v * seqlen_q
                        + (i_q_head + q_head_offset) * cfg.d_head_v * seqlen_q
                    )

                    dq_local = ndarray(
                        block_dim=(d_head_qk_n_tiles,),
                        tile_shape=(d_head_qk_tile_size, q_seq_tile_size * cur_q_tile_group_size),
                        dtype=mixed_dtype,
                        value=0.0 if k_seq_start == 0 else None,
                    )
                    if k_seq_start > 0:
                        for i_d_head_tile in range(d_head_qk_n_tiles):
                            nisa.dma_copy(
                                dq_local[i_d_head_tile],
                                out_dq_ref[
                                    batch_id,
                                    i_q_head + q_head_offset,
                                    i_d_head_tile * d_head_qk_tile_size : (i_d_head_tile + 1) * d_head_qk_tile_size,
                                    i_q_seq_tile * q_seq_tile_size : (i_q_seq_tile + cur_q_tile_group_size)
                                    * q_seq_tile_size,
                                ],
                            )

                    # Load and transpose q, dy
                    q_local, dy_local = load_q_dy(
                        q_ref_hbm_tile=q_ref,
                        dy_ref_hbm_tile=dy_ref,
                        dtype=cfg.kernel_dtype,
                        d_head_qk_n_tiles=d_head_qk_n_tiles,
                        d_head_v_n_tiles=d_head_v_n_tiles,
                        d_head_qk_tile_size=d_head_qk_tile_size,
                        d_head_v_tile_size=d_head_v_tile_size,
                        q_seq_tile_size=q_seq_tile_size * cur_q_tile_group_size,
                        seqlen_q=seqlen_q,
                        offset_q=offset_q + i_q_seq_tile * q_seq_tile_size,
                        offset_dy=offset_dy + i_q_seq_tile * q_seq_tile_size,
                    )

                    for i_d_head_tile in range(d_head_qk_n_tiles):
                        tq_start = i_d_head_tile * trans_q_stride
                        tq_end = tq_start + d_head_qk_tile_size * cur_q_tile_group_size
                        transpose_tiles(
                            src_tensor=q_local[i_d_head_tile],
                            dst_tensor=trans_q_pinned[:, tq_start:tq_end],
                            src_tile_size=q_seq_tile_size,
                            engine=nisa.scalar_engine,
                        )
                    for i_d_head_tile in range(d_head_v_n_tiles):
                        tdy_start = i_d_head_tile * trans_dy_stride
                        tdy_end = tdy_start + d_head_v_tile_size * cur_q_tile_group_size
                        transpose_tiles(
                            src_tensor=dy_local[i_d_head_tile],
                            dst_tensor=dy_trans_pinned[:, tdy_start:tdy_end],
                            src_tile_size=q_seq_tile_size,
                            engine=nisa.scalar_engine,
                        )

                    # Compute dy_o_sum for current q tiles
                    if k_seq_start == 0:
                        o_local = ndarray(
                            block_dim=(d_head_v_n_tiles,),
                            tile_shape=(d_head_v_tile_size, q_seq_tile_size * cur_q_tile_group_size),
                            dtype=o_ref.dtype,
                        )  # o
                        for i_d_head_tile in range(d_head_v_n_tiles):
                            nisa.dma_copy(
                                dst=o_local[i_d_head_tile],
                                src=o_ref[
                                    batch_id,
                                    i_q_head + q_head_offset,
                                    i_d_head_tile * d_head_v_tile_size : (i_d_head_tile + 1) * d_head_v_tile_size,
                                    i_q_seq_tile * q_seq_tile_size : (i_q_seq_tile + cur_q_tile_group_size)
                                    * q_seq_tile_size,
                                ],
                            )

                        dy_o_partial = ndarray(
                            block_dim=(cur_q_tile_group_size,),
                            tile_shape=(q_seq_tile_size, d_head_v_n_tiles),
                            dtype=nl.float32,
                        )
                        for i_d_head_tile in range(d_head_v_n_tiles):
                            tdy_start = i_d_head_tile * trans_dy_stride
                            tdy_end = tdy_start + d_head_v_tile_size * cur_q_tile_group_size
                            compute_rowsum_single_tile(
                                o_tile=o_local[i_d_head_tile],
                                dy_transposed=dy_trans_pinned[:, tdy_start:tdy_end],
                                dy_o_partial=dy_o_partial,
                                i_d_head_tile=i_d_head_tile,
                                q_seq_tile_size=q_seq_tile_size,
                                d_head_v_tile_size=d_head_v_tile_size,
                                num_tiles=cur_q_tile_group_size,
                            )

                        # reduce along all head tile results
                        for i_q_tile_group_size in range(cur_q_tile_group_size):
                            nisa.tensor_reduce(
                                dy_o_sum[i_q_head][:, i_q_seq_tile + i_q_tile_group_size],
                                op=nl.add,
                                data=dy_o_partial[i_q_tile_group_size],
                                axis=1,
                            )

                    # dQ accumulates in PSUM across this section's K tiles and is added to dq_local once. A Q tile
                    # that no K tile of the section reaches gets no matmul, so its columns are zeroed instead
                    # (matmuls must not accumulate onto a memset location); a Q tile group that none reaches
                    # skips the accumulators. Float32 inputs keep one add per K tile: their slower matmuls make
                    # the PE the bottleneck, and the accumulators measured slower there.
                    dq_psum_acc = None
                    if kernel_dtype != nl.float32 and group_has_k:
                        dq_psum_acc = []
                        for i_d_head_tile in range(d_head_qk_n_tiles):
                            dq_acc = nl.ndarray(
                                (d_head_qk_tile_size, q_seq_tile_size * cur_q_tile_group_size),
                                dtype=nl.float32,
                                buffer=nl.psum,
                            )
                            for i_q_tile_group_size in range(cur_q_tile_group_size):
                                if not q_has_k[i_q_tile_group_size]:
                                    nisa.memset(
                                        dq_acc[
                                            :,
                                            i_q_tile_group_size * q_seq_tile_size : (i_q_tile_group_size + 1)
                                            * q_seq_tile_size,
                                        ],
                                        value=0.0,
                                    )
                            dq_psum_acc.append(dq_acc)

                    # Compute dq, dk, dv tiles
                    for i_k_seq_tile in range(cur_k_seq_n_tiles):
                        tile_required, any_tile_required = get_required_tiles_mask(
                            q_tile_group_size=cur_q_tile_group_size,
                            use_causal_mask=use_causal_mask,
                            i_q_seq_tile=i_q_seq_tile,
                            q_seq_tile_size=q_seq_tile_size,
                            k_seq_start=k_seq_start,
                            i_k_seq_tile=i_k_seq_tile,
                            k_seq_tile_size=k_seq_tile_size,
                            sliding_window=sliding_window,
                            cp_offset=cp_offset,
                        )

                        if any_tile_required:
                            v_local, k_local = [], []
                            for i_d_head_tile in range(d_head_qk_n_tiles):
                                k_local.append(
                                    k_loaded[i_d_head_tile][
                                        :, i_k_seq_tile * k_seq_tile_size : (i_k_seq_tile + 1) * k_seq_tile_size
                                    ]
                                )
                            for i_d_head_tile in range(d_head_v_n_tiles):
                                v_local.append(
                                    v_loaded[i_d_head_tile][
                                        :, i_k_seq_tile * k_seq_tile_size : (i_k_seq_tile + 1) * k_seq_tile_size
                                    ]
                                )

                            _flash_attn_bwd_core(
                                cfg=cfg,
                                q_local=q_local,
                                k_local=k_local,
                                v_local=v_local,
                                dy_local=dy_local,
                                dk_local_reduced=dk_local_reduced,
                                dv_local_reduced=dv_local_reduced,
                                dq_local=dq_local,
                                softmax_exp_bias=softmax_exp_bias[i_q_head],
                                dy_o_sum=dy_o_sum[i_q_head][:, i_q_seq_tile : i_q_seq_tile + cur_q_tile_group_size],
                                trans_q_local=trans_q_pinned,
                                trans_dy=dy_trans_pinned,
                                local_i_q_seq_tile=i_q_seq_tile,
                                local_i_k_seq_tile=i_k_seq_tile,
                                use_causal_mask=use_causal_mask,
                                sliding_window=sliding_window,
                                tile_required=tile_required,
                                q_tile_group_size=cur_q_tile_group_size,
                                global_k_seq_offset=k_seq_start,
                                bound_min_sbuf=bound_min_sbuf_slice,
                                bound_max_sbuf=bound_max_sbuf_slice,
                                cp_offset=cp_offset,
                                dq_psum_acc=dq_psum_acc,
                                alternate_dst_copy=alternate_dst_copy,
                            )

                    if dq_psum_acc is not None:
                        for i_d_head_tile in range(d_head_qk_n_tiles):
                            nisa.scalar_tensor_tensor(
                                dst=dq_local[i_d_head_tile],
                                data=dq_psum_acc[i_d_head_tile],
                                op0=nl.multiply,
                                operand0=cfg.softmax_scale,
                                op1=nl.add,
                                operand1=dq_local[i_d_head_tile],
                            )

                    # Write dq
                    for i_d_head_tile in range(d_head_qk_n_tiles):
                        nisa.dma_copy(
                            out_dq_ref[
                                batch_id,
                                i_q_head + q_head_offset,
                                i_d_head_tile * d_head_qk_tile_size : (i_d_head_tile + 1) * d_head_qk_tile_size,
                                i_q_seq_tile * q_seq_tile_size : (i_q_seq_tile + cur_q_tile_group_size)
                                * q_seq_tile_size,
                            ],
                            dq_local[i_d_head_tile],
                        )

            # Write dk, dv
            for i_d_head_tile in range(d_head_qk_n_tiles):
                nisa.dma_copy(
                    out_dk_ref[
                        batch_id,
                        head_id,
                        i_d_head_tile * d_head_qk_tile_size : (i_d_head_tile + 1) * d_head_qk_tile_size,
                        k_seq_start : k_seq_start + cur_k_section_len,
                    ],
                    dk_local_reduced[i_d_head_tile],
                )

            # Write dv: [bs, seqlen_k, nheads_kv, d_head_v] if transpose_dv, else [bs, nheads_kv, d_head_v, seqlen_k]
            if transpose_dv:
                d_head_v = cfg.d_head_v
                # out_dv_ref is [bs, seqlen_k, nheads_kv, d_head_v]
                seq_chunk = min(nl.tile_size.pmax, cur_k_section_len)
                n_seq_chunks = cur_k_section_len // seq_chunk
                for i_d_head_tile in range(d_head_v_n_tiles):
                    for i_seq_chunk in range(n_seq_chunks):
                        src_chunk = dv_local_reduced[i_d_head_tile][
                            :, i_seq_chunk * seq_chunk : (i_seq_chunk + 1) * seq_chunk
                        ]
                        transposed_chunk = nl.ndarray(
                            (seq_chunk, d_head_v_tile_size), dtype=src_chunk.dtype, buffer=nl.psum
                        )
                        nisa.nc_transpose(transposed_chunk, src_chunk)
                        dst_chunk = nl.ndarray((seq_chunk, d_head_v_tile_size), dtype=src_chunk.dtype, buffer=nl.sbuf)
                        nisa.tensor_copy(dst_chunk, transposed_chunk)
                        seq_offset = k_seq_start + i_seq_chunk * seq_chunk
                        nisa.dma_copy(
                            out_dv_ref[
                                batch_id,
                                seq_offset : seq_offset + seq_chunk,
                                head_id,
                                i_d_head_tile * d_head_v_tile_size : (i_d_head_tile + 1) * d_head_v_tile_size,
                            ],
                            dst_chunk,
                        )
            else:
                for i_d_head_tile in range(d_head_v_n_tiles):
                    nisa.dma_copy(
                        out_dv_ref[
                            batch_id,
                            head_id,
                            i_d_head_tile * d_head_v_tile_size : (i_d_head_tile + 1) * d_head_v_tile_size,
                            k_seq_start : k_seq_start + cur_k_section_len,
                        ],
                        dv_local_reduced[i_d_head_tile],
                    )

        # Compute attention sinks grad
        if cfg.num_sinks > 0:
            dsinks_local = nl.ndarray((q_seq_tile_size, nheads_per_kv_head, cfg.num_sinks), dtype=mixed_dtype)
            nisa.memset(dsinks_local, value=0.0)

            # Load sinks
            sink_sigma = nl.ndarray((q_seq_tile_size, nheads_per_kv_head, cfg.num_sinks), dtype=mixed_dtype)
            nisa.dma_copy(
                sink_sigma,
                sinks_ref.ap(
                    pattern=[
                        [0, q_seq_tile_size],
                        [cfg.num_sinks, nheads_per_kv_head],
                        [1, cfg.num_sinks],
                    ],
                    offset=batch_id * cfg.offset_sinks_bs + head_id * nheads_per_kv_head * cfg.offset_sinks_head,
                ),
            )

            # Compute dsinks
            for i_q_head in range(nheads_per_kv_head):
                for i_q_seq_tile in range(q_seq_n_tiles):
                    p_sink = nl.ndarray((q_seq_tile_size, cfg.num_sinks), dtype=cfg.mixed_dtype)
                    nisa.activation(
                        dst=p_sink,
                        op=nl.exp,
                        data=sink_sigma[:, i_q_head],
                        bias=softmax_exp_bias[i_q_head][:, i_q_seq_tile],
                        scale=1.0,
                    )

                    nisa.scalar_tensor_tensor(
                        dsinks_local[:, i_q_head],
                        data=p_sink,
                        op0=nl.multiply,
                        operand0=dy_o_sum[i_q_head][:, i_q_seq_tile],
                        op1=nl.subtract,
                        operand1=dsinks_local[:, i_q_head],
                        reverse1=True,
                    )

            # Write dsinks
            dsinks_reduced = nl.ndarray((1, nheads_per_kv_head, cfg.num_sinks), dtype=mixed_dtype)
            nisa.tensor_partition_reduce(dsinks_reduced, nl.add, dsinks_local)
            nisa.dma_copy(
                out_dsinks_ref.ap(
                    pattern=[[0, 1], [cfg.num_sinks, nheads_per_kv_head], [1, cfg.num_sinks]],
                    offset=batch_id * cfg.offset_sinks_bs + head_id * nheads_per_kv_head * cfg.offset_sinks_head,
                ),
                dsinks_reduced,
            )


def _flash_attn_bwd_core(
    cfg: AttentionBwdConfig,
    q_local: list[nl.NkiTensor],
    k_local: list[nl.NkiTensor],
    v_local: list[nl.NkiTensor],
    dy_local: list[nl.NkiTensor],
    dk_local_reduced: list[nl.NkiTensor],
    dv_local_reduced: list[nl.NkiTensor],
    dq_local: list[nl.NkiTensor],
    softmax_exp_bias: nl.NkiTensor,
    dy_o_sum: nl.NkiTensor,
    trans_q_local: nl.NkiTensor,
    trans_dy: nl.NkiTensor,
    local_i_q_seq_tile: int,
    local_i_k_seq_tile: int,
    use_causal_mask: bool,
    sliding_window: int,
    tile_required: list[bool],
    q_tile_group_size: int = 1,
    global_k_seq_offset: int = 0,
    range_select_bounds: tuple[nl.NkiTensor, nl.NkiTensor] | None = None,
    bound_min_sbuf: nl.NkiTensor | None = None,
    bound_max_sbuf: nl.NkiTensor | None = None,
    cp_offset: int = 0,
    dq_psum_acc: list[nl.NkiTensor] | None = None,
    alternate_dst_copy: bool = True,
) -> None:
    """
    Core backward pass computation for flash attention.

    Args:
        cfg: Attention backward configuration.
        q_local: Unscaled Q tiles, length d_head_qk_n_tiles.
        k_local: K tiles for current section, length d_head_qk_n_tiles.
        v_local: V tiles for current section, length d_head_v_n_tiles.
        dy_local: Gradient dO tiles, length d_head_v_n_tiles.
        dk_local_reduced: Accumulator for dK (sbuf), covers full K section.
        dv_local_reduced: Accumulator for dV (sbuf), covers full K section.
        dq_local: Accumulator for dQ (sbuf), covers current Q tile group.
        softmax_exp_bias: Negative LSE for stable softmax.
        dy_o_sum: D = rowsum(dO ⊙ O) for softmax backward.
        trans_q_local: Pre-transposed Q (block dim folded into free dim).
        trans_dy: Pre-transposed dY (block dim folded into free dim).
        local_i_q_seq_tile: Current Q sequence tile index.
        local_i_k_seq_tile: Current K sequence tile index within section.
        use_causal_mask: Whether to apply causal masking.
        sliding_window: Sliding window size.
        tile_required: Boolean mask indicating which tiles to compute.
        q_tile_group_size: Number of Q tiles being processed.
        global_k_seq_offset: Global offset for K sequence position.
        cp_offset: Context parallelism offset for Q positions.
        dq_psum_acc: PSUM dQ accumulators of the Q tile group, length d_head_qk_n_tiles, each
            (d_head_qk_tile_size, q_seq_tile_size * q_tile_group_size). The dQ matmuls accumulate into them
            and the caller adds them to dq_local once. None to add this call's dQ to dq_local here.
        alternate_dst_copy: Whether the dS^T PSUM -> SBUF copies alternate between the Vector and Scalar
            engines (not for float32 inputs). False keeps them all on Scalar.
    """
    q_seq_tile_size = cfg.q_seq_tile_size
    k_seq_tile_size = cfg.k_seq_tile_size
    k_seq_tile_size_backward = cfg.k_seq_tile_size_backward
    k_seq_fwd_bwd_tile_multiplier = cfg.k_seq_fwd_bwd_multiplier
    d_head_qk_n_tiles = cfg.d_head_qk_n_tiles
    d_head_v_n_tiles = cfg.d_head_v_n_tiles
    d_head_qk_tile_size = cfg.d_head_qk_tile_size
    d_head_v_tile_size = cfg.d_head_v_tile_size
    kernel_dtype = cfg.kernel_dtype
    trans_q_stride = d_head_qk_tile_size * cfg.q_tile_group_size
    trans_dy_stride = d_head_v_tile_size * cfg.q_tile_group_size

    # Step 2. Recompute (softmax(Q^T@K))
    softmax_y = ndarray(
        block_dim=(q_tile_group_size,), tile_shape=(q_seq_tile_size, k_seq_tile_size), dtype=cfg.mixed_dtype
    )
    recompute_qk_softmax(
        cfg=cfg,
        q_local=q_local,
        k_local=k_local,
        softmax_exp_bias=softmax_exp_bias,
        softmax_y=softmax_y,
        use_causal_mask=use_causal_mask,
        sliding_window=sliding_window,
        tile_required=tile_required,
        q_tile_group_size=q_tile_group_size,
        local_i_q_seq_tile=local_i_q_seq_tile,
        local_i_k_seq_tile=local_i_k_seq_tile,
        global_k_seq_offset=global_k_seq_offset,
        range_select_bounds=range_select_bounds,
        bound_min_sbuf=bound_min_sbuf,
        bound_max_sbuf=bound_max_sbuf,
        cp_offset=cp_offset,
    )

    if cfg.mixed_dtype == kernel_dtype:
        softmax_y_mm = softmax_y
    else:
        softmax_y_mm = ndarray(
            block_dim=(q_tile_group_size,), tile_shape=(q_seq_tile_size, k_seq_tile_size), dtype=kernel_dtype
        )
        for i_q_tile_group_size in range(q_tile_group_size):
            if not tile_required[i_q_tile_group_size]:
                continue
            # Alternate the cast between the Vector and Scalar engines to balance their load
            if i_q_tile_group_size % 2 == 1:
                nisa.tensor_copy(
                    softmax_y_mm[i_q_tile_group_size],
                    softmax_y[i_q_tile_group_size],
                    engine=nisa.scalar_engine,
                )
            else:
                nisa.tensor_copy(softmax_y_mm[i_q_tile_group_size], softmax_y[i_q_tile_group_size])

    # Step 3.1: Calculate dV, with matmul(stationary=dy, moving=softmax) where y=softmax@V
    for i_d_head_tile in range(d_head_v_n_tiles):
        dv_psum = nl.ndarray((d_head_v_tile_size, k_seq_tile_size), dtype=nl.float32, buffer=nl.psum)
        tdy_base = i_d_head_tile * trans_dy_stride
        for i_q_tile_group_size in range(q_tile_group_size):
            if not tile_required[i_q_tile_group_size]:
                continue

            nisa.nc_matmul(
                stationary=trans_dy[
                    :,
                    tdy_base + i_q_tile_group_size * d_head_v_tile_size : tdy_base
                    + (i_q_tile_group_size + 1) * d_head_v_tile_size,
                ],
                moving=softmax_y_mm[i_q_tile_group_size][:, :],
                dst=dv_psum,
            )

        nisa.tensor_tensor(
            dv_local_reduced[i_d_head_tile][
                :, local_i_k_seq_tile * k_seq_tile_size : (local_i_k_seq_tile + 1) * k_seq_tile_size
            ],
            data1=dv_local_reduced[i_d_head_tile][
                :, local_i_k_seq_tile * k_seq_tile_size : (local_i_k_seq_tile + 1) * k_seq_tile_size
            ],
            data2=dv_psum,
            op=nl.add,
        )

    # Step 4: Calculate the softmax backward gradients dL/dx, where y=softmax(x).
    # Computes: dL/dx = y * (dL/dy - rowsum(dO_O)), where y = softmax(x)
    softmax_dx_local = ndarray(
        block_dim=(q_tile_group_size,), tile_shape=(q_seq_tile_size, k_seq_tile_size), dtype=kernel_dtype
    )
    compute_softmax_backward_dx(
        cfg=cfg,
        dy_local=dy_local,
        v_local=v_local,
        softmax_y=softmax_y,
        dy_o_sum=dy_o_sum,
        tile_required=tile_required,
        q_tile_group_size=q_tile_group_size,
        softmax_dx_local=softmax_dx_local,
    )

    # Step 5.2 Calculate dQ
    transposed_k_local = ndarray(
        block_dim=(d_head_qk_n_tiles,),
        tile_shape=(k_seq_tile_size_backward, d_head_qk_tile_size * k_seq_fwd_bwd_tile_multiplier),
        dtype=k_local[0].dtype,
    )
    for i_d_head_tile in range(d_head_qk_n_tiles):
        transpose_tiles(
            src_tensor=k_local[i_d_head_tile],
            dst_tensor=transposed_k_local[i_d_head_tile],
            src_tile_size=k_seq_tile_size_backward,
            engine=nisa.scalar_engine,
        )

    transposed_softmax_dx_local = ndarray(
        block_dim=(k_seq_fwd_bwd_tile_multiplier,),
        tile_shape=(k_seq_tile_size_backward, q_seq_tile_size * q_tile_group_size),
        dtype=softmax_dx_local[0].dtype,
    )
    # Float32 inputs keep these copies on Scalar: their blocks are PE-bound, and alternating them measured between
    # 2.4% faster and 1.1% slower across float32 shapes, with no shape rule that avoided every slowdown.
    dst_copy_alternates = alternate_dst_copy and kernel_dtype != nl.float32
    for i_k_seq_tile_backward in range(k_seq_fwd_bwd_tile_multiplier):
        transposed_softmax_dx_local_psum = nl.ndarray(
            (k_seq_tile_size_backward, q_seq_tile_size * q_tile_group_size),
            dtype=softmax_dx_local[0].dtype,
            buffer=nl.psum,
        )
        for i_q_tile_group_size in range(q_tile_group_size):
            if not tile_required[i_q_tile_group_size]:
                continue

            nisa.nc_transpose(
                transposed_softmax_dx_local_psum[
                    :, i_q_tile_group_size * q_seq_tile_size : (i_q_tile_group_size + 1) * q_seq_tile_size
                ],
                softmax_dx_local[i_q_tile_group_size][
                    :,
                    i_k_seq_tile_backward * k_seq_tile_size_backward : (i_k_seq_tile_backward + 1)
                    * k_seq_tile_size_backward,
                ],
            )

        # Alternate the PSUM -> SBUF copy between the Vector and Scalar engines to balance their load
        on_vector = dst_copy_alternates and i_k_seq_tile_backward % 2 == 0
        nisa.tensor_copy(
            transposed_softmax_dx_local[i_k_seq_tile_backward],
            transposed_softmax_dx_local_psum,
            engine=nisa.vector_engine if on_vector else nisa.scalar_engine,
        )

    any_tile_skipped = False
    for i_q_tile_in_group in range(q_tile_group_size):
        if not tile_required[i_q_tile_in_group]:
            any_tile_skipped = True
    for i_d_head_tile in range(d_head_qk_n_tiles):
        if dq_psum_acc is not None:
            dq_psum = dq_psum_acc[i_d_head_tile]
        else:
            dq_psum = nl.ndarray(
                (d_head_qk_tile_size, q_seq_tile_size * q_tile_group_size), dtype=nl.float32, buffer=nl.psum
            )
            if any_tile_skipped:
                nisa.memset(dq_psum, value=0.0)
        for i_k_seq_tile_backward in range(k_seq_fwd_bwd_tile_multiplier):
            for i_q_tile_group_size in range(q_tile_group_size):
                if not tile_required[i_q_tile_group_size]:
                    continue

                nisa.nc_matmul(
                    stationary=transposed_k_local[i_d_head_tile][
                        :,
                        i_k_seq_tile_backward * d_head_qk_tile_size : (i_k_seq_tile_backward + 1) * d_head_qk_tile_size,
                    ],
                    moving=transposed_softmax_dx_local[i_k_seq_tile_backward][
                        :, i_q_tile_group_size * q_seq_tile_size : (i_q_tile_group_size + 1) * q_seq_tile_size
                    ],
                    dst=dq_psum[:, i_q_tile_group_size * q_seq_tile_size : (i_q_tile_group_size + 1) * q_seq_tile_size],
                )

        if dq_psum_acc is None:
            nisa.scalar_tensor_tensor(
                dst=dq_local[i_d_head_tile],
                data=dq_psum,
                op0=nl.multiply,
                operand0=cfg.softmax_scale,
                op1=nl.add,
                operand1=dq_local[i_d_head_tile],
            )

    # Step 5.1 Calculate dK, with matmul(stationary=Q, moving=softmax_dx)
    # Post-multiply by softmax_scale since Q is loaded unscaled
    for i_d_head_tile in range(d_head_qk_n_tiles):
        dk_psum = nl.ndarray((d_head_qk_tile_size, k_seq_tile_size), dtype=nl.float32, buffer=nl.psum)
        tq_base = i_d_head_tile * trans_q_stride
        for i_q_tile_group_size in range(q_tile_group_size):
            if not tile_required[i_q_tile_group_size]:
                continue

            nisa.nc_matmul(
                stationary=trans_q_local[
                    :,
                    tq_base + i_q_tile_group_size * d_head_qk_tile_size : tq_base
                    + (i_q_tile_group_size + 1) * d_head_qk_tile_size,
                ],
                moving=softmax_dx_local[i_q_tile_group_size],
                dst=dk_psum,
            )

        nisa.scalar_tensor_tensor(
            dst=dk_local_reduced[i_d_head_tile][
                :, local_i_k_seq_tile * k_seq_tile_size : (local_i_k_seq_tile + 1) * k_seq_tile_size
            ],
            data=dk_psum,
            op0=nl.multiply,
            operand0=cfg.softmax_scale,
            op1=nl.add,
            operand1=dk_local_reduced[i_d_head_tile][
                :, local_i_k_seq_tile * k_seq_tile_size : (local_i_k_seq_tile + 1) * k_seq_tile_size
            ],
        )
