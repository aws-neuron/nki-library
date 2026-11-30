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
This module implements memory-efficient cross entropy kernels for large vocabularies using the online log-sum-exp algorithm with batched processing.

Numerics
--------
The running log-sum-exp excludes the target logit. With the margin m = z_t - lse_excl this gives

    loss   = softplus(-m)            (= lse_full - z_t, but exact when the target dominates)
    grad_t = -grad_scale * sigmoid(-m)   (= grad_scale * (q_t - 1), formed without subtracting from 1)
    grad_j = grad_scale * exp(z_j - lse_full),  lse_full = max(z_t, lse_excl) + log1p(exp(-|m|))

The textbook forms lse - z_t and exp(z_t - lse) - 1 round to exactly 0 once m exceeds ~5.5 in bf16 or
~16.6 in fp32 (1 + e^-m rounds to 1), which zeroes the loss and the target gradient while the non-target
gradients stay non-zero (Barron, Gnanapragasam, Tschannen, "A Fix for Softmax and Cross-Entropy").
All per-position state is kept in fp32; only the [positions, vocab] chunk buffers use ``dtype``.
"""

import math

import nki
import nki.isa as nisa
import nki.language as nl

from ...core.utils.kernel_helpers import div_ceil, get_verified_program_sharding_info
from .validation import validate_cross_entropy_backward_inputs, validate_cross_entropy_forward_inputs

# Added to the target logit so that exp() of it is exactly 0 in every supported dtype. It must be finite:
# a 0/1 mask multiplied by -inf would give NaN at the unmasked columns.
_EXCLUDED_LOGIT_OFFSET = -1.0e30
# Columns per index-mask tile. Bounds the SBUF cost of the fp32 iota and mask (8 bytes/column/partition)
# independently of chunk_size.
_MASK_TILE_COLS = 8192
# log1p(a), a in [0, 1]: 4-term series below this threshold, log(1 + a) above it. Both branches are within
# ~2e-6 relative at the threshold, and neither depends on log() being accurate next to 1.
_LOG1P_SERIES_THRESHOLD = 2.0**-5


def _load_targets(targets_hbm_shard, start: int, count: int, targets_i32, targets_f32, tag: str) -> None:
    """Load one batch of target indices as int32 (for the gather offsets) and cast them to fp32 (for the mask)."""
    nisa.dma_copy(dst=targets_i32[0:count], src=targets_hbm_shard[start : start + count], name=f"load_targets_{tag}")
    nisa.tensor_copy(src=targets_i32[0:count], dst=targets_f32[0:count], name=f"targets_f32_{tag}")


def _gather_target_logits(
    logits_flat,
    vocab_size: int,
    first_position: int,
    count: int,
    targets_i32,
    row_offsets,
    flat_idx,
    gather_buf,
    target_logits_f32,
    tag: str,
) -> None:
    """target_logits_f32[p] = logits[first_position + p, targets[p]] for p < count, in one indirect DMA.

    vector_offset indexes dimension 0 only, so the gather reads a flat [num_positions * V, 1] view of the
    logits with per-partition offsets row_offsets[p] + targets[p], row_offsets[p] = p * V.
    """
    nisa.tensor_tensor(
        dst=flat_idx[0:count], data1=row_offsets[0:count], data2=targets_i32[0:count], op=nl.add, name=f"flat_idx_{tag}"
    )
    nisa.dma_copy(
        dst=gather_buf[0:count, :],
        src=logits_flat.ap(
            pattern=[[1, count], [1, 1]],
            offset=first_position * vocab_size,
            vector_offset=flat_idx[0:count],
            indirect_dim=0,
        ),
        name=f"load_target_logits_{tag}",
    )
    nisa.tensor_copy(src=gather_buf, dst=target_logits_f32, name=f"target_logit_f32_{tag}")


def _add_at_target_columns(dst, src, iota_tile, mask_tile, rel_targets, num_cols: int, operand, tag: str) -> None:
    """dst[:, c] = src[:, c] + operand * (c == target), processed in _MASK_TILE_COLS pieces.

    ``rel_targets[:, s]`` holds target - (chunk_start + s * _MASK_TILE_COLS), so sub-tile s selects the target
    column where the 0..sub_len-1 iota equals it. ``operand`` is a Python float or an fp32 [positions, 1] tile
    (broadcast along the free dimension).
    """
    # Two plain Vector Engine passes: (iota == target) * operand, then src + that. A single three-operand
    # scalar_tensor_tensor for the second step measured ~30% slower on trn2.
    for sub_idx, sub_start in enumerate(range(0, num_cols, _MASK_TILE_COLS)):
        sub_len = min(_MASK_TILE_COLS, num_cols - sub_start)
        sub = slice(sub_start, sub_start + sub_len)
        nisa.tensor_scalar(
            dst=mask_tile[:, 0:sub_len],
            data=iota_tile[:, 0:sub_len],
            op0=nl.equal,
            operand0=rel_targets[:, sub_idx : sub_idx + 1],
            op1=nl.multiply,
            operand1=operand,
            name=f"target_mask_{tag}_{sub_start}",
        )
        nisa.tensor_tensor(
            dst=dst[:, sub],
            data1=src[:, sub],
            data2=mask_tile[:, 0:sub_len],
            op=nl.add,
            name=f"mask_add_{tag}_{sub_start}",
        )


def _sub_tile_offsets(positions_per_batch: int, mask_tile_cols: int, num_sub_tiles: int):
    """fp32 [positions, num_sub_tiles] tile holding s * mask_tile_cols in column s (same on every partition)."""
    offsets = nl.ndarray((positions_per_batch, num_sub_tiles), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(
        dst=offsets, pattern=[[mask_tile_cols, num_sub_tiles]], offset=0, channel_multiplier=0, name="sub_tile_offsets"
    )
    return offsets


def _relative_targets(dst, targets_f32, sub_tile_offsets, tag: str) -> None:
    """dst[:, s] = target - s * mask_tile_cols (chunk_start is subtracted per chunk)."""
    nisa.tensor_scalar(
        dst=dst,
        data=sub_tile_offsets,
        op0=nl.subtract,
        operand0=targets_f32,
        op1=nl.multiply,
        operand1=-1.0,
        name=f"rel_targets_{tag}",
    )


def _chunk_relative_targets(rel_targets, rel_targets_chunk, chunk_start: int, tag: str):
    """Return the [positions, num_sub_tiles] relative targets for the chunk starting at chunk_start."""
    if chunk_start == 0:
        return rel_targets
    nisa.tensor_scalar(
        dst=rel_targets_chunk, data=rel_targets, op0=nl.subtract, operand0=float(chunk_start), name=f"rel_targets_{tag}"
    )
    return rel_targets_chunk


def _log1p_unit_interval(a, out, scratch0, scratch1, scratch2, tag: str) -> None:
    """out = log1p(a) for fp32 [positions, 1] a in [0, 1]."""
    # Series a * (1 - a * (1/2 - a * (1/3 - a/4))) in Horner form.
    nisa.tensor_scalar(dst=scratch0, data=a, op0=nl.multiply, operand0=-0.25, op1=nl.add, operand1=1.0 / 3.0)
    nisa.tensor_tensor(dst=scratch0, data1=scratch0, data2=a, op=nl.multiply)
    nisa.tensor_scalar(dst=scratch0, data=scratch0, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=0.5)
    nisa.tensor_tensor(dst=scratch0, data1=scratch0, data2=a, op=nl.multiply)
    nisa.tensor_scalar(dst=scratch0, data=scratch0, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0)
    nisa.tensor_tensor(dst=scratch0, data1=scratch0, data2=a, op=nl.multiply, name=f"log1p_series_{tag}")
    # log(1 + a)
    nisa.tensor_scalar(dst=scratch1, data=a, op0=nl.add, operand0=1.0)
    nisa.activation(op=nl.log, data=scratch1, dst=scratch1, name=f"log1p_log_{tag}")
    # Blend: out = small * (series - log(1 + a)) + log(1 + a)
    nisa.tensor_tensor(dst=scratch0, data1=scratch0, data2=scratch1, op=nl.subtract)
    nisa.tensor_scalar(dst=scratch2, data=a, op0=nl.less, operand0=_LOG1P_SERIES_THRESHOLD)
    nisa.scalar_tensor_tensor(
        dst=out,
        data=scratch2,
        op0=nl.multiply,
        operand0=scratch0,
        op1=nl.add,
        operand1=scratch1,
        name=f"log1p_blend_{tag}",
    )


def _margin_terms(target_logits_f32, lse_excl, margin, exp_neg_abs_margin, log1p_term, s0, s1, s2, tag: str) -> None:
    """margin = z_t - lse_excl; exp_neg_abs_margin = exp(-|margin|); log1p_term = log1p(exp(-|margin|))."""
    nisa.tensor_tensor(dst=margin, data1=target_logits_f32, data2=lse_excl, op=nl.subtract, name=f"margin_{tag}")
    nisa.tensor_scalar(dst=exp_neg_abs_margin, data=margin, op0=nl.abs, operand0=0)
    nisa.activation(op=nl.exp, data=exp_neg_abs_margin, dst=exp_neg_abs_margin, scale=-1.0, name=f"exp_nabs_{tag}")
    _log1p_unit_interval(exp_neg_abs_margin, log1p_term, s0, s1, s2, tag)


@nki.jit
def cross_entropy_forward(
    logits_hbm: nl.NkiTensor,
    targets_hbm: nl.NkiTensor,
    positions_per_batch: int = 32,
    chunk_size: int = 32768,
    dtype: nki.dtype = nl.bfloat16,
) -> tuple[nl.NkiTensor, nl.NkiTensor]:
    """
    Cross entropy forward pass using online log-sum-exp algorithm with batching.

    This kernel computes cross entropy loss for large vocabularies using a memory-efficient
    online log-sum-exp algorithm. Optimized for LNC2 (2 cores) with batched processing where
    each core processes multiple positions in batches with vectorized operations.

    Dimensions:
        B: Batch size
        T: Sequence length per batch
        V: Vocabulary size
        num_positions: Total positions (B * T)
        positions_per_batch: Number of positions processed together
        chunk_size: Size of vocabulary chunks

    Args:
        logits_hbm (nl.NkiTensor): [num_positions, V], Input logits tensor in HBM.
            Supported dtypes: nl.bfloat16, nl.float32. MUST be 2D (already flattened).
        targets_hbm (nl.NkiTensor): [num_positions], Target indices tensor in HBM.
            dtype: nl.int32. MUST be 1D (already flattened).
        positions_per_batch (int): Number of positions to process together. Default: 32.
            Larger batches improve HBM bandwidth and SBUF utilization.
            Candidate values (powers of 2): 8, 16, 32, 64, 128.
            Must satisfy: positions_per_batch × chunk_size × dtype_bytes ≤ 24 MiB.
        chunk_size (int): Size of vocabulary chunks. Default: 32768 (32K).
            Must not exceed vocabulary size V or hardware limit (65535).
            Candidate values:
                65535 - F_MAX, ideal for 128K-256K vocabs (bf16 only)
                49152 - 3/4 of F_MAX
                40960 - Good balance
                32768 - Standard, good for 32K-128K vocabs
                16384 - Half of 32K
                8192  - Quarter of 32K
                4096  - Small vocab fallback
                2048  - Minimum practical
            Selection guide:
                - V ≤ 32K: Use chunk_size = V (single chunk)
                - 32K < V ≤ 128K: Use chunk_size = 32768 or 40960
                - 128K < V ≤ 256K: Use chunk_size = 65535 (bf16) or 32768 (fp32)
                - Always verify: positions_per_batch × chunk_size × dtype_bytes ≤ 24 MiB
        dtype (nki.dtype): Data type of the [positions_per_batch, chunk_size] chunk buffers and of loss_hbm.
            Default: nl.bfloat16. Supported types: nl.bfloat16 (2 bytes), nl.float32 (4 bytes).
            Per-position state (running max, running sum, log-sum-exp, margin) is always float32.

    Returns:
        loss_hbm (nl.NkiTensor): [num_positions], Cross entropy loss per position in HBM.
            dtype matches dtype parameter. Buffer: nl.shared_hbm (allocated internally).
        lse_state_hbm (nl.NkiTensor): [num_positions, 2], float32, saved for the backward pass. Column 0 is the
            log-sum-exp over all logits, column 1 the margin logits[position, target] - lse over the non-target
            logits. Buffer: nl.shared_hbm (allocated internally).

    Pseudocode:
        for each batch of positions:
            # Initialize state
            m = -inf  # max value seen so far
            d = 0     # sum of exponentials over non-target logits

            # Process vocabulary in chunks
            for each vocabulary chunk:
                # Load chunk for all positions in batch
                chunk = load_logits_chunk(positions, chunk_range)
                excluded = chunk with the target column pushed to -1e30 (exp -> 0)

                # Update running maximum
                m_new = max(m, max(chunk))

                # Correct previous sum with new maximum
                d = d * exp(m - m_new) + sum(exp(excluded - m_new))
                m = m_new

            # Log-sum-exp over the non-target logits and margin of the target
            lse_excl = m + log(d)
            margin = logits[position, target[position]] - lse_excl

            # Loss, exact for large margins (softplus(-margin) == lse_full - target_logit)
            loss = max(-margin, 0) + log1p(exp(-|margin|))
            lse_full = max(target_logit, lse_excl) + log1p(exp(-|margin|))

            # Save results
            save((lse_full, margin), loss)
    """

    validate_cross_entropy_forward_inputs(logits_hbm, targets_hbm, positions_per_batch, chunk_size)
    grid_ndim, num_cores, core_id = get_verified_program_sharding_info("cross_entropy_forward", (0, 1))

    num_positions = logits_hbm.shape[0]
    vocab_size = logits_hbm.shape[1]
    num_chunks = div_ceil(vocab_size, chunk_size)
    mask_tile_cols = min(_MASK_TILE_COLS, chunk_size)
    num_sub_tiles = div_ceil(chunk_size, mask_tile_cols)

    loss_hbm = nl.ndarray((num_positions,), dtype=dtype, buffer=nl.shared_hbm)
    lse_state_hbm = nl.ndarray((num_positions, 2), dtype=nl.float32, buffer=nl.shared_hbm)

    # Distribute positions contiguously across cores, last core handles remainder
    nominal_positions_per_core = num_positions // num_cores
    shard_offset = core_id * nominal_positions_per_core

    if core_id == num_cores - 1:
        positions_per_core = num_positions - shard_offset
    else:
        positions_per_core = nominal_positions_per_core

    # Create sharded views - logits_hbm kept unsharded for the flat target-logit gather
    position_idx = nl.ds(shard_offset, positions_per_core)
    targets_shard_hbm = targets_hbm[position_idx]
    loss_shard_hbm = loss_hbm[position_idx]
    lse_state_shard_hbm = lse_state_hbm[position_idx, :]

    num_batches = div_ceil(positions_per_core, positions_per_batch)

    def state_tile(dt=nl.float32):
        return nl.ndarray((positions_per_batch, 1), dtype=dt, buffer=nl.sbuf)

    batch_targets_i32 = state_tile(nl.int32)
    batch_targets_f32 = state_tile()
    batch_flat_idx = state_tile(nl.int32)
    row_offsets = state_tile(nl.int32)
    nisa.iota(dst=row_offsets, pattern=[[0, 1]], offset=0, channel_multiplier=vocab_size, name="gather_row_offsets")
    logits_flat = logits_hbm.reshape((num_positions * vocab_size, 1))
    batch_m = state_tile()
    batch_d = state_tile()
    batch_chunk_max = state_tile()
    batch_m_new = state_tile()
    batch_m_diff = state_tile()
    batch_correction = state_tile()
    batch_neg_m_new = state_tile()
    batch_sum_exp = state_tile()
    batch_lse_excl = state_tile()
    batch_target_logits_native = state_tile(logits_hbm.dtype)
    batch_target_logits = state_tile()
    batch_margin = state_tile()
    batch_exp_neg_abs_margin = state_tile()
    batch_log1p = state_tile()
    batch_scratch0 = state_tile()
    batch_scratch1 = state_tile()
    batch_scratch2 = state_tile()
    batch_loss = state_tile()
    batch_loss_native = state_tile(dtype)
    batch_lse_full = state_tile()
    batch_state = nl.ndarray((positions_per_batch, 2), dtype=nl.float32, buffer=nl.sbuf)
    batch_rel_targets = nl.ndarray((positions_per_batch, num_sub_tiles), dtype=nl.float32, buffer=nl.sbuf)
    batch_rel_targets_chunk = nl.ndarray((positions_per_batch, num_sub_tiles), dtype=nl.float32, buffer=nl.sbuf)
    sub_tile_offsets = _sub_tile_offsets(positions_per_batch, mask_tile_cols, num_sub_tiles)

    batch_chunk = nl.ndarray((positions_per_batch, chunk_size), dtype=dtype, buffer=nl.sbuf)
    batch_exp_chunk = nl.ndarray((positions_per_batch, chunk_size), dtype=dtype, buffer=nl.sbuf)
    # Column indices 0..mask_tile_cols-1, identical on every partition; fp32 keeps vocab indices exact.
    iota_tile = nl.ndarray((positions_per_batch, mask_tile_cols), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(dst=iota_tile, pattern=[[1, mask_tile_cols]], offset=0, channel_multiplier=0, name="column_iota")
    mask_tile = nl.ndarray((positions_per_batch, mask_tile_cols), dtype=dtype, buffer=nl.sbuf)

    for batch_idx in range(num_batches):
        batch_start_idx = batch_idx * positions_per_batch
        actual_batch_size = min(positions_per_batch, positions_per_core - batch_start_idx)

        if actual_batch_size <= 0:
            break

        tag = f"batch_{batch_idx}"
        nisa.memset(dst=batch_m, value=-float('inf'), name=f"init_m_{tag}")
        nisa.memset(dst=batch_d, value=0.0, name=f"init_d_{tag}")

        _load_targets(targets_shard_hbm, batch_start_idx, actual_batch_size, batch_targets_i32, batch_targets_f32, tag)
        _relative_targets(batch_rel_targets, batch_targets_f32, sub_tile_offsets, tag)

        for chunk_idx in range(num_chunks):
            chunk_start = chunk_idx * chunk_size
            chunk_end = min(chunk_start + chunk_size, vocab_size)
            actual_chunk_len = chunk_end - chunk_start
            ctag = f"{tag}_chunk_{chunk_idx}"

            if actual_chunk_len < chunk_size:
                nisa.memset(dst=batch_chunk, value=-float('inf'), name=f"pad_batch_chunk_{ctag}")

            nisa.dma_copy(
                dst=batch_chunk[0:actual_batch_size, 0:actual_chunk_len],
                src=logits_hbm[
                    shard_offset + batch_start_idx : shard_offset + batch_start_idx + actual_batch_size,
                    chunk_start:chunk_end,
                ],
                name=f"load_chunk_{ctag}",
            )

            # Target column -> -1e30 so that it contributes exactly 0 to the sum of exponentials.
            rel_targets = _chunk_relative_targets(batch_rel_targets, batch_rel_targets_chunk, chunk_start, ctag)
            _add_at_target_columns(
                batch_exp_chunk,
                batch_chunk,
                iota_tile,
                mask_tile,
                rel_targets,
                chunk_size,
                _EXCLUDED_LOGIT_OFFSET,
                ctag,
            )

            # The running max may include the target: it only has to bound the kept logits from above.
            nisa.tensor_reduce(op=nl.maximum, data=batch_chunk, dst=batch_chunk_max, axis=1, name=f"max_chunk_{ctag}")

            nisa.tensor_tensor(
                dst=batch_m_new, data1=batch_m, data2=batch_chunk_max, op=nl.maximum, name=f"m_new_{ctag}"
            )

            nisa.tensor_tensor(
                dst=batch_m_diff, data1=batch_m, data2=batch_m_new, op=nl.subtract, name=f"m_diff_{ctag}"
            )

            nisa.activation(op=nl.exp, data=batch_m_diff, dst=batch_correction, name=f"correction_{ctag}")

            nisa.tensor_tensor(
                dst=batch_d, data1=batch_d, data2=batch_correction, op=nl.multiply, name=f"d_mult_{ctag}"
            )

            nisa.tensor_scalar(
                dst=batch_neg_m_new, data=batch_m_new, op0=nl.multiply, operand0=-1.0, name=f"neg_m_{ctag}"
            )

            # exp(excluded - m_new) with the row sum accumulated in fp32 before the output is cast to dtype.
            nisa.activation(
                op=nl.exp,
                data=batch_exp_chunk,
                dst=batch_exp_chunk,
                bias=batch_neg_m_new,
                reduce_op=nl.add,
                reduce_res=batch_sum_exp,
                reduce_cmd=nisa.reduce_cmd.reset_reduce,
                name=f"exp_sum_chunk_{ctag}",
            )

            nisa.tensor_tensor(dst=batch_d, data1=batch_d, data2=batch_sum_exp, op=nl.add, name=f"d_add_{ctag}")

            nisa.tensor_copy(src=batch_m_new, dst=batch_m, name=f"update_m_{ctag}")

        # lse_excl = m + log(d)
        nisa.activation(op=nl.log, data=batch_d, dst=batch_lse_excl, name=f"log_d_{tag}")
        nisa.tensor_tensor(dst=batch_lse_excl, data1=batch_m, data2=batch_lse_excl, op=nl.add, name=f"lse_excl_{tag}")

        _gather_target_logits(
            logits_flat,
            vocab_size,
            shard_offset + batch_start_idx,
            actual_batch_size,
            batch_targets_i32,
            row_offsets,
            batch_flat_idx,
            batch_target_logits_native,
            batch_target_logits,
            tag,
        )

        _margin_terms(
            batch_target_logits,
            batch_lse_excl,
            batch_margin,
            batch_exp_neg_abs_margin,
            batch_log1p,
            batch_scratch0,
            batch_scratch1,
            batch_scratch2,
            tag,
        )

        # loss = softplus(-margin) = max(-margin, 0) + log1p(exp(-|margin|))
        nisa.tensor_scalar(
            dst=batch_loss, data=batch_margin, op0=nl.multiply, operand0=-1.0, op1=nl.maximum, operand1=0.0
        )
        nisa.tensor_tensor(dst=batch_loss, data1=batch_loss, data2=batch_log1p, op=nl.add, name=f"loss_{tag}")
        nisa.tensor_copy(src=batch_loss, dst=batch_loss_native, name=f"loss_cast_{tag}")

        # lse_full = max(z_t, lse_excl) + log1p(exp(-|margin|)), saved with the margin for the backward pass
        nisa.tensor_tensor(dst=batch_lse_full, data1=batch_target_logits, data2=batch_lse_excl, op=nl.maximum)
        nisa.tensor_tensor(
            dst=batch_lse_full, data1=batch_lse_full, data2=batch_log1p, op=nl.add, name=f"lse_full_{tag}"
        )
        nisa.tensor_copy(src=batch_lse_full, dst=batch_state[:, 0:1], name=f"state_lse_{tag}")
        nisa.tensor_copy(src=batch_margin, dst=batch_state[:, 1:2], name=f"state_margin_{tag}")

        nisa.dma_copy(
            dst=lse_state_shard_hbm[batch_start_idx : batch_start_idx + actual_batch_size, :],
            src=batch_state[0:actual_batch_size, :],
            name=f"store_state_{tag}",
        )

        nisa.dma_copy(
            dst=loss_shard_hbm[batch_start_idx : batch_start_idx + actual_batch_size],
            src=batch_loss_native[0:actual_batch_size, 0],
            name=f"store_loss_{tag}",
        )

    return loss_hbm, lse_state_hbm


@nki.jit
def cross_entropy_backward(
    logits_hbm: nl.NkiTensor,
    targets_hbm: nl.NkiTensor,
    lse_state_hbm: nl.NkiTensor,
    reduction: str = "mean",
    positions_per_batch: int = 32,
    chunk_size: int = 32768,
    dtype: nki.dtype = nl.bfloat16,
    inplace: bool = True,
) -> nl.NkiTensor:
    """
    Cross entropy backward pass computing gradients with respect to logits.

    This kernel computes the gradient of cross entropy loss with respect to input logits
    using the formula: grad_logits[i, j] = grad_scale * (softmax(logits[i, j]) - 1{j == target[i]})
    where softmax is computed using the saved state from the forward pass, and grad_scale
    is determined by the reduction parameter. The target entry is formed as
    -grad_scale * sigmoid(lse_excl - z_t), which stays exact when the target dominates.

    Optimized for LNC2 (2 cores) with batched processing where each core processes multiple
    positions in batches with vectorized operations.

    TODO: Specify intended usage range (e.g., vocabulary size, sequence length, batch size).

    Dimensions:
        B: Batch size
        T: Sequence length per batch
        V: Vocabulary size
        num_positions: Total positions (B * T)
        positions_per_batch: Number of positions processed together
        chunk_size: Size of vocabulary chunks

    Args:
        logits_hbm (nl.NkiTensor): [num_positions, V], Input logits tensor in HBM.
            Supported dtypes: nl.bfloat16, nl.float32. MUST be 2D (already flattened).
            Same tensor used in forward pass.
        targets_hbm (nl.NkiTensor): [num_positions], Target indices tensor in HBM.
            dtype: nl.int32. MUST be 1D (already flattened).
            Same tensor used in forward pass.
        lse_state_hbm (nl.NkiTensor): [num_positions, 2], float32, the lse_state_hbm output of
            cross_entropy_forward: column 0 the log-sum-exp over all logits, column 1 the margin
            logits[position, target] - lse over the non-target logits.
        reduction (str): How to scale gradients. Default: 'mean'.
            - 'mean': Scale by 1/num_positions (most common, matches PyTorch default)
            - 'sum': Scale by 1.0
        positions_per_batch (int): Number of positions to process together. Default: 32.
            Larger batches improve HBM bandwidth and SBUF utilization.
            Candidate values (powers of 2): 8, 16, 32, 64, 128.
            Recommended: 128 (P_MAX) for maximum throughput.
            Must satisfy: positions_per_batch × chunk_size × dtype_bytes ≤ 24 MiB.
        chunk_size (int): Size of vocabulary chunks. Default: 32768.
            SBUF per-partition limit: chunk_size × dtype_bytes × 2 ≤ 229,376.
            Recommended: 32768 for bf16, 16384 for fp32.
        dtype (nki.dtype): Data type of the [positions_per_batch, chunk_size] chunk buffers and of the
            gradient output. Default: nl.bfloat16. Supported types: nl.bfloat16 (2 bytes), nl.float32 (4 bytes).
            Per-position state is always float32.
        inplace (bool): If True, write gradients directly over logits_hbm to save HBM memory.
            Default: True. When True, logits_hbm is overwritten and cannot be used after.
            Saves num_positions × vocab_size × dtype_bytes of HBM memory.

    Returns:
        grad_logits_hbm (nl.NkiTensor): [num_positions, V], Gradient with respect to logits in HBM.
            dtype matches dtype parameter. If inplace=True, this is the same tensor as logits_hbm.
            Buffer: nl.shared_hbm (allocated internally if inplace=False).

    Pseudocode:
        # Determine gradient scaling
        if reduction == 'mean':
            grad_scale = 1.0 / num_positions
        elif reduction == 'sum':
            grad_scale = 1.0

        for each batch of positions:
            # Load saved state from forward pass
            lse_full, margin = load_lse_state(positions)
            targets = load_targets(positions)
            grad_t = -grad_scale * sigmoid(-margin)

            # Process vocabulary in chunks
            for each vocabulary chunk:
                chunk = load_logits_chunk(positions, chunk_range)
                excluded = chunk with the target column pushed to -1e30 (exp -> 0)

                # grad_scale * softmax, with the target column exactly 0
                grad_chunk = exp(excluded - lse_full + log(grad_scale))

                # Place the target gradient
                for each position in batch:
                    if target[position] in chunk_range:
                        grad_chunk[position, target[position] - chunk_start] = grad_t[position]

                # Store gradient chunk
                save_grad_chunk(grad_chunk)
    """
    num_positions = logits_hbm.shape[0]
    vocab_size = logits_hbm.shape[1]
    num_chunks = div_ceil(vocab_size, chunk_size)
    mask_tile_cols = min(_MASK_TILE_COLS, chunk_size)
    num_sub_tiles = div_ceil(chunk_size, mask_tile_cols)

    # Validate all inputs (including reduction parameter)
    validate_cross_entropy_backward_inputs(
        logits_hbm, targets_hbm, lse_state_hbm, positions_per_batch, chunk_size, reduction=reduction
    )

    # Determine gradient scale based on reduction
    if reduction == "mean":
        grad_scale = 1.0 / num_positions
    else:  # reduction == "sum"
        grad_scale = 1.0

    grid_ndim, num_cores, core_id = get_verified_program_sharding_info("cross_entropy_backward", (0, 1))

    # Use inplace mode to save HBM memory by writing gradients over logits
    if inplace:
        grad_logits_hbm = logits_hbm
    else:
        grad_logits_hbm = nl.ndarray((num_positions, vocab_size), dtype=dtype, buffer=nl.shared_hbm)

    # Distribute positions contiguously across cores, last core handles remainder
    nominal_positions_per_core = num_positions // num_cores
    shard_offset = core_id * nominal_positions_per_core

    if core_id == num_cores - 1:
        positions_per_core = num_positions - shard_offset
    else:
        positions_per_core = nominal_positions_per_core

    # Create sharded views - logits_hbm kept unsharded for .ap() with scalar_offset
    position_idx = nl.ds(shard_offset, positions_per_core)
    targets_shard_hbm = targets_hbm[position_idx]
    lse_state_shard_hbm = lse_state_hbm[position_idx, :]
    grad_logits_shard_hbm = grad_logits_hbm[position_idx, :]

    num_batches = div_ceil(positions_per_core, positions_per_batch)

    def state_tile(dt=nl.float32):
        return nl.ndarray((positions_per_batch, 1), dtype=dt, buffer=nl.sbuf)

    batch_targets_f32 = state_tile()
    batch_state = nl.ndarray((positions_per_batch, 2), dtype=nl.float32, buffer=nl.sbuf)
    batch_rel_targets = nl.ndarray((positions_per_batch, num_sub_tiles), dtype=nl.float32, buffer=nl.sbuf)
    batch_rel_targets_chunk = nl.ndarray((positions_per_batch, num_sub_tiles), dtype=nl.float32, buffer=nl.sbuf)
    sub_tile_offsets = _sub_tile_offsets(positions_per_batch, mask_tile_cols, num_sub_tiles)
    batch_exp_neg_abs_margin = state_tile()
    batch_scratch0 = state_tile()
    batch_scratch1 = state_tile()
    batch_exp_bias = state_tile()
    batch_target_grad = state_tile()

    batch_logits_chunk = nl.ndarray((positions_per_batch, chunk_size), dtype=dtype, buffer=nl.sbuf)
    batch_grad_chunk = nl.ndarray((positions_per_batch, chunk_size), dtype=dtype, buffer=nl.sbuf)
    # Column indices 0..mask_tile_cols-1, identical on every partition; fp32 keeps vocab indices exact.
    iota_tile = nl.ndarray((positions_per_batch, mask_tile_cols), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(dst=iota_tile, pattern=[[1, mask_tile_cols]], offset=0, channel_multiplier=0, name="column_iota")
    mask_tile = nl.ndarray((positions_per_batch, mask_tile_cols), dtype=dtype, buffer=nl.sbuf)

    for batch_idx in range(num_batches):
        batch_start_idx = batch_idx * positions_per_batch
        actual_batch_size = min(positions_per_batch, positions_per_core - batch_start_idx)

        if actual_batch_size <= 0:
            break

        tag = f"batch_{batch_idx}"
        nisa.dma_copy(
            dst=batch_targets_f32[0:actual_batch_size],
            src=targets_shard_hbm[batch_start_idx : batch_start_idx + actual_batch_size],
            name=f"load_targets_{tag}",
        )
        nisa.dma_copy(
            dst=batch_state[0:actual_batch_size, :],
            src=lse_state_shard_hbm[batch_start_idx : batch_start_idx + actual_batch_size, :],
            name=f"load_state_{tag}",
        )
        lse_full = batch_state[:, 0:1]
        margin = batch_state[:, 1:2]
        _relative_targets(batch_rel_targets, batch_targets_f32, sub_tile_offsets, tag)

        # exp(z + exp_bias) = grad_scale * softmax(z)
        nisa.tensor_scalar(
            dst=batch_exp_bias,
            data=lse_full,
            op0=nl.multiply,
            operand0=-1.0,
            op1=nl.add,
            operand1=math.log(grad_scale),
            name=f"exp_bias_{tag}",
        )

        # grad_t = -grad_scale * sigmoid(-margin) = -grad_scale * exp(-max(margin, 0)) / (1 + exp(-|margin|))
        nisa.tensor_scalar(dst=batch_exp_neg_abs_margin, data=margin, op0=nl.abs, operand0=0)
        nisa.activation(
            op=nl.exp, data=batch_exp_neg_abs_margin, dst=batch_exp_neg_abs_margin, scale=-1.0, name=f"exp_nabs_{tag}"
        )
        nisa.tensor_scalar(dst=batch_target_grad, data=margin, op0=nl.maximum, operand0=0.0)
        nisa.activation(op=nl.exp, data=batch_target_grad, dst=batch_target_grad, scale=-1.0, name=f"sig_num_{tag}")
        nisa.tensor_scalar(dst=batch_scratch0, data=batch_exp_neg_abs_margin, op0=nl.add, operand0=1.0)
        nisa.reciprocal(batch_scratch1, batch_scratch0, name=f"sig_den_{tag}")
        nisa.tensor_tensor(dst=batch_target_grad, data1=batch_target_grad, data2=batch_scratch1, op=nl.multiply)
        nisa.tensor_scalar(
            dst=batch_target_grad, data=batch_target_grad, op0=nl.multiply, operand0=-grad_scale, name=f"grad_t_{tag}"
        )

        # Process vocabulary in chunks
        for chunk_idx in range(num_chunks):
            chunk_start = chunk_idx * chunk_size
            chunk_end = min(chunk_start + chunk_size, vocab_size)
            actual_chunk_len = chunk_end - chunk_start
            ctag = f"{tag}_chunk_{chunk_idx}"

            # Initialize chunk with -inf for padding (exp(-inf) = 0, so padded values contribute zero gradient)
            if actual_chunk_len < chunk_size:
                nisa.memset(dst=batch_logits_chunk, value=-float('inf'), name=f"pad_logits_chunk_{ctag}")

            nisa.dma_copy(
                dst=batch_logits_chunk[0:actual_batch_size, 0:actual_chunk_len],
                src=logits_hbm[
                    shard_offset + batch_start_idx : shard_offset + batch_start_idx + actual_batch_size,
                    chunk_start:chunk_end,
                ],
                name=f"load_logits_chunk_{ctag}",
            )

            # Target column -> -1e30 so that its gradient entry is exactly 0 before grad_t is placed.
            rel_targets = _chunk_relative_targets(batch_rel_targets, batch_rel_targets_chunk, chunk_start, ctag)
            _add_at_target_columns(
                batch_grad_chunk,
                batch_logits_chunk,
                iota_tile,
                mask_tile,
                rel_targets,
                chunk_size,
                _EXCLUDED_LOGIT_OFFSET,
                ctag,
            )

            # grad_scale * softmax(z) = exp(z - lse_full + log(grad_scale)), evaluated in fp32 on the engine
            nisa.activation(
                op=nl.exp,
                data=batch_grad_chunk,
                dst=batch_grad_chunk,
                bias=batch_exp_bias,
                name=f"exp_softmax_{ctag}",
            )

            # Place the target gradient; the logits buffer is free again after the exclusion above.
            _add_at_target_columns(
                batch_logits_chunk,
                batch_grad_chunk,
                iota_tile,
                mask_tile,
                rel_targets,
                chunk_size,
                batch_target_grad,
                f"{ctag}_target",
            )

            nisa.dma_copy(
                dst=grad_logits_shard_hbm[batch_start_idx : batch_start_idx + actual_batch_size, chunk_start:chunk_end],
                src=batch_logits_chunk[0:actual_batch_size, 0:actual_chunk_len],
                name=f"store_grad_chunk_{ctag}",
            )

    return grad_logits_hbm
