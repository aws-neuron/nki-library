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

"""Rotational top-k kernel finding the k largest elements along a dimension.

Uses multi-stage rotation and reduction optimized for NeuronCore architecture.
"""

from enum import Enum
from typing import Any, Callable

import nki
import nki.isa as nisa
import nki.language as nl

from ..max.cascaded_max_utils import predicated_folded_load, unfolded_store
from ..utils.kernel_assert import kernel_assert
from ..utils.kernel_helpers import get_ceil_aligned_size, get_verified_program_sharding_info
from ..utils.rotation_matrix import build_rotation_matrix
from .rotational_topk_utils import (
    HW_PARAMS,
    RotationalTopkConfig,
    TopkConfig,
    _get_dtype_finite_max,
    _rank_sort,
    _rank_sort_supported,
    build_stage_offsets,
    build_unfold_matrix,
    chunked_nc_n_gather,
    create_rotational_topk_config,
    create_topk_config,
    insert,
    naive_scanning_topk,
    pe_unfold_supported,
    reshape_with_dma,
    rotate,
    sort,
    topk_core,
    unfold_with_pe,
    validate_config,
    validate_topk_input,
)

# One row with an even vocab_size from this size on runs as the two halves of the row (see _rotational_topk_halves)
_HALVES_MIN_VOCAB = 24576


@nki.jit
def rotational_topk(inp: nl.NkiTensor, config: RotationalTopkConfig) -> tuple[nl.NkiTensor, nl.NkiTensor]:
    """
    Find the k largest elements along the last dimension using rotational algorithm.

    This kernel implements a multi-stage rotational reduction algorithm that efficiently
    finds top-k elements by rotating local maxima across stages and accumulating results.
    The algorithm is optimized for NeuronCore architecture with support for LNC sharding.

    TODO: Specify intended usage range

    Dimensions:
        B: Batch size
        S: Sequence length
        V: Vocabulary size (dimension to reduce over)
        k: Number of top elements to retrieve

    Args:
        inp (nl.NkiTensor): [B, S, V] or [BxS, V], Input tensor in HBM
        config (RotationalTopkConfig): Configuration object containing algorithm parameters

    Returns:
        Tuple[nl.NkiTensor, nl.NkiTensor]: A tuple containing:
            - topk_values: [B, S, k], Top-k values with original shape preserved
            - topk_indices: [B, S, k], Global indices of top-k elements

    Notes:
        - Falls back to scanning approach if only 1 stage fits in memory
        - Supports optional sorting of output via config.sorted flag
        - Uses LNC sharding for parallel execution across multiple cores
        - Handles padding when k is not divisible by 8
        - Optimizes tile size based on vocab_size, k, and sort requirements
        - HW constraints:
            * vocab_size/n_stages must be <= 2^14 (DVE instruction limit)
        - Supports tiling over BxS dimension when BxS > 128
        - One row with an even vocab_size of at least _HALVES_MIN_VOCAB runs as the two halves of the row in one
          tile, then a rank sort of their merged candidates (see _rotational_topk_halves); its output is sorted
          whatever config.sorted says
        - Tested range: vocab_size up to 151,936, k up to 2,048, batch up to 1,024

    Pseudocode:
        # Validate inputs
        validate_topk_input(inp)
        validate_config(config.topk_config)

        # Handle single-stage case
        if n_stages == 1:
            return naive_scanning_topk(inp, config.topk_config)

        # One long row: the two halves of the row as the two rows of one tile
        if halves_config is not None:
            return _rotational_topk_halves(inp, config, halves_config)

        # Multi-stage rotational algorithm per tile
        value, global_index = _topk_rotated_core(inp, config, n_programs, program_id)

        # Optional sorting (per tile); un-fold on TensorE when legal, else via DMA
        if sorted:
            flat_value, flat_index = unfold_with_pe(value, global_index, ...) or reshape_with_dma(...)
            sorted_val, sorted_idx = sort(flat_value, flat_index)
            dma_copy(sorted_val[:true_k], sorted_idx[:true_k] to HBM)
        else:
            unfolded_store(value, global_index to HBM)

        return topk_values, topk_indices
    """
    validate_topk_input(inp=inp, n_fold=config.n_stages, local_top_k_per_stage=config.local_top_k_per_stage)
    validate_config(config.topk_config)

    # Query runtime shard info (replaces the old config.update_shard_info() call).
    # prg_id and n_prgs must come from the NKI runtime context inside the kernel,
    # not from config construction time outside the kernel.
    shard_info = get_verified_program_sharding_info("topk", (0, 1), 2)
    kernel_assert(
        shard_info[1] == config.n_prgs or config.BxS == 1,
        f"n_prgs mismatch ({shard_info[1]=}, {config.n_prgs=}, {config.BxS=})",
    )
    if config.BxS > 1:
        n_prgs = shard_info[1]
        prg_id = shard_info[2]
    else:
        kernel_assert(config.n_prgs == 1, f"n_prgs mismatch, BxS {config.BxS}, n_programs {config.n_prgs}")
        n_prgs = config.n_prgs
        prg_id = config.prg_id

    BxS = config.BxS
    true_k = config.orig_k
    sorted_flag = config.sorted
    index_dtype = config.topk_config.index_dtype
    output_shape = (BxS, true_k)

    # Trivial case: k == vocab_size, return input as-is with sequential indices.
    if true_k == config.vocab_size:
        kernel_assert(
            not sorted_flag,
            f"sorted=True is not supported when k == vocab_size ({true_k}). Use k < vocab_size for sorted output.",
        )
        P_MAX = nl.tile_size.pmax
        topk_indices = nl.ndarray(output_shape, dtype=index_dtype, buffer=nl.shared_hbm)

        tile_rows = min(BxS, P_MAX)
        idx_sb = nl.ndarray((tile_rows, true_k), dtype=index_dtype, buffer=nl.sbuf)
        nisa.iota(idx_sb, [[1, true_k]], offset=0)

        n_full_tiles, remainder = divmod(BxS, tile_rows)
        for tile_idx in nl.affine_range(n_full_tiles):
            nisa.dma_copy(dst=topk_indices[nl.ds(tile_idx * tile_rows, tile_rows), :], src=idx_sb)
        if remainder > 0:
            nisa.dma_copy(
                dst=topk_indices[nl.ds(n_full_tiles * tile_rows, remainder), :], src=idx_sb[nl.ds(0, remainder), :]
            )

        return inp, topk_indices

    # Handle single-stage case (falls back to scanning)
    if config.n_stages == 1:
        # Create a runtime-corrected TopkConfig with the actual prg_id/n_prgs
        # (the original update_shard_info() did this by reconstructing topk_config)
        runtime_topk_config = TopkConfig(
            inp_shape=config.topk_config.inp_shape,
            k=config.orig_k,
            sorted=config.sorted,
            inp_dtype=config.inp_dtype,
            index_dtype=config.index_dtype,
            BxS=config.topk_config.BxS,
            vocab_size=config.topk_config.vocab_size,
            out_shape=config.topk_config.out_shape,
            n_prgs=n_prgs,
            prg_id=prg_id,
            per_lnc_BxS=config.topk_config.per_lnc_BxS,
            _pmax=config.topk_config._pmax,
        )
        topk_values, topk_indices = naive_scanning_topk(inp=inp, topk_config=runtime_topk_config)
        return topk_values, topk_indices

    halves_config = _halves_config(config, inp.dtype)
    if halves_config is not None:
        return _rotational_topk_halves(inp, config, halves_config)

    topk_values = nl.ndarray(output_shape, dtype=inp.dtype, buffer=nl.shared_hbm)
    topk_indices = nl.ndarray(output_shape, dtype=index_dtype, buffer=nl.shared_hbm)

    tile_size = config.tile_size
    n_bxs_tiles = config.n_bxs_tiles
    lnc_batch_start = prg_id * config.per_lnc_BxS

    # Hoist tile-invariant constants out of the loop
    n_stages = config.n_stages
    stage_free_size = config.stage_free_size
    total_partition_dim = n_stages * tile_size
    concatenated_stage_free_dim = stage_free_size + (n_stages * config.local_top_k_per_stage)

    # Un-fold the final stage layout on TensorE where its matmuls are legal; otherwise fall back
    # to the DMA round-trip reshape.
    use_pe_reshape = sorted_flag and pe_unfold_supported(n_stages, config.local_top_k_per_stage)

    # Build the constant matrices before the index-table iota so the identity-matrix reads are not
    # queued behind it and the first max8 only waits on the input load.
    rotation = build_rotation_matrix(n_stages, tile_size, dtype=inp.dtype)
    rotation_f32 = nl.ndarray((total_partition_dim, total_partition_dim), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=rotation_f32, src=rotation, engine=nisa.vector_engine)
    if use_pe_reshape:
        unfold_sel = build_unfold_matrix(n_stages=n_stages, bxs_size=tile_size, dtype=inp.dtype)
        if inp.dtype == nl.float32:
            unfold_sel_f32 = unfold_sel
        else:
            # Entries are exactly 0/1, so a plain cast reproduces the fp32 matrix without a second identity read.
            unfold_sel_f32 = nl.ndarray((total_partition_dim, total_partition_dim), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=unfold_sel_f32, src=unfold_sel, engine=nisa.vector_engine)

    indices = nl.ndarray((total_partition_dim, concatenated_stage_free_dim), dtype=nl.float32)
    nisa.iota(
        dst=indices[:, nl.ds(0, stage_free_size)],
        pattern=[[1, stage_free_size]],
        offset=0,
    )

    stage_offsets = build_stage_offsets(n_stages=n_stages, bxs_size=tile_size, stage_free_size=stage_free_size)

    # Stage offsets on the Scalar engine (idle in the preamble) so the in-order Vector queue does
    # not hold the first max8 behind the index table, which is only needed by the first gather.
    nisa.tensor_scalar(
        dst=indices[:, nl.ds(0, stage_free_size)],
        data=indices[:, nl.ds(0, stage_free_size)],
        op0=nl.add,
        operand0=stage_offsets,
        engine=nisa.scalar_engine,
    )

    # Sort buffers are allocated before the stage loop so they cannot land in the dead index table's
    # address range, where the sort's first max8 would WAR-wait on the last stage's gather.
    if sorted_flag:
        sort_padded_k = get_ceil_aligned_size(true_k, HW_PARAMS.dve_max_alus)
        sort_val_buf = nl.ndarray((tile_size, sort_padded_k), dtype=inp.dtype, buffer=nl.sbuf)
        sort_idx_buf = nl.ndarray((tile_size, sort_padded_k), dtype=nl.uint32, buffer=nl.sbuf)
        sort_gidx_buf = nl.ndarray((tile_size, sort_padded_k), dtype=nl.uint32, buffer=nl.sbuf)
    if use_pe_reshape:
        flat_width = n_stages * config.local_top_k_per_stage
        flat_value_buf = nl.ndarray((tile_size, flat_width), dtype=inp.dtype, buffer=nl.sbuf)
        flat_index_buf = nl.ndarray((tile_size, flat_width), dtype=index_dtype, buffer=nl.sbuf)

    for tile_idx in nl.sequential_range(n_bxs_tiles):
        tile_batch_start = lnc_batch_start + tile_idx * tile_size
        tile_batch_end = min(tile_batch_start + tile_size, min(lnc_batch_start + config.per_lnc_BxS, BxS))

        value, global_index, last_index_rotation = _topk_rotated_core(
            inp=inp,
            config=config,
            batch_start=tile_batch_start,
            batch_end=tile_batch_end,
            rotation=rotation,
            rotation_f32=rotation_f32,
            indices=indices,
        )

        tile_bxs = tile_batch_end - tile_batch_start
        hbm_slice = nl.ds(tile_batch_start, tile_bxs)
        sbuf_slice = nl.ds(0, tile_bxs)

        if sorted_flag:
            if use_pe_reshape:
                flat_value, flat_index = unfold_with_pe(
                    value=value,
                    global_index=global_index,
                    sel=unfold_sel,
                    sel_f32=unfold_sel_f32,
                    n_stages=n_stages,
                    flat_value=flat_value_buf[sbuf_slice, :],
                    flat_index=flat_index_buf[sbuf_slice, :],
                )
            else:
                flat_value = reshape_with_dma(src=value, fold_factor=config.n_stages, dtype=inp.dtype)
                flat_index = reshape_with_dma(src=global_index, fold_factor=config.n_stages, dtype=index_dtype)

            # Up to _RANK_SORT_MAX_ROWS rows: rank the candidates of each row on all 128 partitions instead of
            # ceil(k / 8) dependent max8 passes.
            sort_bufs = (sort_val_buf[sbuf_slice, :], sort_idx_buf[sbuf_slice, :], sort_gidx_buf[sbuf_slice, :])
            if _rank_sort_supported(tile_bxs, flat_value.shape[1], true_k):
                trimmed_val, trimmed_idx = _rank_sort(
                    flat_value, flat_index, true_k, *sort_bufs, after=last_index_rotation
                )
            else:
                trimmed_val, trimmed_idx = sort(flat_value, flat_index, true_k, *sort_bufs)
            nisa.dma_copy(dst=topk_indices[hbm_slice, :true_k], src=trimmed_idx[sbuf_slice, :true_k])
            nisa.dma_copy(dst=topk_values[hbm_slice, :true_k], src=trimmed_val[sbuf_slice, :true_k])
        else:
            global_index_int = nl.ndarray(global_index.shape, dtype=index_dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=global_index_int, src=global_index)

            unfolded_store(
                sbuf=global_index_int[:, :],
                data_hbm=topk_indices,
                fold_factor=config.n_stages,
                batch_start=tile_batch_start,
                batch_end=tile_batch_end,
            )
            unfolded_store(
                sbuf=value[:, :],
                data_hbm=topk_values,
                fold_factor=config.n_stages,
                batch_start=tile_batch_start,
                batch_end=tile_batch_end,
            )

    return topk_values, topk_indices


class SupportedTopkMethods(Enum):
    """Enumeration of supported top-k algorithm methods."""

    SCANNING = 0
    CASCADED = 1
    ROTATIONAL = 2


def _halves_config(config: RotationalTopkConfig, dtype: nl.DType) -> RotationalTopkConfig | None:
    """
    Configuration of the two-row problem that _rotational_topk_halves splits a one-row input into.

    Returns None when the split does not apply: more than one row, an odd vocab_size or one below _HALVES_MIN_VOCAB,
    a dtype without a known finite range, or half geometry whose 2 * n candidates the TensorE un-fold or the rank
    sort cannot take.

    Args:
        config (RotationalTopkConfig): Configuration of the one-row problem
        dtype (nl.DType): Data type of the input tensor (config.inp_dtype may be a numpy dtype)

    Returns:
        RotationalTopkConfig | None: Configuration for a [2, vocab_size / 2] input, or None
    """
    vocab_size = config.vocab_size
    half_vocab, vocab_remainder = divmod(vocab_size, 2)
    k = config.orig_k
    if config.BxS != 1 or vocab_remainder != 0 or vocab_size < _HALVES_MIN_VOCAB or k >= half_vocab:
        return None
    if _get_dtype_finite_max(dtype) is None:
        return None
    half_topk_config = create_topk_config(
        inp_shape=(2, 1, half_vocab), inp_dtype=config.inp_dtype, k=k, sorted=True, num_programs=1
    )
    half_config = create_rotational_topk_config(inp_shape=(2, half_vocab), topk_config=half_topk_config)
    n_candidates = half_config.n_stages * half_config.local_top_k_per_stage
    if (
        half_config.n_stages < 2
        or half_config.tile_size != 2
        or half_config.n_bxs_tiles != 1
        or not pe_unfold_supported(half_config.n_stages, half_config.local_top_k_per_stage)
        or not _rank_sort_supported(1, 2 * n_candidates, k)
    ):
        return None
    return half_config


def _rotational_topk_halves(
    inp: nl.NkiTensor, config: RotationalTopkConfig, half_config: RotationalTopkConfig
) -> tuple[nl.NkiTensor, nl.NkiTensor]:
    """
    Top-k of one row as the two halves of the row in one tile, then a rank sort of their merged candidates.

    The halves are reduced side by side on twice the partitions, so each stage's max8 and match_replace8 cover half
    as many elements. Their n candidates each, with indices into the whole row, are un-folded and merged into one
    row by 0/1 selection matmuls, and _rank_sort sorts the k largest of the 2 * n.

    The 0/1 matmuls of the stages, the un-fold and the merge multiply every candidate but one by zero, and zero
    times an infinity is NaN. A row that is -inf except for a few values would then reach -inf candidates on more
    partitions than as one row, so the input is clamped to the finite range of its dtype first: the result is
    exact whenever the k largest values are finite (and above the folded load's padding value), and +inf comes
    back as the largest finite value.

    Args:
        inp (nl.NkiTensor): [1, V], Input row in HBM
        config (RotationalTopkConfig): Configuration of the one-row problem
        half_config (RotationalTopkConfig): Configuration of the two-half problem, from _halves_config

    Returns:
        Tuple[nl.NkiTensor, nl.NkiTensor]: A tuple containing:
            - topk_values: [1, k], Top-k values, sorted
            - topk_indices: [1, k], Indices of the top-k values in the row
    """
    true_k = config.orig_k
    index_dtype = config.topk_config.index_dtype
    half_vocab = half_config.vocab_size
    n_stages = half_config.n_stages
    local_k = half_config.local_top_k_per_stage
    stage_free_size = half_config.stage_free_size
    n_partitions = 2 * n_stages
    n_candidates = n_stages * local_k  # per half

    rotation = build_rotation_matrix(n_stages, 2, dtype=inp.dtype)
    rotation_f32 = nl.ndarray((n_partitions, n_partitions), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=rotation_f32, src=rotation, engine=nisa.vector_engine)
    unfold_sel = build_unfold_matrix(n_stages, 2, inp.dtype)
    if inp.dtype == nl.float32:
        unfold_sel_f32 = unfold_sel
    else:
        unfold_sel_f32 = nl.ndarray((n_partitions, n_partitions), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=unfold_sel_f32, src=unfold_sel, engine=nisa.vector_engine)

    # Index table: position in the stage, plus the stage's offset in its half, plus the half's offset in the row
    # (half h holds partitions [h * n_stages, (h + 1) * n_stages)), so the stages gather indices into the whole row
    indices = nl.ndarray((n_partitions, stage_free_size + n_candidates), dtype=nl.float32)
    nisa.iota(dst=indices[:, nl.ds(0, stage_free_size)], pattern=[[1, stage_free_size]], offset=0)
    partition = nl.ndarray((n_partitions, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(dst=partition, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    half_offsets = nl.ndarray((n_partitions, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=half_offsets,
        data=partition,
        op0=nl.greater_equal,
        operand0=float(n_stages),
        op1=nl.multiply,
        operand1=float(half_vocab),
    )
    offsets = nl.ndarray((n_partitions, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(
        dst=offsets, data1=build_stage_offsets(n_stages, 2, stage_free_size), data2=half_offsets, op=nl.add
    )
    nisa.tensor_scalar(
        dst=indices[:, nl.ds(0, stage_free_size)],
        data=indices[:, nl.ds(0, stage_free_size)],
        op0=nl.add,
        operand0=offsets,
        engine=nisa.scalar_engine,
    )

    # Buffers for after the stages, allocated before them (see rotational_topk)
    sort_padded_k = get_ceil_aligned_size(true_k, HW_PARAMS.dve_max_alus)
    sort_val_buf = nl.ndarray((1, sort_padded_k), dtype=inp.dtype, buffer=nl.sbuf)
    sort_idx_buf = nl.ndarray((1, sort_padded_k), dtype=nl.uint32, buffer=nl.sbuf)
    sort_gidx_buf = nl.ndarray((1, sort_padded_k), dtype=nl.uint32, buffer=nl.sbuf)
    flat_value = nl.ndarray((2, n_candidates), dtype=inp.dtype, buffer=nl.sbuf)
    flat_index = nl.ndarray((2, n_candidates), dtype=nl.float32, buffer=nl.sbuf)

    value, global_index, last_index_rotation = _topk_rotated_core(
        inp=inp.reshape((2, half_vocab)),
        config=half_config,
        batch_start=0,
        batch_end=2,
        rotation=rotation,
        rotation_f32=rotation_f32,
        indices=indices,
        finite_max=_get_dtype_finite_max(inp.dtype),
    )

    unfold_with_pe(value, global_index, unfold_sel, unfold_sel_f32, n_stages, flat_value, flat_index)

    # Merge the halves into one row of 2 * n candidates, half h in columns [h * n, (h + 1) * n)
    sel_iota = nl.ndarray((2, 2), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(dst=sel_iota, pattern=[[-1, 2]], offset=0, channel_multiplier=1)
    sel_f32 = nl.ndarray((2, 2), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=sel_f32, data=sel_iota, op0=nl.equal, operand0=0.0)
    if inp.dtype == nl.float32:
        sel = sel_f32
    else:
        sel = nl.ndarray((2, 2), dtype=inp.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=sel, src=sel_f32)
    merged_value_ps = nl.ndarray((1, 2 * n_candidates), dtype=nl.float32, buffer=nl.psum)
    merged_index_ps = nl.ndarray((1, 2 * n_candidates), dtype=nl.float32, buffer=nl.psum)
    for half in nl.static_range(2):
        nisa.nc_matmul(
            merged_value_ps[:, nl.ds(half * n_candidates, n_candidates)], sel[0:2, half : half + 1], flat_value
        )
    for half in nl.static_range(2):
        nisa.nc_matmul(
            merged_index_ps[:, nl.ds(half * n_candidates, n_candidates)], sel_f32[0:2, half : half + 1], flat_index
        )
    merged_value = nl.ndarray((1, 2 * n_candidates), dtype=inp.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=merged_value, src=merged_value_ps, engine=nisa.scalar_engine)
    merged_index = nl.ndarray((1, 2 * n_candidates), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=merged_index, src=merged_index_ps, engine=nisa.scalar_engine)

    sorted_value, sorted_index = _rank_sort(
        merged_value, merged_index, true_k, sort_val_buf, sort_idx_buf, sort_gidx_buf, after=last_index_rotation
    )
    topk_values = nl.ndarray((1, true_k), dtype=inp.dtype, buffer=nl.shared_hbm)
    topk_indices = nl.ndarray((1, true_k), dtype=index_dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=topk_indices[0:1, 0:true_k], src=sorted_index[0:1, 0:true_k])
    nisa.dma_copy(dst=topk_values[0:1, 0:true_k], src=sorted_value[0:1, 0:true_k])
    return topk_values, topk_indices


def _topk_rotated_core(
    inp: nl.NkiTensor,
    config: RotationalTopkConfig,
    batch_start: int,
    batch_end: int,
    rotation: nl.NkiTensor,
    rotation_f32: nl.NkiTensor,
    indices: nl.NkiTensor,
    finite_max: float | None = None,
) -> tuple[nl.NkiTensor, nl.NkiTensor, nisa.NkiInstruction | None]:
    """
    Core rotational top-k algorithm implementation.

    Performs multi-stage rotation and reduction to find top-k elements efficiently
    by rotating local maxima across stages and accumulating results.
    Uses on-chip index generation via nisa.iota + nisa.tensor_scalar,
    fast_folded_load with targeted padding, and skips rotation on the last stage.

    Args:
        inp (nl.NkiTensor): [BxS, V], Input tensor in HBM
        config (RotationalTopkConfig): Configuration with algorithm parameters
        batch_start (int): Start index for batch tile
        batch_end (int): End index for batch tile
        rotation (nl.NkiTensor): [N, N], Rotation matrix in the input dtype
        rotation_f32 (nl.NkiTensor): [N, N], Rotation matrix in fp32, for the indices
        indices (nl.NkiTensor): [N, stage_free_size + n_stages * local_top_k_per_stage], Index table (fp32)
        finite_max (float | None): When set, the loaded input is clamped to [-finite_max, finite_max]

    Returns:
        Tuple[nl.NkiTensor, nl.NkiTensor, nisa.NkiInstruction | None]: A tuple containing:
            - value: [total_partition_dim, local_top_k_per_stage], Top-k values
            - global_index: [total_partition_dim, local_top_k_per_stage], Global indices
            - last_index_rotation: The last stage rotation's index matmul (None with one stage), for scheduling

    Pseudocode:
        # Initialize buffers with on-chip index generation
        values = folded_load(inp, n_stages)
        if finite_max is not None:
            values = clamp(values, -finite_max, finite_max)
        indices = iota(0..stage_free_size) + stage_offsets
        rotation_matrix = load_circulant_permutation(n_stages, BxS)

        # Iterative rotation and top-k
        for stage_idx in range(n_stages):
            offset = stage_free_size + (local_top_k * stage_idx)
            local_vals, local_idx = topk_core(values[:, :offset], k=local_top_k)
            global_idx = gather(indices, local_idx)
            if stage_idx < n_stages - 1:
                rotated_vals = matmul(rotation_matrix, local_vals)
                rotated_idx = matmul(rotation_matrix, global_idx)
                values[:, offset:offset+local_top_k] = rotated_vals
                indices[:, offset:offset+local_top_k] = rotated_idx

        return local_vals, global_idx, last rotated_idx matmul
    """
    n_stages = config.n_stages
    local_top_k_per_stage = config.local_top_k_per_stage
    stage_free_size = config.stage_free_size
    BxS_size = config.tile_size

    total_partition_dim = n_stages * BxS_size
    concatenated_stage_free_dim = stage_free_size + (n_stages * local_top_k_per_stage)

    values = nl.ndarray((total_partition_dim, concatenated_stage_free_dim), dtype=inp.dtype)

    predicated_folded_load(
        data_hbm=inp,
        fold_factor=n_stages,
        data_sb=values,
        batch_start=batch_start,
        batch_end=batch_end,
    )

    # predicated_folded_load only writes this shard's valid BxS elements, which
    # occupy partitions [0:valid_pdim] (n_stages consecutive partitions per
    # element). Restrict every downstream op to those partitions so none reads
    # the padding partitions [valid_pdim:total_partition_dim] that the load
    # leaves uninitialized. The rotation matrix is block-diagonal with
    # one n_stages-wide block per element, so its [0:valid_pdim, 0:valid_pdim]
    # sub-block is exactly the rotation for the valid partitions.
    valid_pdim = (batch_end - batch_start) * n_stages
    values = values[0:valid_pdim, :]
    indices = indices[0:valid_pdim, :]
    rotation = rotation[0:valid_pdim, 0:valid_pdim]
    rotation_f32 = rotation_f32[0:valid_pdim, 0:valid_pdim]
    if finite_max is not None:
        nisa.tensor_scalar(
            dst=values[:, 0:stage_free_size],
            data=values[:, 0:stage_free_size],
            op0=nl.maximum,
            operand0=-finite_max,
            op1=nl.minimum,
            operand1=finite_max,
            engine=nisa.vector_engine,
        )

    # Per-stage (vals, local inds, global index) tensors alternate by stage parity so stage i's
    # match_replace8 does not WAR-wait on stage i-1's gather, nor stage i+1's max8 on stage i's rotation.
    stage_vals = nl.ndarray((valid_pdim, 2 * local_top_k_per_stage), dtype=inp.dtype, buffer=nl.sbuf)
    stage_inds = nl.ndarray((valid_pdim, 2 * local_top_k_per_stage), dtype=HW_PARAMS.index_dtype, buffer=nl.sbuf)
    stage_gidx = nl.ndarray((valid_pdim, 2 * local_top_k_per_stage), dtype=indices.dtype, buffer=nl.sbuf)

    last_index_rotation = None
    for stage_idx in nl.static_range(n_stages):
        offset = stage_free_size + (local_top_k_per_stage * stage_idx)
        parity_slice = nl.ds((stage_idx % 2) * local_top_k_per_stage, local_top_k_per_stage)

        value, local_index = topk_core(
            data=values[:, :offset],
            k=local_top_k_per_stage,
            out_vals=stage_vals[:, parity_slice],
            out_inds=stage_inds[:, parity_slice],
        )
        global_index = stage_gidx[:, parity_slice]
        chunked_nc_n_gather(dst=global_index, data=indices[:, :offset], indices=local_index)

        if stage_idx < n_stages - 1:
            rotated_index = nl.ndarray(global_index.shape, dtype=nl.float32, buffer=nl.psum)
            rotated = nl.ndarray(value.shape, dtype=nl.float32, buffer=nl.psum)

            # Values first: they depend only on max8, while the indices depend on the slower gather,
            # so the next stage's max8 input is ready early.
            rotate(dst=rotated, tensor=value, rotation_matrix=rotation)
            insert(tensor=values, values=rotated, offset=offset)
            last_index_rotation = rotate(dst=rotated_index, tensor=global_index, rotation_matrix=rotation_f32)
            insert(tensor=indices, values=rotated_index, offset=offset)

    return value, global_index, last_index_rotation


SUPPORTED_TOPK_METHOD_MAPPING = {
    SupportedTopkMethods.SCANNING: naive_scanning_topk,
    SupportedTopkMethods.ROTATIONAL: rotational_topk,
}


def _kernel(fn: Callable):
    """
    Decorator to create kernel wrapper with grid support.

    Creates a wrapper class that enables grid-based kernel launching syntax
    using bracket notation (e.g., kernel[grid](...)).

    Args:
        fn: Function to wrap with grid support

    Returns:
        Wrapper: Wrapper instance with __getitem__ support for grid launching
    """

    class Wrapper:
        __name__: str = "topk_kernel"

        def __getitem__(self, grid: int | None):
            def launcher(*args: Any, **kw: Any):
                return fn(*args, **kw, lnc=grid)

            return launcher

    return Wrapper()


@_kernel
def topk(
    inp: nl.NkiTensor,
    k: int,
    sorted_flag: bool = True,
    method: SupportedTopkMethods = SupportedTopkMethods.ROTATIONAL,
    lnc: int | None = None,
) -> tuple[nl.NkiTensor, nl.NkiTensor]:
    """
    Find the k largest elements along the last dimension of input tensor.

    This is the main entry point for top-k operations, supporting multiple algorithm
    implementations (scanning, rotational) with automatic method selection and
    configuration.

    Dimensions:
        B: Batch size
        S: Sequence length
        V: Vocabulary size (dimension to reduce over)
        k: Number of top elements to retrieve

    Args:
        inp (nl.NkiTensor): [B, S, V], Input tensor in HBM
        k (int): Number of top elements to retrieve
        sorted_flag (bool): Whether to sort the output (default: True)
        method (SupportedTopkMethods): Algorithm to use (default: ROTATIONAL)
        lnc (Optional[int]): Number of logical cores to use (default: None, auto-detect)

    Returns:
        Tuple[nl.NkiTensor, nl.NkiTensor]: A tuple containing:
            - topk_values: [B, S, k], Top-k values
            - topk_indices: [B, S, k], Indices of top-k elements

    Notes:
        - Automatically fuses batch and sequence dimensions for processing
        - Validates configuration before execution
        - Supports LNC sharding for parallel execution
        - Tested range: vocab_size up to 151,936, k up to 2,048, batch up to 1,024
        - Performance: ~4% mean difference vs historical benchmarks

    Pseudocode:
        # Validate method
        if method not in SupportedTopkMethods:
            raise ValueError("Unsupported method")

        # Initialize and validate configuration
        topk_config = TopkConfig(inp.shape, inp.dtype, k, sorted_flag, lnc)
        validate_config(topk_config)

        # Reshape input to 2D
        inp_2d = inp.reshape([BxS, vocab_size])

        # Create method-specific configuration
        config = RotationalTopkConfig(inp_2d.shape, topk_config)

        # Invoke selected method
        topk_values, topk_indices = selected_method(inp_2d, config)

        # Reshape outputs to original shape
        return topk_values.reshape(original_shape), topk_indices.reshape(original_shape)
    """
    if method not in SupportedTopkMethods:  # pragma: no cover - arg validation, not a functional branch
        raise ValueError(f"Unsupported method '{method}'. Supported methods are: {list(SupportedTopkMethods)}")

    topk_config = create_topk_config(
        inp_shape=inp.shape,
        inp_dtype=getattr(nl, str(inp.dtype).split(".")[-1]),
        k=k,
        sorted=sorted_flag,
        num_programs=lnc or 2,
    )
    kernel_assert(topk_config.is_valid(), f"top k config {topk_config.__dict__} is not valid")
    kernel_assert(
        topk_config.n_prgs == lnc or topk_config.BxS == 1,
        f"num programs mismatch user {lnc}, derived {topk_config.n_prgs}",
    )
    inp = inp.reshape((topk_config.BxS, topk_config.vocab_size))
    selected_topk_method = SUPPORTED_TOPK_METHOD_MAPPING[method]

    config = create_rotational_topk_config(inp_shape=inp.shape, topk_config=topk_config)
    config.log_strategy()
    grid = config.n_prgs
    topk_values, topk_indices = selected_topk_method[grid](inp=inp, config=config)

    topk_values = topk_values.reshape(topk_config.out_shape)
    topk_indices = topk_indices.reshape(topk_config.out_shape)

    return topk_values, topk_indices
