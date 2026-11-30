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

"""MXFP8 backward pass for blockwise dropless MoE matrix multiplication.

Holds the dropless sub-kernel blockwise_mm_bwd_dropless_mxfp8 and its per-block GEMM phases.
"""

import math
from dataclasses import dataclass
from typing import Any, Optional

import nki.isa as nisa
import nki.language as nl

from ....core.moe.moe_cte.bwmm_shard_on_I import DimensionSizes
from ....core.utils.allocator import SbufManager
from ....core.utils.kernel_assert import kernel_assert
from ....core.utils.kernel_helpers import (
    SBUF_QUADRANT_SIZE,
    apply_activation,
    apply_activation_dx,
    div_ceil,
    get_program_sharding_info,
)
from ....core.utils.stream_shuffle_broadcast import stream_shuffle_broadcast
from ...matmul_mxfp8._matmul_mxfp8_generic_api import _make_feature_schedules, generic_matmul_mxfp8_api
from ...matmul_mxfp8.matmul_mxfp8_config import MatmulMxfp8KernelConfig
from ...mlp_mxfp8._common_utils import (
    MATMUL_TILE_K_PHYSICAL,
    TILE_M,
    _allocate_spill_buffer,
    _build_matmul_params,
    _compute_load_tile_shape,
    apply_gradient_clamp,
    build_tile_sizes,
    hbm_dma_transpose,
)
from ...moe.bwd.bwmm_bwd_dropless import (
    _compute_down_proj_bias_grad,
    _compute_gate_up_proj_bias_grad,
    _generate_dynamic_offsets,
    _initialize_gradient_outputs_shard,
)
from ...moe.bwd.moe_bwd_parameters import (
    AffinityOption,
    ClampLimits,
    SkipMode,
)
from ...mxfp_utils.mxfp8_utils._common_utils import (
    create_and_set_active_sbm,
    get_active_sbm,
    in_dynamic_block_loop,
    with_active_sbm,
)
from ...mxfp_utils.mxfp8_utils._dyn_blocks import (
    LNC_CORES,
    BlockRef,
    BlockSharding,
    resolve_blocks,
    run_with_dyn_blocks,
)
from ...mxfp_utils.mxfp8_utils._quantize_mxfp8_utils import INTERLEAVE_FACTOR
from ...mxfp_utils.mxfp8_utils.common_dataclasses import (
    QuantScheme,
    SwizzleMode,
    TensorDescriptor,
    TensorOrientation,
    _fold_fast_dma,
)
from .._config_helpers import same_weight_layout
from ..config_helpers import ExecutionMode
from .config import MXFP8MOEBwdConfig, TransposeMode

# Widest I_TP column span one Phase 1 SwiGLU-backward pass covers in MLP mode (other modes
# take one tile_n per pass); it bounds the pass's transient [tile_m, width] SBUF tiles.
# TODO: Make the MLP postprocessing width part of the phase-one configuration.
_MLP_POSTPROCESS_MAX_WIDTH = 2048
# Bias columns per pass of the down-bias EA-grad term, bounding its transient SBUF.
_DOWN_BIAS_EA_GRAD_CHUNK = 1024
# SBUF budget per partition for the on-chip FP32 weight-gradient sums of one expert.
_ON_CHIP_WEIGHT_GRAD_BYTES_PER_PARTITION = 32 * 1024
# Bytes per FP32 element of those sums.
_FP32_BYTES = 4
# 32 KiB per partition of FP32 zeros: one DMA covers up to 128 x 8192 elements.
_ZERO_TILE_COLS = 8192


@with_active_sbm
def blockwise_mm_bwd_dropless_mxfp8(
    # --- Input TensorDescriptors (constructed from raw tensors at kernel entry) ---
    hidden_states_td: TensorDescriptor,
    output_grad_td: TensorDescriptor,
    gate_up_weight_td: TensorDescriptor,
    down_weight_td: TensorDescriptor,
    token_position_to_id_td: Optional[TensorDescriptor],
    block_to_expert_td: Optional[TensorDescriptor],
    expert_affinities_masked_td: Optional[TensorDescriptor],
    gate_up_proj_act_checkpoint_T_td: TensorDescriptor,
    gate_act_checkpoint_T_td: Optional[TensorDescriptor],
    intermediate_checkpoint_T_td: Optional[TensorDescriptor],
    scaled_intermediate_checkpoint_T_td: Optional[TensorDescriptor],
    down_proj_act_checkpoint_td: Optional[TensorDescriptor],
    # --- Derived dimensions (plain ints) ---
    T: int,
    H: int,
    I_TP: int,
    E: int,
    N: int,
    block_size: int,
    # --- Tensor-local layout conversion modes ---
    output_grad_swizzle_mode: SwizzleMode,
    d_gate_up_swizzle_mode: SwizzleMode,
    d_gate_up_t_swizzle_mode: SwizzleMode,
    hidden_states_t_swizzle_mode: SwizzleMode,
    output_grad_t_swizzle_mode: SwizzleMode,
    scaled_intermediate_t_swizzle_mode: SwizzleMode,
    # --- Config and output gradient buffers ---
    config: MXFP8MOEBwdConfig,
    hidden_states_grad: nl.NkiTensor,
    expert_affinities_masked_grad: Optional[nl.NkiTensor],
    gate_up_proj_weight_grad: nl.NkiTensor,
    down_proj_weight_grad: nl.NkiTensor,
    gate_and_up_proj_bias_grad: Optional[nl.NkiTensor] = None,
    down_proj_bias_grad: Optional[nl.NkiTensor] = None,
    num_valid_tokens_td: Optional[TensorDescriptor] = None,
    token_offset_td: Optional[TensorDescriptor] = None,
    down_proj_bias: Optional[nl.NkiTensor] = None,
    block_configs: Optional[dict] = None,
):
    """MXFP8 backward pass implementation for blockwise dropless MoE.

    Orchestrates the block loop and four matmul phases using MXFP8 quantization.

    Usage range, as validated by the blockwise_mm_bwd_mxfp8 wrapper (this sub-kernel
    does not re-validate its inputs): LNC2 only; block_size a positive multiple of 128
    (MLP mode: one or two blocks); H and I_TP multiples of 32 with 1x32 quantization
    or WRAPX with every BF16 operand on fast DGT, else multiples of 128, and both
    divisible by the LNC core count; AFFINITY_ON_I with SHARD_ON_FREE; SiLU or Swish
    activation; BF16 compute. TODO: Specify intended usage range for T, E, N and top_k.

    Dimensions:
        T: Total number of input tokens (after linearizing across batch dimension)
        H: Hidden dimension size
        I_TP: Intermediate size / tensor parallel degree
        E: Number of experts
        B: Number of tokens per block (block_size)
        N: Total number of blocks

    Args:
        hidden_states_td (TensorDescriptor): [T, H] BF16 or FP16 input hidden states.
        output_grad_td (TensorDescriptor): [T, H] BF16 or FP16 upstream gradient.
        gate_up_weight_td (TensorDescriptor): Gate/up weights, one of: backward-natural
            BF16 [E*H, 2*I_TP] (F_BY_K, reshaped from [E, H, 2, I_TP]); forward-natural
            BF16 [E*I_TP, 2*H] (K_BY_F, reshaped from [E, I_TP, 2, H]), which is
            transposed to backward-natural at entry unless the 1x32 loaders read it in
            place; or pre-quantized FP8 x4 [E*2*I_TP/4, H] with its MXFP8 scales.
        down_weight_td (TensorDescriptor): Down weights, one of: backward-natural BF16
            [E*I_TP, H] (F_BY_K, reshaped from [E, I_TP, H]); forward-natural BF16
            [E*H, I_TP] (K_BY_F, reshaped from [E, H, I_TP]), handled like the gate/up
            weight; or pre-quantized FP8 x4 [E*H/4, I_TP] with its MXFP8 scales.
        token_position_to_id_td (TensorDescriptor, optional): [N*B] token index map
            ([1] dummy for dense MoE); None in MLP mode.
        block_to_expert_td (TensorDescriptor, optional): [N, 1] expert per block ([1, 1]
            dummy for dense MoE); None in MLP mode.
        expert_affinities_masked_td (TensorDescriptor, optional): [T*E, 1] affinities;
            None in MLP mode.
        gate_up_proj_act_checkpoint_T_td (TensorDescriptor): [N, 2, B, I_TP] token-major
            checkpoint of the gate (index 0) and up (index 1) pre-activations.
        gate_act_checkpoint_T_td (TensorDescriptor, optional): pre-computed SiLU(gate_pre).
            Never read; must be None.
        intermediate_checkpoint_T_td (TensorDescriptor, optional): pre-computed gate_act * up.
            Never read; must be None.
        scaled_intermediate_checkpoint_T_td (TensorDescriptor, optional): EA-scaled
            intermediate. Must be None: Phase 1 would skip producing scaled_intermediate,
            but Phase 4 does not read the checkpoint.
        down_proj_act_checkpoint_td (TensorDescriptor, optional): down output checkpoint
            (AFFINITY_ON_H only). Never read; must be None under AFFINITY_ON_I.
        T, H, I_TP, E, N (int): Derived dimensions.
        block_size (int): Tokens per block.
        output_grad_swizzle_mode (SwizzleMode): Phase 1 LHS (output_grad [B, H]) loader.
        d_gate_up_swizzle_mode (SwizzleMode): Phase 2 LHS (d_gate_up [B, 2*I_TP]) loader.
        d_gate_up_t_swizzle_mode (SwizzleMode): Phase 3 d_gate_up operand. PE with dense
            or 1x32 execution reads d_gate_up [B, 2*I_TP] K-by-F; otherwise Phase 1
            also stores d_gate_up_T [2*I_TP, B] for an F-by-K load.
        hidden_states_t_swizzle_mode (SwizzleMode): Phase 3 hidden-states operand: [B, H]
            K-by-F under the same PE rule, else a transposed [H, B] block.
        output_grad_t_swizzle_mode (SwizzleMode): Phase 4 output-grad operand: [B, H]
            K-by-F under the same PE rule, else a transposed [H, B] block.
        scaled_intermediate_t_swizzle_mode (SwizzleMode): Phase 4 scaled-intermediate
            operand: [B, I_TP] K-by-F under the same PE rule, else [I_TP, B].
        config (MXFP8MOEBwdConfig): Kernel configuration.
        block_configs (dict, optional): rows -> config for a shortened last block of
            that many rows; other blocks run ``config``.
        hidden_states_grad (nl.NkiTensor): [T, H] output gradient for hidden states.
        expert_affinities_masked_grad (nl.NkiTensor, optional): [T*E, 1] output affinity
            gradient; None in MLP mode.
        gate_up_proj_weight_grad (nl.NkiTensor): [E, H, 2, I_TP] gate/up weight gradient.
        down_proj_weight_grad (nl.NkiTensor): [E, I_TP, H] down weight gradient.
        gate_and_up_proj_bias_grad (nl.NkiTensor, optional): [E, 2, I_TP] gate/up bias gradient.
            None when bias=False.
        down_proj_bias_grad (nl.NkiTensor, optional): [E, H] down projection bias gradient.
            None when bias=False.
        num_valid_tokens_td (TensorDescriptor, optional): (1,) int32 count of real
            rows, driving the dynamic block loop. None keeps the loop static.
        token_offset_td (TensorDescriptor, optional): (1,) int32 row to start at, as
            in the forward: a static window of ``config.num_static_block`` blocks (at
            most N) from the block holding this row. Must match the forward's.
        down_proj_bias (nl.NkiTensor, optional): [E, H] forward down bias, set exactly
            when bias gradients are requested; adds dY . b to the affinity gradient.

    Returns:
        None. Output gradients are written in-place to the passed-in HBM buffers
        (hidden_states_grad, expert_affinities_masked_grad,
        gate_up_proj_weight_grad, down_proj_weight_grad, and optionally
        gate_and_up_proj_bias_grad, down_proj_bias_grad when bias is enabled).

    Notes:
        - Combines the block-loop structure of the BF16 MoE backward (per-expert
          iteration, indirect token indexing) with the MXFP8 matmul infrastructure
          (TensorDescriptor, generic_matmul_mxfp8_api, spill/reload), plus a
          single-expert path for inputs already packed in contiguous token order.
        - Per-expert slices are backward-natural: W_gate_up[e] is [H, 2*I_TP] and
          W_down[e] is [I_TP, H].
        - The six *_swizzle_mode arguments carry the config fields of the same names.

    Pseudocode:
        For each block b (expert e = block_to_expert[b]; dense: e = 0; no EA terms in MLP mode):
            Phase 1: d_intermediate = output_grad[block] @ W_down[e].T             # [B, I_TP]
                     intermediate = act(gate_pre) * up                  # gate_pre, up: checkpoint
                     dEA[block] = sum_i(d_intermediate * intermediate) (+ dY . b_down[e])
                     d_intermediate *= EA[block]                                   # AFFINITY_ON_I
                     d_gate = d_intermediate * act'(gate_pre) * up; d_up = d_intermediate * act(gate_pre)
                     (each zeroed where its checkpoint is outside config.clamp_limits)
                     scaled_intermediate = intermediate * EA[block]
            Phase 2: hidden_states_grad[block] (+)= d_gate_up @ W_gate_up[e].T    # [B, H]
                     (scatter via token indices; += with accumulate_hidden_states_grad)
            Phase 3: dW_gate_up[e] += hidden_states[block].T @ d_gate_up          # [H, 2*I_TP]
            Phase 4: dW_down[e] += scaled_intermediate.T @ output_grad[block]     # [I_TP, H]
            Bias:    db_gate_up[e] += sum_t d_gate_up[t]; db_down[e] += sum_t EA[t] * output_grad[t]
    """
    # Initialize SbufManager
    if get_active_sbm() == None:
        create_and_set_active_sbm()
    sbm = get_active_sbm()
    sbm.open_scope(name="MXFP8 MOE BWD")

    B = block_size
    NUM_B_TILES = B // TILE_M
    gate_up_weight_td, down_weight_td = _canonicalize_bf16_weight_tds(
        gate_up_weight_td=gate_up_weight_td,
        down_weight_td=down_weight_td,
        H=H,
        I_TP=I_TP,
        E=E,
        config=config,
    )

    if num_valid_tokens_td != None:
        kernel_assert(
            scaled_intermediate_checkpoint_T_td == None,
            "num_valid_tokens does not yet support a scaled-intermediate checkpoint: Phase 4 does "
            "not read one on any path, so scaled_intermediate_checkpoint_T_td must be None",
        )

    _, num_shards, shard_id = get_program_sharding_info()
    H_PER_SHARD = H // num_shards

    # Sums over token blocks go into FP32 HBM accumulators that stand in for the BF16
    # outputs during the block loop; each is cast into its output once at the end.
    fp32_accs = _Fp32Accumulators(num_shards, shard_id, sbm)
    # Static dense blocks run in a known order, so the last one stores the weight
    # gradients' final sum straight to the outputs and needs no cast at the end.
    final_weight_grad_outputs = None
    # Routed blocks of one expert are consecutive, so when one expert's weight-gradient
    # half fits on chip its FP32 sum stays in SBUF across those blocks and each block
    # stores the rounded sum straight to the BF16 outputs: no HBM accumulator, zeroing
    # or cast for the weight gradients.
    on_chip_weight_grad_accs = None
    if N > 1 and config.accumulation_dtype == nl.float32 and not config.execution_mode.is_dense and not block_configs:
        p3_tile_m, p4_tile_m = config.phase3_config.tile_m, config.phase4_config.tile_m
        gate_up_cols = div_ceil(H_PER_SHARD, p3_tile_m) * 2 * I_TP
        down_cols = div_ceil(I_TP, p4_tile_m) * H_PER_SHARD
        if (gate_up_cols + down_cols) * _FP32_BYTES <= _ON_CHIP_WEIGHT_GRAD_BYTES_PER_PARTITION:
            gate_up_sum = sbm.alloc_stack((p3_tile_m, gate_up_cols), dtype=nl.float32, buffer=nl.sbuf)
            down_sum = sbm.alloc_stack((p4_tile_m, down_cols), dtype=nl.float32, buffer=nl.sbuf)
            # The previous block's expert; -1 makes the first block start a new sum.
            previous_expert = sbm.alloc_stack((TILE_M, 1), dtype=nl.int32, buffer=nl.sbuf)
            nisa.memset(gate_up_sum, value=0.0)
            nisa.memset(down_sum, value=0.0)
            nisa.memset(previous_expert, value=-1)
            on_chip_weight_grad_accs = (gate_up_sum, down_sum, previous_expert)
    # With one block nothing is summed across blocks.
    if N > 1 and config.accumulation_dtype == nl.float32:
        if config.execution_mode.is_dense and num_valid_tokens_td == None:
            final_weight_grad_outputs = (gate_up_proj_weight_grad, down_proj_weight_grad)
        cast_weight_grads = final_weight_grad_outputs is None
        if on_chip_weight_grad_accs is None:
            gate_up_proj_weight_grad = fp32_accs.accumulator_for(
                gate_up_proj_weight_grad, rows=E, cols=H * 2 * I_TP, cast=cast_weight_grads
            )
            down_proj_weight_grad = fp32_accs.accumulator_for(
                down_proj_weight_grad, rows=E * I_TP, cols=H, cast=cast_weight_grads
            )
        if config.accumulate_hidden_states_grad:
            hidden_states_grad = fp32_accs.accumulator_for(hidden_states_grad, rows=T, cols=H)
        gate_and_up_proj_bias_grad = fp32_accs.accumulator_for(gate_and_up_proj_bias_grad, rows=E, cols=2 * I_TP)
        down_proj_bias_grad = fp32_accs.accumulator_for(down_proj_bias_grad, rows=E, cols=H)

    # Routed blocks accumulate into every gradient, so it starts at zero. Dense execution
    # writes token gradients directly and initializes weight gradients from block 0.
    if not config.execution_mode.is_dense:
        if config.skip_grad_initialization:
            # The caller zeroes its own outputs, but cannot reach the accumulators.
            fp32_accs.zero()
        else:
            _initialize_gradient_outputs_shard(
                hidden_states_grad=hidden_states_grad,
                gate_up_proj_weight_grad=gate_up_proj_weight_grad,
                down_proj_weight_grad=down_proj_weight_grad,
                num_shards=num_shards,
                shard_id=shard_id,
                down_proj_bias_grad=down_proj_bias_grad,
                gate_and_up_proj_bias_grad=gate_and_up_proj_bias_grad,
                expert_affinities_masked_grad=expert_affinities_masked_grad,
                sbm=sbm,
            )
            nisa.core_barrier(hidden_states_grad, (0, 1))
            nisa.core_barrier(gate_up_proj_weight_grad, (0, 1))
            nisa.core_barrier(down_proj_weight_grad, (0, 1))
            nisa.core_barrier(expert_affinities_masked_grad, (0, 1))
            if gate_and_up_proj_bias_grad is not None:
                nisa.core_barrier(gate_and_up_proj_bias_grad, (0, 1))
            if down_proj_bias_grad is not None:
                nisa.core_barrier(down_proj_bias_grad, (0, 1))

    if config.execution_mode.is_dense:
        expert_idx_bufs = None
        expert_idx_broadcast = None
        iota_vec = None
        token_indices_bufs = None
    else:
        # Bulk-load all expert indices into SBUF.
        expert_idx_bufs = sbm.alloc_stack((1, N), dtype=nl.int32, buffer=nl.sbuf, align=SBUF_QUADRANT_SIZE)
        block_to_expert_2d = block_to_expert_td.data.reshape((1, N))
        nisa.dma_copy(dst=expert_idx_bufs[0, 0:N], src=block_to_expert_2d[0, 0:N])

        """
        iota_vec: [TILE_M, 1] partition-channel iota (0..127). Used by
        _generate_dynamic_offsets to derive per-partition addresses from a
        broadcast scalar.
        """
        iota_vec = sbm.alloc_stack(
            (TILE_M, 1), dtype=nl.int32, buffer=nl.sbuf, name="iota_vec", align=SBUF_QUADRANT_SIZE
        )
        nisa.iota(dst=iota_vec, pattern=[[0, 1]], offset=0, channel_multiplier=1)

        """
        Broadcast all expert indices from (1, N) to (TILE_M, N) once, so each
        partition holds the same expert ID for every block. Phase 1's EA gather
        slices column block_idx out of this tensor per block.
        """
        expert_idx_broadcast = sbm.alloc_stack(
            (TILE_M, N), dtype=nl.int32, buffer=nl.sbuf, name="expert_idx_broadcast", align=SBUF_QUADRANT_SIZE
        )
        stream_shuffle_broadcast(src=expert_idx_bufs, dst=expert_idx_broadcast)

        # Double-buffer token indices: block b reads slot b % 2 and prefetches the
        # next block into the other slot.
        token_indices_bufs = [None, None]

    dims = DimensionSizes(T=T, H=H, B=block_size, E=E, N=N, I_TP=I_TP)
    dims.derive_all_dims()

    if not config.execution_mode.is_dense:
        # Prefetch block 0 token indices.
        token_indices_bufs[0] = _load_token_indices_dgt(
            token_position_to_id=token_position_to_id_td.data, block_idx=0, B=B, NUM_TILES=NUM_B_TILES, sbm=sbm
        )

    """
    Per-expert stride of the down weight for its per-block expert offset, which
    _stage_bwd_block_inputs allocates in fresh SBUF per block to prevent cross-iteration
    aliasing/reordering hazards. BF16 weights hold I_TP * H elements per expert;
    the legacy-DGT scalar_offset indexes the flattened DGT view in chunks of
    vector_size = MATMUL_TILE_K_PHYSICAL, while the F-row and K-row offset paths use
    effective_f_dim instead. Pre-quantized weights step by their data and scales rows
    per expert.
    """
    if down_weight_td.scales is None:
        DOWN_EXPERT_STRIDE_IN_VS = (I_TP * H) // MATMUL_TILE_K_PHYSICAL
        DOWN_SCALES_EXPERT_STRIDE = None
    else:
        DOWN_EXPERT_STRIDE_IN_VS = down_weight_td.data.shape[0] // E
        DOWN_SCALES_EXPERT_STRIDE = down_weight_td.scales.shape[0] // E

    # Phases 3 and 4 contract over tokens, so the natural [B, F] activations (e.g.
    # d_gate_up [B, 2*I_TP]) are K-by-F. Dense execution and 1x32 read an operand whose
    # swizzle mode is PE through the K-by-F loaders and skip its explicit transpose;
    # routed wrapX still transposes.
    use_k_by_f_weight_grad_loads = config.execution_mode.is_dense or config.quant_scheme == QuantScheme._1x32
    # p3_lhs_pe / p4_lhs_pe select the d_gate_up / output_grad operands' K-by-F load, and
    # p3_rhs_pe / p4_rhs_pe the hidden-states / scaled-intermediate ones. The phase
    # functions take hidden states / scaled intermediate as their LHS (M) and
    # d_gate_up / output_grad as their RHS (N).
    p3_lhs_pe = use_k_by_f_weight_grad_loads and d_gate_up_t_swizzle_mode == SwizzleMode.PE
    p3_rhs_pe = use_k_by_f_weight_grad_loads and hidden_states_t_swizzle_mode == SwizzleMode.PE
    p4_lhs_pe = use_k_by_f_weight_grad_loads and output_grad_t_swizzle_mode == SwizzleMode.PE
    p4_rhs_pe = use_k_by_f_weight_grad_loads and scaled_intermediate_t_swizzle_mode == SwizzleMode.PE

    # Cached quantized weights become the primary operands after dense block 0.
    # Routed spill buffers remain phase-local because experts can change.
    cache_down_weight = config.execution_mode.is_dense and N > 1 and not down_weight_td.is_quantized
    cache_gate_up_weight = config.execution_mode.is_dense and N > 1 and not gate_up_weight_td.is_quantized

    # SHARD_ON_FREE runs every block on both cores.
    schedule = resolve_blocks(
        # A dynamic tail with a token offset schedules the whole buffer, shifted at runtime.
        n_blocks=N if token_offset_td == None or num_valid_tokens_td != None else min(config.num_static_block, N),
        block_size=B,
        num_static_block=config.num_static_block,
        has_dynamic=num_valid_tokens_td != None,
        sharding=BlockSharding.SHARD_ON_FREE,
    )
    runner = _BwdBlockRunner(
        {} if block_configs is None else block_configs,
        B=B,
        DOWN_EXPERT_STRIDE_IN_VS=DOWN_EXPERT_STRIDE_IN_VS,
        DOWN_SCALES_EXPERT_STRIDE=DOWN_SCALES_EXPERT_STRIDE,
        E=E,
        H=H,
        I_TP=I_TP,
        N=N,
        NUM_B_TILES=NUM_B_TILES,
        # Routed only: the dense MLP wrappers pass no block_to_expert.
        block_to_expert=block_to_expert_td.data if block_to_expert_td != None else None,
        cache_down_weight=cache_down_weight,
        cache_gate_up_weight=cache_gate_up_weight,
        config=config,
        d_gate_up_swizzle_mode=d_gate_up_swizzle_mode,
        d_gate_up_t_swizzle_mode=d_gate_up_t_swizzle_mode,
        down_proj_bias=down_proj_bias,
        down_proj_bias_grad=down_proj_bias_grad,
        down_proj_weight_grad=down_proj_weight_grad,
        down_weight_td=down_weight_td,
        expert_affinities_masked_grad=expert_affinities_masked_grad,
        expert_affinities_masked_td=expert_affinities_masked_td,
        expert_idx_broadcast=expert_idx_broadcast,
        expert_idx_bufs=expert_idx_bufs,
        final_weight_grad_outputs=final_weight_grad_outputs,
        gate_and_up_proj_bias_grad=gate_and_up_proj_bias_grad,
        gate_up_proj_act_checkpoint_T_td=gate_up_proj_act_checkpoint_T_td,
        gate_up_proj_weight_grad=gate_up_proj_weight_grad,
        gate_up_weight_td=gate_up_weight_td,
        hidden_states_grad=hidden_states_grad,
        hidden_states_t_swizzle_mode=hidden_states_t_swizzle_mode,
        hidden_states_td=hidden_states_td,
        iota_vec=iota_vec,
        last_static_ordinal=schedule.n_static - 1,
        num_shards=num_shards,
        on_chip_weight_grad_accs=on_chip_weight_grad_accs,
        output_grad_swizzle_mode=output_grad_swizzle_mode,
        output_grad_t_swizzle_mode=output_grad_t_swizzle_mode,
        output_grad_td=output_grad_td,
        p3_lhs_pe=p3_lhs_pe,
        p3_rhs_pe=p3_rhs_pe,
        p4_lhs_pe=p4_lhs_pe,
        p4_rhs_pe=p4_rhs_pe,
        sbm=sbm,
        scaled_intermediate_checkpoint_T_td=scaled_intermediate_checkpoint_T_td,
        scaled_intermediate_t_swizzle_mode=scaled_intermediate_t_swizzle_mode,
        shard_id=shard_id,
        token_indices_bufs=token_indices_bufs,
        token_position_to_id_td=token_position_to_id_td,
    )
    run_with_dyn_blocks(
        schedule=schedule,
        num_valid_tokens=num_valid_tokens_td.data if num_valid_tokens_td != None else None,
        shard_id=shard_id,
        sbm=sbm,
        runner=runner,
        token_offset=token_offset_td.data if token_offset_td != None else None,
        n_buffer_blocks=N,
    )

    fp32_accs.cast_to_outputs()

    sbm.close_scope()


def _valid_tiles_in_block(total_tiles: int, block_idx: int, tiles_per_block: int) -> int:
    """Return a full block's tile count, trimmed for the final partial block."""
    return min(tiles_per_block, total_tiles - block_idx * tiles_per_block)


def _canonicalize_bf16_weight_tds(
    gate_up_weight_td: TensorDescriptor,
    down_weight_td: TensorDescriptor,
    H: int,
    I_TP: int,
    E: int,
    config: MXFP8MOEBwdConfig,
):
    """Convert forward-natural BF16 weights to shared backward-natural views.

    1x32 weights stay forward-natural: the 1x32 loaders read K-by-F tiles directly, and a
    routed block selects its expert with a K-row k_scalar_offset. The wrapX K-by-F (PE)
    loader needs 128-wide F tiles and applies no expert offset, so wrapX weights are
    transposed once here.
    """
    _, num_shards, shard_id = get_program_sharding_info()
    H_PER_SHARD = H // num_shards
    H_SHARD_OFFSET = shard_id * H_PER_SHARD

    def _transposed(td: TensorDescriptor) -> bool:
        loads_directly = td.quant_scheme == QuantScheme._1x32
        return not td.is_quantized and not td.is_f_by_k and not loads_directly

    if _transposed(gate_up_weight_td):
        gate_up_canonical = get_active_sbm().alloc(
            (E * H, 2 * I_TP),
            dtype=gate_up_weight_td.data.dtype,
            buffer=nl.shared_hbm,
            name="gate_up_weight_backward_natural",
        )
        for expert_idx in range(E):
            src_row_offset = expert_idx * I_TP
            dst_row_offset = expert_idx * H + H_SHARD_OFFSET
            hbm_dma_transpose(
                src_hbm=gate_up_weight_td.data,
                dst_hbm=gate_up_canonical,
                M=I_TP,
                N=H_PER_SHARD,
                src_row_offset=src_row_offset,
                src_col_offset=H_SHARD_OFFSET,
                dst_row_offset=dst_row_offset,
            )
            hbm_dma_transpose(
                src_hbm=gate_up_weight_td.data,
                dst_hbm=gate_up_canonical,
                M=I_TP,
                N=H_PER_SHARD,
                src_row_offset=src_row_offset,
                src_col_offset=H + H_SHARD_OFFSET,
                dst_row_offset=dst_row_offset,
                dst_col_offset=I_TP,
            )
        if num_shards > 1:
            nisa.core_barrier(gate_up_canonical, (0, 1))
        gate_up_weight_td = TensorDescriptor(
            data=gate_up_canonical,
            swizzle_mode=_fold_fast_dma(config.gate_up_weight_swizzle_mode, config.fast_dma_transpose),
            quant_scheme=config.phase2_config.quant_scheme,
            orientation=TensorOrientation.F_BY_K,
        )

    if _transposed(down_weight_td):
        down_canonical = get_active_sbm().alloc(
            (E * I_TP, H),
            dtype=down_weight_td.data.dtype,
            buffer=nl.shared_hbm,
            name="down_weight_backward_natural",
        )
        for expert_idx in range(E):
            hbm_dma_transpose(
                src_hbm=down_weight_td.data,
                dst_hbm=down_canonical,
                M=H_PER_SHARD,
                N=I_TP,
                src_row_offset=expert_idx * H + H_SHARD_OFFSET,
                dst_row_offset=expert_idx * I_TP,
                dst_col_offset=H_SHARD_OFFSET,
            )
        if num_shards > 1:
            nisa.core_barrier(down_canonical, (0, 1))
        down_weight_td = TensorDescriptor(
            data=down_canonical,
            swizzle_mode=_fold_fast_dma(config.down_weight_swizzle_mode, config.fast_dma_transpose),
            quant_scheme=config.phase1_config.quant_scheme,
            orientation=TensorOrientation.F_BY_K,
        )

    return gate_up_weight_td, down_weight_td


def _load_token_indices_dgt(
    token_position_to_id: nl.NkiTensor,
    block_idx: int,
    B: int,
    NUM_TILES: int,
    sbm: SbufManager,
    src_token_offset: int = 0,
):
    """Load and transpose token indices for the current block using DGT.

    Single hardware-accelerated `nisa.dma_transpose` (DGT) — no PE, no PSUM —
    to gather-transpose tokens [block_idx*B + src_token_offset : ... + NUM_TILES*TILE_M]
    into SBUF in [TILE_M, NUM_TILES] partition-major layout. Lets prefetch
    overlap freely with PE/PSUM compute in the block loop.

    Each call allocates a fresh buffer. Reloading one double-buffered slot that
    earlier blocks' indirect DMAs read left later blocks with that slot's stale
    indices on trn3 hardware.

    Gives the same result as `core.moe.moe_cte.moe_cte_utils.load_token_indices`
    (a strided HWDGE dma_copy there), plus `src_token_offset` for the MXFP8 forward's
    half-block tail.

    Args:
        token_position_to_id (nl.NkiTensor): [N*B] full token position map.
        block_idx (int): Current block index.
        B (int): Block size.
        NUM_TILES (int): Number of TILE_M-sized tiles to load. Normally B // TILE_M
            (the whole block); a half-block tail (MXFP8 fwd, odd N) passes
            (B // TILE_M) // 2 to load only its half of the block's tokens.
        sbm (SbufManager): Allocates the result. The result may be read in a later
            block's scope, which relies on the auto-allocating SbufManager.
        src_token_offset (int): Token offset within the block to start loading at
            (default 0 = start of block). The MXFP8 fwd half-block tail passes
            shard_id * (B // 2) so each core loads its contiguous half of the tail
            block's tokens into a compact [TILE_M, NUM_TILES] buffer.

    Returns:
        nl.NkiTensor: [TILE_M, NUM_TILES] transposed token indices in SBUF.
    """
    result = sbm.alloc_stack((TILE_M, NUM_TILES), dtype=nl.int32, align=SBUF_QUADRANT_SIZE)
    offset = block_idx * B + src_token_offset
    nisa.dma_transpose(
        dst=result.ap(pattern=[[NUM_TILES, TILE_M], [1, 1], [1, 1], [1, NUM_TILES]]),
        src=token_position_to_id.ap(
            pattern=[[TILE_M, NUM_TILES], [1, 1], [1, 1], [1, TILE_M]],
            offset=offset,
        ),
    )
    return result


def _load_token_indices_at(
    token_position_to_id: nl.NkiTensor,
    block_index: nl.NkiTensor,
    B: int,
    NUM_TILES: int,
    sbm: SbufManager,
    tag: str,
    src_token_offset: int = 0,
):
    """:func:`_load_token_indices_dgt` for a block whose index is a runtime (1, 1) tensor.

    A strided copy through a block-major view with ``block_index`` as the scalar_offset:
    a loop body cannot DMA-transpose a kernel input (NCC_IBIR251).
    """
    result = sbm.alloc_stack((TILE_M, NUM_TILES), dtype=nl.int32, name=f"token_indices_{tag}", align=SBUF_QUADRANT_SIZE)
    blocks = token_position_to_id.reshape((token_position_to_id.shape[0] // B, B))
    nisa.dma_copy(
        dst=result.ap(pattern=[[NUM_TILES, TILE_M], [1, NUM_TILES]]),
        src=blocks.ap(
            pattern=[[1, TILE_M], [TILE_M, NUM_TILES]],
            offset=src_token_offset,
            scalar_offset=block_index,
            indirect_dim=0,
        ),
        dge_mode=nisa.dge_mode.swdge,
    )
    return result


def _load_block_expert_at(block_to_expert: nl.NkiTensor, block_index: nl.NkiTensor, sbm: SbufManager, tag: str):
    """[TILE_M, 1] ``block_to_expert[block_index]`` on every partition, for a runtime index.

    One column of the bulk expert broadcast, so the per-block helpers read it at block 0.
    """
    expert = sbm.alloc_stack((TILE_M, 1), dtype=nl.int32, name=f"block_expert_{tag}", align=SBUF_QUADRANT_SIZE)
    nisa.dma_copy(
        dst=expert,
        src=block_to_expert.ap(pattern=[[0, TILE_M], [1, 1]], offset=0, scalar_offset=block_index, indirect_dim=0),
        dge_mode=nisa.dge_mode.swdge,
    )
    return expert


# Phase 1: Down Projection Output Grad + SwiGLU Backward


def _load_bias_broadcast(
    bias: nl.NkiTensor,
    expert_idx_broadcast: nl.NkiTensor,
    block_idx: int,
    skip_dma: SkipMode,
    sbm: SbufManager,
    name: str,
    col_offset: int = 0,
    width: Optional[int] = None,
):
    """Load a block's expert bias row onto all TILE_M token partitions with one DMA.

    The stride-0 partition dim repeats the row; scalar_offset selects the expert's row
    of the [E, W] bias (it scales by the tensor's row stride, not the pattern's).

    Args:
        bias (nl.NkiTensor): [E, W] bias in HBM.
        expert_idx_broadcast (nl.NkiTensor): [TILE_M, N] int32 block experts in SBUF.
        block_idx (int): Block whose expert selects the row.
        col_offset (int): First bias column to load.
        width (int, optional): Columns to load; None loads through the end of the row.

    Returns:
        nl.NkiTensor: [TILE_M, width] bias, every partition holding the same row.
    """
    width = bias.shape[1] - col_offset if width is None else width
    row_bcast = sbm.alloc_stack((TILE_M, width), dtype=bias.dtype, buffer=nl.sbuf, name=name, align=SBUF_QUADRANT_SIZE)
    if skip_dma.skip_weight:
        # A skipped (out-of-range) expert leaves a zero bias.
        nisa.memset(row_bcast, value=0.0)
    nisa.dma_copy(
        dst=row_bcast,
        src=bias.ap(
            pattern=[[0, TILE_M], [1, width]],
            offset=col_offset,
            scalar_offset=expert_idx_broadcast[0:1, block_idx : block_idx + 1],
            indirect_dim=0,
        ),
        oob_mode=nisa.oob_mode.skip if skip_dma.skip_weight else nisa.oob_mode.error,
        # A runtime expert offset inside a dynamic loop takes SWDGE, as _block_dge does.
        **({"dge_mode": nisa.dge_mode.swdge} if in_dynamic_block_loop() else {}),
    )
    return row_bcast


def _add_down_bias_affinity_grad(
    output_grad_block: nl.NkiTensor,
    down_proj_bias: nl.NkiTensor,
    ea_grad_accum_list: list,
    expert_idx_broadcast: nl.NkiTensor,
    block_idx: int,
    B: int,
    H: int,
    tile_m: int,
    shard_id: int,
    num_shards: int,
    skip_dma: SkipMode,
    sbm: SbufManager,
    tag: str,
    b_tiles: Optional[tuple] = None,
):
    """Add dY[t] . b[expert] to each token's AFFINITY_ON_I EA-grad accumulator.

    The forward scales x @ W_down + b by the affinity, so the bias term belongs in
    dEA[t] next to sum_i(d_intermediate * intermediate). Each core adds the dot over
    its half of H; the sendrecv that sums the cores' I_TP halves also sums these.
    Under the Phase 1 row split no sendrecv follows, so ``b_tiles`` (first B-tile,
    count) names this core's tiles and the dot runs over the whole H.

    Args:
        output_grad_block (nl.NkiTensor): [B, H] gathered block output gradient in HBM.
        down_proj_bias (nl.NkiTensor): [E, H] down bias in HBM.
        ea_grad_accum_list (list): Per-b_tile [tile_m, 1] fp32 accumulators.
    """
    if b_tiles is None:
        h_per_shard, h_base = H // num_shards, shard_id * (H // num_shards)
        tile_range = range(div_ceil(B, tile_m))
    else:
        h_per_shard, h_base = H, 0
        tile_range = range(b_tiles[0], b_tiles[0] + b_tiles[1])
    for chunk_start in range(0, h_per_shard, _DOWN_BIAS_EA_GRAD_CHUNK):
        width = min(_DOWN_BIAS_EA_GRAD_CHUNK, h_per_shard - chunk_start)
        h_off = h_base + chunk_start
        sbm.open_scope(name=f"down_bias_ea_grad_{tag}_{chunk_start}")
        bias_bcast = _load_bias_broadcast(
            bias=down_proj_bias,
            expert_idx_broadcast=expert_idx_broadcast,
            block_idx=block_idx,
            skip_dma=skip_dma,
            sbm=sbm,
            name=f"down_bias_ea_{tag}_{chunk_start}",
            col_offset=h_off,
            width=width,
        )
        # Double-buffer the per-tile loads; the bias above stays outside the sections.
        sbm.open_scope(interleave_degree=2, name=f"down_bias_ea_tiles_{tag}_{chunk_start}")
        for b_tile in tile_range:
            rows = min(tile_m, B - b_tile * tile_m)
            d_out = sbm.alloc_stack((tile_m, width), dtype=output_grad_block.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dst=d_out[0:rows, 0:width],
                src=output_grad_block[nl.ds(b_tile * tile_m, rows), nl.ds(h_off, width)],
            )
            product = sbm.alloc_stack((tile_m, width), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(
                dst=product[0:rows, 0:width],
                data1=d_out[0:rows, 0:width],
                data2=bias_bcast[0:rows, 0:width],
                op=nl.multiply,
            )
            dot = sbm.alloc_stack((tile_m, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=dot[0:rows, 0:1], op=nl.add, data=product[0:rows, 0:width], axis=1)
            nisa.tensor_tensor(
                dst=ea_grad_accum_list[b_tile][0:rows, 0:1],
                data1=ea_grad_accum_list[b_tile][0:rows, 0:1],
                data2=dot[0:rows, 0:1],
                op=nl.add,
            )
            sbm.increment_section()
        sbm.close_scope()
        sbm.close_scope()


def _phase1_splits_block_rows(
    execution_mode: ExecutionMode, quant_scheme: QuantScheme, num_shards: int, rows: int, I_TP: int
) -> bool:
    """Whether routed Phase 1 splits each block's B-tiles across the LNC cores.

    The default SHARD_ON_FREE split gives each core half of I_TP, so both cores load and
    quantize the whole output-grad block and exchange their partial EA-grad sums. Split
    on B-tiles instead, each core runs its own tokens over the whole I_TP: it quantizes
    half of the block and owns its tokens' complete EA-grad sums, a down bias's dY . b
    term included. But it quantizes the whole down weight instead of half: per core the
    split quantizes rows/2 * H + H * I_TP elements against rows * H + H * I_TP / 2, which
    is less only when I_TP < rows. Routed 1x32, and only when every core gets a B-tile.
    """
    return (
        not execution_mode.is_dense
        and quant_scheme == QuantScheme._1x32
        and num_shards > 1
        and I_TP < rows
        and div_ceil(rows, TILE_M) >= num_shards
    )


def _phase1_b_tile_range(num_b_tiles: int, num_shards: int, shard_id: int) -> tuple:
    """(first B-tile, B-tile count) of this core when a block's B-tiles split across the cores.

    Used by the Phase 1 row split and the EA-grad scatter split. The first core takes the
    extra tile of an odd count.
    """
    per_shard = div_ceil(num_b_tiles, num_shards)
    start = per_shard * shard_id
    return start, min(per_shard, num_b_tiles - start)


def _compute_phase1_down_proj_output_grad_mxfp8(
    output_grad_td: TensorDescriptor,
    down_weight_td: TensorDescriptor,
    gate_up_proj_act_checkpoint_td: TensorDescriptor,
    block_idx: int,
    expert_idx: Optional[nl.NkiTensor],
    B: int,
    H: int,
    I_TP: int,
    E: int,
    shard_id: int,
    num_shards: int,
    blocking: MatmulMxfp8KernelConfig,
    config: MXFP8MOEBwdConfig,
    sbm: SbufManager,
    block_token_pos_to_id_full: Optional[nl.NkiTensor],
    expert_affinities_masked: Optional[nl.NkiTensor],
    expert_affinities_masked_grad: Optional[nl.NkiTensor],
    expert_idx_broadcast: Optional[nl.NkiTensor],
    block_stride: int,
    clamp_limits: ClampLimits = ClampLimits(),
    scaled_intermediate_checkpoint_T_td: Optional[TensorDescriptor] = None,
    output_grad_m_offset: int = 0,
    block_scalar_offset: Optional[nl.NkiTensor] = None,
    block_tag: Optional[str] = None,
    cache_weight: bool = False,
    store_d_gate_up_transpose: bool = True,
    down_proj_bias: Optional[nl.NkiTensor] = None,
):
    """Phase 1: Compute gradient through down projection + SwiGLU backward.

    Steps:
        A) Matmul: d_intermediate = output_grad[block] @ W_down[expert].T  → [B, I_TP]
           (this core's I_TP half under SHARD_ON_FREE). The caller supplies the LHS:
           a block-local [B, H] tensor (routed blocks gathered by _gather_block_tokens,
           dynamic dense blocks staged by _stage_block_rows), or for a static dense
           block the full [T, H] tensor with output_grad_m_offset selecting its rows.
        B) SwiGLU backward using checkpointed activations (act is SiLU or Swish):
            gate_pre = checkpoint[block, 0, :, :]  (gate pre-activation)
            gate_act = act(gate_pre)
            up = checkpoint[block, 1, :, :]
            silu_dx = act'(gate_pre)
            d_gate = d_intermediate * (silu_dx * up)
            d_up = d_intermediate * gate_act
           Under AFFINITY_ON_I, d_intermediate is first scaled by the token's affinity
           (after the unscaled value feeds the EA grad).
        C) Store d_gate, d_up into the interleaved d_gate_up
           [B, 2, I_TP] (Phase 2's input).
        D) When store_d_gate_up_transpose is set (Phase 3 reads d_gate_up F-by-K: routed
           wrapX, or d_gate_up_t_swizzle_mode other than PE), transpose d_gate and d_up
           into d_gate_up_T [2*I_TP, B]. Otherwise Phase 3 feeds d_gate_up [B, 2*I_TP]
           directly to the K-by-F loader.
        E) core_barrier d_gate_up, and scaled_intermediate and d_gate_up_T when produced,
           to make cross-shard writes visible.

    Args:
        output_grad_td (TensorDescriptor): Matmul LHS: this block's [B, H] output gradient,
            or the full [T, H] tensor for a static dense block (see Step A).
        down_weight_td (TensorDescriptor): Full down weight; a routed block's expert
            offset is set on the descriptor (_set_expert_offset_on_td). Backward-natural
            BF16 [E*I_TP, H], forward-natural 1x32 BF16 [E*H, I_TP] (K-by-F), or
            pre-quantized x4 [E*H/4, I_TP] with scales; or the quantized down weight an
            earlier dense block cached.
        cache_weight (bool): Keep the quantized down weight for reuse by later
            dense blocks. A quantized input under this policy is block-local.
        gate_up_proj_act_checkpoint_td (TensorDescriptor): [N, 2, B, I_TP] checkpoint.
        block_idx (int): Current block index.
        expert_idx (nl.NkiTensor, optional): Expert index (dynamic). Unused.
        B (int): Block size.
        H (int): Hidden dimension.
        I_TP (int): Intermediate dimension.
        E (int): Number of experts.
        shard_id (int): LNC shard ID.
        num_shards (int): Number of LNC shards.
        blocking (MatmulMxfp8KernelConfig): Blocking parameters for this phase.
        config (MXFP8MOEBwdConfig): Kernel configuration.
        sbm (SbufManager): SBUF memory manager.
        block_token_pos_to_id_full (nl.NkiTensor, optional): [TILE_M=128, NUM_B_TILES] SBUF
            int32 tensor of global token indices for this block. Routed blocks build the
            EA gather/scatter offsets from it; None for dense blocks.
        expert_affinities_masked (nl.NkiTensor, optional): [T*E, 1] global affinities. Phase 1
            (AFFINITY_ON_I) gathers a per-token EA scalar per b_tile and uses it
            to (a) pre-scale scaled_intermediate and (b) post-scale
            d_intermediate before SwiGLU bwd. None in MLP mode.
        expert_affinities_masked_grad (nl.NkiTensor, optional): [T*E, 1] global EA grad output.
            Phase 1 accumulates dEA[t] = sum_i(d_intermediate[t,i] * intermediate_tile[t,i])
            per b_tile and scatters it (after sendrecv across LNC shards under
            SHARD_ON_FREE). None in MLP mode.
        expert_idx_broadcast (nl.NkiTensor, optional): [TILE_M, N] SBUF int32 tensor with the
            expert ID for each block broadcast across all 128 partitions. Sliced
            per block to feed _generate_dynamic_offsets. None for dense blocks.
        scaled_intermediate_checkpoint_T_td (TensorDescriptor, optional): A forward-saved
            post-EA scaled intermediate (gate_act * up * EA). When given, Phase 1 skips
            computing and storing scaled_intermediate. Phase 4 does not read the
            checkpoint yet, so callers must pass None (the wrapper rejects it).
        down_proj_bias (nl.NkiTensor, optional): [E, H] forward down bias. The forward
            scales it by the affinity, so dEA[t] also gets dY[t] . b[expert].
        output_grad_m_offset (int): Row offset into output_grad_td for this block.
            Dense execution keeps the full tensor descriptor and addresses each
            block explicitly so PE-loader access patterns preserve the HBM base.
        block_stride (int): Rows between dense blocks in the [T, 1] affinity
            tensors. A shortened last block computes ``B`` rows of a
            ``block_stride``-row slot.
        block_scalar_offset (nl.NkiTensor, optional): (1, 1) runtime index of a
            runtime-indexed block. Dense blocks add it as a scalar_offset on block-major
            views for their affinity loads and EA-grad stores; None addresses
            ``block_idx`` statically.
        block_tag (str, optional): Name fragment that makes this block's buffer names unique.
        store_d_gate_up_transpose (bool): Produce d_gate_up_T for an F-by-K Phase 3 load.

    Returns:
        tuple:
            - d_gate_up (nl.NkiTensor): [B, 2, I_TP] shared_hbm
              with d_gate at [:, 0, :] and d_up at [:, 1, :]. Phase 2 LHS.
            - scaled_intermediate (nl.NkiTensor or None): [B, I_TP] shared_hbm
              holding gate_act * up * EA (= the scaled intermediate, AFFINITY_ON_I).
              Phase 4 LHS source. None when the caller passed
              scaled_intermediate_checkpoint_T_td.
            - d_gate_up_T (nl.NkiTensor or None): [2*I_TP, B] shared_hbm with
              the transposed d_gate||d_up for an F-by-K Phase 3 load. None when
              Phase 3 loads d_gate_up as K-by-F (store_d_gate_up_transpose=False).
            - down_weightq_td (TensorDescriptor or None): Quantized down weight
              for reuse by later dense blocks; None unless cache_weight.

    NOTE: An F-by-K Phase 3 load needs the transposed d_gate_up:
      - Phase 2 contracts over 2*I_TP (I_TP per term for split weights), so its LHS
        must have I_TP at data.shape[1] — d_gate_up[B, 2, I_TP] (or [B, 2*I_TP]) has B
        at dim 0 and works.
      - Phase 3 contracts over B, so its F-by-K d_gate_up operand (the RHS, N=2*I_TP)
        must have B at data.shape[1] — that's d_gate_up_T[2*I_TP, B].
    A K-by-F Phase 3 load (dense or 1x32 with PE swizzle) instead describes
    d_gate_up[B, 2*I_TP] as K-by-F, so the generic loader reads it in place and the
    transposed HBM copy is skipped.
    """
    psum_copy_in_schedule, lhs_loader_schedule, rhs_loader_schedule = _make_feature_schedules(config.phase1_config)

    tag = block_tag
    # Allocate per-block HBM outputs. Names follow the BF16 BWD kernel
    # convention so the scheduler can identify them per block.
    d_gate_up = sbm.alloc(
        (B, 2, I_TP),
        dtype=config.compute_dtype,
        buffer=nl.shared_hbm,
        name=f"d_gate_up_shared_block_{tag}",
    )
    """
    gate_act * up * EA (the scaled intermediate, Phase 4 LHS). Skipped when
    the caller passes a forward-saved scaled_intermediate checkpoint, which holds
    the same value (Phase 4 does not read it yet; see the docstring).
    """
    skip_scaled_intermediate_compute = scaled_intermediate_checkpoint_T_td != None
    if skip_scaled_intermediate_compute:
        scaled_intermediate = None
    else:
        scaled_intermediate = sbm.alloc(
            (B, I_TP),
            dtype=config.compute_dtype,
            buffer=nl.shared_hbm,
            name=f"scaled_intermediate_shared_block_{tag}",
        )
    if store_d_gate_up_transpose:
        d_gate_up_T = sbm.alloc(
            (2 * I_TP, B),
            dtype=config.compute_dtype,
            buffer=nl.shared_hbm,
            name=f"d_gate_up_T_shared_block_{tag}",
        )
    else:
        d_gate_up_T = None

    TILES_IN_BLOCK_M = blocking.TILES_IN_BLOCK_M
    TILES_IN_BLOCK_N = blocking.TILES_IN_BLOCK_N
    TILES_IN_BLOCK_K = blocking.TILES_IN_BLOCK_K
    """
    SHARD_ON_FREE: split I_TP across LNC cores. Each core processes only its
    half of the I_TP free dim — matmul, SwiGLU bwd, and HBM stores all use
    I_TP_SHARD_OFFSET to map per-shard local indices to global I_TP positions.
    Down weight load uses rhs_n_offset; HBM writes (d_gate_up, scaled_intermediate,
    d_gate_up_T) and checkpoint reads add the offset directly to i_off.
    """
    split_rows = _phase1_splits_block_rows(
        execution_mode=config.execution_mode, quant_scheme=config.quant_scheme, num_shards=num_shards, rows=B, I_TP=I_TP
    )
    if split_rows:
        # See _phase1_splits_block_rows: this core's B-tiles over the whole I_TP.
        I_TP_PER_SHARD = I_TP
        I_TP_SHARD_OFFSET = 0
    else:
        I_TP_PER_SHARD = I_TP // num_shards
        I_TP_SHARD_OFFSET = I_TP_PER_SHARD * shard_id
    rhs_n_offset = 0 if cache_weight and down_weight_td.is_quantized else I_TP_SHARD_OFFSET

    # Tile shapes are normalized on the phase config at the kernel boundary.
    # Phase 1: d_intermediate = output_grad[B,H] @ W_down[I,H].T
    #   -> M=B, K=H, N=I_TP_PER_SHARD.
    tile_m = blocking.tile_m
    tile_n = blocking.tile_n
    tile_k = blocking.tile_k
    tiles = build_tile_sizes(tile_m=tile_m, l_tile_k=tile_k, tile_n=tile_n)

    NUM_B_TILES = div_ceil(B, tile_m)
    NUM_I_TILES = div_ceil(I_TP_PER_SHARD, tile_n)
    TILES_IN_LOAD_M = blocking.TILES_IN_LOAD_M
    TILES_IN_LOAD_N = blocking.TILES_IN_LOAD_N
    if split_rows:
        b_tile_start, num_local_b_tiles = _phase1_b_tile_range(NUM_B_TILES, num_shards, shard_id)
        # A config sized for whole-block rows (or I_TP halves) would spill into the peer's
        # rows, or reload the LHS once per N block: one M block of this core's tiles, one
        # N block over I_TP.
        TILES_IN_BLOCK_M = min(TILES_IN_BLOCK_M, num_local_b_tiles)
        TILES_IN_BLOCK_N = max(TILES_IN_BLOCK_N, NUM_I_TILES)
        TILES_IN_LOAD_M = math.gcd(TILES_IN_LOAD_M, TILES_IN_BLOCK_M)
        TILES_IN_LOAD_N = math.gcd(TILES_IN_LOAD_N, TILES_IN_BLOCK_N)
    else:
        b_tile_start, num_local_b_tiles = 0, NUM_B_TILES
    BLOCK_N = TILES_IN_BLOCK_N * tile_n
    NUM_K_TILES = div_ceil(H, tile_k)
    NUM_M_BLOCKS = div_ceil(num_local_b_tiles, TILES_IN_BLOCK_M)
    NUM_N_BLOCKS = div_ceil(NUM_I_TILES, TILES_IN_BLOCK_N)
    NUM_K_BLOCKS = div_ceil(NUM_K_TILES, TILES_IN_BLOCK_K)

    lhs_load_tile_shape = _compute_load_tile_shape(output_grad_td, tiles, tile_m)
    rhs_load_tile_shape = _compute_load_tile_shape(down_weight_td, tiles, tile_n)
    bd = _build_matmul_params(
        TILES_IN_BLOCK_M,
        TILES_IN_BLOCK_N,
        TILES_IN_BLOCK_K,
        lhs_load_tile_shape=lhs_load_tile_shape,
        rhs_load_tile_shape=rhs_load_tile_shape,
        tiles=tiles,
    )

    # Spill/reload buffers. Weight storage can outlive this phase and become
    # the primary descriptor for later dense blocks.
    output_gradq_td = None
    down_weightq_td = None
    spill_reload = config.phase1_config.spill_reload
    if spill_reload or cache_weight:
        data_buffer = nl.private_hbm if config.phase1_config.run_with_lnc2 else nl.hbm
        if spill_reload and not output_grad_td.is_quantized and NUM_N_BLOCKS > 1:
            output_gradq_td = _allocate_spill_buffer(
                num_k_blocks=NUM_K_BLOCKS,
                num_f_blocks=NUM_M_BLOCKS,
                block_f_logical=bd.BLOCK_M_LOGICAL,
                tiles_in_block_k=TILES_IN_BLOCK_K,
                data_buffer=data_buffer,
                quant_scheme=config.phase1_config.quant_scheme,
            )
        if not down_weight_td.is_quantized and (NUM_M_BLOCKS > 1 or cache_weight):
            down_weightq_td = _allocate_spill_buffer(
                num_k_blocks=NUM_K_BLOCKS,
                num_f_blocks=NUM_N_BLOCKS,
                block_f_logical=bd.BLOCK_N_LOGICAL,
                tiles_in_block_k=TILES_IN_BLOCK_K,
                data_buffer=data_buffer,
                quant_scheme=config.phase1_config.quant_scheme,
            )

    sbuf_step_p = TILES_IN_BLOCK_M * BLOCK_N

    # output_grad_td is block-local [B, H] (gathered or staged by the caller, which
    # handles OOB tokens), or the full [T, H] tensor addressed by output_grad_m_offset.

    """
    ------------------------------------------------------------------------
    AFFINITY_ON_I — EA pre-load and grad accumulator setup.
    ------------------------------------------------------------------------
    Pre-load one EA scalar per token of the block:
      - ea_offsets_all[b_tile]: [TILE_M, 1] int32 token-major flat addresses
        (token_id * E + expert_idx) for the b_tile, used as vector_offset for
        both the EA gather and the EA-grad scatter.
      - ea_tiles_all[:, b_tile]: [TILE_M] fp32 EA values for the b_tile,
        consumed by the per-tile pre-scale and post-scale steps.
    Per-b_tile fp32 EA-grad accumulators are zeroed; each accumulates
      dEA[t] = sum_i (d_intermediate[t,i] * intermediate_tile[t,i])
    over all (n_block, tile_n) iterations of the matmul loop, then is
    combined across LNC shards and scattered after the loop.
    """
    is_affinity_i = config.affinity_option == AffinityOption.AFFINITY_ON_I and not (
        config.execution_mode == ExecutionMode.MLP
    )

    if is_affinity_i:
        if not config.execution_mode.is_dense:
            ea_expert_idx_tensor = expert_idx_broadcast[0:tile_m, block_idx : block_idx + 1]
        ea_tiles_all = sbm.alloc_stack(
            (tile_m, NUM_B_TILES),
            dtype=nl.float32,
            name=f"ea_tiles_all_{tag}",
            align=SBUF_QUADRANT_SIZE,
        )
        ea_offsets_all = []
        ea_grad_accum_list = []
        ea_grad_reduced_list = []
        for b_tile in range(NUM_B_TILES):
            if not b_tile_start <= b_tile < b_tile_start + num_local_b_tiles:
                # The peer core's B-tile under the Phase 1 row split.
                ea_offsets_all.append(None)
                ea_grad_accum_list.append(None)
                ea_grad_reduced_list.append(None)
                continue
            ea_dst = sbm.alloc_stack(
                (tile_m, 1),
                dtype=nl.float32,
                name=f"ea_load_{tag}_{b_tile}",
                align=SBUF_QUADRANT_SIZE,
            )
            if config.execution_mode.is_dense:
                # E == 1, so [T, 1] reshapes to one row per block and the runtime block
                # index rides dim 0.
                ea_blocks = expert_affinities_masked.reshape(
                    (expert_affinities_masked.shape[0] // block_stride, block_stride)
                )
                nisa.dma_copy(
                    dst=ea_dst,
                    src=ea_blocks.ap(
                        pattern=[[1, tile_m], [1, 1]],
                        offset=block_idx * block_stride + b_tile * tile_m,
                        scalar_offset=block_scalar_offset,
                        indirect_dim=0,
                    ),
                    dge_mode=_block_dge(block_scalar_offset),
                )
            else:
                token_off = sbm.alloc_stack(
                    (tile_m, 1),
                    dtype=nl.int32,
                    name=f"ea_off_{tag}_{b_tile}",
                    align=SBUF_QUADRANT_SIZE,
                )
                addr_tmp = sbm.alloc_stack(
                    (tile_m, 1),
                    dtype=nl.int32,
                    name=f"ea_addr_{tag}_{b_tile}",
                    align=SBUF_QUADRANT_SIZE,
                )
                _generate_dynamic_offsets(
                    block_token_pos_to_id=block_token_pos_to_id_full,
                    expert_idx_tensor=ea_expert_idx_tensor,
                    token_indices_offset=token_off,
                    addr=addr_tmp,
                    b_tile_idx=b_tile,
                    skip_dma=config.skip_dma,
                    E=E,
                )
                ea_offsets_all.append(token_off)
                if config.skip_dma.skip_token:
                    nisa.memset(ea_dst, value=0.0)
                nisa.dma_copy(
                    dst=ea_dst,
                    src=expert_affinities_masked.ap(
                        pattern=[[expert_affinities_masked.shape[1], tile_m], [1, 1]],
                        offset=0,
                        vector_offset=token_off,
                        indirect_dim=0,
                    ),
                    oob_mode=nisa.oob_mode.skip if config.skip_dma.skip_token else nisa.oob_mode.error,
                )
            nisa.tensor_copy(dst=ea_tiles_all[:, b_tile], src=ea_dst)

            acc = sbm.alloc_stack(
                (tile_m, 1),
                dtype=nl.float32,
                name=f"ea_grad_acc_{tag}_{b_tile}",
                align=SBUF_QUADRANT_SIZE,
            )
            nisa.memset(acc, value=0.0)
            ea_grad_accum_list.append(acc)
            ea_grad_reduced_list.append(
                sbm.alloc_stack(
                    (tile_m, 1),
                    dtype=config.compute_dtype,
                    name=f"ea_gr_{tag}_{b_tile}",
                    align=SBUF_QUADRANT_SIZE,
                )
            )

    for m_block_idx in nl.sequential_range(NUM_M_BLOCKS):
        m_block_start = m_block_idx * TILES_IN_BLOCK_M

        for n_block_idx in range(NUM_N_BLOCKS):
            n_block_start = n_block_idx * TILES_IN_BLOCK_N

            acc_sbuf = sbm.alloc_stack(shape=(tile_m, TILES_IN_BLOCK_M * BLOCK_N), dtype=nl.float32, buffer=nl.sbuf)
            acc_td = TensorDescriptor(data=acc_sbuf)

            for k_block_idx in nl.sequential_range(NUM_K_BLOCKS):
                generic_matmul_mxfp8_api(
                    psum_copy_in_schedule=psum_copy_in_schedule,
                    lhs_strided_copy_swizzle_1x32_schedule=lhs_loader_schedule,
                    rhs_strided_copy_swizzle_1x32_schedule=rhs_loader_schedule,
                    lhs_hbm_td=output_grad_td,
                    rhs_hbm_td=down_weight_td,
                    bd=bd,
                    output_td=acc_td,
                    block_idx_m=(m_block_idx, m_block_idx + 1),
                    block_idx_n=(n_block_idx, n_block_idx + 1),
                    block_idx_k=(k_block_idx, k_block_idx + 1),
                    lhs_m_offset=output_grad_m_offset + b_tile_start * tile_m,
                    rhs_n_offset=rhs_n_offset,
                    TILES_IN_LOAD_M=TILES_IN_LOAD_M,
                    TILES_IN_LOAD_N=TILES_IN_LOAD_N,
                    TILES_IN_LOAD_K=blocking.TILES_IN_LOAD_K,
                    lhs_matmul_tile_shape_physical=tiles['lhs_matmul_tile_physical'],
                    rhs_matmul_tile_shape_physical=tiles['rhs_matmul_tile_physical'],
                    lhs_load_tile_shape=lhs_load_tile_shape,
                    rhs_load_tile_shape=rhs_load_tile_shape,
                    lhs_quantize_tile_shape=tiles['lhs_quantize_tile'],
                    rhs_quantize_tile_shape=tiles['rhs_quantize_tile'],
                    initialize_accumulator=(k_block_idx == 0),
                    spill_reload=spill_reload,
                    lhsq_td=output_gradq_td,
                    rhsq_td=down_weightq_td,
                    use_scale_packing=config.phase1_config.enable_scale_packing,
                )

            # SwiGLU backward: compute d_gate and d_up from matmul result
            m_tiles_in_block = _valid_tiles_in_block(num_local_b_tiles, m_block_idx, TILES_IN_BLOCK_M)
            n_tiles_in_block = _valid_tiles_in_block(NUM_I_TILES, n_block_idx, TILES_IN_BLOCK_N)
            for tile_m_idx in nl.affine_range(m_tiles_in_block):
                m_idx = b_tile_start + m_block_start + tile_m_idx
                row_offset = m_idx * tile_m  # offset within the block
                actual_m = min(tile_m, B - row_offset)

                postprocess_width = (
                    min(BLOCK_N, _MLP_POSTPROCESS_MAX_WIDTH) if config.execution_mode == ExecutionMode.MLP else tile_n
                )
                postprocess_span = min(n_tiles_in_block * tile_n, I_TP_PER_SHARD - n_block_start * tile_n)
                num_postprocess_tiles = div_ceil(postprocess_span, postprocess_width)
                for postprocess_idx in nl.affine_range(num_postprocess_tiles):
                    n_offset = postprocess_idx * postprocess_width
                    shard_n_start = n_block_start * tile_n + n_offset
                    actual_n = min(postprocess_width, postprocess_span - n_offset)
                    i_off = I_TP_SHARD_OFFSET + shard_n_start

                    """
                    Load token-major [B, I_TP] checkpointed activations for this tile.

                    NOTE: Assumption is that if clamping is used, then the saved gate/up activations have
                    already been clamped and hence the clamping of the projections is not done here.
                    This is a specific scenario used by GPT-OSS.
                    """
                    gate_pre_checkpoint = sbm.alloc_stack(
                        shape=(actual_m, actual_n), dtype=config.compute_dtype, buffer=nl.sbuf
                    )
                    up_checkpoint = sbm.alloc_stack(
                        shape=(actual_m, actual_n), dtype=config.compute_dtype, buffer=nl.sbuf
                    )

                    gate_up_proj_act_checkpoint = gate_up_proj_act_checkpoint_td.data
                    # Statically addressed: the hardware DGE keeps their descriptors off GpSimd.
                    ckpt_dge = {} if in_dynamic_block_loop() else {"dge_mode": nisa.dge_mode.hwdge}
                    nisa.dma_copy(
                        dst=gate_pre_checkpoint,
                        src=gate_up_proj_act_checkpoint[
                            block_idx,
                            0,
                            row_offset : row_offset + actual_m,
                            i_off : i_off + actual_n,
                        ],
                        **ckpt_dge,
                    )
                    nisa.dma_copy(
                        dst=up_checkpoint,
                        src=gate_up_proj_act_checkpoint[
                            block_idx,
                            1,
                            row_offset : row_offset + actual_m,
                            i_off : i_off + actual_n,
                        ],
                        **ckpt_dge,
                    )

                    # Compute gate_act = act(gate_pre) and silu_dx = act'(gate_pre)
                    silu_dx = sbm.alloc_stack(shape=(actual_m, actual_n), dtype=config.compute_dtype, buffer=nl.sbuf)
                    apply_activation_dx(silu_dx, gate_pre_checkpoint, config.activation_type)

                    gate_act = sbm.alloc_stack(shape=(actual_m, actual_n), dtype=config.compute_dtype, buffer=nl.sbuf)
                    apply_activation(gate_act, gate_pre_checkpoint, config.activation_type)

                    # d_gate_act = silu_dx * up
                    d_gate_act = sbm.alloc_stack(shape=(actual_m, actual_n), dtype=config.compute_dtype, buffer=nl.sbuf)
                    nisa.tensor_tensor(
                        dst=d_gate_act, data1=silu_dx, data2=up_checkpoint, op=nl.multiply, engine=nisa.vector_engine
                    )

                    """
                    Read matmul result from accumulator. Under AFFINITY_ON_I the
                    EA grad uses the *unscaled* d_intermediate, so we compute
                    EA grad first, then post-scale the accumulator before
                    deriving d_gate / d_up.
                    """
                    sbuf_offset = tile_m_idx * BLOCK_N + n_offset
                    acc_tile = acc_sbuf.ap(pattern=[[sbuf_step_p, actual_m], [1, actual_n]], offset=sbuf_offset)

                    # Compute the pre-EA intermediate: gate_act * up.
                    # This unscaled value feeds the EA-grad reduction below.
                    intermediate_tile = sbm.alloc_stack(
                        shape=(actual_m, actual_n), dtype=config.compute_dtype, buffer=nl.sbuf
                    )
                    nisa.tensor_tensor(
                        dst=intermediate_tile,
                        data1=gate_act,
                        data2=up_checkpoint,
                        op=nl.multiply,
                    )
                    scaled_intermediate_tile = intermediate_tile

                    if is_affinity_i:
                        global_b_tile_idx = m_idx  # m_idx is already the per-block tile index
                        ea_scalar = ea_tiles_all[:, global_b_tile_idx]

                        """
                        EA grad: dEA[t] += sum_i (d_intermediate[t,i] * intermediate_tile[t,i]).
                        Uses the *unscaled* intermediate (pre-EA) — that's the
                        mathematically correct partner for the d_intermediate sum.
                        """
                        ea_product = sbm.alloc_stack(shape=(actual_m, actual_n), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_tensor(
                            dst=ea_product,
                            data1=acc_tile,
                            data2=intermediate_tile,
                            op=nl.multiply,
                        )
                        ea_reduce = sbm.alloc_stack(shape=(actual_m, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_reduce(
                            dst=ea_reduce,
                            op=nl.add,
                            data=ea_product,
                            axis=1,
                        )
                        nisa.tensor_tensor(
                            dst=ea_grad_accum_list[global_b_tile_idx],
                            op=nl.add,
                            data1=ea_grad_accum_list[global_b_tile_idx],
                            data2=ea_reduce,
                        )

                        """
                        Build scaled_intermediate_tile = intermediate_tile * EA
                        (the post-EA value, Phase 4 LHS). Skipped when the
                        caller forward-saved scaled_intermediate — we won't
                        store it below, so the scaling is wasted.
                        """
                        if not skip_scaled_intermediate_compute:
                            scaled_intermediate_tile = sbm.alloc_stack(
                                shape=(actual_m, actual_n), dtype=config.compute_dtype, buffer=nl.sbuf
                            )
                            nisa.tensor_scalar(
                                dst=scaled_intermediate_tile,
                                data=intermediate_tile,
                                op0=nl.multiply,
                                operand0=ea_scalar,
                            )

                        """
                        Post-scale d_intermediate (acc_tile) by EA. In-place
                        write back into the matmul accumulator slice — this
                        is the AFFINITY_ON_I post-scale on d_intermediate
                        before SwiGLU bwd reads acc_tile.
                        """
                        nisa.tensor_scalar(
                            dst=acc_tile,
                            data=acc_tile,
                            op0=nl.multiply,
                            operand0=ea_scalar,
                        )

                    # Clamp mask buffers for the non-linear (gate) and linear (up) gradient
                    # clamps. Never read: apply_gradient_clamp allocates its own masks.
                    if (
                        clamp_limits.non_linear_clamp_upper_limit != None
                        or clamp_limits.non_linear_clamp_lower_limit != None
                    ):
                        clamp_upper_mask = sbm.alloc_stack(
                            shape=(actual_m, actual_n), dtype=config.compute_dtype, align=SBUF_QUADRANT_SIZE
                        )
                        clamp_lower_mask = sbm.alloc_stack(
                            shape=(actual_m, actual_n), dtype=config.compute_dtype, align=SBUF_QUADRANT_SIZE
                        )
                        clamp_mask = sbm.alloc_stack(
                            shape=(actual_m, actual_n), dtype=config.compute_dtype, align=SBUF_QUADRANT_SIZE
                        )

                    if clamp_limits.linear_clamp_upper_limit != None or clamp_limits.linear_clamp_lower_limit != None:
                        linear_clamp_upper_mask = sbm.alloc_stack(
                            shape=(actual_m, actual_n), dtype=config.compute_dtype, align=SBUF_QUADRANT_SIZE
                        )
                        linear_clamp_lower_mask = sbm.alloc_stack(
                            shape=(actual_m, actual_n), dtype=config.compute_dtype, align=SBUF_QUADRANT_SIZE
                        )
                        linear_clamp_mask = sbm.alloc_stack(
                            shape=(actual_m, actual_n), dtype=config.compute_dtype, align=SBUF_QUADRANT_SIZE
                        )

                    # d_gate = d_intermediate * d_gate_act
                    d_gate = sbm.alloc_stack(shape=(actual_m, actual_n), dtype=config.compute_dtype, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=d_gate, data1=acc_tile, data2=d_gate_act, op=nl.multiply)

                    # Apply gradient clamping for non-linear activation backward pass
                    apply_gradient_clamp(
                        gradient=d_gate,
                        activation=gate_pre_checkpoint,
                        upper_limit=clamp_limits.non_linear_clamp_upper_limit,
                        lower_limit=clamp_limits.non_linear_clamp_lower_limit,
                        dtype=nl.bfloat16,
                    )

                    # d_up = d_intermediate * gate_act
                    d_up = sbm.alloc_stack(shape=(actual_m, actual_n), dtype=config.compute_dtype, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=d_up, data1=acc_tile, data2=gate_act, op=nl.multiply)

                    # Apply gradient clamping for linear activation (up) backward pass
                    apply_gradient_clamp(
                        gradient=d_up,
                        activation=up_checkpoint,
                        upper_limit=clamp_limits.linear_clamp_upper_limit,
                        lower_limit=clamp_limits.linear_clamp_lower_limit,
                        dtype=nl.bfloat16,
                    )

                    # Store d_gate and d_up into the consolidated [B, 2, I_TP]
                    # HBM tensor (Phase 2 LHS).
                    nisa.dma_copy(
                        dst=d_gate_up[row_offset : row_offset + actual_m, 0, i_off : i_off + actual_n],
                        src=d_gate,
                    )
                    nisa.dma_copy(
                        dst=d_gate_up[row_offset : row_offset + actual_m, 1, i_off : i_off + actual_n],
                        src=d_up,
                    )

                    """
                    Store scaled_intermediate_tile to scaled_intermediate[B, I_TP]
                    — Phase 4's dW_down LHS. Skipped when scaled_intermediate
                    was forward-saved (see signature).
                    """
                    if not skip_scaled_intermediate_compute:
                        nisa.dma_copy(
                            dst=scaled_intermediate[row_offset : row_offset + actual_m, i_off : i_off + actual_n],
                            src=scaled_intermediate_tile,
                        )

                    if store_d_gate_up_transpose:
                        """
                        Transpose d_gate and d_up into scratch for routed wrapX Phase 3.
                        Otherwise Phase 3 consumes d_gate_up directly as K-by-F.
                        """
                        _transpose_tile_to_scratch(
                            src_sbuf=d_gate,
                            dst_scratch=d_gate_up_T,
                            s_offset=row_offset,
                            dst_row_offset=i_off,
                            I=I_TP,
                            B=B,
                            dtype=config.compute_dtype,
                            sbm=sbm,
                        )
                        _transpose_tile_to_scratch(
                            src_sbuf=d_up,
                            dst_scratch=d_gate_up_T,
                            s_offset=row_offset,
                            dst_row_offset=I_TP + i_off,
                            I=I_TP,
                            B=B,
                            dtype=config.compute_dtype,
                            sbm=sbm,
                        )

    """
    ------------------------------------------------------------------------
    AFFINITY_ON_I — combine EA grad across LNC shards and scatter to HBM.
    Under SHARD_ON_FREE each shard holds a partial sum over its half of I_TP;
    sendrecv with the peer adds the two halves to recover the full
        dEA[t] = sum_i (d_intermediate[t,i] * intermediate_tile[t,i])
    before scattering one EA grad per (token, expert) pair.
    ------------------------------------------------------------------------
    """
    if is_affinity_i and down_proj_bias is not None:
        _add_down_bias_affinity_grad(
            output_grad_block=output_grad_td.data,
            down_proj_bias=down_proj_bias,
            ea_grad_accum_list=ea_grad_accum_list,
            expert_idx_broadcast=expert_idx_broadcast,
            block_idx=block_idx,
            B=B,
            H=H,
            tile_m=tile_m,
            shard_id=shard_id,
            num_shards=num_shards,
            skip_dma=config.skip_dma,
            sbm=sbm,
            tag=tag,
            b_tiles=(b_tile_start, num_local_b_tiles) if split_rows else None,
        )

    if is_affinity_i:
        recv_buf_list = []

        # Under the Phase 1 row split each core already holds its tokens' whole sums.
        for b_tile in range(0 if split_rows else NUM_B_TILES):
            recv_buf_list.append(
                sbm.alloc_stack(
                    (tile_m, 1),
                    dtype=nl.float32,
                    name=f"ea_recv_{tag}_{b_tile}",
                    align=SBUF_QUADRANT_SIZE,
                )
            )
            nisa.sendrecv(
                src=ea_grad_accum_list[b_tile],
                dst=recv_buf_list[b_tile],
                send_to_rank=(1 - shard_id),
                recv_from_rank=(1 - shard_id),
                pipe_id=0,
            )
            nisa.tensor_tensor(
                dst=ea_grad_accum_list[b_tile],
                op=nl.add,
                data1=ea_grad_accum_list[b_tile],
                data2=recv_buf_list[b_tile],
            )

        # Each shard scatters its assigned half of the b_tiles, no overlap
        # so there's no WAW hazard. (Shard-on-free splits B-tiles half/half.) With fewer
        # B-tiles than shards, every shard scatters all of them.
        if NUM_B_TILES >= num_shards:
            # An odd tile count gives the first shard the extra tile.
            shard_tile_start, tiles_per_shard = _phase1_b_tile_range(NUM_B_TILES, num_shards, shard_id)
        else:
            tiles_per_shard = NUM_B_TILES
            shard_tile_start = 0

        for b_tile in range(tiles_per_shard):
            tile_idx = shard_tile_start + b_tile
            nisa.tensor_copy(
                dst=ea_grad_reduced_list[tile_idx],
                src=ea_grad_accum_list[tile_idx],
                engine=nisa.scalar_engine,
            )
            if config.execution_mode.is_dense:
                # E == 1, so [T, 1] reshapes to one row per block and the runtime block
                # index rides dim 0.
                ea_grad_blocks = expert_affinities_masked_grad.reshape(
                    (expert_affinities_masked_grad.shape[0] // block_stride, block_stride)
                )
                nisa.dma_copy(
                    dst=ea_grad_blocks.ap(
                        pattern=[[1, tile_m], [1, 1]],
                        offset=block_idx * block_stride + tile_idx * tile_m,
                        scalar_offset=block_scalar_offset,
                        indirect_dim=0,
                    ),
                    src=ea_grad_reduced_list[tile_idx],
                    dge_mode=_block_dge(block_scalar_offset),
                )
            else:
                nisa.dma_copy(
                    dst=expert_affinities_masked_grad.ap(
                        pattern=[[1, tile_m], [1, 1]],
                        offset=0,
                        vector_offset=ea_offsets_all[tile_idx],
                        indirect_dim=0,
                    ),
                    src=ea_grad_reduced_list[tile_idx],
                    oob_mode=nisa.oob_mode.skip if config.skip_dma.skip_token else nisa.oob_mode.error,
                )

    # Make per-shard writes visible to the other LNC core before any consumer
    # phase reads these tensors.
    # Routed blocks run back to back on GpSimd's queue (token gathers and scatters), so a
    # barrier waiting there would hold the next block's gathers; the Sync engine waits instead.
    barrier_engine = {} if config.execution_mode.is_dense else {"engine": nisa.engine.sync}
    nisa.core_barrier(d_gate_up, (0, 1), **barrier_engine)
    if not skip_scaled_intermediate_compute:
        nisa.core_barrier(scaled_intermediate, (0, 1), **barrier_engine)
    if store_d_gate_up_transpose:
        nisa.core_barrier(d_gate_up_T, (0, 1), **barrier_engine)

    if cache_weight and down_weight_td.is_quantized:
        down_weightq_td = down_weight_td
    return d_gate_up, scaled_intermediate, d_gate_up_T, down_weightq_td if cache_weight else None


def _transpose_tile_to_scratch(
    src_sbuf: nl.NkiTensor,
    dst_scratch: nl.NkiTensor,
    s_offset: int,
    dst_row_offset: int,
    I: int,
    B: int,
    dtype: Any,
    sbm: SbufManager,
):
    """Transpose an [actual_m, actual_n] SBUF tile and store to scratch in transposed layout.

    Transposes src_sbuf[actual_m, actual_n] → dst_scratch[dst_row_offset:, s_offset:] as [actual_n, actual_m].

    Args:
        src_sbuf (nl.NkiTensor): [actual_m, actual_n] source tile in SBUF.
        dst_scratch (nl.NkiTensor): [2*I, B] transposed scratch in HBM.
        s_offset (int): Column offset in scratch (maps to sequence position).
        dst_row_offset (int): Row offset in scratch for this tile.
        I (int): Intermediate dimension. Unused.
        B (int): Block size (column count of scratch). Unused.
        dtype: Data type of the transposed tile.
        sbm (SbufManager): SBUF memory manager.
    """
    actual_m = src_sbuf.shape[0]
    actual_n = src_sbuf.shape[1]
    NUM_SUB = div_ceil(actual_n, actual_m)
    for subtile_idx in range(NUM_SUB):
        sub_off = subtile_idx * actual_m
        sub_width = min(actual_m, actual_n - sub_off)
        # Transpose on PE (PSUM dst routes to PE; SBUF dst routes to DVE
        # which caps at 32x32). Tiles up to 128x128 use PE.
        tile_t_psum = nl.ndarray((sub_width, actual_m), dtype=dtype, buffer=nl.psum)
        nisa.nc_transpose(dst=tile_t_psum, data=src_sbuf[:, sub_off : sub_off + sub_width])
        # PSUM -> SBUF before DMA (HBM cannot read directly from PSUM)
        tile_t = sbm.alloc_stack(shape=(sub_width, actual_m), dtype=dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=tile_t, src=tile_t_psum, engine=nisa.scalar_engine)
        nisa.dma_copy(
            dst=dst_scratch[
                dst_row_offset + sub_off : dst_row_offset + sub_off + sub_width, s_offset : s_offset + actual_m
            ],
            src=tile_t,
        )


def _block_dge(block_scalar_offset: Optional[nl.NkiTensor]):
    """DGE mode for a per-block DMA.

    A runtime offset must be a descriptor-generated DMA, and inside a dynamic loop the
    backend accepts only SWDGE for these patterns -- HWDGE aborts the dynamic queues.
    Without a runtime offset the DMA stays a plain static copy.
    """
    return nisa.dge_mode.swdge if block_scalar_offset is not None else nisa.dge_mode.none


# Phase 2: Hidden States Gradient (with scatter via token indices)


def _compute_phase2_hidden_states_grad_mxfp8(
    d_gate_up_td: TensorDescriptor,
    gate_up_weight_td: Any,
    hidden_states_grad: nl.NkiTensor,
    block_token_pos_to_id_full: Optional[nl.NkiTensor],
    B: int,
    H: int,
    I_TP: int,
    shard_id: int,
    num_shards: int,
    blocking: MatmulMxfp8KernelConfig,
    config: MXFP8MOEBwdConfig,
    sbm: SbufManager,
    block_token_offset: int,
    block_stride: int,
    cache_weight: bool = False,
    block_scalar_offset: Optional[nl.NkiTensor] = None,
):
    """Phase 2: Compute hidden states gradient and write it to the output.

    Computes: partial_hidden_grad = d_gate_up[B, 2*I_TP] @ W[E*H, 2*I_TP].T → [B, H_shard]
    with the block's expert slice W[e] = [H, 2*I_TP].
    This is equivalent to d_gate @ W_gate.T + d_up @ W_up.T in a single matmul
    because [d_gate|d_up] @ [W_gate|W_up].T = d_gate @ W_gate.T + d_up @ W_up.T.
    Unquantized forward-natural weights [E*I_TP, 2*H] hold W_gate and W_up side by side on
    the free axis instead, so the two terms run as K=I_TP matmuls into one
    accumulator. The routed path scatters to hidden_states_grad[token_ids, H_shard],
    adding into it when accumulate_hidden_states_grad is set.
    The single-expert dense path writes directly to its contiguous block slice.

    Args:
        d_gate_up_td (TensorDescriptor): [B, 2*I_TP], Combined gate/up gradient (block-local).
        gate_up_weight_td (TensorDescriptor or tuple): Full gate/up weight; a routed block's
            expert offset is set on the descriptor (_set_expert_offset_on_td).
            Backward-natural BF16 [E*H, 2*I_TP], forward-natural 1x32 BF16 [E*I_TP, 2*H]
            (K-by-F, split into gate and up K terms), or pre-quantized x4
            [E*2*I_TP/4, H] with scales. A later dense block gets what an earlier one
            cached instead: the quantized weight, or the (gate, up) pair of quantized
            halves of forward-natural weights.
        cache_weight (bool): Keep the quantized gate/up weight for reuse by
            later dense blocks. A quantized input under this policy is local.
        hidden_states_grad (nl.NkiTensor): [T, H], Global output tensor.
        block_token_pos_to_id_full (nl.NkiTensor, optional): [TILE_M, NUM_B_TILES] token
            indices, or None in the dense execution modes (DENSE_MOE, MLP).
        B (int): Block size.
        H (int): Hidden dimension.
        I_TP (int): Intermediate dimension.
        shard_id (int): LNC shard ID.
        num_shards (int): Number of LNC shards.
        blocking (MatmulMxfp8KernelConfig): Phase 2 blocking parameters.
        config (MXFP8MOEBwdConfig): Kernel configuration.
        sbm (SbufManager): SBUF memory manager.
        block_token_offset (int): Dense only: first token row of this block (0 for a
            runtime-indexed block, which block_scalar_offset addresses instead).
        block_stride (int): Rows between dense blocks in hidden_states_grad. A
            shortened last block computes ``B`` rows of a ``block_stride``-row slot.
        block_scalar_offset (nl.NkiTensor, optional): (1, 1) runtime index of a
            runtime-indexed block; dense stores add it as a scalar_offset on the
            block-major view of hidden_states_grad.

    Returns:
        The quantized gate/up weight for later dense blocks when ``cache_weight``: a
        TensorDescriptor, or a (gate, up) tuple of them for split forward-natural
        weights. None otherwise.
    """
    psum_copy_in_schedule, lhs_loader_schedule, rhs_loader_schedule = _make_feature_schedules(config.phase2_config)
    # Dense [T, H] reshapes to one row per block so a runtime block index rides
    # dim 0; a runtime-indexed block passes block_token_offset=0.
    dx_blocks = None
    if config.execution_mode.is_dense:
        dx_blocks = hidden_states_grad.reshape((hidden_states_grad.shape[0] // block_stride, block_stride * H))
    TILES_IN_BLOCK_M = blocking.TILES_IN_BLOCK_M
    TILES_IN_BLOCK_N = blocking.TILES_IN_BLOCK_N
    TILES_IN_BLOCK_K = blocking.TILES_IN_BLOCK_K
    H_PER_SHARD = H // num_shards
    # Each core writes only its H half; _Fp32Accumulators relies on this to cast without a barrier.
    H_SHARD_OFFSET = H_PER_SHARD * shard_id

    # One matmul per K term: the combined K=2*I_TP, or gate then up (K=I_TP each) for
    # forward-natural BF16 weights. Gate reads d_gate_up[:, :I_TP] against W[:, :H] and
    # up reads d_gate_up[:, I_TP:] against W[:, H:]; cached halves are shard-local.
    cached_halves = isinstance(gate_up_weight_td, tuple)
    split_k = cached_halves or (not gate_up_weight_td.is_quantized and not gate_up_weight_td.is_f_by_k)
    if cached_halves:
        rhs_tds, rhs_n_offsets = gate_up_weight_td, (0, 0)
    elif split_k:
        rhs_tds, rhs_n_offsets = (gate_up_weight_td, gate_up_weight_td), (H_SHARD_OFFSET, H + H_SHARD_OFFSET)
    else:
        rhs_n_offset = 0 if cache_weight and gate_up_weight_td.is_quantized else H_SHARD_OFFSET
        rhs_tds, rhs_n_offsets = (gate_up_weight_td,), (rhs_n_offset,)
    lhs_k_offsets = (0, I_TP) if split_k else (0,)
    if split_k:
        d_gate_up_td.effective_k_dim = I_TP

    # Tile shapes are normalized on the phase config at the kernel boundary.
    # Phase 2: hidden_states_grad = d_gate_up[B,2I] @ W_gate_up[H,2I].T -> M=B, K=2*I_TP, N=H_PER_SHARD.
    tile_m = blocking.tile_m
    tile_n = blocking.tile_n
    tile_k = blocking.tile_k
    tiles = build_tile_sizes(tile_m=tile_m, l_tile_k=tile_k, tile_n=tile_n)

    BLOCK_N = TILES_IN_BLOCK_N * tile_n
    NUM_B_TILES = div_ceil(B, tile_m)
    NUM_H_TILES = div_ceil(H_PER_SHARD, tile_n)
    NUM_K_TILES = div_ceil(I_TP if split_k else 2 * I_TP, tile_k)
    NUM_M_BLOCKS = div_ceil(NUM_B_TILES, TILES_IN_BLOCK_M)
    NUM_N_BLOCKS = div_ceil(NUM_H_TILES, TILES_IN_BLOCK_N)
    NUM_K_BLOCKS = div_ceil(NUM_K_TILES, TILES_IN_BLOCK_K)

    lhs_load_tile_shape = _compute_load_tile_shape(d_gate_up_td, tiles, tile_m)
    rhs_load_tile_shape = _compute_load_tile_shape(rhs_tds[0], tiles, tile_n)
    bd = _build_matmul_params(
        TILES_IN_BLOCK_M,
        TILES_IN_BLOCK_N,
        TILES_IN_BLOCK_K,
        rhs_load_tile_shape=rhs_load_tile_shape,
        lhs_load_tile_shape=lhs_load_tile_shape,
        tiles=tiles,
    )

    # Spill/reload buffers. Weight storage can outlive this phase and become
    # the primary descriptor for later dense blocks.
    num_terms = len(rhs_tds)
    d_gate_upq_tds = [None] * num_terms
    gate_up_weightq_tds = [None] * num_terms
    spill_reload = config.phase2_config.spill_reload
    if spill_reload or cache_weight:
        data_buffer = nl.private_hbm if config.phase2_config.run_with_lnc2 else nl.hbm
        if spill_reload and NUM_N_BLOCKS > 1:
            d_gate_upq_tds = [
                _allocate_spill_buffer(
                    num_k_blocks=NUM_K_BLOCKS,
                    num_f_blocks=NUM_M_BLOCKS,
                    block_f_logical=bd.BLOCK_M_LOGICAL,
                    tiles_in_block_k=TILES_IN_BLOCK_K,
                    data_buffer=data_buffer,
                    quant_scheme=config.phase2_config.quant_scheme,
                )
                for _ in range(num_terms)
            ]
        if not rhs_tds[0].is_quantized and (NUM_M_BLOCKS > 1 or cache_weight):
            gate_up_weightq_tds = [
                _allocate_spill_buffer(
                    num_k_blocks=NUM_K_BLOCKS,
                    num_f_blocks=NUM_N_BLOCKS,
                    block_f_logical=bd.BLOCK_N_LOGICAL,
                    tiles_in_block_k=TILES_IN_BLOCK_K,
                    data_buffer=data_buffer,
                    quant_scheme=config.phase2_config.quant_scheme,
                )
                for _ in range(num_terms)
            ]

    for idx_m in range(NUM_M_BLOCKS):
        for idx_n in range(NUM_N_BLOCKS):
            output_sbuf = sbm.alloc_stack(shape=(tile_m, TILES_IN_BLOCK_M, BLOCK_N), dtype=nl.float32, buffer=nl.sbuf)
            output_sbuf_td = TensorDescriptor(data=output_sbuf)

            # d_gate_up[B, 2*I_TP] @ gate_up_weight.T → [B, H], one call per K term.
            for term in range(num_terms):
                generic_matmul_mxfp8_api(
                    psum_copy_in_schedule=psum_copy_in_schedule,
                    lhs_strided_copy_swizzle_1x32_schedule=lhs_loader_schedule,
                    rhs_strided_copy_swizzle_1x32_schedule=rhs_loader_schedule,
                    lhs_hbm_td=d_gate_up_td,
                    rhs_hbm_td=rhs_tds[term],
                    bd=bd,
                    output_td=output_sbuf_td,
                    block_idx_m=(idx_m, idx_m + 1),
                    block_idx_n=(idx_n, idx_n + 1),
                    lhs_m_offset=0,
                    rhs_n_offset=rhs_n_offsets[term],
                    lhs_k_offset=lhs_k_offsets[term],
                    TILES_IN_LOAD_M=blocking.TILES_IN_LOAD_M,
                    TILES_IN_LOAD_N=blocking.TILES_IN_LOAD_N,
                    TILES_IN_LOAD_K=blocking.TILES_IN_LOAD_K,
                    lhs_matmul_tile_shape_physical=tiles['lhs_matmul_tile_physical'],
                    rhs_matmul_tile_shape_physical=tiles['rhs_matmul_tile_physical'],
                    lhs_load_tile_shape=lhs_load_tile_shape,
                    rhs_load_tile_shape=rhs_load_tile_shape,
                    lhs_quantize_tile_shape=tiles['lhs_quantize_tile'],
                    rhs_quantize_tile_shape=tiles['rhs_quantize_tile'],
                    spill_reload=spill_reload,
                    lhsq_td=d_gate_upq_tds[term],
                    rhsq_td=gate_up_weightq_tds[term],
                    use_scale_packing=config.phase2_config.enable_scale_packing,
                    initialize_accumulator=term == 0,
                )

            """
            Scatter result to hidden_states_grad via token indices.
            When accumulate_hidden_states_grad=True, multiple experts contribute
            to the same token's hidden grad (top-K > 1 routing): the DMA engine
            adds this block's contribution into hidden_states_grad[token_id, :]
            in place (dma_compute). When False, we
            overwrite — correct only when each token is touched by exactly one
            block (top-K = 1).
            """
            actual_n = min(BLOCK_N, H_PER_SHARD - idx_n * BLOCK_N)
            sbuf_step = TILES_IN_BLOCK_M * BLOCK_N
            m_tiles_in_block = _valid_tiles_in_block(NUM_B_TILES, idx_m, TILES_IN_BLOCK_M)
            for tile_m_idx in nl.affine_range(m_tiles_in_block):
                b_tile_idx = idx_m * TILES_IN_BLOCK_M + tile_m_idx
                h_col_base = idx_n * BLOCK_N + H_SHARD_OFFSET
                actual_m = min(tile_m, B - b_tile_idx * tile_m)

                sbuf_offset = tile_m_idx * BLOCK_N
                result_tile = sbm.alloc_stack(
                    shape=(actual_m, actual_n), dtype=hidden_states_grad.dtype, buffer=nl.sbuf
                )
                # Copy from the fp32 matmul accumulator in the destination dtype
                nisa.tensor_copy(
                    dst=result_tile,
                    src=output_sbuf.ap(pattern=[[sbuf_step, actual_m], [1, actual_n]], offset=sbuf_offset),
                )

                if config.execution_mode.is_dense:
                    token_start = block_token_offset + b_tile_idx * tile_m
                    nisa.dma_copy(
                        dst=dx_blocks.ap(
                            pattern=[[H, actual_m], [1, actual_n]],
                            offset=token_start * H + h_col_base,
                            scalar_offset=block_scalar_offset,
                            indirect_dim=0,
                        ),
                        src=result_tile,
                        dge_mode=_block_dge(block_scalar_offset),
                    )
                else:
                    # Build the token-index vector for this B-tile (one int32 per partition).
                    token_indices_col = block_token_pos_to_id_full[:, b_tile_idx : b_tile_idx + 1]

                    hidden_grad_ap = hidden_states_grad.ap(
                        pattern=[[H, actual_m], [1, actual_n]],
                        offset=h_col_base,
                        vector_offset=token_indices_col,
                        indirect_dim=0,
                    )
                    hidden_grad_oob = nisa.oob_mode.skip if config.skip_dma.skip_token else nisa.oob_mode.error
                    if config.accumulate_hidden_states_grad:
                        # Read-modify-write in the DMA engine (top-K blocks add into each token row):
                        # one indirect DMA instead of gather + add + scatter.
                        nisa.dma_compute(
                            dst=hidden_grad_ap,
                            srcs=[hidden_grad_ap, result_tile],
                            reduce_op=nl.add,
                            oob_mode=hidden_grad_oob,
                        )
                    else:
                        nisa.dma_copy(dst=hidden_grad_ap, src=result_tile, oob_mode=hidden_grad_oob)

    if not cache_weight:
        return None
    if rhs_tds[0].is_quantized:
        gate_up_weightq_tds = rhs_tds
    return tuple(gate_up_weightq_tds) if split_k else gate_up_weightq_tds[0]


def _accumulate_weight_grad_tile(
    acc_tile: nl.NkiTensor,
    weight_grad_hbm: nl.NkiTensor,
    expert_idx: Optional[nl.NkiTensor],
    row_stride: int,
    base_offset: int,
    sbm: SbufManager,
    accumulate: bool,
    store_hbm: Optional[nl.NkiTensor] = None,
):
    """Write an [actual_m, actual_n] matmul result to a weight gradient.

    The phase 3/4 operand order makes the accumulator's M/N axes match the
    destination HBM row/column axes, so no NC transpose or PSUM staging is needed.
    ``accumulate`` adds the existing gradient in ``weight_grad_hbm`` first. The sum
    goes to ``store_hbm`` (default ``weight_grad_hbm``); a DMA casts it to that dtype.
    """
    actual_m = acc_tile.shape[0]
    actual_n = acc_tile.shape[1]
    store_hbm = weight_grad_hbm if store_hbm is None else store_hbm

    def _tile_ap(tensor: nl.NkiTensor):
        if expert_idx is None:
            return tensor.ap(pattern=[[row_stride, actual_m], [1, actual_n]], offset=base_offset)
        return tensor.ap(
            pattern=[[row_stride, actual_m], [1, actual_n]],
            offset=base_offset,
            scalar_offset=expert_idx,
            indirect_dim=0,
        )

    # A runtime expert offset inside a dynamic loop takes SWDGE, as _block_dge does.
    dge = nisa.dge_mode.swdge if expert_idx is not None and in_dynamic_block_loop() else nisa.dge_mode.hwdge
    if accumulate:
        existing = sbm.alloc_stack((actual_m, actual_n), dtype=weight_grad_hbm.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=existing, src=_tile_ap(weight_grad_hbm), dge_mode=dge)
        nisa.tensor_tensor(dst=acc_tile, op=nl.add, data1=acc_tile, data2=existing)
    if store_hbm.dtype == acc_tile.dtype:
        nisa.dma_copy(dst=_tile_ap(store_hbm), src=acc_tile, dge_mode=dge)
    else:
        # The DMA casts to the output dtype (HWDGE requires matching dtypes).
        nisa.dma_copy(dst=_tile_ap(store_hbm), src=acc_tile)


def _accumulate_weight_grad_block(
    acc_sbuf: nl.NkiTensor,
    sbuf_step: int,
    block_n: int,
    m_tiles: int,
    last_m: int,
    n_cols: int,
    tile_m: int,
    weight_grad_hbm: nl.NkiTensor,
    expert_idx: nl.NkiTensor,
    row_stride: int,
    base_offset: int,
    sbm: SbufManager,
    accumulate: bool,
    on_chip_acc: Optional[tuple] = None,
):
    """:func:`_accumulate_weight_grad_tile` for a whole matmul block of an expert's gradient.

    ``acc_sbuf`` holds ``m_tiles`` M-tiles of ``block_n`` columns per partition (tile t at
    free offset ``t * block_n``); M-tile t, partition p, column c goes to the expert's
    gradient element ``base_offset + (t * tile_m + p) * row_stride + c``. The full
    M-tiles move as one 3-D access pattern and a partial
    last tile (``last_m`` rows) as another, so each load and store is one DMA per block
    instead of one per tile, each with its own expert-offset register load, and the next
    block of the same expert waits on far fewer of them.

    ``on_chip_acc`` is ``(acc, keep, tile_step, offset)``: the expert's persistent FP32
    SBUF sum, whose M-tile t of this block starts at free offset ``offset + t * tile_step``,
    and a [P, 1] factor that is 1.0 while the block's expert continues and 0.0 on its first
    block. ``acc = acc * keep + result`` restarts the sum per expert, and every block stores
    the rounded sum, so the expert's last block leaves its total and nothing is read back.
    """
    store_tiles = sbm.alloc_stack((tile_m, m_tiles, n_cols), dtype=weight_grad_hbm.dtype, buffer=nl.sbuf)
    # The runtime expert offset inside a dynamic loop takes SWDGE, as _block_dge does.
    dge = nisa.dge_mode.swdge if in_dynamic_block_loop() else nisa.dge_mode.hwdge
    full = m_tiles if last_m == tile_m else m_tiles - 1
    groups = [(0, full, tile_m)] if full > 0 else []
    if full < m_tiles:
        groups.append((full, 1, last_m))
    for first_tile, num_tiles, rows in groups:
        acc_view = store_tiles[0:rows, first_tile : first_tile + num_tiles, 0:n_cols]
        result = acc_sbuf.ap(
            pattern=[[sbuf_step, rows], [block_n, num_tiles], [1, n_cols]], offset=first_tile * block_n
        )
        weight_grad_ap = weight_grad_hbm.ap(
            pattern=[[row_stride, rows], [tile_m * row_stride, num_tiles], [1, n_cols]],
            offset=base_offset + first_tile * tile_m * row_stride,
            scalar_offset=expert_idx,
            indirect_dim=0,
        )
        if on_chip_acc is not None:
            acc, keep, tile_step, offset = on_chip_acc
            expert_sum = acc.ap(
                pattern=[[acc.shape[1], rows], [tile_step, num_tiles], [1, n_cols]],
                offset=offset + first_tile * tile_step,
            )
            nisa.scalar_tensor_tensor(
                dst=expert_sum,
                data=expert_sum,
                op0=nl.multiply,
                operand0=keep[0:rows, 0:1],
                op1=nl.add,
                operand1=result,
            )
            nisa.tensor_copy(dst=acc_view, src=expert_sum)
        else:
            nisa.tensor_copy(dst=acc_view, src=result)
            if accumulate:
                existing = sbm.alloc_stack((rows, num_tiles, n_cols), dtype=weight_grad_hbm.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=existing, src=weight_grad_ap, dge_mode=dge)
                nisa.tensor_tensor(dst=acc_view, op=nl.add, data1=acc_view, data2=existing)
        nisa.dma_copy(dst=weight_grad_ap, src=acc_view, dge_mode=dge)


# Phase 3: Gate/Up Weight Gradient (accumulated across blocks)


def _compute_phase3_gate_up_weight_grad_mxfp8(
    lhs_td: TensorDescriptor,
    rhs_td: TensorDescriptor,
    gate_up_proj_weight_grad: nl.NkiTensor,
    expert_idx: Optional[nl.NkiTensor],
    B: int,
    H: int,
    I_TP: int,
    shard_id: int,
    num_shards: int,
    blocking: MatmulMxfp8KernelConfig,
    config: MXFP8MOEBwdConfig,
    sbm: SbufManager,
    accumulate_weight_grad: bool,
    gate_up_proj_weight_grad_dst: Optional[nl.NkiTensor] = None,
    on_chip_acc: Optional[tuple] = None,
):
    """Phase 3: Compute gate/up weight gradient.

    Computes hidden_states[block].T @ d_gate_up so the [H, 2*I_TP]
    accumulator layout matches gate_up_proj_weight_grad directly. ``lhs_td`` is the
    block's hidden states (M = this core's H half, K = B) and ``rhs_td`` its d_gate_up
    (N = 2*I_TP), each natural [B, F] K-by-F or transposed [F, B]. The sum is stored
    to ``gate_up_proj_weight_grad_dst`` when given, else back to the gradient.
    ``expert_idx`` (routed) selects the expert's gradient rows; ``on_chip_acc`` is
    (expert sum, keep factor) for the SBUF-resident sums (see _accumulate_weight_grad_block).
    """
    psum_copy_in_schedule, lhs_loader_schedule, rhs_loader_schedule = _make_feature_schedules(config.phase3_config)
    TILES_IN_BLOCK_M = blocking.TILES_IN_BLOCK_M
    TILES_IN_BLOCK_N = blocking.TILES_IN_BLOCK_N
    TILES_IN_BLOCK_K = blocking.TILES_IN_BLOCK_K
    H_PER_SHARD = H // num_shards
    # Each core writes only its H half; _Fp32Accumulators relies on this to cast without a barrier.
    H_SHARD_OFFSET = H_PER_SHARD * shard_id

    tile_m = blocking.tile_m
    tile_n = blocking.tile_n
    tile_k = blocking.tile_k
    tiles = build_tile_sizes(tile_m=tile_m, l_tile_k=tile_k, tile_n=tile_n)

    BLOCK_M = TILES_IN_BLOCK_M * tile_m
    BLOCK_N = TILES_IN_BLOCK_N * tile_n
    phase3_n = 2 * I_TP
    NUM_H_TILES = div_ceil(H_PER_SHARD, tile_m)
    NUM_I_TILES = div_ceil(phase3_n, tile_n)
    NUM_K_TILES = div_ceil(B, tile_k)
    TILES_IN_BLOCK_K = min(TILES_IN_BLOCK_K, NUM_K_TILES)
    NUM_M_BLOCKS = div_ceil(NUM_H_TILES, TILES_IN_BLOCK_M)
    NUM_N_BLOCKS = div_ceil(NUM_I_TILES, TILES_IN_BLOCK_N)
    NUM_K_BLOCKS = max(1, div_ceil(NUM_K_TILES, TILES_IN_BLOCK_K))

    lhs_load_tile_shape = _compute_load_tile_shape(lhs_td, tiles, tile_m)
    rhs_load_tile_shape = _compute_load_tile_shape(rhs_td, tiles, tile_n)
    bd = _build_matmul_params(
        TILES_IN_BLOCK_M,
        TILES_IN_BLOCK_N,
        TILES_IN_BLOCK_K,
        lhs_load_tile_shape=lhs_load_tile_shape,
        rhs_load_tile_shape=rhs_load_tile_shape,
        tiles=tiles,
    )

    lhsq_td = None
    rhsq_td = None
    if config.phase3_config.spill_reload and NUM_K_BLOCKS > 0:
        data_buffer = nl.private_hbm if config.phase3_config.run_with_lnc2 else nl.hbm
        if not lhs_td.is_quantized and NUM_N_BLOCKS > 1:
            lhsq_td = _allocate_spill_buffer(
                num_k_blocks=NUM_K_BLOCKS,
                num_f_blocks=NUM_M_BLOCKS,
                block_f_logical=bd.BLOCK_M_LOGICAL,
                tiles_in_block_k=TILES_IN_BLOCK_K,
                data_buffer=data_buffer,
                quant_scheme=config.phase3_config.quant_scheme,
            )
        if not rhs_td.is_quantized and NUM_M_BLOCKS > 1:
            rhsq_td = _allocate_spill_buffer(
                num_k_blocks=NUM_K_BLOCKS,
                num_f_blocks=NUM_N_BLOCKS,
                block_f_logical=bd.BLOCK_N_LOGICAL,
                tiles_in_block_k=TILES_IN_BLOCK_K,
                data_buffer=data_buffer,
                quant_scheme=config.phase3_config.quant_scheme,
            )

    for m_block_idx in nl.sequential_range(NUM_M_BLOCKS):
        for n_block_idx in range(NUM_N_BLOCKS):
            acc_sbuf = sbm.alloc_stack(shape=(tile_m, TILES_IN_BLOCK_M * BLOCK_N), dtype=nl.float32, buffer=nl.sbuf)
            acc_td = TensorDescriptor(data=acc_sbuf)

            for k_block_idx in nl.sequential_range(NUM_K_BLOCKS):
                generic_matmul_mxfp8_api(
                    psum_copy_in_schedule=psum_copy_in_schedule,
                    lhs_strided_copy_swizzle_1x32_schedule=lhs_loader_schedule,
                    rhs_strided_copy_swizzle_1x32_schedule=rhs_loader_schedule,
                    lhs_hbm_td=lhs_td,
                    rhs_hbm_td=rhs_td,
                    bd=bd,
                    output_td=acc_td,
                    block_idx_m=(m_block_idx, m_block_idx + 1),
                    block_idx_n=(n_block_idx, n_block_idx + 1),
                    block_idx_k=(k_block_idx, k_block_idx + 1),
                    lhs_m_offset=H_SHARD_OFFSET,
                    rhs_n_offset=0,
                    TILES_IN_LOAD_M=blocking.TILES_IN_LOAD_M,
                    TILES_IN_LOAD_N=blocking.TILES_IN_LOAD_N,
                    TILES_IN_LOAD_K=blocking.TILES_IN_LOAD_K,
                    lhs_matmul_tile_shape_physical=tiles['lhs_matmul_tile_physical'],
                    rhs_matmul_tile_shape_physical=tiles['rhs_matmul_tile_physical'],
                    lhs_load_tile_shape=lhs_load_tile_shape,
                    rhs_load_tile_shape=rhs_load_tile_shape,
                    lhs_quantize_tile_shape=tiles['lhs_quantize_tile'],
                    rhs_quantize_tile_shape=tiles['rhs_quantize_tile'],
                    initialize_accumulator=(k_block_idx == 0),
                    spill_reload=config.phase3_config.spill_reload,
                    lhsq_td=lhsq_td,
                    rhsq_td=rhsq_td,
                    use_scale_packing=config.phase3_config.enable_scale_packing,
                )

            sbuf_step = TILES_IN_BLOCK_M * BLOCK_N
            m_tiles_in_block = _valid_tiles_in_block(NUM_H_TILES, m_block_idx, TILES_IN_BLOCK_M)
            n_tiles_in_block = _valid_tiles_in_block(NUM_I_TILES, n_block_idx, TILES_IN_BLOCK_N)
            if expert_idx is not None:
                m_rows = H_PER_SHARD - m_block_idx * BLOCK_M
                _accumulate_weight_grad_block(
                    acc_sbuf=acc_sbuf,
                    sbuf_step=sbuf_step,
                    block_n=BLOCK_N,
                    m_tiles=m_tiles_in_block,
                    last_m=min(tile_m, m_rows - (m_tiles_in_block - 1) * tile_m),
                    n_cols=min(BLOCK_N, phase3_n - n_block_idx * BLOCK_N),
                    tile_m=tile_m,
                    weight_grad_hbm=gate_up_proj_weight_grad,
                    expert_idx=expert_idx,
                    row_stride=2 * I_TP,
                    base_offset=(H_SHARD_OFFSET + m_block_idx * BLOCK_M) * 2 * I_TP + n_block_idx * BLOCK_N,
                    sbm=sbm,
                    accumulate=accumulate_weight_grad,
                    # The expert sum holds M-tile h at free offset h * phase3_n.
                    on_chip_acc=None
                    if on_chip_acc is None
                    else (*on_chip_acc, phase3_n, m_block_idx * TILES_IN_BLOCK_M * phase3_n + n_block_idx * BLOCK_N),
                )
                continue
            for tile_m_idx in nl.affine_range(m_tiles_in_block):
                h_off = H_SHARD_OFFSET + m_block_idx * BLOCK_M + tile_m_idx * tile_m
                actual_m = min(tile_m, H_PER_SHARD - (m_block_idx * BLOCK_M + tile_m_idx * tile_m))
                for tile_n_idx in nl.affine_range(n_tiles_in_block):
                    i_base = n_block_idx * BLOCK_N + tile_n_idx * tile_n
                    actual_n = min(tile_n, phase3_n - i_base)
                    sbuf_offset = tile_m_idx * BLOCK_N + tile_n_idx * tile_n

                    acc_tile = sbm.alloc_stack(
                        (actual_m, actual_n), dtype=gate_up_proj_weight_grad.dtype, buffer=nl.sbuf
                    )
                    nisa.tensor_copy(
                        dst=acc_tile,
                        src=acc_sbuf.ap(pattern=[[sbuf_step, actual_m], [1, actual_n]], offset=sbuf_offset),
                    )
                    _accumulate_weight_grad_tile(
                        acc_tile=acc_tile,
                        weight_grad_hbm=gate_up_proj_weight_grad,
                        expert_idx=expert_idx,
                        row_stride=2 * I_TP,
                        base_offset=h_off * 2 * I_TP + i_base,
                        sbm=sbm,
                        accumulate=accumulate_weight_grad,
                        store_hbm=gate_up_proj_weight_grad_dst,
                    )


# Phase 4: Down Projection Weight Gradient (accumulated across blocks)


def _compute_phase4_down_weight_grad_mxfp8(
    lhs_td: TensorDescriptor,
    rhs_td: TensorDescriptor,
    down_proj_weight_grad: nl.NkiTensor,
    expert_idx: Optional[nl.NkiTensor],
    B: int,
    H: int,
    I_TP: int,
    shard_id: int,
    num_shards: int,
    blocking: MatmulMxfp8KernelConfig,
    config: MXFP8MOEBwdConfig,
    sbm: SbufManager,
    accumulate_weight_grad: bool,
    down_proj_weight_grad_dst: Optional[nl.NkiTensor] = None,
    on_chip_acc: Optional[tuple] = None,
):
    """Phase 4: Compute down projection weight gradient.

    Computes scaled_intermediate[block].T @ output_grad[block] so the [I_TP, H]
    accumulator layout matches down_proj_weight_grad directly. ``lhs_td`` is the
    block's scaled intermediate (M = I_TP, K = B) and ``rhs_td`` its output gradient
    (N = this core's H half), each natural [B, F] K-by-F or transposed [F, B]. The sum
    is stored to ``down_proj_weight_grad_dst`` when given, else back to the gradient.
    ``expert_idx`` and ``on_chip_acc`` are as in Phase 3.
    """
    psum_copy_in_schedule, lhs_loader_schedule, rhs_loader_schedule = _make_feature_schedules(config.phase4_config)
    TILES_IN_BLOCK_M = blocking.TILES_IN_BLOCK_M
    TILES_IN_BLOCK_N = blocking.TILES_IN_BLOCK_N
    TILES_IN_BLOCK_K = blocking.TILES_IN_BLOCK_K
    H_PER_SHARD = H // num_shards
    # Each core writes only its H half; _Fp32Accumulators relies on this to cast without a barrier.
    H_SHARD_OFFSET = H_PER_SHARD * shard_id

    tile_m = blocking.tile_m
    tile_n = blocking.tile_n
    tile_k = blocking.tile_k
    tiles = build_tile_sizes(tile_m=tile_m, l_tile_k=tile_k, tile_n=tile_n)

    BLOCK_M = TILES_IN_BLOCK_M * tile_m
    BLOCK_N = TILES_IN_BLOCK_N * tile_n
    NUM_I_TILES = div_ceil(I_TP, tile_m)
    NUM_H_TILES = div_ceil(H_PER_SHARD, tile_n)
    NUM_K_TILES = div_ceil(B, tile_k)
    TILES_IN_BLOCK_K = min(TILES_IN_BLOCK_K, NUM_K_TILES)
    NUM_M_BLOCKS = div_ceil(NUM_I_TILES, TILES_IN_BLOCK_M)
    NUM_N_BLOCKS = div_ceil(NUM_H_TILES, TILES_IN_BLOCK_N)
    NUM_K_BLOCKS = max(1, div_ceil(NUM_K_TILES, TILES_IN_BLOCK_K))

    lhs_load_tile_shape = _compute_load_tile_shape(lhs_td, tiles, tile_m)
    rhs_load_tile_shape = _compute_load_tile_shape(rhs_td, tiles, tile_n)
    bd = _build_matmul_params(
        TILES_IN_BLOCK_M,
        TILES_IN_BLOCK_N,
        TILES_IN_BLOCK_K,
        lhs_load_tile_shape=lhs_load_tile_shape,
        rhs_load_tile_shape=rhs_load_tile_shape,
        tiles=tiles,
    )

    lhsq_td = None
    rhsq_td = None
    if config.phase4_config.spill_reload and NUM_K_BLOCKS > 0:
        data_buffer = nl.private_hbm if config.phase4_config.run_with_lnc2 else nl.hbm
        if not lhs_td.is_quantized:
            lhsq_td = _allocate_spill_buffer(
                num_k_blocks=NUM_K_BLOCKS,
                num_f_blocks=NUM_M_BLOCKS,
                block_f_logical=bd.BLOCK_M_LOGICAL,
                tiles_in_block_k=TILES_IN_BLOCK_K,
                data_buffer=data_buffer,
                quant_scheme=config.phase4_config.quant_scheme,
            )
        if not rhs_td.is_quantized:
            rhsq_td = _allocate_spill_buffer(
                num_k_blocks=NUM_K_BLOCKS,
                num_f_blocks=NUM_N_BLOCKS,
                block_f_logical=bd.BLOCK_N_LOGICAL,
                tiles_in_block_k=TILES_IN_BLOCK_K,
                data_buffer=data_buffer,
                quant_scheme=config.phase4_config.quant_scheme,
            )

    for idx_m in nl.sequential_range(NUM_M_BLOCKS):
        for idx_n in nl.sequential_range(NUM_N_BLOCKS):
            output_sbuf = sbm.alloc_stack(shape=(tile_m, TILES_IN_BLOCK_M, BLOCK_N), dtype=nl.float32, buffer=nl.sbuf)
            output_sbuf_td = TensorDescriptor(data=output_sbuf)

            generic_matmul_mxfp8_api(
                psum_copy_in_schedule=psum_copy_in_schedule,
                lhs_strided_copy_swizzle_1x32_schedule=lhs_loader_schedule,
                rhs_strided_copy_swizzle_1x32_schedule=rhs_loader_schedule,
                lhs_hbm_td=lhs_td,
                rhs_hbm_td=rhs_td,
                bd=bd,
                output_td=output_sbuf_td,
                block_idx_m=(idx_m, idx_m + 1),
                block_idx_n=(idx_n, idx_n + 1),
                rhs_n_offset=H_SHARD_OFFSET,
                TILES_IN_LOAD_M=blocking.TILES_IN_LOAD_M,
                TILES_IN_LOAD_N=blocking.TILES_IN_LOAD_N,
                TILES_IN_LOAD_K=blocking.TILES_IN_LOAD_K,
                lhs_matmul_tile_shape_physical=tiles['lhs_matmul_tile_physical'],
                rhs_matmul_tile_shape_physical=tiles['rhs_matmul_tile_physical'],
                lhs_load_tile_shape=lhs_load_tile_shape,
                rhs_load_tile_shape=rhs_load_tile_shape,
                lhs_quantize_tile_shape=tiles['lhs_quantize_tile'],
                rhs_quantize_tile_shape=tiles['rhs_quantize_tile'],
                spill_reload=config.phase4_config.spill_reload,
                lhsq_td=lhsq_td,
                rhsq_td=rhsq_td,
                use_scale_packing=config.phase4_config.enable_scale_packing,
            )

            sbuf_step = TILES_IN_BLOCK_M * BLOCK_N
            m_tiles_in_block = _valid_tiles_in_block(NUM_I_TILES, idx_m, TILES_IN_BLOCK_M)
            n_tiles_in_block = _valid_tiles_in_block(NUM_H_TILES, idx_n, TILES_IN_BLOCK_N)
            if expert_idx is not None:
                m_rows = I_TP - idx_m * BLOCK_M
                _accumulate_weight_grad_block(
                    acc_sbuf=output_sbuf,
                    sbuf_step=sbuf_step,
                    block_n=BLOCK_N,
                    m_tiles=m_tiles_in_block,
                    last_m=min(tile_m, m_rows - (m_tiles_in_block - 1) * tile_m),
                    n_cols=min(BLOCK_N, H_PER_SHARD - idx_n * BLOCK_N),
                    tile_m=tile_m,
                    weight_grad_hbm=down_proj_weight_grad,
                    expert_idx=expert_idx,
                    row_stride=H,
                    base_offset=(idx_m * BLOCK_M) * H + H_SHARD_OFFSET + idx_n * BLOCK_N,
                    sbm=sbm,
                    accumulate=accumulate_weight_grad,
                    # The expert sum holds M-tile i at free offset i * H_PER_SHARD.
                    on_chip_acc=None
                    if on_chip_acc is None
                    else (*on_chip_acc, H_PER_SHARD, idx_m * TILES_IN_BLOCK_M * H_PER_SHARD + idx_n * BLOCK_N),
                )
                continue
            for tile_m_idx in nl.affine_range(m_tiles_in_block):
                i_base = idx_m * BLOCK_M + tile_m_idx * tile_m
                actual_m = min(tile_m, I_TP - i_base)
                for tile_n_idx in nl.affine_range(n_tiles_in_block):
                    h_off = H_SHARD_OFFSET + idx_n * BLOCK_N + tile_n_idx * tile_n
                    actual_n = min(tile_n, H_PER_SHARD - (idx_n * BLOCK_N + tile_n_idx * tile_n))
                    sbuf_offset = tile_m_idx * BLOCK_N + tile_n_idx * tile_n

                    acc_tile = sbm.alloc_stack((actual_m, actual_n), dtype=down_proj_weight_grad.dtype, buffer=nl.sbuf)
                    nisa.tensor_copy(
                        dst=acc_tile,
                        src=output_sbuf.ap(pattern=[[sbuf_step, actual_m], [1, actual_n]], offset=sbuf_offset),
                    )
                    _accumulate_weight_grad_tile(
                        acc_tile=acc_tile,
                        weight_grad_hbm=down_proj_weight_grad,
                        expert_idx=expert_idx,
                        row_stride=H,
                        base_offset=i_base * H + h_off,
                        sbm=sbm,
                        accumulate=accumulate_weight_grad,
                        store_hbm=down_proj_weight_grad_dst,
                    )


def _set_expert_offset_on_td(
    td: TensorDescriptor,
    expert_idx_broadcast: nl.NkiTensor,
    block_idx: int,
    expert_stride: Optional[int],
    scales_stride: Optional[int],
    effective_f_dim: int,
    name_prefix: str,
    sbm: SbufManager,
):
    """Set the per-expert weight offset on a TensorDescriptor for the current block.

    Handles four paths: K-by-F 1x32 BF16 (a K-row offset, see below), unswizzled F-by-K
    1x32 or fast-DGT BF16 (an int32 F-row offset in f_scalar_offset, which
    load_tile_PE_Swizzle_1x32 and the fast DGT loader apply), unswizzled legacy-DGT
    WRAPX BF16 (a float32 scalar_offset in DGT vector units, broadcast across TILE_M
    partitions) and prequantized (uint32 scalar_offset in data rows plus a separate
    scales offset).

    On the F-row path effective_f_dim is both the per-expert row stride and the clamp
    extent; expert_stride (DGT vector units) is unused. A K-by-F 1x32 BF16 weight
    takes a K-row offset instead (k_scalar_offset, applied by the 1x32 K-by-F loaders),
    and effective_f_dim is then its per-expert K-row stride and K clamp.
    """
    if td.scales is None and td.quant_scheme == QuantScheme._1x32 and not td.is_f_by_k:
        # The stacked [E * K, F] weight's expert rows start at expert * effective_f_dim.
        kernel_assert(
            td.data.shape[0] % effective_f_dim == 0,
            "a per-expert K-by-F 1x32 BF16 weight must stack whole experts of effective_f_dim K rows on dim 0, "
            f"got {td.data.shape[0]} rows for effective_f_dim={effective_f_dim}",
        )
        offset_buf = sbm.alloc_stack(
            (1, 1),
            dtype=nl.int32,
            buffer=nl.sbuf,
            name=f"{name_prefix}_expert_offset_{block_idx}",
            align=SBUF_QUADRANT_SIZE,
        )
        nisa.tensor_scalar(
            dst=offset_buf,
            data=expert_idx_broadcast[0:1, block_idx : block_idx + 1],
            op0=nl.multiply,
            operand0=effective_f_dim,
        )
        td.k_scalar_offset = offset_buf
        td.effective_k_dim = effective_f_dim
    elif td.scales is None and (td.quant_scheme == QuantScheme._1x32 or td.fast_dma_transpose):
        # The stacked [E * F, K] weight's expert rows start at expert * effective_f_dim.
        kernel_assert(
            td.is_f_by_k,
            f"a per-expert BF16 weight with an F-row offset must be F-by-K: its expert offset rides dim 0, "
            f"got {td.orientation}",
        )
        kernel_assert(
            td.data.shape[0] % effective_f_dim == 0,
            "a per-expert BF16 weight with an F-row offset must stack whole experts of effective_f_dim rows on "
            f"dim 0, got {td.data.shape[0]} rows for effective_f_dim={effective_f_dim}",
        )
        offset_buf = sbm.alloc_stack(
            (1, 1),
            dtype=nl.int32,
            buffer=nl.sbuf,
            name=f"{name_prefix}_expert_offset_{block_idx}",
            align=SBUF_QUADRANT_SIZE,
        )
        nisa.tensor_scalar(
            dst=offset_buf,
            data=expert_idx_broadcast[0:1, block_idx : block_idx + 1],
            op0=nl.multiply,
            operand0=effective_f_dim,
        )
        td.f_scalar_offset = offset_buf
        td.effective_f_dim = effective_f_dim
    elif td.scales is None:
        offset_buf = sbm.alloc_stack(
            (TILE_M, 1),
            dtype=nl.float32,
            buffer=nl.sbuf,
            name=f"{name_prefix}_expert_offset_{block_idx}",
            align=SBUF_QUADRANT_SIZE,
        )
        nisa.tensor_scalar(
            dst=offset_buf,
            data=expert_idx_broadcast[0:TILE_M, block_idx : block_idx + 1],
            op0=nl.multiply,
            operand0=expert_stride,
        )
        td.scalar_offset = offset_buf
        td.effective_f_dim = effective_f_dim
    else:
        offset_buf = sbm.alloc_stack(
            (1, 1),
            dtype=nl.uint32,
            buffer=nl.sbuf,
            name=f"{name_prefix}_expert_offset_{block_idx}",
            align=SBUF_QUADRANT_SIZE,
        )
        nisa.tensor_scalar(
            dst=offset_buf,
            data=expert_idx_broadcast[0:1, block_idx : block_idx + 1],
            op0=nl.multiply,
            operand0=expert_stride,
        )
        scales_offset_buf = sbm.alloc_stack(
            (1, 1),
            dtype=nl.uint32,
            buffer=nl.sbuf,
            name=f"{name_prefix}_expert_offset_scales_{block_idx}",
            align=SBUF_QUADRANT_SIZE,
        )
        nisa.tensor_scalar(
            dst=scales_offset_buf,
            data=expert_idx_broadcast[0:1, block_idx : block_idx + 1],
            op0=nl.multiply,
            operand0=scales_stride,
        )
        td.scalar_offset = offset_buf
        td.scalar_offset_scales = scales_offset_buf
        td.effective_f_dim = effective_f_dim


# Block runner: per-block scratch, staging and the four GEMM phases


@dataclass
class _BwdBlockInputs:
    """Per-block handles produced by :func:`_stage_bwd_block_inputs`."""

    gate_up_checkpoint: Any
    accumulate_weight_grad: bool
    gate_up_proj_weight_grad_dst: Any
    down_proj_weight_grad_dst: Any
    expert_idx: Any
    block_token_pos_to_id_full: Any
    hidden_states_block: Any
    output_grad_block: Any
    hidden_states_block_T: Any
    output_grad_block_T: Any
    scaled_intermediate_T: Any
    # Routed: [TILE_M, cols] block experts and this block's column, else None and 0.
    expert_idx_broadcast: Any = None
    expert_col: int = 0


def _stage_checkpoint_block(checkpoint_td: TensorDescriptor, B: int, I_TP: int, ref: BlockRef, sbm: SbufManager):
    """Copy the first ``B`` rows of one token-major checkpoint block into scratch.

    Checkpoint reads downstream use static DMA slices/transposes and therefore may not
    read a kernel input from inside a dynamic loop. Staging once per block makes those
    reads internal. A shortened last block stages ``B < ref.block_size`` rows of its
    gate and up halves.
    """
    checkpoint = checkpoint_td.data
    slot_rows = ref.block_size
    cols = I_TP
    dst = sbm.alloc(
        (2 * B, cols),
        dtype=checkpoint.dtype,
        buffer=nl.shared_hbm,
        name=f"gate_up_ckpt_staged_{ref.tag}",
    )
    # 3-D block-major view: dim-0 spans one block, so the runtime index lands as-is.
    blocks = checkpoint.reshape((checkpoint.shape[0], 2 * slot_rows, cols))
    # A whole block copies both halves at once; a shortened one copies each half's prefix.
    halves = [(0, 2 * B)] if B == slot_rows else [(0, B), (slot_rows, B)]
    for half_idx, (src_row, rows) in enumerate(halves):
        nisa.dma_copy(
            dst=dst if len(halves) == 1 else dst[nl.ds(half_idx * B, rows), 0:cols],
            src=blocks.ap(
                pattern=[[cols, rows], [1, cols]],
                offset=src_row * cols,
                scalar_offset=ref.index,
                indirect_dim=0,
            ),
            dge_mode=nisa.dge_mode.swdge,
        )
    return TensorDescriptor(data=dst.reshape((1, 2, B, I_TP)))


def _stage_block_rows(src: nl.NkiTensor, B: int, feature_dim: int, ref: BlockRef, sbm: SbufManager, name_prefix: str):
    """Copy this block's ``B`` rows of ``src`` into a fresh [B, feature_dim] scratch.

    Only the dynamic path needs this: ``src`` dim-0 spans one row, so the runtime block
    index is scaled to rows and applied as a scalar_offset.
    """
    dst = sbm.alloc(
        (B, feature_dim),
        dtype=src.dtype,
        buffer=nl.shared_hbm,
        name=f"{name_prefix}_staged_{ref.tag}",
    )
    row_offset = sbm.alloc_stack((1, 1), dtype=nl.int32, name=f"{name_prefix}_row_{ref.tag}", align=SBUF_QUADRANT_SIZE)
    nisa.tensor_scalar(dst=row_offset, data=ref.index, op0=nl.multiply, operand0=ref.block_size)
    nisa.dma_copy(
        dst=dst,
        src=src.ap(
            pattern=[[feature_dim, B], [1, feature_dim]],
            offset=0,
            scalar_offset=row_offset,
            indirect_dim=0,
        ),
        dge_mode=nisa.dge_mode.swdge,
    )
    return dst


class _BwdWeightCache:
    """Quantized weight buffers carried across the block loop (E == 1 only).

    gate_up is a (gate, up) pair when the weights are forward-natural.
    """

    def __init__(self):
        self.down = None
        self.gate_up = None


class _BwdBlockRunner:
    """Per-block work for the MXFP8 MoE backward, in the shape dyn_blocks expects.

    Holds everything constant across blocks plus the two quantized weight buffers
    carried from one block to the next, so the entry points take only a BlockRef.
    A shortened block found in ``block_configs`` runs that config instead, reusing
    the carried weights of each phase that lays them out the same way.

    Routed static blocks run software-pipelined: a block's Phase 1 is traced ahead of
    the previous block's Phases 2-4. Each engine runs its instructions in program
    order, so this gives every queue independent work while a phase waits on its
    inputs (Phase 2 on the cross-core barrier, Phases 3-4 on the previous block's
    weight-gradient store). run_with_dyn_blocks calls :meth:`flush` after the static
    blocks.
    """

    def __init__(self, block_configs: dict, **state: Any):
        self._block_configs = block_configs
        self._state = state
        self._cache = _BwdWeightCache()
        self._deferred = None

    def prep_inputs(self, ref: BlockRef) -> _BwdBlockInputs:
        return _stage_bwd_block_inputs(ref, **self._state)

    def flush(self):
        """Run Phases 2-4 of the block whose Phase 1 ran last."""
        if self._deferred is not None:
            ref, inputs, phase1_outputs = self._deferred
            self._deferred = None
            _compute_bwd_block(ref, inputs, self._cache, phase1_outputs=phase1_outputs, **self._state)

    def process_block(self, ref: BlockRef, inputs: _BwdBlockInputs):
        block_config = self._block_configs.get(ref.rows)
        # Dense blocks hand their quantized weights to the next block's Phase 1, so only
        # routed ones (which requantize every block) may reorder.
        pipelined = (
            block_config is None
            and not self._state["config"].execution_mode.is_dense
            and ref.static_ordinal != None
            and not ref.is_dynamic
        )
        if pipelined:
            phase1_outputs = _compute_bwd_block(ref, inputs, self._cache, phase1_only=True, **self._state)
            self.flush()
            self._deferred = (ref, inputs, phase1_outputs)
            return
        self.flush()
        if block_config is None:
            _compute_bwd_block(ref, inputs, self._cache, **self._state)
            return
        # Phase 1 quantizes the down weights and phase 2 the gate/up weights. Where its
        # phase lays them out like the whole blocks' phase, this block reads their carried
        # copy; otherwise it quantizes its own and leaves the carried one untouched.
        config = self._state["config"]
        reuse_down = same_weight_layout(block_config.phase1_config, config.phase1_config)
        reuse_gate_up = same_weight_layout(block_config.phase2_config, config.phase2_config)
        cache = _BwdWeightCache()
        if reuse_down:
            cache.down = self._cache.down
        if reuse_gate_up:
            cache.gate_up = self._cache.gate_up
        state = dict(
            self._state,
            config=block_config,
            cache_down_weight=self._state["cache_down_weight"] and reuse_down,
            cache_gate_up_weight=self._state["cache_gate_up_weight"] and reuse_gate_up,
        )
        _compute_bwd_block(ref, inputs, cache, **state)


def _stage_bwd_block_inputs(
    ref: BlockRef,
    *,
    block_to_expert: Optional[nl.NkiTensor],
    B: int,
    DOWN_EXPERT_STRIDE_IN_VS: int,
    DOWN_SCALES_EXPERT_STRIDE: Optional[int],
    E: int,
    H: int,
    I_TP: int,
    N: int,
    NUM_B_TILES: int,
    cache_down_weight: bool,
    cache_gate_up_weight: bool,
    config: MXFP8MOEBwdConfig,
    d_gate_up_swizzle_mode: SwizzleMode,
    d_gate_up_t_swizzle_mode: SwizzleMode,
    down_proj_bias: Optional[nl.NkiTensor],
    down_proj_bias_grad: Optional[nl.NkiTensor],
    down_proj_weight_grad: nl.NkiTensor,
    down_weight_td: TensorDescriptor,
    expert_affinities_masked_grad: Optional[nl.NkiTensor],
    expert_affinities_masked_td: Optional[TensorDescriptor],
    expert_idx_broadcast: Optional[nl.NkiTensor],
    expert_idx_bufs: Optional[nl.NkiTensor],
    final_weight_grad_outputs: Optional[tuple],
    gate_and_up_proj_bias_grad: Optional[nl.NkiTensor],
    gate_up_proj_act_checkpoint_T_td: TensorDescriptor,
    gate_up_proj_weight_grad: nl.NkiTensor,
    gate_up_weight_td: TensorDescriptor,
    hidden_states_grad: nl.NkiTensor,
    hidden_states_t_swizzle_mode: SwizzleMode,
    hidden_states_td: TensorDescriptor,
    iota_vec: Optional[nl.NkiTensor],
    last_static_ordinal: int,
    num_shards: int,
    on_chip_weight_grad_accs: Optional[tuple],
    output_grad_swizzle_mode: SwizzleMode,
    output_grad_t_swizzle_mode: SwizzleMode,
    output_grad_td: TensorDescriptor,
    p3_lhs_pe: bool,
    p3_rhs_pe: bool,
    p4_lhs_pe: bool,
    p4_rhs_pe: bool,
    sbm: SbufManager,
    scaled_intermediate_checkpoint_T_td: Optional[TensorDescriptor],
    scaled_intermediate_t_swizzle_mode: SwizzleMode,
    shard_id: int,
    token_indices_bufs: Optional[list],
    token_position_to_id_td: Optional[TensorDescriptor],
):
    """Allocate this block's scratch and stage its token rows.

    Returns the handles :func:`_compute_bwd_block` needs. On the dynamic path the
    block index is only known at runtime, so the two natural-layout blocks are staged
    into scratch rather than sliced out of the full tensor.
    """
    block_idx = 0 if ref.is_dynamic else ref.index
    # A shortened last block runs ref.rows rows; ref.block_size stays the block stride.
    B = ref.rows
    # Natural-layout blocks feed the K-by-F loaders; the routed path gathers the other
    # Phase 3/4 operands straight into the transposed scratches.
    hidden_states_block = None
    output_grad_block = None
    # The first static block initializes the dense weight gradients; every later block
    # accumulates. A loop body is never first, since the static prefix covers at least one.
    accumulate_weight_grad = not config.execution_mode.is_dense or ref.static_ordinal == None or ref.static_ordinal > 0
    # The last static dense block stores the summed weight gradients straight to the outputs.
    gate_up_proj_weight_grad_dst, down_proj_weight_grad_dst = gate_up_proj_weight_grad, down_proj_weight_grad
    if final_weight_grad_outputs is not None and ref.static_ordinal == last_static_ordinal:
        gate_up_proj_weight_grad_dst, down_proj_weight_grad_dst = final_weight_grad_outputs
    if config.execution_mode.is_dense:
        expert_idx = None
        block_token_pos_to_id_full = None
    elif ref.is_dynamic:
        # One body for every iteration, so each reads its block's indices and expert.
        expert_idx_broadcast = _load_block_expert_at(
            block_to_expert=block_to_expert, block_index=ref.index, sbm=sbm, tag=ref.tag
        )
        expert_idx = expert_idx_broadcast[0, 0]
        block_token_pos_to_id_full = _load_token_indices_at(
            token_position_to_id=token_position_to_id_td.data,
            block_index=ref.index,
            B=ref.block_size,
            NUM_TILES=B // TILE_M,
            sbm=sbm,
            tag=ref.tag,
        )
    else:
        expert_idx = expert_idx_bufs[0, block_idx]
        token_slot = block_idx % 2
        block_token_pos_to_id_full = token_indices_bufs[token_slot]

    if not config.execution_mode.is_dense:
        # The expert column is block_idx: 0 on a runtime-indexed block's own broadcast.
        _set_expert_offset_on_td(
            td=down_weight_td,
            expert_idx_broadcast=expert_idx_broadcast,
            block_idx=block_idx,
            expert_stride=DOWN_EXPERT_STRIDE_IN_VS,
            scales_stride=DOWN_SCALES_EXPERT_STRIDE,
            # Per-expert dim-0 rows: F = I_TP backward-natural, K = H forward-natural, H/4 x4.
            effective_f_dim=(I_TP if down_weight_td.is_f_by_k else H)
            if down_weight_td.scales is None
            else H // INTERLEAVE_FACTOR,
            name_prefix=f"down_{ref.tag}",
            sbm=sbm,
        )

    """
    Per-block HBM transpose scratch. A dense or 1x32 operand configured with PE
    swizzle stays in natural [B, F] layout and skips its scratch allocation.
    """
    if p3_rhs_pe:
        hidden_states_block_T = None
    else:
        hidden_states_block_T = sbm.alloc(
            (H, B),
            dtype=config.compute_dtype,
            buffer=nl.shared_hbm,
            name=f"hidden_states_block_T_shared_block_{ref.tag}",
        )
    if p4_lhs_pe:
        output_grad_block_T = None
    else:
        output_grad_block_T = sbm.alloc(
            (H, B),
            dtype=config.compute_dtype,
            buffer=nl.shared_hbm,
            name=f"output_grad_block_T_shared_block_{ref.tag}",
        )
    if p4_rhs_pe:
        scaled_intermediate_T = None
    else:
        scaled_intermediate_T = sbm.alloc(
            (I_TP, B),
            dtype=config.compute_dtype,
            buffer=nl.shared_hbm,
            name=f"scaled_intermediate_T_shared_block_{ref.tag}",
        )

    # Prefetch next block's token indices
    if not config.execution_mode.is_dense and ref.next_index is not None:
        next_token_slot = (block_idx + 1) % 2
        token_indices_bufs[next_token_slot] = _load_token_indices_dgt(
            token_position_to_id=token_position_to_id_td.data,
            block_idx=ref.next_index,
            B=B,
            NUM_TILES=NUM_B_TILES,
            sbm=sbm,
        )

    if config.execution_mode.is_dense:
        if ref.is_dynamic:
            # nl.ds cannot take a runtime start, and phases 3/4 read these as K-by-F
            # (tokens on dim 0) where no runtime offset is supported. Materialize the
            # block so everything downstream stays statically addressed from row 0.
            # TODO: with token_offset every static block is runtime-indexed, so each
            # stages its own copies here (and of its checkpoint slot), costing extra
            # HBM traffic and per-block scratch. Letting phases 1-4 take a runtime row
            # offset, as the forward's loaders do, would remove the copies.
            hidden_states_block = _stage_block_rows(
                src=hidden_states_td.data, B=B, feature_dim=H, ref=ref, sbm=sbm, name_prefix="hidden_states"
            )
            output_grad_block = _stage_block_rows(
                src=output_grad_td.data, B=B, feature_dim=H, ref=ref, sbm=sbm, name_prefix="output_grad"
            )
        else:
            token_start = block_idx * B
            hidden_states_block = hidden_states_td.data[nl.ds(token_start, B), 0:H]
            output_grad_block = output_grad_td.data[nl.ds(token_start, B), 0:H]
        if not p3_rhs_pe:
            _load_contiguous_block_transposed(
                src=hidden_states_block,
                dst=hidden_states_block_T,
                B=B,
                feature_dim=H,
                sbm=sbm,
                transpose_mode=config.phase3_transpose_mode,
            )
        if not p4_lhs_pe:
            _load_contiguous_block_transposed(
                src=output_grad_block,
                dst=output_grad_block_T,
                B=B,
                feature_dim=H,
                sbm=sbm,
                transpose_mode=config.phase4_transpose_mode,
            )
    else:
        # --- Phase 3 LHS (M = H): hidden states, natural [B, H] or transposed to [H, B] ---
        if p3_rhs_pe:
            hidden_states_block = sbm.alloc(
                (B, H),
                dtype=config.compute_dtype,
                buffer=nl.shared_hbm,
                name=f"hidden_states_block_shared_block_{ref.tag}",
            )
            # Phase 3 reads only this core's H half (lhs_m_offset=H_SHARD_OFFSET).
            _gather_block_tokens(
                src=hidden_states_td.data,
                dst=hidden_states_block,
                token_indices=block_token_pos_to_id_full,
                B=B,
                feature_dim=H,
                skip_dma=config.skip_dma,
                sbm=sbm,
                f_offset=shard_id * (H // num_shards),
                num_f=H // num_shards,
            )
        else:
            _gather_block_tokens_transposed(
                src=hidden_states_td.data,
                dst=hidden_states_block_T,
                token_indices=block_token_pos_to_id_full,
                B=B,
                feature_dim=H,
                skip_dma=config.skip_dma,
                sbm=sbm,
                transpose_mode=config.phase3_transpose_mode,
            )

        # --- Phase 4 RHS (N = H): transposed output grad; the K-by-F path reuses the Phase 1 block ---
        if not p4_lhs_pe:
            _gather_block_tokens_transposed(
                src=output_grad_td.data,
                dst=output_grad_block_T,
                token_indices=block_token_pos_to_id_full,
                B=B,
                feature_dim=H,
                skip_dma=config.skip_dma,
                sbm=sbm,
                transpose_mode=config.phase4_transpose_mode,
            )

    """
    Routed blocks gather their output-grad rows here into a block-local [B, H] tensor
    instead of an indirect DMA inside Phase 1. Phase 1 loads it with the
    output_grad_swizzle_mode loader, the Phase 4 K-by-F path reuses it, and the
    down-bias gradient reduces its rows directly.
    TODO: the current compiler has issues when TILES_IN_LOAD_M != 4, hence
    load_tile_PE_swizzle_wrapX cannot be used here yet.
    """

    if not config.execution_mode.is_dense:
        output_grad_block = sbm.alloc(
            (B, H),
            dtype=config.compute_dtype,
            buffer=nl.shared_hbm,
            name=f"output_grad_block_shared_block_{ref.tag}",
        )
        _gather_block_tokens(
            src=output_grad_td.data,
            dst=output_grad_block,
            token_indices=block_token_pos_to_id_full,
            B=B,
            feature_dim=H,
            skip_dma=config.skip_dma,
            sbm=sbm,
        )

    gate_up_checkpoint = gate_up_proj_act_checkpoint_T_td
    if ref.is_dynamic:
        gate_up_checkpoint = _stage_checkpoint_block(checkpoint_td=gate_up_checkpoint, B=B, I_TP=I_TP, ref=ref, sbm=sbm)

    return _BwdBlockInputs(
        gate_up_checkpoint=gate_up_checkpoint,
        accumulate_weight_grad=accumulate_weight_grad,
        gate_up_proj_weight_grad_dst=gate_up_proj_weight_grad_dst,
        down_proj_weight_grad_dst=down_proj_weight_grad_dst,
        expert_idx=expert_idx,
        block_token_pos_to_id_full=block_token_pos_to_id_full,
        hidden_states_block=hidden_states_block,
        output_grad_block=output_grad_block,
        hidden_states_block_T=hidden_states_block_T,
        output_grad_block_T=output_grad_block_T,
        scaled_intermediate_T=scaled_intermediate_T,
        expert_idx_broadcast=expert_idx_broadcast,
        expert_col=block_idx,
    )


def _compute_bwd_block(
    ref: BlockRef,
    inputs: _BwdBlockInputs,
    cache: _BwdWeightCache,
    phase1_outputs: Optional[tuple] = None,
    phase1_only: bool = False,
    *,
    block_to_expert: Optional[nl.NkiTensor],
    B: int,
    DOWN_EXPERT_STRIDE_IN_VS: int,
    DOWN_SCALES_EXPERT_STRIDE: Optional[int],
    E: int,
    H: int,
    I_TP: int,
    N: int,
    NUM_B_TILES: int,
    cache_down_weight: bool,
    cache_gate_up_weight: bool,
    config: MXFP8MOEBwdConfig,
    d_gate_up_swizzle_mode: SwizzleMode,
    d_gate_up_t_swizzle_mode: SwizzleMode,
    down_proj_bias: Optional[nl.NkiTensor],
    down_proj_bias_grad: Optional[nl.NkiTensor],
    down_proj_weight_grad: nl.NkiTensor,
    down_weight_td: TensorDescriptor,
    expert_affinities_masked_grad: Optional[nl.NkiTensor],
    expert_affinities_masked_td: Optional[TensorDescriptor],
    expert_idx_broadcast: Optional[nl.NkiTensor],
    expert_idx_bufs: Optional[nl.NkiTensor],
    final_weight_grad_outputs: Optional[tuple],
    gate_and_up_proj_bias_grad: Optional[nl.NkiTensor],
    gate_up_proj_act_checkpoint_T_td: TensorDescriptor,
    gate_up_proj_weight_grad: nl.NkiTensor,
    gate_up_weight_td: TensorDescriptor,
    hidden_states_grad: nl.NkiTensor,
    hidden_states_t_swizzle_mode: SwizzleMode,
    hidden_states_td: TensorDescriptor,
    iota_vec: Optional[nl.NkiTensor],
    last_static_ordinal: int,
    num_shards: int,
    on_chip_weight_grad_accs: Optional[tuple],
    output_grad_swizzle_mode: SwizzleMode,
    output_grad_t_swizzle_mode: SwizzleMode,
    output_grad_td: TensorDescriptor,
    p3_lhs_pe: bool,
    p3_rhs_pe: bool,
    p4_lhs_pe: bool,
    p4_rhs_pe: bool,
    sbm: SbufManager,
    scaled_intermediate_checkpoint_T_td: Optional[TensorDescriptor],
    scaled_intermediate_t_swizzle_mode: SwizzleMode,
    shard_id: int,
    token_indices_bufs: Optional[list],
    token_position_to_id_td: Optional[TensorDescriptor],
):
    """Run the four GEMM phases for one block and write its gradients.

    Phase 1 recomputes the SwiGLU backward from the forward's checkpoints, phase 2
    writes this block's hidden-states gradient, and phases 3 and 4 accumulate the
    weight gradients across blocks.

    ``phase1_only`` stops after Phase 1 and returns its outputs; passing them back as
    ``phase1_outputs`` later runs Phases 2-4 (see :class:`_BwdBlockRunner`).
    """
    block_idx = 0 if ref.is_dynamic else ref.index
    block_scalar_offset = ref.index if ref.is_dynamic else None
    expert_idx_broadcast = inputs.expert_idx_broadcast
    # A shortened last block runs ref.rows rows; ref.block_size stays the block stride.
    B = ref.rows
    accumulate_weight_grad = inputs.accumulate_weight_grad
    expert_idx = inputs.expert_idx
    block_token_pos_to_id_full = inputs.block_token_pos_to_id_full
    hidden_states_block = inputs.hidden_states_block
    output_grad_block = inputs.output_grad_block
    hidden_states_block_T = inputs.hidden_states_block_T
    output_grad_block_T = inputs.output_grad_block_T
    scaled_intermediate_T = inputs.scaled_intermediate_T
    if not config.execution_mode.is_dense or ref.is_dynamic:
        # Routed gathers, and the dynamic path stages; both give a [B, H] block.
        phase1_output_grad = output_grad_block
    else:
        phase1_output_grad = output_grad_td.data
    output_grad_block_td = TensorDescriptor(
        data=phase1_output_grad,
        swizzle_mode=_fold_fast_dma(output_grad_swizzle_mode, config.fast_dma_transpose),
        quant_scheme=config.phase1_config.quant_scheme,
        disable_dma_transpose=not config.dma_transpose_enabled,
    )
    # Phase 1: Down projection output grad + SwiGLU backward
    """
    Phase 1 produces these natural-layout HBM outputs:
      - d_gate_up [B, 2, I_TP]: Phase 2 LHS (K=2*I_TP, or two K=I_TP terms) and Phase 3 RHS.
      - scaled_intermediate   [B, I_TP]:    Phase 4 LHS source; None when a
        scaled-intermediate checkpoint is passed.
    Phase 1 also produces d_gate_up_T [2*I_TP, B] unless Phase 3 consumes d_gate_up
    as K-by-F (dense or 1x32 with d_gate_up_t_swizzle_mode=PE).
    """

    if phase1_outputs is None:
        phase1_outputs = _compute_phase1_down_proj_output_grad_mxfp8(
            output_grad_td=output_grad_block_td,
            down_weight_td=cache.down if cache.down is not None else down_weight_td,
            gate_up_proj_act_checkpoint_td=inputs.gate_up_checkpoint,
            block_idx=block_idx,
            expert_idx=expert_idx,
            B=B,
            H=H,
            I_TP=I_TP,
            E=E,
            shard_id=shard_id,
            num_shards=num_shards,
            blocking=config.phase1_config,
            config=config,
            sbm=sbm,
            clamp_limits=config.clamp_limits,
            block_token_pos_to_id_full=block_token_pos_to_id_full,
            expert_affinities_masked=expert_affinities_masked_td.data
            if expert_affinities_masked_td is not None
            else None,
            expert_affinities_masked_grad=expert_affinities_masked_grad,
            expert_idx_broadcast=expert_idx_broadcast,
            scaled_intermediate_checkpoint_T_td=scaled_intermediate_checkpoint_T_td,
            output_grad_m_offset=block_idx * B if config.execution_mode.is_dense else 0,
            block_scalar_offset=block_scalar_offset,
            block_tag=ref.tag,
            cache_weight=cache_down_weight,
            store_d_gate_up_transpose=not p3_lhs_pe,
            down_proj_bias=down_proj_bias,
            block_stride=ref.block_size,
        )
        if phase1_only:
            return phase1_outputs
    d_gate_up, scaled_intermediate, d_gate_up_T, down_weightq_new = phase1_outputs

    # 1.0 while this block continues the previous block's expert, 0.0 on an expert's first
    # block: the on-chip weight-gradient sums restart there. Blocks reach here in order, and
    # the previous expert lives in SBUF, so a runtime-indexed block compares the same way.
    keep_expert_sum = None
    if on_chip_weight_grad_accs is not None:
        gate_up_sum, down_sum, previous_expert = on_chip_weight_grad_accs
        block_expert = expert_idx_broadcast[0:TILE_M, block_idx : block_idx + 1]
        keep_expert_sum = sbm.alloc_stack((TILE_M, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=keep_expert_sum, data1=block_expert, data2=previous_expert, op=nl.equal)
        nisa.tensor_copy(dst=previous_expert, src=block_expert)

    # Phase 2: Hidden states gradient (scatter to output)
    """
    Use combined d_gate_up[B, 2*I_TP] @ gate_up_weight[e][H, 2*I_TP].T → [B, H]
    This computes d_gate @ W_gate.T + d_up @ W_up.T in a single matmul, or in
    two for unquantized forward-natural (1x32) weights and their cached halves.
    """
    d_gate_up_2d_td = TensorDescriptor(
        data=d_gate_up.reshape((B, 2 * I_TP)),
        swizzle_mode=_fold_fast_dma(d_gate_up_swizzle_mode, config.fast_dma_transpose),
        quant_scheme=config.phase2_config.quant_scheme,
        disable_dma_transpose=not config.dma_transpose_enabled,
    )

    """
    Per-expert stride of gate_up_weight for _set_expert_offset_on_td:
    BF16 weights hold H * 2 * I_TP elements per expert. The legacy-DGT
    scalar_offset is in vector_size units (MATMUL_TILE_K_PHYSICAL = 128), so its
    stride is H * 2 * I_TP / MATMUL_TILE_K_PHYSICAL, and that offset must be float32
    for nisa.tensor_scalar compatibility in set_vector_offset. The F-row and K-row
    offset paths use effective_f_dim instead. Pre-quantized weights step by their
    data and scales rows per expert.
    """
    if gate_up_weight_td.scales is None:
        GATE_UP_EXPERT_STRIDE = (H * 2 * I_TP) // MATMUL_TILE_K_PHYSICAL
        GATE_UP_SCALES_EXPERT_STRIDE = None
    else:
        GATE_UP_EXPERT_STRIDE = gate_up_weight_td.data.shape[0] // E
        GATE_UP_SCALES_EXPERT_STRIDE = gate_up_weight_td.scales.shape[0] // E

    if not config.execution_mode.is_dense:
        _set_expert_offset_on_td(
            td=gate_up_weight_td,
            expert_idx_broadcast=expert_idx_broadcast,
            block_idx=block_idx,
            expert_stride=GATE_UP_EXPERT_STRIDE,
            scales_stride=GATE_UP_SCALES_EXPERT_STRIDE,
            # Per-expert dim-0 rows: F = H backward-natural, K = I_TP forward-natural, 2*I_TP/4 x4.
            effective_f_dim=(H if gate_up_weight_td.is_f_by_k else I_TP)
            if gate_up_weight_td.scales is None
            else 2 * I_TP // INTERLEAVE_FACTOR,
            name_prefix=f"gate_up_{ref.tag}",
            sbm=sbm,
        )

    gate_up_weightq_new = _compute_phase2_hidden_states_grad_mxfp8(
        d_gate_up_td=d_gate_up_2d_td,
        gate_up_weight_td=cache.gate_up if cache.gate_up is not None else gate_up_weight_td,
        hidden_states_grad=hidden_states_grad,
        block_token_pos_to_id_full=block_token_pos_to_id_full,
        B=B,
        H=H,
        I_TP=I_TP,
        shard_id=shard_id,
        num_shards=num_shards,
        blocking=config.phase2_config,
        config=config,
        sbm=sbm,
        block_token_offset=block_idx * B,
        block_scalar_offset=block_scalar_offset,
        cache_weight=cache_gate_up_weight,
        block_stride=ref.block_size,
    )

    # Phase 3: Gate/up weight gradient (accumulate)
    if p3_lhs_pe:
        phase3_d_gate_up_td = TensorDescriptor(
            data=d_gate_up.reshape((B, 2 * I_TP)),
            orientation=TensorOrientation.K_BY_F,
            swizzle_mode=SwizzleMode.PE,
            quant_scheme=config.phase3_config.quant_scheme,
            disable_dma_transpose=config.pe_transpose_only or not config.dma_transpose_enabled,
        )
    else:
        phase3_d_gate_up_td = TensorDescriptor(
            data=d_gate_up_T,
            swizzle_mode=_fold_fast_dma(d_gate_up_t_swizzle_mode, config.fast_dma_transpose),
            quant_scheme=config.phase3_config.quant_scheme,
            disable_dma_transpose=not config.dma_transpose_enabled,
        )
    if p3_rhs_pe:
        phase3_hidden_states_td = TensorDescriptor(
            data=hidden_states_block,
            orientation=TensorOrientation.K_BY_F,
            swizzle_mode=SwizzleMode.PE,
            quant_scheme=config.phase3_config.quant_scheme,
            disable_dma_transpose=config.pe_transpose_only or not config.dma_transpose_enabled,
        )
    else:
        phase3_hidden_states_td = TensorDescriptor(
            data=hidden_states_block_T,
            swizzle_mode=_fold_fast_dma(hidden_states_t_swizzle_mode, config.fast_dma_transpose),
            quant_scheme=config.phase3_config.quant_scheme,
            disable_dma_transpose=not config.dma_transpose_enabled,
        )

    _compute_phase3_gate_up_weight_grad_mxfp8(
        lhs_td=phase3_hidden_states_td,
        rhs_td=phase3_d_gate_up_td,
        gate_up_proj_weight_grad=gate_up_proj_weight_grad,
        expert_idx=expert_idx,
        B=B,
        H=H,
        I_TP=I_TP,
        shard_id=shard_id,
        num_shards=num_shards,
        blocking=config.phase3_config,
        config=config,
        sbm=sbm,
        accumulate_weight_grad=accumulate_weight_grad,
        gate_up_proj_weight_grad_dst=inputs.gate_up_proj_weight_grad_dst,
        on_chip_acc=None if on_chip_weight_grad_accs is None else (gate_up_sum, keep_expert_sum),
    )

    # Phase 4: Down projection weight gradient (accumulate)
    """
    Phase 4 normally prepares scaled_intermediate_T [I_TP, B] for an
    F-by-K load. Dense or 1x32 PE mode consumes scaled_intermediate [B, I_TP]
    directly through the selected scheme's K-by-F PE loader.
    """
    if not p4_rhs_pe:
        _transpose_block_to_hbm(
            src=scaled_intermediate,
            dst=scaled_intermediate_T,
            B=B,
            feature_dim=I_TP,
            shard_offset=0,
            sbm=sbm,
            transpose_mode=config.phase4_transpose_mode,
        )
        nisa.core_barrier(scaled_intermediate_T, (0, 1))

    if not p4_lhs_pe:
        nisa.core_barrier(output_grad_block_T, (0, 1))
    if p4_lhs_pe:
        phase4_output_grad_td = TensorDescriptor(
            data=output_grad_block,
            orientation=TensorOrientation.K_BY_F,
            swizzle_mode=SwizzleMode.PE,
            quant_scheme=config.phase4_config.quant_scheme,
            disable_dma_transpose=config.pe_transpose_only or not config.dma_transpose_enabled,
        )
    else:
        phase4_output_grad_td = TensorDescriptor(
            data=output_grad_block_T,
            swizzle_mode=_fold_fast_dma(output_grad_t_swizzle_mode, config.fast_dma_transpose),
            quant_scheme=config.phase4_config.quant_scheme,
            disable_dma_transpose=not config.dma_transpose_enabled,
        )
    if p4_rhs_pe:
        phase4_scaled_intermediate_td = TensorDescriptor(
            data=scaled_intermediate,
            orientation=TensorOrientation.K_BY_F,
            swizzle_mode=SwizzleMode.PE,
            quant_scheme=config.phase4_config.quant_scheme,
            disable_dma_transpose=config.pe_transpose_only or not config.dma_transpose_enabled,
        )
    else:
        phase4_scaled_intermediate_td = TensorDescriptor(
            data=scaled_intermediate_T,
            swizzle_mode=_fold_fast_dma(scaled_intermediate_t_swizzle_mode, config.fast_dma_transpose),
            quant_scheme=config.phase4_config.quant_scheme,
            disable_dma_transpose=not config.dma_transpose_enabled,
        )

    _compute_phase4_down_weight_grad_mxfp8(
        lhs_td=phase4_scaled_intermediate_td,
        rhs_td=phase4_output_grad_td,
        down_proj_weight_grad=down_proj_weight_grad,
        expert_idx=expert_idx,
        B=B,
        H=H,
        I_TP=I_TP,
        shard_id=shard_id,
        num_shards=num_shards,
        blocking=config.phase4_config,
        config=config,
        sbm=sbm,
        accumulate_weight_grad=accumulate_weight_grad,
        down_proj_weight_grad_dst=inputs.down_proj_weight_grad_dst,
        on_chip_acc=None if on_chip_weight_grad_accs is None else (down_sum, keep_expert_sum),
    )

    # Bias gradients: reduce over B dimension and accumulate per-expert.
    # The down-bias gradient must be affinity-weighted before the token
    # reduction (AFFINITY_ON_I). Routed blocks pass their gathered [B, H] output-grad
    # rows (rows_gathered) plus the block token indices, which the helper uses only to
    # gather the per-token affinities: a runtime-indexed (dynamic) block's loop body
    # cannot DMA-transpose a kernel input. Such a block is never the first. Dense
    # execution takes no bias (the wrapper rejects it), so its arm is never used.
    first_bias_block = block_idx == 0 and not ref.is_dynamic
    routed = not config.execution_mode.is_dense
    if down_proj_bias_grad != None:
        _compute_down_proj_bias_grad(
            down_proj_output_grad_hbm=output_grad_block if routed else output_grad_td.data,
            down_proj_bias_grad=down_proj_bias_grad,
            expert_idx=expert_idx,
            B_DIM=B,
            H_DIM=H,
            num_shards=num_shards,
            shard_id=shard_id,
            dtype=config.compute_dtype,
            sbm=sbm,
            block_token_pos_to_id_full=block_token_pos_to_id_full,
            skip_dma=config.skip_dma,
            block_idx=block_idx,
            iota_vec=iota_vec,
            expert_idx_broadcast=expert_idx_broadcast,
            expert_affinities_masked=expert_affinities_masked_td.data
            if expert_affinities_masked_td is not None
            else None,
            E=E,
            first_block=first_bias_block,
            rows_gathered=routed,
            accumulation_dtype=config.accumulation_dtype,
        )

    if gate_and_up_proj_bias_grad != None:
        _compute_gate_up_proj_bias_grad(
            gate_up_proj_output_grad_hbm=d_gate_up.reshape((B, 2, I_TP)),
            gate_and_up_proj_bias_grad=gate_and_up_proj_bias_grad,
            expert_idx=expert_idx,
            B=B,
            I_TP=I_TP,
            shard_id=shard_id,
            dtype=config.compute_dtype,
            sbm=sbm,
            block_idx=block_idx,
            iota_vec=iota_vec,
            expert_idx_broadcast=expert_idx_broadcast,
            first_block=first_bias_block,
            accumulation_dtype=config.accumulation_dtype,
        )

    if ref.static_ordinal != None:
        cache.down = down_weightq_new
        cache.gate_up = gate_up_weightq_new


class _Fp32Accumulators:
    """FP32 HBM accumulators standing in for lower-precision gradient outputs.

    Each accumulator is viewed as [rows, cols]. The block loop's two cores each write
    one half of the columns: phases 2-4 and the down bias shard on H, and every view's
    columns begin with the H axis, so a core's H half is a contiguous column range; the
    gate/up bias puts gate on core 0 and up on core 1. Each core zeroes and casts only
    the half it writes, so neither needs a barrier.
    """

    def __init__(self, num_shards: int, shard_id: int, sbm: SbufManager):
        kernel_assert(num_shards == LNC_CORES, f"FP32 accumulators split across {LNC_CORES} cores, got {num_shards}")
        self.shard_id = shard_id
        self.sbm = sbm
        self.entries = []  # (accumulator, output, rows, cols, cast)

    def accumulator_for(self, output: Optional[nl.NkiTensor], rows: int, cols: int, cast: bool = True):
        """Return the tensor to accumulate into in place of ``output``.

        That is ``output`` itself when it is None or already FP32, else a new FP32
        accumulator. :meth:`cast_to_outputs` casts it into ``output`` unless ``cast`` is
        False, in which case the block loop stores the final sum to ``output`` itself.
        """
        if output is None or output.dtype == nl.float32:
            return output
        kernel_assert(cols % LNC_CORES == 0, f"{cols} accumulator columns do not split across {LNC_CORES} cores")
        acc = nl.ndarray(output.shape, dtype=nl.float32, buffer=nl.shared_hbm)
        self.entries.append((acc, output, rows, cols, cast))
        return acc

    def _owned(self, tensor: nl.NkiTensor, rows: int, cols: int):
        """This core's [rows, cols / LNC_CORES] half of ``tensor`` viewed as [rows, cols]."""
        width = cols // LNC_CORES
        start = self.shard_id * width
        return tensor.reshape((rows, cols))[:, start : start + width]

    def zero(self):
        """Zero this core's half of every accumulator."""
        if not self.entries:
            return
        self.sbm.open_scope(name="Zero FP32 gradient accumulators")
        zeros = self.sbm.alloc_stack((nl.tile_size.pmax, _ZERO_TILE_COLS), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(zeros, value=0.0)
        for acc, _, rows, cols, _ in self.entries:
            owned = self._owned(acc, rows, cols)
            width = cols // LNC_CORES
            for row_start in range(0, rows, nl.tile_size.pmax):
                valid_rows = min(nl.tile_size.pmax, rows - row_start)
                for col_start in range(0, width, _ZERO_TILE_COLS):
                    valid_cols = min(_ZERO_TILE_COLS, width - col_start)
                    nisa.dma_copy(
                        dst=owned[row_start : row_start + valid_rows, col_start : col_start + valid_cols],
                        src=zeros[0:valid_rows, 0:valid_cols],
                    )
        self.sbm.close_scope()

    def cast_to_outputs(self):
        """Cast this core's half of every accumulator into its output, one HBM-to-HBM DMA each."""
        for acc, output, rows, cols, cast in self.entries:
            if cast:
                nisa.dma_copy(dst=self._owned(output, rows, cols), src=self._owned(acc, rows, cols))


# Helper Functions: Token Gather/Scatter and Transpose


def _gather_block_tokens(
    src: nl.NkiTensor,
    dst: nl.NkiTensor,
    token_indices: nl.NkiTensor,
    B: int,
    feature_dim: int,
    skip_dma: SkipMode,
    sbm: SbufManager,
    f_offset: int = 0,
    num_f: Optional[int] = None,
):
    """Gather tokens from src (non-transposed): src[token_ids, cols] → dst[B, cols].

    One indirect DMA per B-tile covers the whole column range: an indirect DMA
    costs about the same however wide its rows are, so slicing the row only adds DMAs.

    Args:
        src (nl.NkiTensor): [T, feature_dim], Source tensor in HBM.
        dst (nl.NkiTensor): [B, feature_dim], Destination tensor in HBM.
        token_indices (nl.NkiTensor): [TILE_M, NUM_B_TILES], Token indices in SBUF.
        B (int): Block size.
        feature_dim (int): Feature dimension (H).
        skip_dma (SkipMode): OOB handling.
        sbm (SbufManager): SBUF memory manager.
        f_offset (int): First column to gather.
        num_f (int): Columns to gather (default: through the end of the row).
    """
    NUM_B_TILES = div_ceil(B, TILE_M)
    num_f = feature_dim - f_offset if num_f is None else num_f

    for b_tile_idx in range(NUM_B_TILES):
        b_off = b_tile_idx * TILE_M
        actual_b = min(TILE_M, B - b_off)
        vec_ap = token_indices.ap(
            [[NUM_B_TILES, actual_b], [1, 1]],
            offset=b_tile_idx,
        )
        # TODO: make the row chunk tunable; a (128, H) tile is 14 KiB per partition at H=7168.
        tile = sbm.alloc_stack((actual_b, num_f), dtype=src.dtype, buffer=nl.sbuf)

        if skip_dma.skip_token:
            nisa.memset(tile, value=0)
        nisa.dma_copy(
            dst=tile,
            src=src.ap(
                pattern=[[feature_dim, actual_b], [1, num_f]],
                offset=f_offset,
                vector_offset=vec_ap,
                indirect_dim=0,
            ),
            oob_mode=nisa.oob_mode.skip if skip_dma.skip_token else nisa.oob_mode.error,
        )
        # The Sync queue also carries the weight loads the GEMMs wait on, in program order, so
        # this store (which waits on the indirect gather) goes on the Act queue's hardware DGE.
        nisa.dma_copy(
            dst=dst[b_off : b_off + actual_b, f_offset : f_offset + num_f],
            src=tile,
            **({} if in_dynamic_block_loop() else {"dge_mode": nisa.dge_mode.hwdge, "engine": nisa.engine.scalar}),
        )


def _gather_block_tokens_transposed(
    src: nl.NkiTensor,
    dst: nl.NkiTensor,
    token_indices: nl.NkiTensor,
    B: int,
    feature_dim: int,
    skip_dma: SkipMode,
    sbm: SbufManager,
    transpose_mode: Optional[TransposeMode] = None,
):
    """Gather tokens from src and store transposed: src[token_ids, :].T → dst[feature_dim, B].

    Uses dma_copy with int32 vector offsets to gather rows, then selects the
    configured transpose engine before storing to transposed HBM.

    Args:
        src (nl.NkiTensor): [T, feature_dim], Source tensor in HBM.
        dst (nl.NkiTensor): [feature_dim, B], Destination transposed tensor in HBM.
        token_indices (nl.NkiTensor): [TILE_M, NUM_B_TILES], Token indices in SBUF.
        B (int): Block size.
        feature_dim (int): Feature dimension (H).
        skip_dma (SkipMode): OOB handling.
        sbm (SbufManager): SBUF memory manager.
        transpose_mode (TransposeMode): Transpose engine.
    """
    NUM_B_TILES = div_ceil(B, TILE_M)
    NUM_F_TILES = div_ceil(feature_dim, TILE_M)
    use_dma = transpose_mode == TransposeMode.DMA

    for b_tile_idx in range(NUM_B_TILES):
        actual_b = min(TILE_M, B - b_tile_idx * TILE_M)
        vec_ap = token_indices.ap(
            [[NUM_B_TILES, actual_b], [1, 1]],
            offset=b_tile_idx,
        )

        col_offset = b_tile_idx * TILE_M
        for f_tile_idx in range(NUM_F_TILES):
            f_off = f_tile_idx * TILE_M
            actual_f = min(TILE_M, feature_dim - f_off)

            # Step 1: Gather [actual_b, actual_f] using dma_copy (int32 vector_offset)
            tile = sbm.alloc_stack((actual_b, actual_f), dtype=src.dtype, buffer=nl.sbuf)
            if skip_dma.skip_token:
                nisa.memset(tile, value=0)
            nisa.dma_copy(
                dst=tile,
                src=src.ap(
                    pattern=[[feature_dim, actual_b], [1, actual_f]],
                    offset=f_off,
                    vector_offset=vec_ap,
                    indirect_dim=0,
                ),
                oob_mode=nisa.oob_mode.skip if skip_dma.skip_token else nisa.oob_mode.error,
            )

            tile_t = sbm.alloc_stack((actual_f, actual_b), dtype=src.dtype, buffer=nl.sbuf)
            if use_dma:
                nisa.dma_transpose(dst=tile_t, src=tile)
            else:
                tile_t_psum = nl.ndarray((actual_f, actual_b), dtype=src.dtype, buffer=nl.psum)
                nisa.nc_transpose(dst=tile_t_psum, data=tile)
                nisa.tensor_copy(dst=tile_t, src=tile_t_psum, engine=nisa.scalar_engine)

            nisa.dma_copy(
                dst=dst[f_off : f_off + actual_f, col_offset : col_offset + actual_b],
                src=tile_t,
            )


def _load_contiguous_block_transposed(
    src: nl.NkiTensor,
    dst: nl.NkiTensor,
    B: int,
    feature_dim: int,
    sbm: SbufManager,
    transpose_mode: Optional[TransposeMode] = None,
):
    """Load contiguous [B, feature_dim] tiles and store them as [feature_dim, B]."""
    NUM_B_TILES = div_ceil(B, TILE_M)
    NUM_F_TILES = div_ceil(feature_dim, TILE_M)
    use_dma = transpose_mode == TransposeMode.DMA

    for b_tile_idx in range(NUM_B_TILES):
        b_off = b_tile_idx * TILE_M
        actual_b = min(TILE_M, B - b_off)
        for f_tile_idx in range(NUM_F_TILES):
            f_off = f_tile_idx * TILE_M
            actual_f = min(TILE_M, feature_dim - f_off)
            tile = sbm.alloc_stack((actual_b, actual_f), dtype=src.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dst=tile,
                src=src[b_off : b_off + actual_b, f_off : f_off + actual_f],
            )

            tile_t = sbm.alloc_stack((actual_f, actual_b), dtype=src.dtype, buffer=nl.sbuf)
            if use_dma:
                nisa.dma_transpose(dst=tile_t, src=tile)
            else:
                tile_t_psum = nl.ndarray((actual_f, actual_b), dtype=src.dtype, buffer=nl.psum)
                nisa.nc_transpose(dst=tile_t_psum, data=tile)
                nisa.tensor_copy(dst=tile_t, src=tile_t_psum, engine=nisa.scalar_engine)

            nisa.dma_copy(
                dst=dst[f_off : f_off + actual_f, b_off : b_off + actual_b],
                src=tile_t,
            )


def _transpose_block_to_hbm(
    src: nl.NkiTensor,
    dst: nl.NkiTensor,
    B: int,
    feature_dim: int,
    shard_offset: int,
    sbm: SbufManager,
    transpose_mode: Optional[TransposeMode] = None,
):
    """Transpose a [B, feature_dim] block to [feature_dim, B] in HBM.

    transpose_mode selects the mechanism:
      NC  (default): load [B,F]->SBUF, nc_transpose->PSUM, copy PSUM->SBUF, store [F,B]->HBM.
                     Uses the PE array for the transpose (burns PE cycles).
      DMA          : load [B,F]->SBUF, then per 128-column tile an SBUF->SBUF dma_transpose
                     and a dma_copy of the [f,b] tile to HBM — no nc_transpose, no PSUM hop.
                     Moves the transpose off the PE onto the (often idle) DMA engine.

    Args:
        src (nl.NkiTensor): [B, feature_dim], Source block in HBM.
        dst (nl.NkiTensor): [feature_dim, B], Destination transposed block in HBM.
        B (int): Block size.
        feature_dim (int): Feature dimension.
        shard_offset (int): Offset for sharding. Unused.
        sbm (SbufManager): SBUF memory manager.
        transpose_mode (TransposeMode): Transpose engine.
    """
    NUM_B_TILES = div_ceil(B, TILE_M)
    NUM_F_TILES = div_ceil(feature_dim, TILE_M)
    use_dma = transpose_mode == TransposeMode.DMA

    for b_tile_idx in range(NUM_B_TILES):
        b_off = b_tile_idx * TILE_M
        actual_b = min(TILE_M, B - b_off)
        row_tile = sbm.alloc_stack((actual_b, feature_dim), dtype=src.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=row_tile, src=src[b_off : b_off + actual_b, 0:feature_dim])
        for f_tile_idx in range(NUM_F_TILES):
            f_off = f_tile_idx * TILE_M
            actual_f = min(TILE_M, feature_dim - f_off)
            sub = row_tile[:, f_off : f_off + actual_f]

            if use_dma:
                # DMA-engine transpose OFF the PE. dma_transpose requires an SBUF dst, so
                # transpose SBUF->SBUF then dma_copy the [f,b] tile to HBM. No PE, no PSUM.
                tile_t = sbm.alloc_stack((actual_f, actual_b), dtype=src.dtype, buffer=nl.sbuf)
                nisa.dma_transpose(dst=tile_t, src=sub)
                nisa.dma_copy(dst=dst[f_off : f_off + actual_f, b_off : b_off + actual_b], src=tile_t)
            else:
                # NC path: transpose on PE (PSUM dst routes to PE; SBUF dst routes to DVE
                # which caps at 32x32). Tiles up to 128x128 use PE.
                tile_t_psum = nl.ndarray((actual_f, actual_b), dtype=src.dtype, buffer=nl.psum)
                nisa.nc_transpose(dst=tile_t_psum, data=sub)
                # PSUM -> SBUF before DMA (HBM cannot read directly from PSUM). Alternate the
                # copy across scalar/vector engines to relieve the scalar-COPY bottleneck.
                tile_t = sbm.alloc_stack((actual_f, actual_b), dtype=src.dtype, buffer=nl.sbuf)
                # TODO: Use the base nc_transpose wrapper's ratio-based Scalar/Vector drain selection.
                drain_engine = nisa.scalar_engine if (f_tile_idx % 2 == 0) else nisa.vector_engine
                nisa.tensor_copy(dst=tile_t, src=tile_t_psum, engine=drain_engine)
                nisa.dma_copy(dst=dst[f_off : f_off + actual_f, b_off : b_off + actual_b], src=tile_t)
