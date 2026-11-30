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

"""MXFP8 backward pass kernel entry point for blockwise MoE matrix multiplication."""

from typing import Optional, Union

import nki.isa as nisa
import nki.language as nl
from nki.dtype import float8_e4m3fn_x4

from ....core.utils.kernel_assert import kernel_assert
from ....core.utils.kernel_helpers import div_ceil
from ...mlp_mxfp8._common_utils import TILE_M, get_tile_sizes
from ...moe.bwd.moe_bwd_parameters import (
    ActFnType,
    AffinityOption,
    ShardOption,
    SkipMode,
)
from ...mxfp_utils.mxfp8_utils._dyn_blocks import LNC_CORES, tail_sizes_for
from ...mxfp_utils.mxfp8_utils._quantize_mxfp8_utils import INTERLEAVE_FACTOR, MX_PARTITION_SIZE
from ...mxfp_utils.mxfp8_utils.common_dataclasses import (
    LncShardingMode,
    QuantScheme,
    SwizzleMode,
    TensorDescriptor,
    TensorOrientation,
    _fold_fast_dma,
)
from .._config_cache import get_cached_moe_block_configs, get_cached_moe_bwd_config
from .._config_helpers import (
    BWD_PHASE_NAMES,
    copy_config,
    input_shape_from_tensors,
    make_moe_config_key,
    phase_block_configs,
    phases_for_size,
    validate_token_offset,
    view_prequantized_weight_as_x4,
    with_phases,
)
from .._expert_windows import (
    ExpertSlot,
    ExpertStack,
    expert_entry,
    expert_view,
    keep_owned_rows,
    run_expert_windows,
    validate_expert_windows,
    window_leading_rows,
    zero_fill,
)
from ..config_helpers import ExecutionMode
from .bwmm_bwd_dropless_mxfp8 import _phase1_splits_block_rows, blockwise_mm_bwd_dropless_mxfp8
from .config import _OPERAND_SWIZZLE_MODE_NAMES, MXFP8MOEBwdConfig, TransposeMode


def blockwise_mm_bwd_mxfp8(
    # --- Input tensors (MLP mode passes None for the routing tensors and affinities) ---
    hidden_states: nl.NkiTensor,
    expert_affinities_masked: Optional[nl.NkiTensor],
    gate_up_proj_weight: nl.NkiTensor,
    down_proj_weight: nl.NkiTensor,
    token_position_to_id: Optional[nl.NkiTensor],
    block_to_expert: Optional[nl.NkiTensor],
    output_hidden_states_grad: nl.NkiTensor,
    block_size: int = 4096,
    # --- Checkpoint tensors: gate_up_proj_act_checkpoint_T is required, the others must be None ---
    gate_up_proj_act_checkpoint_T: Optional[nl.NkiTensor] = None,
    gate_act_checkpoint_T: Optional[nl.NkiTensor] = None,
    intermediate_checkpoint_T: Optional[nl.NkiTensor] = None,
    scaled_intermediate_checkpoint_T: Optional[nl.NkiTensor] = None,
    # Down projection activation checkpoint for AFFINITY_ON_H, which is not supported: must be None.
    down_proj_act_checkpoint: Optional[nl.NkiTensor] = None,
    # --- Fused kernel configuration (all non-tensor knobs live here) ---
    config: Optional[MXFP8MOEBwdConfig] = None,
    # --- Optional pre-quantized weight scales ---
    gate_up_weight_scales: Optional[nl.NkiTensor] = None,
    down_weight_scales: Optional[nl.NkiTensor] = None,
    # --- Hardware dynamic block loop ---
    num_valid_tokens: Optional[nl.NkiTensor] = None,
    token_offset: Optional[nl.NkiTensor] = None,
    # --- Forward down bias (required exactly when config.bias=True) ---
    down_proj_bias: Optional[nl.NkiTensor] = None,
    # --- Optional caller-owned gradient buffers (see config.skip_grad_initialization) ---
    hidden_states_grad_out: Optional[nl.NkiTensor] = None,
    expert_affinities_masked_grad_out: Optional[nl.NkiTensor] = None,
    gate_up_proj_weight_grad_out: Optional[nl.NkiTensor] = None,
    down_proj_weight_grad_out: Optional[nl.NkiTensor] = None,
    gate_and_up_proj_bias_grad_out: Optional[nl.NkiTensor] = None,
    down_proj_bias_grad_out: Optional[nl.NkiTensor] = None,
) -> tuple:
    """
    MXFP8 backward pass for blockwise Mixture of Experts on trn3 with LNC2.

    Computes the gradients of a gated-MLP MoE layer (hidden states, expert affinities,
    gate/up and down weights, and with config.bias the biases) using MXFP8 quantized
    matrix multiplication, one block of B tokens at a time. config.execution_mode picks
    how blocks map to tokens. DENSE_MOE, the default (also when config is None), runs one
    expert over contiguous token blocks and never reads the routing tensors. ROUTED_MOE
    gathers each block's tokens through token_position_to_id and takes its expert from
    block_to_expert; a routed caller must set it. MLP runs one expert without routing
    tensors, affinities or dynamic blocks.

    Only weights (gate_up_proj_weight, down_proj_weight) support pre-quantized
    MXFP8 inputs. Activations (hidden_states, output_hidden_states_grad) must be
    BF16 or FP16. With one token_offset entry per expert (E > 1), the experts' rows
    are packed back to back and each expert runs over the forward's static window for it.

    Supported range (checked at entry):
        - A launch grid of exactly 2 programs (LNC2 on trn3).
        - H and I_TP: multiples of 32 with QuantScheme._1x32, or with WRAPX when every
          BF16 operand loads through fast DGT (config.fast_dma_transpose, no PE-swizzle
          operand); otherwise multiples of 128.
        - B (block_size): a positive multiple of 128. DENSE_MOE and MLP need E == 1 and
          T divisible by B; MLP needs T / B in {1, 2}.
        - ActFnType.SiLU or ActFnType.Swish, AffinityOption.AFFINITY_ON_I,
          ShardOption.SHARD_ON_FREE, compute_dtype BF16, FP8 float8_e4m3fn_x4.
        - config.bias and config.skip_grad_initialization: ROUTED_MOE only. A token_offset
          needs DENSE_MOE.
        - BF16 WRAPX weights with SwizzleMode.PE: dense execution with E == 1 only.
        - Phase config tile_k: 128, 256 or 512.

    TODO: Specify intended usage range (e.g., recommended T, H, I_TP, B, E ranges
    where this kernel is performance-optimized).

    Dimensions:
        T: Total number of input tokens (after linearizing across batch dimension)
        H: Hidden dimension size
        I_TP: Intermediate size / tensor parallel degree
        E: Number of experts
        B: Number of tokens per block (block_size)
        N: Total number of blocks. Routed: token_position_to_id.shape[0] / B (a dropless
            routing has ((T*TopK - (E-1) )/ B + E-1) blocks). Dense and MLP: T / B.

    Args:
        hidden_states (nl.NkiTensor): [T, H], Input hidden states (BF16 or FP16) on HBM.
        expert_affinities_masked (Optional[nl.NkiTensor]): [T * E, 1], Expert affinities on HBM.
            [E, T, 1] with an [E] token_offset (E > 1), as the forward got them. None in MLP mode.
        gate_up_proj_weight (nl.NkiTensor): Raw BF16 gate/up weights on HBM.
            Backward-natural [E,H,2,I_TP] is the default; set
            config.gate_up_weight_td.orientation=K_BY_F for forward-natural
            [E,I_TP,2,H]. When gate_up_weight_scales is provided the weight is
            pre-quantized MXFP8 (K=2*I_TP): FP8 [E, 2*I_TP/4, H*4] as returned by
            quantize_mxfp8, or the same bytes as x4 [E, 2*I_TP/4, H].
        down_proj_weight (nl.NkiTensor): Raw BF16 down weights on HBM.
            Backward-natural [E,I_TP,H] is the default; set
            config.down_weight_td.orientation=K_BY_F for forward-natural
            [E,H,I_TP]. When down_weight_scales is provided the weight is
            pre-quantized MXFP8 (K=H): FP8 [E, H/4, I_TP*4] as returned by
            quantize_mxfp8, or the same bytes as x4 [E, H/4, I_TP].
        token_position_to_id (Optional[nl.NkiTensor]): [N * B] int32, Token position to
            block mapping (ROUTED_MOE). Use a dummy [1] tensor with ExecutionMode.DENSE_MOE
            (the dense path derives blocks from contiguous token order and never reads it)
            and None with ExecutionMode.MLP.
        block_to_expert (Optional[nl.NkiTensor]): [N, 1] int32, Expert index per block
            (ROUTED_MOE). Use a dummy [1, 1] tensor with ExecutionMode.DENSE_MOE and None
            with ExecutionMode.MLP.
        output_hidden_states_grad (nl.NkiTensor): [T, H], Upstream gradient (BF16 or FP16) from output.
        block_size (int): Number of tokens per block, any positive multiple of 128.
            The config cache is keyed by block_size, not T.
        gate_up_proj_act_checkpoint_T (nl.NkiTensor): Required, despite the None default:
            recomputing the gate and up activations is not supported. Checkpointed gate/up
            activations in token-major [N, 2, B, I_TP] layout ([E, N, 2, B, I_TP], the
            forward's, with an [E] token_offset)
            (gate_pre = checkpoint[block, 0], up = checkpoint[block, 1]).
        gate_act_checkpoint_T (Optional[nl.NkiTensor]): Must be None (not supported). Reserved
            for a pre-computed [N, I_TP, B] SiLU(gate_pre); the kernel recomputes it per
            block from gate_up_proj_act_checkpoint_T.
        intermediate_checkpoint_T (Optional[nl.NkiTensor]): Must be None (not supported).
            Reserved for a pre-computed [N, I_TP, B] gate_act * up; the kernel recomputes
            it per block.
        scaled_intermediate_checkpoint_T (Optional[nl.NkiTensor]): Must be None (not
            supported). Reserved for a pre-computed [N, I_TP, B] intermediate *
            expert_affinity (Affinity I mode) saved from the forward pass. Phase 4 uses
            the scaled_intermediate Phase 1 computes (already EA-scaled under
            AFFINITY_ON_I).
        down_proj_act_checkpoint (Optional[nl.NkiTensor]): Must be None. Reserved for the
            [N, B, H] output_grad * expert_affinity checkpoint of Affinity H mode, which is
            not supported.
        num_valid_tokens (Optional[nl.NkiTensor]): [1] int32, how many leading rows of
            hidden_states hold real tokens. Enables the hardware dynamic block loop.
            Real tokens MUST be the leading rows. Values above T are clamped to T.
            Routed MoE counts rows of token_position_to_id instead, as in the forward.
            Not supported with ExecutionMode.MLP. The last dynamic block
            is shortened as in the forward, reads only those checkpoint rows, and
            runs the phase configs cached for its size, if any.
            hidden_states_grad rows and expert_affinities_masked_grad entries past
            the effective count are UNDEFINED; give the forward the same count.
            [E] int32, one count per expert, with an [E] token_offset.
        token_offset (Optional[nl.NkiTensor]): [E] int32, the forward's window starts,
            one per expert; requires ExecutionMode.DENSE_MOE and config.num_static_block
            >= 1 (the window length in blocks). Pass the same values, num_valid_tokens and
            config.num_static_block as the forward. With one entry, gradient rows outside the window are
            UNDEFINED. With E > 1 (ascending offsets), each expert runs over its window
            in turn, writing its rows into hidden_states_grad (hidden_states_grad_out
            when given) as the forward does its output. expert_affinities_masked_grad
            is [E, T, 1], zero outside the rows each expert owns: [token_offset[e],
            token_offset[e] + num_valid_tokens[e]), or up to the next expert's start (the
            buffer end for the last) without num_valid_tokens. It and the weight
            gradients are written per expert straight into the *_grad_out buffers when
            given. The checkpoints and weight scales go to each expert's call by
            expert. Bias is unsupported (dense).
        down_proj_bias (Optional[nl.NkiTensor]): [E, H] down bias the forward applied, in
            hidden_states' dtype, required exactly when config.bias=True. The forward scales
            x @ W_down + b by the affinity, so the affinity gradient adds dY . b for each
            token's expert.
        config (Optional[MXFP8MOEBwdConfig]): fused backward configuration carrying every
            non-tensor knob — compute/quant dtypes, activation, sharding + affinity
            placement, the four per-phase matmul configs (which own their own blocking,
            spill/reload and scale packing), the P3/P4 transpose modes, the per-operand
            swizzle modes, clamp limits, skip-DMA mode, the execution mode, and the
            accumulation / grad-init / fast-DMA flags. When None a default
            ``MXFP8MOEBwdConfig()`` is used, so the framework can call the kernel with
            only the tensors + ``block_size``; its execution_mode is DENSE_MOE.
            See ``MXFP8MOEBwdConfig`` for per-field
            docs and defaults. Each phase of a block of R rows (block_size, or a
            shortened dynamic last block) runs its config.<phase>_block_configs
            entry for R, else the cache entry for R, else the default. A shortened
            block with neither for any phase runs the whole blocks' defaults.
        gate_up_weight_scales (Optional[nl.NkiTensor]): [E, 2*I_TP/32, H] float8_e8m0fnu
            MXFP8 scales of the pre-quantized gate/up weight: one per 32 rows of K=2*I_TP,
            in the dense HBM layout quantize_mxfp8 writes. Passing them selects the
            pre-quantized path. The kernel reads them as [E * shape[1], shape[2]] with
            shape[1] rows per expert; their shape and dtype are not checked.
        down_weight_scales (Optional[nl.NkiTensor]): [E, H/32, I_TP] float8_e8m0fnu MXFP8
            scales of the pre-quantized down weight (K=H), laid out and read like
            gate_up_weight_scales.
        hidden_states_grad_out (Optional[nl.NkiTensor]): [T, H] buffer, in hidden_states' dtype,
            that receives (and is returned as) hidden_states_grad.
        expert_affinities_masked_grad_out (Optional[nl.NkiTensor]): [T * E, 1] buffer, in
            expert_affinities_masked's dtype, for expert_affinities_masked_grad; [E, T, 1]
            with an [E] token_offset (E > 1).
        gate_up_proj_weight_grad_out (Optional[nl.NkiTensor]): [E, H, 2, I_TP] BF16 buffer for
            gate_up_proj_weight_grad.
        down_proj_weight_grad_out (Optional[nl.NkiTensor]): [E, I_TP, H] BF16 buffer for
            down_proj_weight_grad.
        gate_and_up_proj_bias_grad_out (Optional[nl.NkiTensor]): [E, 2, I_TP] buffer, in
            config.compute_dtype, for gate_and_up_proj_bias_grad (config.bias=True).
        down_proj_bias_grad_out (Optional[nl.NkiTensor]): [E, H] buffer, in
            config.compute_dtype, for down_proj_bias_grad (config.bias=True). Routed
            execution accumulates every block into the *_grad_out buffers, so they must
            start at zero. With config.skip_grad_initialization (routed only) the caller
            zeroes them, and every gradient the call returns needs one; otherwise the
            kernel does. Dense execution initializes each gradient from its first block,
            so its buffers need no zeroing. MLP mode takes no affinity-gradient buffer.

    Returns:
        tuple: Gradient tensors. ROUTED_MOE and DENSE_MOE return the first four, plus the
        two bias gradients when config.bias=True (routed only). MLP mode returns
        (hidden_states_grad, gate_up_proj_weight_grad, down_proj_weight_grad).
            - hidden_states_grad (nl.NkiTensor): [T, H], Gradient for hidden states.
            - expert_affinities_masked_grad (nl.NkiTensor): [T * E, 1], Gradient for affinities;
              [E, T, 1] with an [E] token_offset (E > 1).
            - gate_up_proj_weight_grad (nl.NkiTensor): [E, H, 2, I_TP] BF16, Gradient for gate/up
              weights, backward-natural for either weight orientation.
            - down_proj_weight_grad (nl.NkiTensor): [E, I_TP, H] BF16, Gradient for down weights,
              backward-natural for either weight orientation.
            - gate_and_up_proj_bias_grad (nl.NkiTensor, optional): [E, 2, I_TP], if bias=True.
            - down_proj_bias_grad (nl.NkiTensor, optional): [E, H], if bias=True.

    Pseudocode:
        # Weights in backward-natural layout: W_down[e] [I_TP, H], W_gate_up[e] [H, 2*I_TP].
        # An [E] token_offset (E > 1) runs everything below once per expert e, over its
        # window, with its slice of the weights, affinities, checkpoint and gradients.
        zero the gradient outputs (ROUTED_MOE, unless config.skip_grad_initialization)
        blocks = range(N); with a [1] token_offset, the config.num_static_block blocks from
                 the block holding token_offset; with num_valid_tokens, config.num_static_block
                 static blocks, then a dynamic loop over the blocks that hold valid rows, the
                 last one shortened to the smallest of B/4, B/2, B (whole tiles) that covers them

        for block in blocks:
            expert = block_to_expert[block] if ROUTED_MOE else 0
            tokens = token_position_to_id[block] if ROUTED_MOE else the block's contiguous rows
            ea = expert_affinities_masked[tokens * E + expert] (MLP: no affinity)
            gate_pre, up = checkpoint[block, 0], checkpoint[block, 1]

            Phase 1: d_intermediate = output_grad[tokens] @ W_down[expert].T      # [B, I_TP]
                     affinity_grad[tokens * E + expert] = sum_i(d_intermediate * act(gate_pre) * up)
                         (+ output_grad[tokens] . b_down[expert] with config.bias)
                     d_intermediate *= ea
                     d_gate = d_intermediate * act'(gate_pre) * up
                     d_up = d_intermediate * act(gate_pre)
                     scaled_intermediate = act(gate_pre) * up * ea                # [B, I_TP]

            Phase 2: hidden_states_grad[tokens] (+)= d_gate_up @ W_gate_up[expert].T  # [B, H]

            Phase 3: dW_gate_up[expert] += hidden_states[tokens].T @ d_gate_up   # [H, 2*I_TP]

            Phase 4: dW_down[expert] += scaled_intermediate.T @ output_grad[tokens]  # [I_TP, H]

            config.bias: accumulate down_proj_bias_grad[expert] from output_grad[tokens]
                         and gate_and_up_proj_bias_grad[expert] from d_gate_up

        Phase 1 splits I_TP (or the block's rows) and Phases 2-4 split H across the two cores.
    """
    if token_offset == None or token_offset.shape[0] == 1:
        return _blockwise_mm_bwd_mxfp8(
            hidden_states=hidden_states,
            expert_affinities_masked=expert_affinities_masked,
            gate_up_proj_weight=gate_up_proj_weight,
            down_proj_weight=down_proj_weight,
            token_position_to_id=token_position_to_id,
            block_to_expert=block_to_expert,
            output_hidden_states_grad=output_hidden_states_grad,
            block_size=block_size,
            gate_up_proj_act_checkpoint_T=gate_up_proj_act_checkpoint_T,
            gate_act_checkpoint_T=gate_act_checkpoint_T,
            intermediate_checkpoint_T=intermediate_checkpoint_T,
            scaled_intermediate_checkpoint_T=scaled_intermediate_checkpoint_T,
            down_proj_act_checkpoint=down_proj_act_checkpoint,
            config=config,
            gate_up_weight_scales=gate_up_weight_scales,
            down_weight_scales=down_weight_scales,
            num_valid_tokens=num_valid_tokens,
            token_offset=token_offset,
            down_proj_bias=down_proj_bias,
            hidden_states_grad_out=hidden_states_grad_out,
            expert_affinities_masked_grad_out=expert_affinities_masked_grad_out,
            gate_up_proj_weight_grad_out=gate_up_proj_weight_grad_out,
            down_proj_weight_grad_out=down_proj_weight_grad_out,
            gate_and_up_proj_bias_grad_out=gate_and_up_proj_bias_grad_out,
            down_proj_bias_grad_out=down_proj_bias_grad_out,
        )

    # Several experts packed back to back: the one-call kernel once per expert, every
    # call writing its window's hidden-state gradient rows into one shared buffer.
    config = MXFP8MOEBwdConfig() if config == None else config
    T, H = hidden_states.shape
    num_experts = token_offset.shape[0]
    validate_expert_windows(
        expert_affinities_masked=expert_affinities_masked,
        gate_up_proj_weight=gate_up_proj_weight,
        down_proj_weight=down_proj_weight,
        token_offset=token_offset,
        T=T,
        execution_mode=config.execution_mode,
        num_valid_tokens=num_valid_tokens,
        bias=config.bias,
        num_static_block=config.num_static_block,
    )
    kernel_assert(
        gate_up_proj_act_checkpoint_T == None
        or (len(gate_up_proj_act_checkpoint_T.shape) == 5 and gate_up_proj_act_checkpoint_T.shape[0] == num_experts),
        f"several experts' windows need the forward's [E={num_experts}, N, 2, B, I_TP] gate_up_proj_act_checkpoint_T, "
        f"got {None if gate_up_proj_act_checkpoint_T == None else tuple(gate_up_proj_act_checkpoint_T.shape)}",
    )
    hidden_states_grad = hidden_states_grad_out
    if hidden_states_grad == None:
        hidden_states_grad = nl.ndarray((T, H), dtype=hidden_states.dtype, buffer=nl.shared_hbm)

    def expert_kwargs(expert_idx):
        return dict(
            hidden_states=hidden_states,
            expert_affinities_masked=expert_affinities_masked[expert_idx],
            gate_up_proj_weight=expert_entry(gate_up_proj_weight, expert_idx),
            down_proj_weight=expert_entry(down_proj_weight, expert_idx),
            token_position_to_id=token_position_to_id,
            block_to_expert=block_to_expert,
            output_hidden_states_grad=output_hidden_states_grad,
            block_size=block_size,
            gate_up_proj_act_checkpoint_T=expert_view(gate_up_proj_act_checkpoint_T, expert_idx),
            gate_act_checkpoint_T=expert_view(gate_act_checkpoint_T, expert_idx),
            intermediate_checkpoint_T=expert_view(intermediate_checkpoint_T, expert_idx),
            scaled_intermediate_checkpoint_T=expert_view(scaled_intermediate_checkpoint_T, expert_idx),
            down_proj_act_checkpoint=expert_view(down_proj_act_checkpoint, expert_idx),
            config=config,
            gate_up_weight_scales=expert_entry(gate_up_weight_scales, expert_idx),
            down_weight_scales=expert_entry(down_weight_scales, expert_idx),
            num_valid_tokens=expert_entry(num_valid_tokens, expert_idx),
            token_offset=expert_entry(token_offset, expert_idx),
            down_proj_bias=expert_entry(down_proj_bias, expert_idx),
            hidden_states_grad_out=hidden_states_grad,
            expert_affinities_masked_grad_out=affinity_grads.slot(expert_idx),
            gate_up_proj_weight_grad_out=gate_up_grads.slot(expert_idx, keeps_expert_axis=True),
            down_proj_weight_grad_out=down_grads.slot(expert_idx, keeps_expert_axis=True),
        )

    # The per-expert gradients ([T, 1] affinities, [1, ...] weights; no bias, rejected
    # above) go straight into [E, ...] stacks, the caller's buffers or new ones, through
    # each call's *_grad_out. The affinity stack starts zeroed: a call writes only its
    # window's rows, and keeps only the rows its expert owns.
    affinity_grads = ExpertStack("expert_affinities_masked_grad_out", num_experts, expert_affinities_masked_grad_out)
    gate_up_grads = ExpertStack("gate_up_proj_weight_grad_out", num_experts, gate_up_proj_weight_grad_out)
    down_grads = ExpertStack("down_proj_weight_grad_out", num_experts, down_proj_weight_grad_out)
    if affinity_grads.tensor == None:
        affinity_grads.tensor = nl.ndarray(
            (num_experts, T, 1), dtype=expert_affinities_masked.dtype, buffer=nl.shared_hbm
        )
    kernel_assert(
        tuple(affinity_grads.tensor.shape) == (num_experts, T, 1),
        f"expert_affinities_masked_grad_out must be [E={num_experts}, T={T}, 1] with several experts' windows, "
        f"got {tuple(affinity_grads.tensor.shape)}",
    )
    zero_fill(affinity_grads.tensor)

    def keep_expert_rows(expert_idx, outputs):
        keep_owned_rows(
            grad=affinity_grads.tensor[expert_idx],
            token_offset=token_offset,
            num_valid_tokens=num_valid_tokens,
            expert_idx=expert_idx,
        )

    run_expert_windows(
        _blockwise_mm_bwd_mxfp8,
        expert_kwargs,
        token_offset,
        shared=(hidden_states_grad,),
        leading_rows=window_leading_rows(
            T=T,
            block_size=block_size,
            num_static_block=config.num_static_block,
            has_dynamic=num_valid_tokens != None,
        ),
        after_each=keep_expert_rows,
    )
    for grads in (gate_up_grads, down_grads):
        nisa.core_barrier(grads.tensor, (0, 1))
    return hidden_states_grad, affinity_grads.tensor, gate_up_grads.tensor, down_grads.tensor


def _weight_orientation(config_td: Optional[TensorDescriptor]) -> TensorOrientation:
    """Resolve an optional config descriptor to the raw BF16 input orientation."""
    if config_td is None:
        return TensorOrientation.F_BY_K
    return config_td.orientation


def _build_bf16_weight_td(
    data: nl.NkiTensor,
    config_td: Optional[TensorDescriptor],
    f_by_k_shape: tuple,
    k_by_f_shape: tuple,
    swizzle_mode: SwizzleMode,
    quant_scheme: QuantScheme,
) -> TensorDescriptor:
    """Attach layout metadata and reshape one raw BF16 weight."""
    orientation = _weight_orientation(config_td)
    return TensorDescriptor(
        data=data.reshape(k_by_f_shape if orientation == TensorOrientation.K_BY_F else f_by_k_shape),
        swizzle_mode=swizzle_mode,
        quant_scheme=quant_scheme,
        orientation=orientation,
    )


def _wrapx_operands_fast_dgt(
    config: MXFP8MOEBwdConfig,
    unset_swizzle_modes: list,
    gate_up_weight_quantized: bool = False,
    down_weight_quantized: bool = False,
) -> bool:
    """Whether every WRAPX BF16 operand can load through fast DGT: fast DMA transpose is on
    and each swizzle mode is DGT or left unset (unset modes resolve to DGT for H or I_TP not
    a multiple of 128). A pre-quantized weight is loaded by dma_copy, so its mode is ignored."""
    skipped = set(unset_swizzle_modes)
    if gate_up_weight_quantized:
        skipped.add("gate_up_weight_swizzle_mode")
    if down_weight_quantized:
        skipped.add("down_weight_swizzle_mode")
    return (
        config.quant_scheme == QuantScheme.WRAPX
        and config.fast_dma_transpose
        and not config.pe_transpose_only
        and all(name in skipped or getattr(config, name) == SwizzleMode.DGT for name in _OPERAND_SWIZZLE_MODE_NAMES)
    )


def _validate_kernel_options(
    config: MXFP8MOEBwdConfig,
    down_proj_act_checkpoint: Optional[nl.NkiTensor],
    E: int,
    gate_act_checkpoint_T: Optional[nl.NkiTensor] = None,
    intermediate_checkpoint_T: Optional[nl.NkiTensor] = None,
    scaled_intermediate_checkpoint_T: Optional[nl.NkiTensor] = None,
    gate_up_weight_scales: Optional[nl.NkiTensor] = None,
    down_weight_scales: Optional[nl.NkiTensor] = None,
    down_proj_bias: Optional[nl.NkiTensor] = None,
    expert_affinities_masked_grad_out: Optional[Union[nl.NkiTensor, ExpertSlot]] = None,
) -> None:
    """Validate kernel-level options against the feature set this entry supports.

    Options this entry does not support are rejected here so callers fail loudly
    instead of silently getting wrong gradients. TODOs flag the features still to
    be implemented.
    """
    kernel_assert(
        config.execution_mode != ExecutionMode.MLP or expert_affinities_masked_grad_out == None,
        "MLP mode has no affinity gradient, so expert_affinities_masked_grad_out must be None",
    )
    kernel_assert(
        not (config.skip_grad_initialization and config.execution_mode.is_dense),
        "skip_grad_initialization is routed-only: dense blocks initialize every gradient themselves",
    )

    # SHARD_ON_HIDDEN is only valid with AFFINITY_ON_I — the H-shard reduce-scatter
    # on B tiles assumes the gate/up function produces the per-token EA grad inline.
    if config.shard_option == ShardOption.SHARD_ON_HIDDEN:
        kernel_assert(
            config.affinity_option == AffinityOption.AFFINITY_ON_I,
            f"SHARD_ON_HIDDEN only supports AFFINITY_ON_I, got config.affinity_option={config.affinity_option}",
        )

    # TODO: support AFFINITY_ON_H (down_proj_act_checkpoint consumption, separate
    # EA-grad function).
    kernel_assert(
        config.affinity_option == AffinityOption.AFFINITY_ON_I,
        "blockwise_mm_bwd_mxfp8 currently only supports AFFINITY_ON_I, "
        f"got config.affinity_option={config.affinity_option}",
    )

    # TODO: support SHARD_ON_HIDDEN once the H-shard reduce-scatter and
    # per-core B-tile partitioning are wired into the MXFP8 dropless impl.
    kernel_assert(
        config.shard_option == ShardOption.SHARD_ON_FREE,
        f"blockwise_mm_bwd_mxfp8 currently only supports SHARD_ON_FREE, got config.shard_option={config.shard_option}",
    )

    kernel_assert(
        config.clamp_limits != None,
        "config.clamp_limits must not be None",
    )
    kernel_assert(
        config.activation_type in (ActFnType.SiLU, ActFnType.Swish),
        f"blockwise_mm_bwd_mxfp8 supports ActFnType.SiLU and ActFnType.Swish, got {config.activation_type}",
    )

    # down_proj_act_checkpoint is required for AFFINITY_ON_H (used to compute d_affinity)
    # and must be None for AFFINITY_ON_I (EA grad is derived inline during Phase 1).
    if config.affinity_option == AffinityOption.AFFINITY_ON_I:
        kernel_assert(
            down_proj_act_checkpoint == None,
            "down_proj_act_checkpoint must be None for AFFINITY_ON_I",
        )
    else:
        kernel_assert(
            down_proj_act_checkpoint != None,
            "down_proj_act_checkpoint is required for AFFINITY_ON_H",
        )

    kernel_assert(gate_act_checkpoint_T == None, "gate_act_checkpoint_T is not currently supported; pass None")
    kernel_assert(intermediate_checkpoint_T == None, "intermediate_checkpoint_T is not currently supported; pass None")
    kernel_assert(
        scaled_intermediate_checkpoint_T == None,
        "scaled_intermediate_checkpoint_T is not currently supported; pass None",
    )
    # TODO: support wrapX PE-swizzle weight loads with E > 1 (load_tile_PE_swizzle_wrapX would
    # have to apply the per-expert TensorDescriptor.scalar_offset). Routed execution sets that
    # offset on the weights even for E == 1. 1x32 BF16 weights load through the 1x32 PE loader
    # in either weight mode (no DGT setup), which takes the offset as f_scalar_offset, and
    # pre-quantized weights load through dma_copy, so only WRAPX BF16 weights are checked.
    if (E > 1 or not config.execution_mode.is_dense) and config.quant_scheme == QuantScheme.WRAPX:
        for name, swizzle_mode, weight_scales in (
            ("gate_up_weight", config.gate_up_weight_swizzle_mode, gate_up_weight_scales),
            ("down_weight", config.down_weight_swizzle_mode, down_weight_scales),
        ):
            kernel_assert(
                weight_scales is not None or swizzle_mode != SwizzleMode.PE,
                f"BF16 {name} with QuantScheme.WRAPX and {name}_swizzle_mode=PE requires E == 1 dense execution, "
                f"got E={E}, {config.execution_mode}: the wrapX PE-transpose loader ignores the per-expert "
                "scalar_offset; for routed MoE use SwizzleMode.DGT, QuantScheme._1x32 phase configs, or "
                "pre-quantized weights",
            )
    # The weights load with the phase-config scheme; a weight TD only supplies orientation,
    # so a different quant_scheme on it would be silently ignored.
    for name, weight_td in (("gate_up_weight_td", config.gate_up_weight_td), ("down_weight_td", config.down_weight_td)):
        if weight_td != None:
            kernel_assert(
                weight_td.quant_scheme == config.quant_scheme,
                f"config.{name} quant_scheme must match the phase-config quant_scheme, "
                f"got {weight_td.quant_scheme} vs {config.quant_scheme}",
            )
    kernel_assert(
        config.fp8_x4_dtype == float8_e4m3fn_x4,
        f"config.fp8_x4_dtype must be float8_e4m3fn_x4, the only tested FP8 format (E5M2 is untested), "
        f"got {config.fp8_x4_dtype}",
    )
    kernel_assert(
        config.compute_dtype == nl.bfloat16,
        f"config.compute_dtype must be nl.bfloat16 (DGT does not support FP32), got {config.compute_dtype}",
    )
    if config.execution_mode.is_dense:
        kernel_assert(
            not config.accumulate_hidden_states_grad,
            f"config.execution_mode={config.execution_mode} (dense) requires accumulate_hidden_states_grad=False",
        )
        kernel_assert(
            not config.bias,
            f"config.execution_mode={config.execution_mode} (dense) does not currently support bias gradients; "
            "config.bias=True needs ExecutionMode.ROUTED_MOE",
        )
    # The affinity gradient needs the forward's down bias whenever bias gradients are on.
    kernel_assert(
        (down_proj_bias is not None) == config.bias,
        f"down_proj_bias must be provided exactly when config.bias=True (config.bias={config.bias})",
    )
    if config.execution_mode == ExecutionMode.MLP:
        kernel_assert(
            config.execution_mode.is_dense,
            f"ExecutionMode.MLP must be a dense execution mode, got {config.execution_mode}",
        )


def _validate_inputs_and_derive_dims(
    hidden_states: nl.NkiTensor,
    output_hidden_states_grad: nl.NkiTensor,
    gate_up_proj_act_checkpoint_T: Optional[nl.NkiTensor],
    gate_up_proj_weight: nl.NkiTensor,
    down_proj_weight: nl.NkiTensor,
    gate_up_weight_scales: Optional[nl.NkiTensor],
    down_proj_weight_scales: Optional[nl.NkiTensor],
    token_position_to_id: Optional[nl.NkiTensor],
    block_to_expert: Optional[nl.NkiTensor],
    expert_affinities_masked: Optional[nl.NkiTensor],
    block_size: int,
    num_shards: int,
    single_expert_dense: bool = False,
    gate_up_weight_orientation: TensorOrientation = TensorOrientation.F_BY_K,
    down_weight_orientation: TensorOrientation = TensorOrientation.F_BY_K,
    mlp_mode: bool = False,
    quant_scheme: QuantScheme = QuantScheme._1x32,
    down_proj_bias: Optional[nl.NkiTensor] = None,
    wrapx_fast_dgt: bool = False,
) -> tuple:
    """Validate raw inputs and return derived dimensions as plain ints.

    NKI does not allow tensors inside dataclasses, so all checks operate on the
    raw nl.NkiTensor inputs directly and only ints are returned. Validation covers:
      - mandatory tensors are present
      - weight ranks (gate_up: 4D, down: 3D) and full shape consistency
      - activation shapes and dtypes (BF16/FP16 only — they cannot be MXFP8 since
        per-block indirect-DMA gather breaks 32-element quantization groups)
      - routing tensor shapes
      - dimension alignment (H, I_TP multiples of 32 for 1x32, or for WRAPX with every
        BF16 operand on fast DGT (wrapx_fast_dgt); else of 128)
      - LNC sharding divisibility for both H (SHARD_ON_HIDDEN) and I_TP (SHARD_ON_FREE)

    Returns:
        (T, H, I_TP, E, N): derived ints used to allocate output buffers and
        thread through the dropless impl.
    """
    # Mandatory inputs must be present.
    required = (
        ("hidden_states", hidden_states),
        ("output_hidden_states_grad", output_hidden_states_grad),
        ("gate_up_proj_act_checkpoint_T", gate_up_proj_act_checkpoint_T),
        ("gate_up_proj_weight", gate_up_proj_weight),
        ("down_proj_weight", down_proj_weight),
    )
    if not mlp_mode:
        required += (
            ("token_position_to_id", token_position_to_id),
            ("block_to_expert", block_to_expert),
            ("expert_affinities_masked", expert_affinities_masked),
        )
    for entry in required:
        name = entry[0]
        tensor = entry[1]
        kernel_assert(tensor != None, f"{name} is required")

    # Derive dimensions from raw shapes. hidden_states is always [T, H]. Derive
    # I_TP from the declared down-weight layout before validating the checkpoint.
    gate_up_weight_quantized = gate_up_weight_scales is not None
    down_weight_quantized = down_proj_weight_scales is not None

    T = hidden_states.shape[0]
    H = hidden_states.shape[1]
    E = down_proj_weight.shape[0]
    if down_weight_quantized:
        I_TP = down_proj_weight.shape[2]
    elif down_weight_orientation == TensorOrientation.K_BY_F:
        I_TP = down_proj_weight.shape[2]
    else:
        I_TP = down_proj_weight.shape[1]
    # The dense execution modes (DENSE_MOE, MLP) read contiguous block slices and never consult the
    # routing tensors, so N comes from the token count rather than from the
    # (dummy) token_position_to_id length — matching blockwise_mm_fwd_mxfp8, which
    # lets one dummy routing pair satisfy both passes.
    if single_expert_dense:
        N, leftover_tokens = divmod(T, block_size)
        kernel_assert(E == 1, f"dense execution (ExecutionMode.DENSE_MOE or MLP) requires E=1, got E={E}")
        kernel_assert(
            leftover_tokens == 0,
            f"dense execution (ExecutionMode.DENSE_MOE or MLP) requires T={T} divisible by block_size={block_size}",
        )
    else:
        N = token_position_to_id.shape[0] // block_size

    # TODO: support gate_up_proj_act_checkpoint_T=None by re-running the gate/up
    # forward matmul (hidden_states @ gate_up_proj_weight).

    kernel_assert(
        gate_up_proj_act_checkpoint_T != None,
        "gate_up_proj_act_checkpoint_T is currently required by blockwise_mm_bwd_mxfp8 — "
        "recompute of gate and up activations is not yet supported",
    )

    # gate_up_proj_act_checkpoint_T ranks + full shape match.
    gate_up_proj_act_checkpoint_T_shape = gate_up_proj_act_checkpoint_T.shape

    kernel_assert(
        len(gate_up_proj_act_checkpoint_T_shape) == 4,
        "gate_up_proj_act_checkpoint_T must be 4D [N, 2, B, I_TP], "
        f"got rank {len(gate_up_proj_act_checkpoint_T_shape)}",
    )
    expected_checkpoint_shape = (N, 2, block_size, I_TP)
    kernel_assert(
        gate_up_proj_act_checkpoint_T_shape == expected_checkpoint_shape,
        f"gate_up_proj_act_checkpoint_T shape {tuple(gate_up_proj_act_checkpoint_T_shape)} "
        f"must match [N, 2, B, I_TP] {expected_checkpoint_shape}",
    )

    # Weight ranks + full shape match.
    if not gate_up_weight_quantized:
        gate_up_shape = gate_up_proj_weight.shape
        if gate_up_weight_orientation == TensorOrientation.K_BY_F:
            kernel_assert(
                len(gate_up_shape) == 4 and gate_up_shape == (E, I_TP, 2, H),
                f"gate_up_weight shape {tuple(gate_up_shape)} must match forward-natural "
                f"[E={E}, I_TP={I_TP}, 2, H={H}] (gate_up_weight_td.orientation=K_BY_F)",
            )
        else:
            kernel_assert(
                len(gate_up_shape) == 4 and gate_up_shape == (E, H, 2, I_TP),
                f"gate_up_weight shape {tuple(gate_up_shape)} must match backward-natural "
                f"[E={E}, H={H}, 2, I_TP={I_TP}] (gate_up_weight_td.orientation=F_BY_K)",
            )
    else:
        gate_up_shape = gate_up_proj_weight.shape
        kernel_assert(
            len(gate_up_shape) == 3,
            f"pre-quantized gate_up_weight must be 3D [E, 2*I_TP/4, H*4], got rank {len(gate_up_shape)}",
        )
        kernel_assert(
            gate_up_shape == (E, 2 * I_TP // INTERLEAVE_FACTOR, H),
            f"pre-quantized gate_up_weight x4 shape {tuple(gate_up_shape)} must match "
            f"[E={E}, 2*I_TP/4={2 * I_TP // INTERLEAVE_FACTOR}, H={H}] (FP8 [E, 2*I_TP/4, H*4])",
        )

    if not down_weight_quantized:
        down_shape = down_proj_weight.shape
        if down_weight_orientation == TensorOrientation.K_BY_F:
            kernel_assert(
                len(down_shape) == 3 and down_shape == (E, H, I_TP),
                f"down_weight shape {tuple(down_shape)} must match forward-natural "
                f"[E={E}, H={H}, I_TP={I_TP}] (down_weight_td.orientation=K_BY_F)",
            )
        else:
            kernel_assert(
                len(down_shape) == 3 and down_shape == (E, I_TP, H),
                f"down_weight shape {tuple(down_shape)} must match backward-natural "
                f"[E={E}, I_TP={I_TP}, H={H}] (down_weight_td.orientation=F_BY_K)",
            )
    else:
        down_shape = down_proj_weight.shape
        kernel_assert(
            len(down_shape) == 3,
            f"pre-quantized down_weight must be 3D [E, H/4, I_TP*4], got rank {len(down_shape)}",
        )
        kernel_assert(
            down_shape == (E, H // INTERLEAVE_FACTOR, I_TP),
            f"pre-quantized down_weight x4 shape {tuple(down_shape)} must match "
            f"[E={E}, H/4={H // INTERLEAVE_FACTOR}, I_TP={I_TP}] (FP8 [E, H/4, I_TP*4])",
        )

    # Activations: [T, H], BF16 or FP16 only (gathered per-block via indirect DMA).
    hidden_states_shape = hidden_states.shape
    kernel_assert(
        len(hidden_states_shape) == 2 and hidden_states_shape == (T, H),
        f"hidden_states shape {tuple(hidden_states_shape)} must match [T={T}, H={H}]",
    )
    kernel_assert(
        hidden_states.dtype in (nl.bfloat16, nl.float16),
        f"hidden_states dtype must be bfloat16 or float16, got {hidden_states.dtype}",
    )
    output_grad_shape = output_hidden_states_grad.shape
    kernel_assert(
        len(output_grad_shape) == 2 and output_grad_shape == (T, H),
        f"output_hidden_states_grad shape {tuple(output_grad_shape)} must match [T={T}, H={H}]",
    )
    kernel_assert(
        output_hidden_states_grad.dtype in (nl.bfloat16, nl.float16),
        f"output_hidden_states_grad dtype must be bfloat16 or float16, got {output_hidden_states_grad.dtype}",
    )

    # TODO: add dtype asserts for token_position_to_id / block_to_expert (int32) and
    # expert_affinities_masked (activation dtype).

    # Dense MoE uses single-entry routing dummies; MLP omits them entirely.
    if not mlp_mode:
        token_position_to_id_shape = token_position_to_id.shape
        block_to_expert_shape = block_to_expert.shape
        if single_expert_dense:
            kernel_assert(
                len(token_position_to_id_shape) == 1 and token_position_to_id_shape[0] == 1,
                "ExecutionMode.DENSE_MOE expects dummy token_position_to_id shape [1], "
                f"got {tuple(token_position_to_id_shape)}",
            )
            kernel_assert(
                len(block_to_expert_shape) == 2 and block_to_expert_shape == (1, 1),
                "ExecutionMode.DENSE_MOE expects dummy block_to_expert shape [1, 1], "
                f"got {tuple(block_to_expert_shape)}",
            )
        else:
            kernel_assert(
                len(token_position_to_id_shape) == 1 and token_position_to_id_shape[0] == N * block_size,
                f"token_position_to_id shape {tuple(token_position_to_id_shape)} must be [N*B = {N * block_size}]",
            )
            kernel_assert(
                len(block_to_expert_shape) == 2 and block_to_expert_shape == (N, 1),
                f"block_to_expert shape {tuple(block_to_expert_shape)} must match [N={N}, 1]",
            )
        expert_affinities_shape = expert_affinities_masked.shape
        kernel_assert(
            len(expert_affinities_shape) == 2 and expert_affinities_shape == (T * E, 1),
            f"expert_affinities_masked shape {tuple(expert_affinities_shape)} must match [T*E = {T * E}, 1]",
        )

    # block_size must be a multiple of 128 (the PE partition dim); partial tiles cover
    # the rest. block_size may exceed T -- routing pads unused positions.
    if mlp_mode:
        kernel_assert(
            N in (1, 2) and block_size % 128 == 0,
            "ExecutionMode.MLP requires one or two sequence blocks (T / block_size in (1, 2)) and block_size a "
            f"multiple of 128, got N={N}, block_size={block_size}",
        )
    else:
        # Blocks are whole 128-row tiles, contiguous (dense) or gathered (routed).
        kernel_assert(
            block_size > 0 and block_size % 128 == 0,
            f"block_size must be a positive multiple of 128, got {block_size}",
        )
    # 1x32 loads a 32/64/96 K tail as one zero-padded tile, since its layout does not
    # depend on how K is tiled, and routed 1x32 weights take their expert offset in F rows.
    # The WRAPX fast DGT loader splits a K tail into 256/128/32-multiple tiles like the
    # quantize kernel and takes routed expert offsets in F rows, so WRAPX with every BF16
    # operand on fast DGT also takes multiples of 32. The WRAPX PE-swizzle loader only covers
    # K and F in multiples of 128, the legacy DGT loader K in multiples of 128.
    align = MX_PARTITION_SIZE if quant_scheme == QuantScheme._1x32 or wrapx_fast_dgt else 128
    align_hint = (
        "" if align == MX_PARTITION_SIZE else " (multiples of 32 need fast_dma_transpose and no PE-swizzle operand)"
    )
    kernel_assert(H % align == 0, f"H={H} must be divisible by {align} with quant_scheme={quant_scheme}{align_hint}")
    kernel_assert(
        I_TP % align == 0, f"I_TP={I_TP} must be divisible by {align} with quant_scheme={quant_scheme}{align_hint}"
    )

    # LNC sharding: SHARD_ON_HIDDEN splits H, SHARD_ON_FREE splits I_TP — both
    # must divide evenly across cores.
    kernel_assert(H % num_shards == 0, f"H={H} must be divisible by num_shards={num_shards}")
    kernel_assert(I_TP % num_shards == 0, f"I_TP={I_TP} must be divisible by num_shards={num_shards}")

    if down_proj_bias is not None:
        kernel_assert(
            tuple(down_proj_bias.shape) == (E, H),
            f"down_proj_bias shape {tuple(down_proj_bias.shape)} must be [{E}, {H}]",
        )
        kernel_assert(
            down_proj_bias.dtype == hidden_states.dtype,
            f"down_proj_bias dtype must match hidden_states ({hidden_states.dtype}), got {down_proj_bias.dtype}",
        )

    return T, H, I_TP, E, N


def _phase_shapes(rows: int, H: int, I_TP: int, num_shards: int, split_phase1_rows: bool = False) -> tuple:
    """(M, K, N) of the four backward GEMMs for a block of ``rows`` tokens, on one core.

    ``split_phase1_rows`` (see _phase1_splits_block_rows): Phase 1 runs the first core's
    share of the block's TILE_M-row tiles over the whole I_TP.
    """
    phase1_rows = min(rows, div_ceil(div_ceil(rows, TILE_M), num_shards) * TILE_M) if split_phase1_rows else rows
    return (
        (phase1_rows, H, I_TP) if split_phase1_rows else (rows, H, I_TP // num_shards),
        (rows, 2 * I_TP, H // num_shards),
        (H // num_shards, rows, 2 * I_TP),
        (I_TP, rows, H // num_shards),
    )


def _resolve_phase_configs(
    config: MXFP8MOEBwdConfig,
    phase_shapes: tuple,
    hidden_size: int,
    run_with_lnc2: bool,
) -> None:
    """Resolve phase configs before kernel execution."""
    config.resolve_phase_defaults()
    phase_configs = (
        config.phase1_config,
        config.phase2_config,
        config.phase3_config,
        config.phase4_config,
    )
    phase_names = ("phase1", "phase2", "phase3", "phase4")

    for phase_name, phase_config, phase_shape in zip(phase_names, phase_configs, phase_shapes):
        phase_m, phase_k, phase_n = phase_shape
        phase_config.M = phase_m
        phase_config.K = phase_k
        phase_config.N = phase_n

        phase_config.lnc_sharding = LncShardingMode.from_bools(run_with_lnc2, phase_config.lnc_2_shard_rhs)
        if phase_config.TILES_IN_BLOCK_M is None:
            phase_config.TILES_IN_BLOCK_M = 1
        if phase_config.TILES_IN_BLOCK_N is None:
            phase_config.TILES_IN_BLOCK_N = 1
        if phase_config.TILES_IN_BLOCK_K is None:
            phase_config.TILES_IN_BLOCK_K = 1
        if phase_config.TILES_IN_LOAD_M is None:
            phase_config.TILES_IN_LOAD_M = 1
        if phase_config.TILES_IN_LOAD_N is None:
            phase_config.TILES_IN_LOAD_N = 1

        # H=384 retains the original padded tile geometry.
        default_tiles = (
            get_tile_sizes(512, 512, 512) if hidden_size == 384 else get_tile_sizes(phase_k, phase_m, phase_n)
        )
        if phase_config.tile_m is None:
            phase_config.tile_m = default_tiles["tile_m"]
        if phase_config.tile_k is None:
            phase_config.tile_k = default_tiles["l_tile_k"]
        if phase_config.tile_n is None:
            phase_config.tile_n = default_tiles["tile_n"]

        kernel_assert(
            phase_config.quant_scheme in (QuantScheme.WRAPX, QuantScheme._1x32),
            f"{phase_name}: unsupported quant_scheme {phase_config.quant_scheme!r}",
        )
        kernel_assert(
            phase_config.tile_k in (128, 256, 512),
            f"{phase_name}: tile_k must be 128, 256, or 512, got {phase_config.tile_k}",
        )
        # The loader fetches whole TILES_IN_LOAD groups; a remainder would leave block tiles unloaded.
        kernel_assert(
            phase_config.TILES_IN_BLOCK_M % phase_config.TILES_IN_LOAD_M == 0,
            f"{phase_name}: TILES_IN_BLOCK_M ({phase_config.TILES_IN_BLOCK_M}) must be a multiple of "
            f"TILES_IN_LOAD_M ({phase_config.TILES_IN_LOAD_M})",
        )
        kernel_assert(
            phase_config.TILES_IN_BLOCK_N % phase_config.TILES_IN_LOAD_N == 0,
            f"{phase_name}: TILES_IN_BLOCK_N ({phase_config.TILES_IN_BLOCK_N}) must be a multiple of "
            f"TILES_IN_LOAD_N ({phase_config.TILES_IN_LOAD_N})",
        )


def _grad_out_or_alloc(
    grad_out: Optional[Union[nl.NkiTensor, ExpertSlot]],
    shape: tuple,
    dtype: nl.DType,
    buffer: nl.MemoryRegion,
    name: str,
) -> nl.NkiTensor:
    """Return the caller's gradient buffer ``name`` after checking its shape and dtype, else
    allocate one; an ``ExpertSlot`` (several experts' windows) hands out its expert's part."""
    if grad_out == None:
        return nl.ndarray(shape, dtype=dtype, buffer=buffer)
    if isinstance(grad_out, ExpertSlot):
        return grad_out.take(shape, dtype)
    kernel_assert(
        tuple(grad_out.shape) == tuple(shape) and grad_out.dtype == dtype,
        f"{name} must be {tuple(shape)} {dtype}, got {tuple(grad_out.shape)} {grad_out.dtype}",
    )
    return grad_out


def _blockwise_mm_bwd_mxfp8(
    # --- Input tensors (MLP mode passes None for the routing tensors and affinities) ---
    hidden_states: nl.NkiTensor,
    expert_affinities_masked: Optional[nl.NkiTensor],
    gate_up_proj_weight: nl.NkiTensor,
    down_proj_weight: nl.NkiTensor,
    token_position_to_id: Optional[nl.NkiTensor],
    block_to_expert: Optional[nl.NkiTensor],
    output_hidden_states_grad: nl.NkiTensor,
    block_size: int = 4096,
    # --- Checkpoint tensors: gate_up_proj_act_checkpoint_T is required, the others must be None ---
    gate_up_proj_act_checkpoint_T: Optional[nl.NkiTensor] = None,
    gate_act_checkpoint_T: Optional[nl.NkiTensor] = None,
    intermediate_checkpoint_T: Optional[nl.NkiTensor] = None,
    scaled_intermediate_checkpoint_T: Optional[nl.NkiTensor] = None,
    # Down projection activation checkpoint for AFFINITY_ON_H, which is not supported: must be None.
    down_proj_act_checkpoint: Optional[nl.NkiTensor] = None,
    # --- Fused kernel configuration (all non-tensor knobs live here) ---
    config: Optional[MXFP8MOEBwdConfig] = None,
    # --- Optional pre-quantized weight scales ---
    gate_up_weight_scales: Optional[nl.NkiTensor] = None,
    down_weight_scales: Optional[nl.NkiTensor] = None,
    # --- Hardware dynamic block loop ---
    num_valid_tokens: Optional[nl.NkiTensor] = None,
    token_offset: Optional[nl.NkiTensor] = None,
    # --- Forward down bias (required exactly when config.bias=True) ---
    down_proj_bias: Optional[nl.NkiTensor] = None,
    # --- Optional caller-owned gradient buffers (see config.skip_grad_initialization); several
    # experts' windows pass an ExpertSlot for the affinity and weight gradients ---
    hidden_states_grad_out: Optional[nl.NkiTensor] = None,
    expert_affinities_masked_grad_out: Optional[Union[nl.NkiTensor, ExpertSlot]] = None,
    gate_up_proj_weight_grad_out: Optional[Union[nl.NkiTensor, ExpertSlot]] = None,
    down_proj_weight_grad_out: Optional[Union[nl.NkiTensor, ExpertSlot]] = None,
    gate_and_up_proj_bias_grad_out: Optional[nl.NkiTensor] = None,
    down_proj_bias_grad_out: Optional[nl.NkiTensor] = None,
) -> tuple:
    """One call of ``blockwise_mm_bwd_mxfp8``: one expert's window with a [1]
    token_offset, or the whole call without one. Arguments and returns as there."""
    config = MXFP8MOEBwdConfig() if config == None else copy_config(config)
    gate_up_proj_weight = view_prequantized_weight_as_x4(gate_up_proj_weight, gate_up_weight_scales)
    down_proj_weight = view_prequantized_weight_as_x4(down_proj_weight, down_weight_scales)
    shape = input_shape_from_tensors(
        gate_up_weight=gate_up_proj_weight,
        down_weight=down_proj_weight,
        rows_per_core=block_size,
        execution_mode=config.execution_mode,
        gate_up_scales=gate_up_weight_scales,
        down_scales=down_weight_scales,
        num_valid_tokens=num_valid_tokens,
    )
    key = make_moe_config_key(
        input_shape=shape,
        weight_dtype=(gate_up_proj_weight.dtype, down_proj_weight.dtype),
        config=config,
        backward=True,
    )
    user_config = config
    # Each phase of a block of R rows runs, in order: the caller's config for that
    # phase at R, the cache entry for R, or the default.
    user_blocks = phase_block_configs(config, BWD_PHASE_NAMES)
    cached_config = get_cached_moe_bwd_config(key, config)
    if cached_config != None:
        config = cached_config
    whole_block_phases = phases_for_size(blocks=user_blocks, rows=block_size, cached=None, phase_names=BWD_PHASE_NAMES)
    uses_defaults = cached_config == None and len(whole_block_phases) == 0
    config = with_phases(config, whole_block_phases, config, BWD_PHASE_NAMES)
    # A shortened dynamic last block resolves its own size the same way.
    tail_sizes = []
    tail_configs = {}
    if num_valid_tokens != None:
        tail_sizes = [rows for rows in tail_sizes_for(block_size) if rows < block_size]
        # The backward runs every row of a block on both cores.
        tail_configs = get_cached_moe_block_configs(
            key=key,
            config=config,
            user_config=user_config,
            rows_per_core={rows: rows for rows in tail_sizes},
            backward=True,
        )
    # Operands the caller left unset move to fast DGT below when H or I_TP is not a multiple of 128.
    unset_swizzle_modes = [name for name in _OPERAND_SWIZZLE_MODE_NAMES if getattr(config, name) == None]
    config.resolve_phase_defaults()
    if config.execution_mode == ExecutionMode.MLP:
        kernel_assert(
            num_valid_tokens is None,
            "ExecutionMode.MLP does not support dynamic blocks: num_valid_tokens must be None",
        )
    # The config leaves skip_dma None, so default it here.
    if config.skip_dma == None:
        config.skip_dma = SkipMode(skip_token=False, skip_weight=False)

    gate_up_cfg_td = config.gate_up_weight_td
    down_cfg_td = config.down_weight_td

    if config.pe_transpose_only:
        kernel_assert(
            config.execution_mode.is_dense,
            f"pe_transpose_only requires a dense config.execution_mode (DENSE_MOE or MLP), got {config.execution_mode}",
        )
        kernel_assert(
            config.phase3_transpose_mode == TransposeMode.NC and config.phase4_transpose_mode == TransposeMode.NC,
            f"pe_transpose_only requires NC transpose modes, got phase3_transpose_mode={config.phase3_transpose_mode}, "
            f"phase4_transpose_mode={config.phase4_transpose_mode}",
        )
        for tensor_name, swizzle_mode in (
            ("output_grad", config.output_grad_swizzle_mode),
            ("down_weight", config.down_weight_swizzle_mode),
            ("d_gate_up", config.d_gate_up_swizzle_mode),
            ("gate_up_weight", config.gate_up_weight_swizzle_mode),
            ("d_gate_up_T", config.d_gate_up_t_swizzle_mode),
            ("hidden_states_T", config.hidden_states_t_swizzle_mode),
            ("output_grad_T", config.output_grad_t_swizzle_mode),
            ("scaled_intermediate_T", config.scaled_intermediate_t_swizzle_mode),
        ):
            kernel_assert(
                swizzle_mode == SwizzleMode.PE,
                f"pe_transpose_only requires SwizzleMode.PE for {tensor_name}, got {swizzle_mode}",
            )

    # LNC2 sharding is a launch fact, not a config knob: read it from the grid.
    num_shards = nl.num_programs(axes=0)
    kernel_assert(
        num_shards == LNC_CORES,
        f"Kernel is expected to run only with LNC{LNC_CORES} (a grid of {LNC_CORES} programs), "
        f"got num_shards={num_shards}",
    )
    T, H, I_TP, E, N = _validate_inputs_and_derive_dims(
        hidden_states=hidden_states,
        output_hidden_states_grad=output_hidden_states_grad,
        gate_up_proj_act_checkpoint_T=gate_up_proj_act_checkpoint_T,
        gate_up_proj_weight=gate_up_proj_weight,
        down_proj_weight=down_proj_weight,
        gate_up_weight_scales=gate_up_weight_scales,
        down_proj_weight_scales=down_weight_scales,
        token_position_to_id=token_position_to_id,
        block_to_expert=block_to_expert,
        expert_affinities_masked=expert_affinities_masked,
        block_size=block_size,
        num_shards=num_shards,
        single_expert_dense=config.execution_mode.is_dense,
        gate_up_weight_orientation=_weight_orientation(gate_up_cfg_td),
        down_weight_orientation=_weight_orientation(down_cfg_td),
        mlp_mode=(config.execution_mode == ExecutionMode.MLP),
        quant_scheme=config.quant_scheme,
        down_proj_bias=down_proj_bias,
        wrapx_fast_dgt=_wrapx_operands_fast_dgt(
            config,
            unset_swizzle_modes,
            gate_up_weight_quantized=gate_up_weight_scales is not None,
            down_weight_quantized=down_weight_scales is not None,
        ),
    )
    if config.quant_scheme == QuantScheme.WRAPX and (H % 128 != 0 or I_TP % 128 != 0):
        # The WRAPX PE-swizzle loader only covers K and F in multiples of 128; fast DGT takes
        # any multiple of 32.
        for name in unset_swizzle_modes:
            setattr(config, name, SwizzleMode.DGT)
    validate_token_offset(token_offset, num_valid_tokens, config)

    def splits_phase1_rows(rows):
        return _phase1_splits_block_rows(
            execution_mode=config.execution_mode,
            quant_scheme=config.quant_scheme,
            num_shards=num_shards,
            rows=rows,
            I_TP=I_TP,
        )

    _resolve_phase_configs(
        config=config,
        phase_shapes=_phase_shapes(
            rows=block_size, H=H, I_TP=I_TP, num_shards=num_shards, split_phase1_rows=splits_phase1_rows(block_size)
        ),
        hidden_size=H,
        run_with_lnc2=num_shards > 1,
    )
    # The defaults generated for block_size run at any row count. When the whole
    # blocks run them too, a tail keeps their config and carried weights.
    default_config = config
    if tail_sizes and not uses_defaults:
        default_config = with_phases(config, {}, user_config, BWD_PHASE_NAMES)
        _resolve_phase_configs(
            config=default_config,
            phase_shapes=_phase_shapes(
                rows=block_size, H=H, I_TP=I_TP, num_shards=num_shards, split_phase1_rows=splits_phase1_rows(block_size)
            ),
            hidden_size=H,
            run_with_lnc2=num_shards > 1,
        )
    block_configs = {}
    for rows in tail_sizes:
        phases = phases_for_size(user_blocks, rows, tail_configs.get(rows), BWD_PHASE_NAMES)
        if len(phases) > 0:
            block_config = with_phases(config, phases, user_config, BWD_PHASE_NAMES)
            _resolve_phase_configs(
                config=block_config,
                phase_shapes=_phase_shapes(
                    rows=rows, H=H, I_TP=I_TP, num_shards=num_shards, split_phase1_rows=splits_phase1_rows(rows)
                ),
                hidden_size=H,
                run_with_lnc2=num_shards > 1,
            )
            block_configs[rows] = block_config
        elif not uses_defaults:
            block_configs[rows] = default_config

    _validate_kernel_options(
        config=config,
        down_proj_act_checkpoint=down_proj_act_checkpoint,
        E=E,
        gate_act_checkpoint_T=gate_act_checkpoint_T,
        intermediate_checkpoint_T=intermediate_checkpoint_T,
        scaled_intermediate_checkpoint_T=scaled_intermediate_checkpoint_T,
        gate_up_weight_scales=gate_up_weight_scales,
        down_weight_scales=down_weight_scales,
        down_proj_bias=down_proj_bias,
        expert_affinities_masked_grad_out=expert_affinities_masked_grad_out,
    )

    # Tensor-bearing descriptors cannot cross the kernel-entry boundary, so build them
    # here from the raw tensor arguments for the internal helpers.
    hidden_states_td = TensorDescriptor(
        data=hidden_states,
        disable_dma_transpose=not config.dma_transpose_enabled,
        swizzle_mode=_fold_fast_dma(config.hidden_states_t_swizzle_mode, config.fast_dma_transpose),
        quant_scheme=config.phase3_config.quant_scheme,
    )
    output_grad_td = TensorDescriptor(
        data=output_hidden_states_grad,
        disable_dma_transpose=not config.dma_transpose_enabled,
        swizzle_mode=_fold_fast_dma(config.output_grad_swizzle_mode, config.fast_dma_transpose),
        quant_scheme=config.phase1_config.quant_scheme,
    )

    gate_up_weight_quantized = gate_up_weight_scales is not None
    down_weight_quantized = down_weight_scales is not None

    # Raw BF16 accepts backward-natural F_BY_K or forward-natural K_BY_F. The
    # dropless implementation canonicalizes K_BY_F weights once before the block
    # loop because gate/up's [I_TP,2,H] ordering cannot directly feed the
    # combined Phase-2 contraction.
    if not gate_up_weight_quantized:
        gate_up_weight_td = _build_bf16_weight_td(
            data=gate_up_proj_weight,
            config_td=gate_up_cfg_td,
            f_by_k_shape=(E * H, 2 * I_TP),
            k_by_f_shape=(E * I_TP, 2 * H),
            swizzle_mode=_fold_fast_dma(config.gate_up_weight_swizzle_mode, config.fast_dma_transpose),
            quant_scheme=config.phase2_config.quant_scheme,
        )
    else:
        # Pre-quantized: data [E, 2*I_TP//4, H] → 2D [E*2*I_TP//4, H]
        # Dense scales [E, K_per_expert // 32, F] → 2D [E*K_per_expert // 32, F]
        gate_up_scales_2d = gate_up_weight_scales.reshape(
            (E * gate_up_weight_scales.shape[1], gate_up_weight_scales.shape[2])
        )
        gate_up_weight_td = TensorDescriptor(
            data=gate_up_proj_weight.reshape((E * 2 * I_TP // INTERLEAVE_FACTOR, H)),
            scales=gate_up_scales_2d,
            swizzle_mode=config.gate_up_weight_swizzle_mode,
            quant_scheme=config.phase2_config.quant_scheme,
        )
    if not down_weight_quantized:
        down_weight_td = _build_bf16_weight_td(
            data=down_proj_weight,
            config_td=down_cfg_td,
            f_by_k_shape=(E * I_TP, H),
            k_by_f_shape=(E * H, I_TP),
            swizzle_mode=_fold_fast_dma(config.down_weight_swizzle_mode, config.fast_dma_transpose),
            quant_scheme=config.phase1_config.quant_scheme,
        )
    else:
        # Pre-quantized: data [E, H//4, I_TP] → 2D [E*H//4, I_TP]
        # Dense scales [E, K_per_expert // 32, F] → 2D [E*K_per_expert // 32, F]
        down_scales_2d = down_weight_scales.reshape((E * down_weight_scales.shape[1], down_weight_scales.shape[2]))
        down_weight_td = TensorDescriptor(
            data=down_proj_weight.reshape((E * H // INTERLEAVE_FACTOR, I_TP)),
            scales=down_scales_2d,
            swizzle_mode=config.down_weight_swizzle_mode,
            quant_scheme=config.phase1_config.quant_scheme,
        )

    if not config.dma_transpose_enabled:
        for operand in (hidden_states_td, gate_up_weight_td, down_weight_td, output_grad_td):
            operand.disable_dma_transpose = True

    if config.execution_mode == ExecutionMode.MLP:
        token_position_to_id_td = None
        block_to_expert_td = None
        expert_affinities_masked_td = None
    else:
        token_position_to_id_td = TensorDescriptor(data=token_position_to_id)
        block_to_expert_td = TensorDescriptor(data=block_to_expert)
        expert_affinities_masked_td = TensorDescriptor(data=expert_affinities_masked)
    gate_up_proj_act_checkpoint_T_td = TensorDescriptor(data=gate_up_proj_act_checkpoint_T)
    gate_act_checkpoint_T_td = TensorDescriptor(data=gate_act_checkpoint_T) if gate_act_checkpoint_T != None else None
    intermediate_checkpoint_T_td = (
        TensorDescriptor(data=intermediate_checkpoint_T) if intermediate_checkpoint_T != None else None
    )
    scaled_intermediate_checkpoint_T_td = (
        TensorDescriptor(data=scaled_intermediate_checkpoint_T) if scaled_intermediate_checkpoint_T != None else None
    )
    down_proj_act_checkpoint_td = (
        TensorDescriptor(data=down_proj_act_checkpoint) if down_proj_act_checkpoint != None else None
    )

    # Allocate output gradient tensors
    hbm_buffer = nl.shared_hbm if num_shards > 1 else nl.hbm

    grad_outs = (
        hidden_states_grad_out,
        expert_affinities_masked_grad_out,
        gate_up_proj_weight_grad_out,
        down_proj_weight_grad_out,
    )
    if config.skip_grad_initialization:
        # Routed blocks accumulate into the gradients, so skipping the kernel's zeroing
        # is only correct for zeroed caller buffers.
        if config.bias:
            grad_outs += (gate_and_up_proj_bias_grad_out, down_proj_bias_grad_out)
        grad_out_names = (
            "hidden_states_grad_out",
            "expert_affinities_masked_grad_out",
            "gate_up_proj_weight_grad_out",
            "down_proj_weight_grad_out",
            "gate_and_up_proj_bias_grad_out",
            "down_proj_bias_grad_out",
        )
        kernel_assert(
            all(g != None for g in grad_outs),
            "routed skip_grad_initialization needs a zeroed *_grad_out buffer for every gradient it returns, "
            f"got None for {[name for name, g in zip(grad_out_names, grad_outs) if g == None]}",
        )
    hidden_states_grad = _grad_out_or_alloc(
        hidden_states_grad_out, (T, H), hidden_states.dtype, hbm_buffer, name="hidden_states_grad_out"
    )
    expert_affinities_masked_grad = (
        None
        if (config.execution_mode == ExecutionMode.MLP)
        else _grad_out_or_alloc(
            expert_affinities_masked_grad_out,
            tuple(expert_affinities_masked.shape),
            expert_affinities_masked.dtype,
            hbm_buffer,
            name="expert_affinities_masked_grad_out",
        )
    )
    gate_up_proj_weight_grad = _grad_out_or_alloc(
        gate_up_proj_weight_grad_out, (E, H, 2, I_TP), nl.bfloat16, hbm_buffer, name="gate_up_proj_weight_grad_out"
    )
    down_proj_weight_grad = _grad_out_or_alloc(
        down_proj_weight_grad_out, (E, I_TP, H), nl.bfloat16, hbm_buffer, name="down_proj_weight_grad_out"
    )

    gate_and_up_proj_bias_grad = None
    down_proj_bias_grad = None
    if config.bias:
        gate_and_up_proj_bias_grad = _grad_out_or_alloc(
            gate_and_up_proj_bias_grad_out,
            (E, 2, I_TP),
            config.compute_dtype,
            hbm_buffer,
            name="gate_and_up_proj_bias_grad_out",
        )
        down_proj_bias_grad = _grad_out_or_alloc(
            down_proj_bias_grad_out, (E, H), config.compute_dtype, hbm_buffer, name="down_proj_bias_grad_out"
        )

    num_valid_tokens_td = None
    if num_valid_tokens is not None:
        kernel_assert(
            len(num_valid_tokens.shape) == 1 and num_valid_tokens.shape[0] == 1,
            f"num_valid_tokens shape {tuple(num_valid_tokens.shape)} must be [1]",
        )
        kernel_assert(
            num_valid_tokens.dtype == nl.int32,
            f"num_valid_tokens dtype must be int32, got {num_valid_tokens.dtype}",
        )
        num_valid_tokens_td = TensorDescriptor(data=num_valid_tokens)
    token_offset_td = TensorDescriptor(data=token_offset) if token_offset is not None else None

    blockwise_mm_bwd_dropless_mxfp8(
        hidden_states_td=hidden_states_td,
        output_grad_td=output_grad_td,
        gate_up_weight_td=gate_up_weight_td,
        down_weight_td=down_weight_td,
        token_position_to_id_td=token_position_to_id_td,
        block_to_expert_td=block_to_expert_td,
        expert_affinities_masked_td=expert_affinities_masked_td,
        gate_up_proj_act_checkpoint_T_td=gate_up_proj_act_checkpoint_T_td,
        gate_act_checkpoint_T_td=gate_act_checkpoint_T_td,
        intermediate_checkpoint_T_td=intermediate_checkpoint_T_td,
        scaled_intermediate_checkpoint_T_td=scaled_intermediate_checkpoint_T_td,
        down_proj_act_checkpoint_td=down_proj_act_checkpoint_td,
        T=T,
        H=H,
        I_TP=I_TP,
        E=E,
        N=N,
        block_size=block_size,
        config=config,
        block_configs=block_configs,
        hidden_states_grad=hidden_states_grad,
        expert_affinities_masked_grad=expert_affinities_masked_grad,
        gate_up_proj_weight_grad=gate_up_proj_weight_grad,
        down_proj_weight_grad=down_proj_weight_grad,
        gate_and_up_proj_bias_grad=gate_and_up_proj_bias_grad,
        down_proj_bias_grad=down_proj_bias_grad,
        output_grad_swizzle_mode=config.output_grad_swizzle_mode,
        d_gate_up_swizzle_mode=config.d_gate_up_swizzle_mode,
        d_gate_up_t_swizzle_mode=config.d_gate_up_t_swizzle_mode,
        hidden_states_t_swizzle_mode=config.hidden_states_t_swizzle_mode,
        output_grad_t_swizzle_mode=config.output_grad_t_swizzle_mode,
        scaled_intermediate_t_swizzle_mode=config.scaled_intermediate_t_swizzle_mode,
        num_valid_tokens_td=num_valid_tokens_td,
        token_offset_td=token_offset_td,
        down_proj_bias=down_proj_bias,
    )

    if config.execution_mode == ExecutionMode.MLP:
        return hidden_states_grad, gate_up_proj_weight_grad, down_proj_weight_grad

    if config.bias:
        return (
            hidden_states_grad,
            expert_affinities_masked_grad,
            gate_up_proj_weight_grad,
            down_proj_weight_grad,
            gate_and_up_proj_bias_grad,
            down_proj_bias_grad,
        )

    return (
        hidden_states_grad,
        expert_affinities_masked_grad,
        gate_up_proj_weight_grad,
        down_proj_weight_grad,
    )
