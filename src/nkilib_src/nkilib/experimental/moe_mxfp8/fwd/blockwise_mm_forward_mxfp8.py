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

"""MXFP8 forward pass kernel entry point for blockwise MoE matrix multiplication.

The public wrapper for the training forward MoE FFN validates the inputs and delegates to the dropless impl.
"""

from typing import Optional

import nki.isa as nisa
import nki.language as nl
from nki.dtype import float8_e4m3fn_x4

from ....core.utils.kernel_assert import kernel_assert
from ....core.utils.kernel_helpers import div_ceil
from ...moe.bwd.moe_bwd_parameters import (
    ActFnType,
    AffinityOption,
    ShardOption,
)
from ...mxfp_utils.mxfp8_utils._dyn_blocks import LNC_CORES, can_split_block, tail_sizes_for
from ...mxfp_utils.mxfp8_utils._quantize_mxfp8_utils import INTERLEAVE_FACTOR, MX_PARTITION_SIZE
from ...mxfp_utils.mxfp8_utils.common_dataclasses import (
    QuantScheme,
    SwizzleMode,
    TensorDescriptor,
    TensorOrientation,
)
from .._config_cache import get_cached_moe_block_configs, get_cached_moe_fwd_config
from .._config_helpers import (
    FWD_PHASE_NAMES,
    copy_config,
    fwd_rows_per_core,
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
    run_expert_windows,
    validate_expert_windows,
    window_leading_rows,
)
from ..config_helpers import ExecutionMode
from .bwmm_fwd_dropless_mxfp8 import blockwise_mm_fwd_dropless_mxfp8
from .config import MXFP8MOEFwdConfig, _auto_generate_moe_fwd_configs


def blockwise_mm_fwd_mxfp8(
    # --- Required input tensors ---
    hidden_states: nl.NkiTensor,
    expert_affinities_masked: Optional[nl.NkiTensor],
    gate_up_proj_weight: nl.NkiTensor,
    down_proj_weight: nl.NkiTensor,
    token_position_to_id: Optional[nl.NkiTensor],
    block_to_expert: Optional[nl.NkiTensor],
    block_size: int = 4096,
    # --- Fused kernel configuration (all non-tensor knobs live here) ---
    config: Optional[MXFP8MOEFwdConfig] = None,
    # --- Optional pre-quantized weight scales (enables the MXFP8 x4 weight path) ---
    gate_up_weight_scales: Optional[nl.NkiTensor] = None,
    down_weight_scales: Optional[nl.NkiTensor] = None,
    # --- Optional hardware dynamic block loop (mirrors the bf16 hybrid kernel) ---
    num_valid_tokens: Optional[nl.NkiTensor] = None,
    # --- Optional static windows at runtime rows, one per expert of a packed buffer ---
    token_offset: Optional[nl.NkiTensor] = None,
    # --- Optional biases (required exactly when config.bias=True) ---
    gate_and_up_proj_bias: Optional[nl.NkiTensor] = None,
    down_proj_bias: Optional[nl.NkiTensor] = None,
) -> tuple:
    """MXFP8 forward pass for blockwise (dropless) Mixture of Experts and the MoE-based MLP.

    Computes the MoE FFN output and emits the gate/up activation checkpoint the MXFP8
    MoE backward (``blockwise_mm_bwd_mxfp8``) consumes, so fwd + bwd form a
    validated training pair. Tokens are processed in fixed-size blocks of B rows, each
    block run by one expert; this kernel never computes routing.
    ``config.execution_mode`` selects how blocks map to tokens:

      - ``ExecutionMode.DENSE_MOE`` (default): hidden_states already holds one
        expert's block-aligned tokens and both weights have E=1; block n is rows
        [n*B, (n+1)*B). token_position_to_id and block_to_expert are dummies.
      - ``ExecutionMode.ROUTED_MOE``: an upstream router assigns each block an expert
        (block_to_expert) and lists its tokens (token_position_to_id); the kernel
        gathers each block's rows and scatters the results back to them.
      - ``ExecutionMode.MLP``: a gated MLP over hidden_states (E=1) in one or two
        blocks, without routing tensors, expert affinities or dynamic blocks.

    With one token_offset entry per expert (E > 1, DENSE_MOE), the experts' rows are
    packed back to back in hidden_states (expert parallelism with several local
    experts per rank) and each expert runs over its own static window.

    Only weights support pre-quantized MXFP8 inputs. Activations (hidden_states)
    must be BF16 because they are gathered per-block via indirect DMA, which would
    break MXFP8 32-element quantization groups.

    Usage range (asserted at entry):
      - LNC2 only (2 cores, ShardOption.SHARD_ON_BLOCK), AffinityOption.AFFINITY_ON_I,
        ActFnType.SiLU or ActFnType.Swish, compute_dtype BF16, fp8_x4_dtype E4M3.
      - H, I_TP: multiples of 32 with QuantScheme._1x32 (the default), or with
        QuantScheme.WRAPX when every BF16 operand loads through fast DGT
        (fast_dma_transpose and no PE-swizzle BF16 weight); multiples of 128 otherwise.
      - B: a positive multiple of 128. N >= 2, or N == 1 when B is a multiple of 256
        (the block halves across the cores) or, in DENSE_MOE, with num_valid_tokens.
        MLP: N in {1, 2}.
      - DENSE_MOE / MLP: E == 1 per call (an [E] token_offset runs one call per
        expert) and T % B == 0.
      - Pre-quantized weights: I_TP != H.
      - Bias: ROUTED_MOE only. config.reuse_spilled_weights applies to DENSE_MOE / MLP only
        (the config turns it off for ROUTED_MOE).
      - TODO: Specify intended usage range for T, E and top_k.

    Dimensions:
        T: total tokens (linearized across batch)
        H: hidden dimension
        I_TP: intermediate size / tensor-parallel degree
        E: number of experts
        B: tokens per block (block_size)
        top_k: experts per token (ROUTED_MOE; not a kernel argument)
        N: number of blocks. DENSE_MOE / MLP: T / B. ROUTED_MOE:
            token_position_to_id.shape[0] / B, which a dropless router sizes as
            ceil((T*top_k - (E-1)) / B) + (E-1).

    Args:
        hidden_states (nl.NkiTensor): [T, H], input hidden states (BF16) on HBM.
        expert_affinities_masked (Optional[nl.NkiTensor]): [T*E, 1], expert affinities
            on HBM: row t*E + e holds token t's affinity for expert e, zero where the
            token is not routed to e. BF16 or FP32 (not checked); the kernel reads it
            into FP32. [E, T, 1] with an [E] token_offset (E > 1):
            expert e's affinity for each row, zero on the rows it does not own. None
            (unused) in MLP.
        gate_up_proj_weight (nl.NkiTensor): Gate/up weights on HBM. BF16 defaults
            to forward-natural [E, I_TP, 2, H], reinterpreted [E, I_TP, 2*H] (F-by-K,
            F=I_TP, K=2*H): per intermediate channel the 2*H columns are [gate(H), up(H)]
            contiguous (the transpose of the backward's [E, H, 2, I_TP]). The forward
            GEMMs contract over H, so gate/up is a K-slice of the 2*H weight (gate K in
            [0,H), up K in [H,2H)) via rhs_k_offset while the hidden LHS stays H-long.
            Setting config.gate_up_weight_td.orientation=K_BY_F accepts the
            backward-natural BF16 layout [E, H, 2, I_TP] instead; gate/up are then
            selected as free-axis slices. MLP defaults to K_BY_F.
            When gate_up_weight_scales is provided the weight is pre-quantized MXFP8
            in the K-by-F layout (K=2*H): FP8 [E, 2*H/4, I_TP*4] as returned by
            quantize_mxfp8, or the same bytes as x4 [E, 2*H/4, I_TP].
        down_proj_weight (nl.NkiTensor): Down weights on HBM. BF16 defaults to
            forward-natural [E, H, I_TP] (F-by-K, transpose of the backward's
            [E, I_TP, H]); setting config.down_weight_td.orientation=K_BY_F accepts
            backward-natural [E, I_TP, H] (the MLP default). The two weight
            orientations are independent. The down GEMM contracts over I_TP. When
            down_weight_scales is provided the weight is pre-quantized MXFP8 in the
            K-by-F layout (K=I_TP): FP8 [E, I_TP/4, H*4] as returned by quantize_mxfp8,
            or the same bytes as x4 [E, I_TP/4, H].
        token_position_to_id (Optional[nl.NkiTensor]): [N*B] int32, block-position ->
            token id map: entry n*B + r is the hidden_states row that block n
            computes at row r (pad id = -1 under skip_dma). Use a dummy [1] tensor in
            DENSE_MOE; None (unused) in MLP.
        block_to_expert (Optional[nl.NkiTensor]): [N, 1] int32, expert index per block.
            Use a dummy [1, 1] tensor in DENSE_MOE; None (unused) in MLP.
        block_size (int): B, tokens per block, any positive multiple of 128 (default
            4096). MLP wrappers pass T/2 so compute and checkpoint use two
            blocks, one per core. A single block (T == block_size) is split
            across the cores. The config cache is keyed by the rows each core
            runs per block, not T: block_size for whole blocks, half of it for
            a lone block or a shortened last block that the cores split.
        config (Optional[MXFP8MOEFwdConfig]): fused forward configuration carrying every
            non-tensor knob: execution mode, compute/quant dtypes, activation,
            sharding + affinity placement, the two per-phase matmul configs
            (gate_up/down) and their per-block-size variants, the checkpoint emission
            config, clamp limits, skip-DMA mode, bias, the weight layout descriptors,
            the static block count, and the DMA-transpose / fast-DGT / spill-reuse
            flags. When None a default ``MXFP8MOEFwdConfig()`` (DENSE_MOE) is
            used, so the framework can call the kernel with only the tensors +
            ``block_size``. See ``MXFP8MOEFwdConfig`` for per-field docs and defaults.
            Each phase of a block of R rows (block_size, or a shortened dynamic last
            block) runs its config.<phase>_block_configs entry for R, else the cache
            entry for the rows each core runs of it, else the default. A shortened block with neither for
            any phase runs the whole blocks' defaults.
        gate_up_weight_scales (Optional[nl.NkiTensor]): [E, 2*H/32, I_TP] MXFP8 scales
            (float8_e8m0fnu exponent bytes, as quantize_mxfp8 writes them) for
            pre-quantized gate/up weights. Passing scales auto-selects the pre-quantized path:
            gate_up_proj_weight is consumed as pre-quantized MXFP8 (FP8
            [E, 2*H/4, I_TP*4] or x4 [E, 2*H/4, I_TP]) and the on-chip quantize is skipped; when None,
            gate_up_proj_weight is unswizzled BF16 in the orientation selected by
            config.gate_up_weight_td. The x4 swizzle scheme is the phase-config
            quant_scheme (config.gate_up_config / config.down_config): _1x32 by default,
            with scale packing on; set both phase configs' quant_scheme=QuantScheme.WRAPX
            for WRAPX. The offline weight swizzle must match this scheme; a supplied
            config weight TD must carry the same quant_scheme.
        down_weight_scales (Optional[nl.NkiTensor]): [E, I_TP/32, H] MXFP8 scales for
            pre-quantized down weights. When provided, down_proj_weight is consumed as pre-quantized MXFP8
            (FP8 [E, I_TP/4, H*4] or x4 [E, I_TP/4, H]; same scheme resolution as gate/up); when None,
            it is unswizzled BF16 in the orientation selected by
            config.down_weight_td.
        num_valid_tokens (Optional[nl.NkiTensor]): [1] int32, how many leading rows of
            hidden_states hold real tokens. Enables the hardware dynamic block loop.
            Real tokens MUST be the leading rows. Values above T are clamped to T.
            Not supported in MLP.
            Routed MoE counts rows of token_position_to_id instead (clamped to N*B):
            pass live blocks * block_size, where the live blocks lead the table and
            the rest are all padding; skipped blocks then add nothing to the output.
            A dynamic block costs more than a static one, so a static prefix near the
            typical live count (the expected count under balanced routing, which is
            above the balanced E * ceil(ceil(T * top_k / E) / block_size) once
            per-step noise is counted) suits routing best. The rows past the static prefix run as
            whole blocks, then one last block of the smallest of block_size / 4,
            / 2 and / 1 (whole tiles) that holds the rest; a shortened last block
            runs the phase configs cached for its size, if any. Output rows and
            checkpoint slots past the effective count are UNDEFINED; consumers must
            ignore that region, and the backward must be given the same count.
        token_offset (Optional[nl.NkiTensor]): [E] int32, one start row per expert, E
            the weights' expert count. Runs a fixed window of config.num_static_block
            blocks (clamped to N), all static, starting at the block that holds the
            row (clamped so the window stays in range), instead of the leading blocks,
            so an expert's rows are read in place from a buffer that packs several
            experts back to back. A window of ``ceil(rows / block_size) + 1`` blocks
            covers ``rows`` rows starting anywhere in a block. Requires DENSE_MOE and
            num_static_block >= 1. With num_valid_tokens (one entry per expert, the
            rows from its token_offset row) the static blocks are a prefix and the
            dynamic block loop runs on as far as those rows reach, as without an
            offset. Checkpoint slots stay absolute, so the backward must be given the
            same offsets, counts and num_static_block. With one entry, affinities must be zero for rows the
            caller does not own and output rows outside the window are UNDEFINED. With
            E > 1 (ascending offsets), each expert runs over its window in turn, writing
            its rows into one output; rows below its start row keep the earlier
            experts' values. So every row an expert owns (nonzero affinity) comes from
            that expert's call, and must lie inside its blocks; rows no window covers
            are UNDEFINED. The other arguments with an expert axis (weights,
            scales, num_valid_tokens) go to each expert's call by expert. Bias is
            unsupported (dense).
        gate_and_up_proj_bias (Optional[nl.NkiTensor]): [E, 2, I_TP] gate/up bias
            (dtype of hidden_states), required exactly when config.bias=True. Added to the gate/up GEMM
            results before the clamp, so the saved checkpoint includes it.
        down_proj_bias (Optional[nl.NkiTensor]): [E, H] down-projection bias (dtype of
            hidden_states), required exactly when config.bias=True. Each token adds its affinity times
            its expert's row. Bias is supported in routed MoE only.

    Returns:
        tuple:
            - output_hidden_states (nl.NkiTensor): [T, H] MoE FFN output (dtype of
              hidden_states).
          followed by the gate/up activation checkpoint, present only when
          config.checkpoint_config.save_gate_up_proj_act is set:
            - gate_up_proj_act_checkpoint_T (nl.NkiTensor): config.compute_dtype,
              clamped gate pre-activation at [block, 0] and up at [block, 1], stored
              token-major as [N, 2, B, I_TP]; [E, N, 2, B, I_TP] with an [E]
              token_offset (E > 1), expert e's checkpoint at [e], slots outside its
              window UNDEFINED.

    Notes:
        - This wrapper mirrors the backward wrapper (``blockwise_mm_backward_mxfp8.py``):
          it validates inputs, derives dims, builds the 2-D stacked-expert weight
          ``TensorDescriptor``s, allocates the output slabs and the gate/up activation
          checkpoint, then delegates to the dropless impl. It returns the layer output
          plus the checkpoint the backward consumes.

    Pseudocode:
        config = caller presets, then config.<phase>_block_configs / cache / defaults
        validate inputs; derive T, H, I_TP, E, N
        if ROUTED_MOE: zero this core's output slab [T, H]
        for n in this core's blocks (static prefix, then with num_valid_tokens a
                dynamic tail; a lone or odd last block halves across the cores when
                B is a multiple of 256):
            e = block_to_expert[n] if ROUTED_MOE else 0
            rows = token_position_to_id[n*B : (n+1)*B] if ROUTED_MOE else [n*B, (n+1)*B)
            x = hidden_states[rows]                                   # [B, H]
            gate = x @ W_gate[e] (+ b_gate[e]); up = x @ W_up[e] (+ b_up[e])
            gate = clamp(gate, non-linear limits); up = clamp(up, linear limits)
            checkpoint[n, 0], checkpoint[n, 1] = gate, up              # when saved
            inter = act(gate) * up * affinity[rows, e]                 # no affinity in MLP
            y = inter @ W_down[e] (+ affinity[rows, e] * b_down[e])    # [B, H]
            if ROUTED_MOE: slab[core][rows] = y, or += y with is_tensor_update_accumulating
            else: output[rows] = y
        if ROUTED_MOE: output = slab[0] + slab[1]
    """
    if token_offset == None or token_offset.shape[0] == 1:
        return _blockwise_mm_fwd_mxfp8(
            hidden_states=hidden_states,
            expert_affinities_masked=expert_affinities_masked,
            gate_up_proj_weight=gate_up_proj_weight,
            down_proj_weight=down_proj_weight,
            token_position_to_id=token_position_to_id,
            block_to_expert=block_to_expert,
            block_size=block_size,
            config=config,
            gate_up_weight_scales=gate_up_weight_scales,
            down_weight_scales=down_weight_scales,
            num_valid_tokens=num_valid_tokens,
            token_offset=token_offset,
            gate_and_up_proj_bias=gate_and_up_proj_bias,
            down_proj_bias=down_proj_bias,
        )

    # Several experts packed back to back: the one-call kernel once per expert, every
    # call writing its window's rows into one shared output.
    config = MXFP8MOEFwdConfig() if config == None else config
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
    output_hidden_states = nl.ndarray((T, H), dtype=hidden_states.dtype, buffer=nl.shared_hbm)

    def expert_kwargs(expert_idx):
        return dict(
            hidden_states=hidden_states,
            expert_affinities_masked=expert_affinities_masked[expert_idx],
            gate_up_proj_weight=expert_entry(gate_up_proj_weight, expert_idx),
            down_proj_weight=expert_entry(down_proj_weight, expert_idx),
            token_position_to_id=token_position_to_id,
            block_to_expert=block_to_expert,
            block_size=block_size,
            config=config,
            gate_up_weight_scales=expert_entry(gate_up_weight_scales, expert_idx),
            down_weight_scales=expert_entry(down_weight_scales, expert_idx),
            num_valid_tokens=expert_entry(num_valid_tokens, expert_idx),
            token_offset=expert_entry(token_offset, expert_idx),
            gate_and_up_proj_bias=expert_entry(gate_and_up_proj_bias, expert_idx),
            down_proj_bias=expert_entry(down_proj_bias, expert_idx),
            output_hidden_states_out=output_hidden_states,
            gate_up_proj_act_checkpoint_out=checkpoints.slot(expert_idx),
        )

    # Each call writes its checkpoint straight into its slot of the [E, N, 2, B, I_TP] stack.
    checkpoints = ExpertStack("gate_up_proj_act_checkpoint_T", num_experts)
    run_expert_windows(
        _blockwise_mm_fwd_mxfp8,
        expert_kwargs,
        token_offset,
        shared=(output_hidden_states,),
        leading_rows=window_leading_rows(T, block_size, config.num_static_block, num_valid_tokens != None),
    )
    if not config.checkpoint_config.save_gate_up_proj_act:
        return (output_hidden_states,)
    nisa.core_barrier(checkpoints.tensor, (0, 1))
    return output_hidden_states, checkpoints.tensor


def _blockwise_mm_fwd_mxfp8(
    # --- Required input tensors ---
    hidden_states: nl.NkiTensor,
    expert_affinities_masked: Optional[nl.NkiTensor],
    gate_up_proj_weight: nl.NkiTensor,
    down_proj_weight: nl.NkiTensor,
    token_position_to_id: Optional[nl.NkiTensor],
    block_to_expert: Optional[nl.NkiTensor],
    block_size: int = 4096,
    # --- Fused kernel configuration (all non-tensor knobs live here) ---
    config: Optional[MXFP8MOEFwdConfig] = None,
    # --- Optional pre-quantized weight scales (enables the MXFP8 x4 weight path) ---
    gate_up_weight_scales: Optional[nl.NkiTensor] = None,
    down_weight_scales: Optional[nl.NkiTensor] = None,
    # --- Optional hardware dynamic block loop (mirrors the bf16 hybrid kernel) ---
    num_valid_tokens: Optional[nl.NkiTensor] = None,
    # --- Optional static window at a runtime row (one expert of a packed buffer) ---
    token_offset: Optional[nl.NkiTensor] = None,
    # --- Optional biases (required exactly when config.bias=True) ---
    gate_and_up_proj_bias: Optional[nl.NkiTensor] = None,
    down_proj_bias: Optional[nl.NkiTensor] = None,
    output_hidden_states_out: Optional[nl.NkiTensor] = None,
    gate_up_proj_act_checkpoint_out: Optional[ExpertSlot] = None,
) -> tuple:
    """One call of ``blockwise_mm_fwd_mxfp8``: one expert's window with a [1]
    token_offset, or the whole call without one. Arguments and returns as there.

    ``output_hidden_states_out``: a caller-owned [T, H] buffer the call writes its
    output rows into instead of allocating its own. ``gate_up_proj_act_checkpoint_out``:
    where its [N, 2, B, I_TP] checkpoint goes instead, when saved."""
    config = MXFP8MOEFwdConfig() if config == None else copy_config(config)
    # The cache lookup below reads these shapes; a cached config keeps the caller's execution_mode.
    _validate_required_inputs_and_block_size(
        hidden_states=hidden_states,
        gate_up_proj_weight=gate_up_proj_weight,
        down_proj_weight=down_proj_weight,
        token_position_to_id=token_position_to_id,
        block_to_expert=block_to_expert,
        expert_affinities_masked=expert_affinities_masked,
        block_size=block_size,
        mlp_mode=(config.execution_mode == ExecutionMode.MLP),
    )
    gate_up_proj_weight = view_prequantized_weight_as_x4(gate_up_proj_weight, gate_up_weight_scales)
    down_proj_weight = view_prequantized_weight_as_x4(down_proj_weight, down_weight_scales)
    # The cache is keyed by the rows each core runs, which a lone block halves. A
    # token offset without a dynamic tail runs a window of num_static_block blocks.
    n_blocks = (
        div_ceil(hidden_states.shape[0], block_size)
        if config.execution_mode.is_dense
        else token_position_to_id.shape[0] // block_size
    )
    if token_offset != None and num_valid_tokens == None and config.num_static_block != None:
        n_blocks = min(config.num_static_block, n_blocks)
    shape = input_shape_from_tensors(
        gate_up_proj_weight,
        down_proj_weight,
        fwd_rows_per_core(block_size, block_size, n_blocks),
        config.execution_mode,
        gate_up_weight_scales,
        down_weight_scales,
        num_valid_tokens=num_valid_tokens,
    )
    key = make_moe_config_key(
        shape,
        (gate_up_proj_weight.dtype, down_proj_weight.dtype),
        config,
        backward=False,
    )
    user_config = config
    # Each phase of a block of R rows runs, in order: the caller's config for that
    # phase at R, the cache entry for R, or the default.
    user_blocks = phase_block_configs(config, FWD_PHASE_NAMES)
    cached_config = get_cached_moe_fwd_config(key, config)
    if cached_config != None:
        config = cached_config
    whole_block_phases = phases_for_size(user_blocks, block_size, None, FWD_PHASE_NAMES)
    uses_defaults = cached_config == None and len(whole_block_phases) == 0
    config = with_phases(config, whole_block_phases, config, FWD_PHASE_NAMES)
    # A shortened dynamic last block resolves its own size the same way.
    tail_sizes = []
    tail_configs = {}
    if num_valid_tokens != None:
        tail_sizes = [rows for rows in tail_sizes_for(block_size) if rows < block_size]
        tail_rows = {rows: fwd_rows_per_core(rows, block_size, n_blocks) for rows in tail_sizes}
        tail_configs = get_cached_moe_block_configs(key, config, user_config, tail_rows, backward=False)

    # The dense modes (DENSE_MOE / MLP: E=1, top_k=1) write disjoint output rows directly,
    # so the per-block output scatter never accumulates; force accumulation off to match
    # the direct path regardless of what the caller set.
    if config.execution_mode.is_dense:
        config.is_tensor_update_accumulating = False

    # The phase configs carry the one quantization scheme for every operand (BF16 or
    # pre-quantized); unset, it is _1x32 with scale packing on
    # (config.*_config.enable_scale_packing).
    config.resolve_phase_defaults()
    quant_scheme = config.quant_scheme

    # Resolve optional weight descriptors once. Their orientation governs BF16 shapes.
    # Descriptors the kernel builds follow the resolved scheme; 1x32 loads only via PE.
    # MLP's shared BF16 layout is a tensor fact, resolved after matching caller presets.
    gate_up_cfg_td = config.gate_up_weight_td
    down_cfg_td = config.down_weight_td
    default_orientation = TensorOrientation.K_BY_F if config.execution_mode == ExecutionMode.MLP else None
    default_swizzle = SwizzleMode.PE if quant_scheme == QuantScheme._1x32 else SwizzleMode.DGT
    if gate_up_cfg_td == None:
        gate_up_cfg_td = TensorDescriptor(
            orientation=default_orientation, quant_scheme=quant_scheme, swizzle_mode=default_swizzle
        )
    if down_cfg_td == None:
        down_cfg_td = TensorDescriptor(
            orientation=default_orientation, quant_scheme=quant_scheme, swizzle_mode=default_swizzle
        )
    _validate_kernel_options(
        config=config,
        gate_up_weight_scales=gate_up_weight_scales,
        down_weight_scales=down_weight_scales,
        num_valid_tokens=num_valid_tokens,
        gate_and_up_proj_bias=gate_and_up_proj_bias,
        down_proj_bias=down_proj_bias,
    )

    # LNC2 sharding is a launch fact, not a config knob: read the shard count from
    # the grid. The kernel is only supported under LNC2 (num_shards == 2).
    num_shards = nl.num_programs(axes=0)
    kernel_assert(num_shards == LNC_CORES, f"Kernel is LNC{LNC_CORES}-only, got {num_shards} cores")
    T, H, I_TP, E, N = _validate_inputs_and_derive_dims(
        hidden_states=hidden_states,
        gate_up_proj_weight=gate_up_proj_weight,
        down_proj_weight=down_proj_weight,
        token_position_to_id=token_position_to_id,
        block_to_expert=block_to_expert,
        expert_affinities_masked=expert_affinities_masked,
        block_size=block_size,
        single_expert_dense=config.execution_mode.is_dense,
        gate_up_weight_scales=gate_up_weight_scales,
        down_weight_scales=down_weight_scales,
        gate_up_weight_orientation=_weight_orientation(gate_up_cfg_td),
        down_weight_orientation=_weight_orientation(down_cfg_td),
        num_valid_tokens=num_valid_tokens,
        mlp_mode=(config.execution_mode == ExecutionMode.MLP),
        quant_scheme=quant_scheme,
        gate_and_up_proj_bias=gate_and_up_proj_bias,
        down_proj_bias=down_proj_bias,
        wrapx_fast_dgt=_wrapx_operands_fast_dgt(
            config, gate_up_cfg_td, down_cfg_td, gate_up_weight_scales, down_weight_scales
        ),
    )
    validate_token_offset(token_offset, num_valid_tokens, config)

    # The shared MXFP8 matmul mis-computes a pre-quantized GEMM that is LOGICALLY SQUARE
    # (contraction K == free/output N) on the mixed BF16-LHS x x4-RHS path. I_TP == H makes
    # BOTH forward GEMMs square (gate/up: K=H, N=I_TP; down: K=I_TP, N=H), so the gate/up
    # result is already wrong (its checkpoint fails first) -- this is NOT a down-phase issue,
    # and it is independent of config.execution_mode, the gate/up weight slicing, tiling, and the
    # load mode. Fail loudly until the shared matmul's square-K==N pre-quant path is fixed; real
    # MoE shapes never have hidden == intermediate/TP (Qwen3 H=4096, I_TP in {1536, 768}).
    # TODO(matmul-mxfp8): fix the K==N pre-quantized matmul + remove this guard.
    kernel_assert(
        not ((gate_up_weight_scales is not None or down_weight_scales is not None) and I_TP == H),
        f"pre-quantized weights with I_TP == H ({I_TP}) are not yet supported: the shared MXFP8 "
        "matmul is incorrect for a logically-square (K == N) pre-quantized GEMM; real MoE shapes "
        "have hidden != intermediate/TP",
    )

    # Auto-generate the per-phase matmul configs from the derived dims. The
    # forward drives generic_matmul_mxfp8_api directly (not the generic matmul
    # kernel entry point), so its configs never otherwise pass through
    # auto_generate_default — this fills the derived fields (tile sizes,
    # TILES_IN_LOAD_M/N) the dropless impl feeds into the matmul calls.
    _auto_generate_moe_fwd_configs(config, block_size=block_size, H=H, I_TP=I_TP)
    # The defaults generated for block_size run at any row count. When the whole
    # blocks run them too, a tail keeps their config and spilled weights.
    default_config = config
    if tail_sizes and not uses_defaults:
        default_config = with_phases(config, {}, user_config, FWD_PHASE_NAMES)
        _auto_generate_moe_fwd_configs(default_config, block_size=block_size, H=H, I_TP=I_TP)
    block_configs = {}
    for rows in tail_sizes:
        phases = phases_for_size(user_blocks, rows, tail_configs.get(rows), FWD_PHASE_NAMES)
        if len(phases) > 0:
            block_config = with_phases(config, phases, user_config, FWD_PHASE_NAMES)
            _auto_generate_moe_fwd_configs(block_config, block_size=rows, H=H, I_TP=I_TP)
            block_configs[rows] = block_config
        elif not uses_defaults:
            block_configs[rows] = default_config

    # Build data-bearing TensorDescriptors locally (passed flat into the dropless
    # impl). Weights are either unswizzled BF16 (F-by-K) or pre-quantized MXFP8 x4
    # (K-by-F, /4); the dropless impl branches on ``weight_td.scales is None`` and the
    # matmul API skips the on-chip quantize/spill for an already-quantized operand.
    # For the BF16 path the layout facts (swizzle_mode / quant_scheme / orientation /
    # scales_are_packed) come from the caller's config weight TDs (validated against the
    # phase-config scheme) or the scheme-derived defaults above; the orchestrator's
    # fast_dma_transpose still folds DGT into DGT_FAST. For the x4 path the layout facts are
    # auto-resolved by TensorDescriptor (quantized => is_swizzled, K_BY_F orientation,
    # packed-scales set from the phase config) and carry the resolved quant scheme.
    hidden_states_td = TensorDescriptor(data=hidden_states)

    gate_up_weight_quantized = gate_up_weight_scales is not None
    down_weight_quantized = down_weight_scales is not None

    # Build the two data-bearing descriptors through one orientation-processing
    # helper. For F_BY_K gate/up, [gate|up] is a K-slice and effective_k_dim=H
    # caps each half. For K_BY_F it is an N-slice, so the stored K is already H;
    # sharding the doubled free dimension presents one I_TP-wide half to the GEMM.
    if not gate_up_weight_quantized:
        gate_up_weight_td = _build_bf16_weight_td(
            data=gate_up_proj_weight,
            config_td=gate_up_cfg_td,
            f_by_k_shape=(E * I_TP, 2 * H),
            k_by_f_shape=(E * H, 2 * I_TP),
            f_by_k_effective_k_dim=H,
            shard_k_by_f=True,
        )
    else:
        # x4 [E, 2*H/4, I_TP] -> 2D [E*2*H/4, I_TP] (K-by-F, K/4=2*H/4, F=I_TP).
        # Dense scales [E, K // 32, F] -> 2D [E * K // 32, F].
        gate_up_scales_2d = gate_up_weight_scales.reshape(
            (E * gate_up_weight_scales.shape[1], gate_up_weight_scales.shape[2])
        )
        gate_up_weight_td = TensorDescriptor(
            data=gate_up_proj_weight.reshape((E * (2 * H // INTERLEAVE_FACTOR), I_TP)),
            scales=gate_up_scales_2d,
            effective_k_dim=H,
            quant_scheme=quant_scheme,
            swizzle_mode=default_swizzle,
        )

    if not down_weight_quantized:
        down_weight_td = _build_bf16_weight_td(
            data=down_proj_weight,
            config_td=down_cfg_td,
            f_by_k_shape=(E * H, I_TP),
            k_by_f_shape=(E * I_TP, H),
        )
    else:
        # x4 [E, I_TP/4, H] -> 2D [E*I_TP/4, H] (K-by-F, K/4=I_TP/4, F=H).
        # Dense scales [E, K // 32, F] -> 2D [E * K // 32, F].
        down_scales_2d = down_weight_scales.reshape((E * down_weight_scales.shape[1], down_weight_scales.shape[2]))
        down_weight_td = TensorDescriptor(
            data=down_proj_weight.reshape((E * (I_TP // INTERLEAVE_FACTOR), H)),
            scales=down_scales_2d,
            quant_scheme=quant_scheme,
            swizzle_mode=default_swizzle,
        )

    if not config.dma_transpose_enabled:
        for operand in (hidden_states_td, gate_up_weight_td, down_weight_td):
            operand.disable_dma_transpose = True

    if config.execution_mode == ExecutionMode.MLP:
        token_position_to_id_td = None
        block_to_expert_td = None
        expert_affinities_masked_td = None
    else:
        token_position_to_id_td = TensorDescriptor(data=token_position_to_id)
        block_to_expert_td = TensorDescriptor(data=block_to_expert)
        expert_affinities_masked_td = TensorDescriptor(data=expert_affinities_masked)
    num_valid_tokens_td = TensorDescriptor(data=num_valid_tokens) if num_valid_tokens is not None else None
    token_offset_td = TensorDescriptor(data=token_offset) if token_offset is not None else None

    # Allocate outputs. SHARD_ON_BLOCK gives each core its own scratch output
    # slab (output_slabs[shard_id]); the per-shard slabs are summed into the
    # returned [T, H] output by the final reduce. Separate slabs avoid the
    # cross-core write race when top_k > 1 routes a token's blocks onto
    # different cores. Checkpoints are written per-block, so no cross-core
    # aliasing there (each core owns a disjoint block subset).
    #
    # The dense modes (DENSE_MOE / MLP: E=1, top_k=1) write disjoint output rows per core
    # directly into output_hidden_states, so the scratch slabs are unnecessary
    # (skips their alloc + zero-init + reduce in the dropless impl).
    # When blocks sum top-k contributions the slabs take config.accumulation_dtype
    # (FP32 by default), so neither those sums nor the cross-core reduce round.
    checkpoint_config = config.checkpoint_config
    hbm_buffer = nl.shared_hbm
    output_hidden_states = output_hidden_states_out
    if output_hidden_states == None:
        output_hidden_states = nl.ndarray((T, H), dtype=hidden_states.dtype, buffer=hbm_buffer)
    output_slabs = (
        None
        if config.execution_mode.is_dense
        else nl.ndarray(
            (LNC_CORES, T, H),
            dtype=config.accumulation_dtype if config.is_tensor_update_accumulating else hidden_states.dtype,
            buffer=hbm_buffer,
        )
    )
    # Allocate the gate/up checkpoint only when its save flag is set; a disabled
    # checkpoint is passed to the impl as None so it skips the store.
    gate_up_proj_act_checkpoint_T = None
    if checkpoint_config.save_gate_up_proj_act:
        gate_up_shape = (N, 2, block_size, I_TP)
        if gate_up_proj_act_checkpoint_out != None:
            gate_up_proj_act_checkpoint_T = gate_up_proj_act_checkpoint_out.take(gate_up_shape, config.compute_dtype)
        else:
            gate_up_proj_act_checkpoint_T = nl.ndarray(gate_up_shape, dtype=config.compute_dtype, buffer=hbm_buffer)

    blockwise_mm_fwd_dropless_mxfp8(
        hidden_states_td=hidden_states_td,
        gate_up_weight_td=gate_up_weight_td,
        down_weight_td=down_weight_td,
        token_position_to_id_td=token_position_to_id_td,
        block_to_expert_td=block_to_expert_td,
        expert_affinities_masked_td=expert_affinities_masked_td,
        T=T,
        H=H,
        I_TP=I_TP,
        E=E,
        N=N,
        block_size=block_size,
        config=config,
        block_configs=block_configs,
        output_hidden_states=output_hidden_states,
        output_slabs=output_slabs,
        gate_up_proj_act_checkpoint_T=gate_up_proj_act_checkpoint_T,
        num_valid_tokens_td=num_valid_tokens_td,
        token_offset_td=token_offset_td,
        gate_and_up_proj_bias=gate_and_up_proj_bias,
        down_proj_bias=down_proj_bias,
    )

    # Return arity tracks the save flag (mirrors the backward's bias-conditional
    # return): the gate/up checkpoint is appended only when saved, so the test
    # framework's positional output mapping never sees a None. Order is fixed: output
    # first, then the gate/up activation checkpoint.
    outputs = [output_hidden_states]
    if checkpoint_config.save_gate_up_proj_act:
        outputs.append(gate_up_proj_act_checkpoint_T)
    return tuple(outputs)


def _weight_orientation(config_td: Optional[TensorDescriptor]) -> TensorOrientation:
    """Resolve an optional config descriptor to the BF16 input orientation."""
    if config_td is None:
        return TensorOrientation.F_BY_K
    return config_td.orientation


def _loads_bf16_weight_via_pe(
    config_td: TensorDescriptor, weight_scales: Optional[nl.NkiTensor], is_dense: bool
) -> bool:
    """Whether a WRAPX BF16 weight loads through the PE swizzle. Routed K_BY_F weights are
    rebuilt as F_BY_K DGT before the block loop."""
    if weight_scales is not None or config_td.swizzle_mode != SwizzleMode.PE:
        return False
    return is_dense or config_td.orientation != TensorOrientation.K_BY_F


def _wrapx_operands_fast_dgt(
    config: MXFP8MOEFwdConfig,
    gate_up_cfg_td: TensorDescriptor,
    down_cfg_td: TensorDescriptor,
    gate_up_weight_scales: Optional[nl.NkiTensor],
    down_weight_scales: Optional[nl.NkiTensor],
) -> bool:
    """Whether every WRAPX BF16 operand loads through fast DGT: fast DMA transpose is on and
    no BF16 weight loads through the PE swizzle. The activations follow fast_dma_transpose."""
    return (
        config.quant_scheme == QuantScheme.WRAPX
        and config.fast_dma_transpose
        and not _loads_bf16_weight_via_pe(gate_up_cfg_td, gate_up_weight_scales, config.execution_mode.is_dense)
        and not _loads_bf16_weight_via_pe(down_cfg_td, down_weight_scales, config.execution_mode.is_dense)
    )


def _build_bf16_weight_td(
    data: nl.NkiTensor,
    config_td: TensorDescriptor,
    f_by_k_shape: tuple,
    k_by_f_shape: tuple,
    f_by_k_effective_k_dim: Optional[int] = None,
    shard_k_by_f: bool = False,
) -> TensorDescriptor:
    """Attach config metadata and reshape one BF16 weight for its declared orientation."""
    k_by_f = config_td.orientation == TensorOrientation.K_BY_F
    return TensorDescriptor(
        data=data.reshape(k_by_f_shape if k_by_f else f_by_k_shape),
        effective_k_dim=None if k_by_f else f_by_k_effective_k_dim,
        swizzle_mode=config_td.swizzle_mode,
        quant_scheme=config_td.quant_scheme,
        orientation=config_td.orientation,
        scales_are_packed=config_td.scales_are_packed,
        is_col_parallel_sharded=shard_k_by_f and k_by_f,
        disable_dma_transpose=config_td.disable_dma_transpose,
    )


def _validate_kernel_options(
    config: MXFP8MOEFwdConfig,
    gate_up_weight_scales: Optional[nl.NkiTensor] = None,
    down_weight_scales: Optional[nl.NkiTensor] = None,
    num_valid_tokens: Optional[nl.NkiTensor] = None,
    gate_and_up_proj_bias: Optional[nl.NkiTensor] = None,
    down_proj_bias: Optional[nl.NkiTensor] = None,
):
    """Gate features not yet wired into the MXFP8 forward dropless impl.

    Keeps the forward in lockstep with the backward's supported set: AFFINITY_ON_I,
    SiLU or Swish, E4M3, LNC2, BF16 compute. Sharding for the forward is SHARD_ON_BLOCK.
    """
    kernel_assert(
        config.affinity_option == AffinityOption.AFFINITY_ON_I,
        "blockwise_mm_fwd_mxfp8 currently only supports AFFINITY_ON_I, "
        f"got config.affinity_option={config.affinity_option}",
    )
    kernel_assert(
        config.shard_option == ShardOption.SHARD_ON_BLOCK,
        f"blockwise_mm_fwd_mxfp8 currently only supports SHARD_ON_BLOCK, got config.shard_option={config.shard_option}",
    )
    if config.execution_mode == ExecutionMode.MLP:
        kernel_assert(
            config.execution_mode.is_dense,
            f"config.execution_mode=ExecutionMode.MLP must be a dense mode, got {config.execution_mode}",
        )
        kernel_assert(
            num_valid_tokens is None,
            "config.execution_mode=ExecutionMode.MLP does not support dynamic blocks: num_valid_tokens must be None",
        )
    kernel_assert(
        config.activation_type in (ActFnType.SiLU, ActFnType.Swish),
        f"blockwise_mm_fwd_mxfp8 supports ActFnType.SiLU and ActFnType.Swish, got {config.activation_type}",
    )
    kernel_assert(
        config.fp8_x4_dtype == float8_e4m3fn_x4,
        f"config.fp8_x4_dtype must be float8_e4m3fn_x4 (E5M2 is untested), got {config.fp8_x4_dtype}",
    )
    kernel_assert(
        config.compute_dtype == nl.bfloat16,
        f"config.compute_dtype must be nl.bfloat16 (DGT does not support FP32), got {config.compute_dtype}",
    )
    quant_scheme = config.quant_scheme
    # A caller weight descriptor must describe the scheme the matmul configs load with;
    # the only 1x32 loader is the PE swizzle, so DGT / DGT_FAST would be ignored.
    for entry in (("gate_up_weight_td", config.gate_up_weight_td), ("down_weight_td", config.down_weight_td)):
        name = entry[0]
        weight_td = entry[1]
        if weight_td != None:
            kernel_assert(
                weight_td.quant_scheme == quant_scheme,
                f"config.{name} quant_scheme must match the gate_up_config/down_config quant_scheme, "
                f"got {weight_td.quant_scheme} vs {quant_scheme}",
            )
            kernel_assert(
                quant_scheme != QuantScheme._1x32 or weight_td.swizzle_mode == SwizzleMode.PE,
                f"config.{name} with quant_scheme=_1x32 requires swizzle_mode=SwizzleMode.PE, "
                f"got {weight_td.swizzle_mode}",
            )
    # Reusing one quantized weight copy across blocks is only correct when every
    # block uses the same expert. The dense modes (DENSE_MOE / MLP) assert E == 1, making
    # that a compile-time fact; the routed path would need a runtime same-expert predicate.
    kernel_assert(
        not config.reuse_spilled_weights or config.execution_mode.is_dense,
        "config.reuse_spilled_weights=True requires a dense config.execution_mode (ExecutionMode.DENSE_MOE or "
        "ExecutionMode.MLP, E=1); set config.reuse_spilled_weights=False, "
        f"got execution_mode={config.execution_mode}",
    )
    # Routed BF16 weights are sliced per expert at load time: the WRAPX DGT loader applies
    # scalar_offset, the fast-DGT and 1x32 loaders f_scalar_offset; the wrapX PE loader applies
    # neither. Routed WRAPX K_BY_F weights are rebuilt as F_BY_K before the block loop, so only
    # an F_BY_K WRAPX descriptor can select the wrapX PE loader.
    if not config.execution_mode.is_dense and quant_scheme == QuantScheme.WRAPX:
        for name, weight_td, weight_scales in (
            ("gate_up_weight_td", config.gate_up_weight_td, gate_up_weight_scales),
            ("down_weight_td", config.down_weight_td, down_weight_scales),
        ):
            if weight_scales is None and weight_td != None and weight_td.orientation != TensorOrientation.K_BY_F:
                kernel_assert(
                    weight_td.swizzle_mode in (SwizzleMode.DGT, SwizzleMode.DGT_FAST),
                    f"routed MoE BF16 config.{name} with QuantScheme.WRAPX requires swizzle_mode=SwizzleMode.DGT "
                    f"or DGT_FAST, got {weight_td.swizzle_mode}: the wrapX PE-swizzle weight loader ignores the "
                    "per-expert offset (dense-only); use QuantScheme._1x32 phase configs for a PE weight load",
                )
    # config.bias switches the bias on, as in the backward, so both tensors must agree with it.
    for name, bias in (("gate_and_up_proj_bias", gate_and_up_proj_bias), ("down_proj_bias", down_proj_bias)):
        kernel_assert(
            (bias is not None) == config.bias,
            f"{name} must be provided exactly when config.bias=True (config.bias={config.bias})",
        )
    # The backward computes bias gradients only for routed MoE.
    kernel_assert(
        not config.bias or config.execution_mode == ExecutionMode.ROUTED_MOE,
        f"bias is only supported in routed MoE, got execution_mode={config.execution_mode}",
    )


def _validate_required_inputs_and_block_size(
    hidden_states: Optional[nl.NkiTensor],
    gate_up_proj_weight: Optional[nl.NkiTensor],
    down_proj_weight: Optional[nl.NkiTensor],
    token_position_to_id: Optional[nl.NkiTensor],
    block_to_expert: Optional[nl.NkiTensor],
    expert_affinities_masked: Optional[nl.NkiTensor],
    block_size: int,
    mlp_mode: bool,
):
    """Check that the tensors the mode needs are present and, outside MLP, that block_size is
    a positive multiple of 128. Needs only the caller's inputs and execution mode, so the
    entry runs it before the config-cache lookup reads the tensor shapes."""
    required = (
        ("hidden_states", hidden_states),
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
    if not mlp_mode:
        # Blocks are whole 128-row tiles, contiguous (dense) or gathered (routed).
        kernel_assert(
            block_size > 0 and block_size % 128 == 0,
            f"block_size must be a positive multiple of 128, got {block_size}",
        )


def _validate_inputs_and_derive_dims(
    hidden_states: Optional[nl.NkiTensor],
    gate_up_proj_weight: Optional[nl.NkiTensor],
    down_proj_weight: Optional[nl.NkiTensor],
    token_position_to_id: Optional[nl.NkiTensor],
    block_to_expert: Optional[nl.NkiTensor],
    expert_affinities_masked: Optional[nl.NkiTensor],
    block_size: int,
    single_expert_dense: bool = False,
    gate_up_weight_scales: Optional[nl.NkiTensor] = None,
    down_weight_scales: Optional[nl.NkiTensor] = None,
    gate_up_weight_orientation: TensorOrientation = TensorOrientation.F_BY_K,
    down_weight_orientation: TensorOrientation = TensorOrientation.F_BY_K,
    num_valid_tokens: Optional[nl.NkiTensor] = None,
    mlp_mode: bool = False,
    quant_scheme: QuantScheme = QuantScheme._1x32,
    gate_and_up_proj_bias: Optional[nl.NkiTensor] = None,
    down_proj_bias: Optional[nl.NkiTensor] = None,
    wrapx_fast_dgt: bool = False,
) -> tuple:
    """Validate raw inputs and return derived dims (T, H, I_TP, E, N) as plain ints.

    Mirrors the backward's validator but on the forward's input set (no
    output_hidden_states_grad, no checkpoints as inputs). Activations are BF16
    only (gathered per-block via indirect DMA, which breaks MXFP8 quant groups).
    Weights are either unswizzled BF16 or pre-quantized MXFP8 x4 (when the
    matching ``*_weight_scales`` are provided). ``single_expert_dense`` is
    ``config.execution_mode.is_dense`` (DENSE_MOE or MLP) and ``mlp_mode`` is
    ``config.execution_mode == ExecutionMode.MLP``.
    """
    _validate_required_inputs_and_block_size(
        hidden_states=hidden_states,
        gate_up_proj_weight=gate_up_proj_weight,
        down_proj_weight=down_proj_weight,
        token_position_to_id=token_position_to_id,
        block_to_expert=block_to_expert,
        expert_affinities_masked=expert_affinities_masked,
        block_size=block_size,
        mlp_mode=mlp_mode,
    )

    gate_up_weight_quantized = gate_up_weight_scales is not None
    down_weight_quantized = down_weight_scales is not None

    T = hidden_states.shape[0]
    H = hidden_states.shape[1]
    E = down_proj_weight.shape[0]
    # Both GEMMs contract over the input dim (gate/up over H, down over I_TP).
    # Raw BF16 accepts either forward-natural F_BY_K or backward-natural K_BY_F.
    # Pre-quantized x4 keeps its fixed forward-kernel layout:
    #   BF16 F_BY_K: gate_up [E, I_TP, 2, H]  down [E, H, I_TP]
    #   BF16 K_BY_F: gate_up [E, H, 2, I_TP]  down [E, I_TP, H]
    #   x4:          gate_up [E, 2*H/4, I_TP] down [E, I_TP/4, H]
    # gate_up packs the "2" (gate/up) into the K axis: per intermediate channel the 2*H
    # columns are [gate(H), up(H)], so gate/up is a K-slice (rhs_k_offset=0/H). H is read
    # from hidden_states ([T, H]); I_TP from the down weight (its trailing dim for BF16
    # F_BY_K, dim 1 for BF16 K_BY_F, or dim-1 * 4 for the x4 K-by-F layout).
    # Pre-quantized weights arrive in the forward-natural x4 layout (gate_up
    # [E, 2*H/4, I_TP], down [E, I_TP/4, H]) plus their MX scales, so the on-chip
    # quantize path is skipped and the matmul consumes the weight directly. The x4
    # data must be swizzled with the SAME K permutation as the activation load mode,
    # the phase-config quant_scheme (WRAPX or 1x32). The caller (weight producer) is
    # responsible for matching the two.
    if down_weight_quantized:
        I_TP = down_proj_weight.shape[1] * INTERLEAVE_FACTOR
    elif down_weight_orientation == TensorOrientation.K_BY_F:
        I_TP = down_proj_weight.shape[1]
    else:
        I_TP = down_proj_weight.shape[2]
    N = div_ceil(T, block_size) if single_expert_dense else token_position_to_id.shape[0] // block_size

    # Weight ranks + full shapes, per orientation.
    gate_up_shape = gate_up_proj_weight.shape
    if not gate_up_weight_quantized:
        if gate_up_weight_orientation == TensorOrientation.K_BY_F:
            kernel_assert(
                len(gate_up_shape) == 4 and gate_up_shape == (E, H, 2, I_TP),
                f"gate_up_weight shape {tuple(gate_up_shape)} must match backward-natural "
                f"[E={E}, H={H}, 2, I_TP={I_TP}] (gate_up_weight_td.orientation=K_BY_F)",
            )
        else:
            kernel_assert(
                len(gate_up_shape) == 4 and gate_up_shape == (E, I_TP, 2, H),
                f"gate_up_weight shape {tuple(gate_up_shape)} must match "
                f"[E={E}, I_TP={I_TP}, 2, H={H}] (gate_up_weight_td.orientation=F_BY_K)",
            )
    else:
        kernel_assert(
            len(gate_up_shape) == 3 and gate_up_shape == (E, 2 * H // INTERLEAVE_FACTOR, I_TP),
            f"pre-quantized gate_up_weight x4 shape {tuple(gate_up_shape)} must match "
            f"[E={E}, 2*H/4={2 * H // INTERLEAVE_FACTOR}, I_TP={I_TP}] (FP8 [E, 2*H/4, I_TP*4])",
        )

    down_shape = down_proj_weight.shape
    if not down_weight_quantized:
        if down_weight_orientation == TensorOrientation.K_BY_F:
            kernel_assert(
                len(down_shape) == 3 and down_shape == (E, I_TP, H),
                f"down_weight shape {tuple(down_shape)} must match backward-natural "
                f"[E={E}, I_TP={I_TP}, H={H}] (down_weight_td.orientation=K_BY_F)",
            )
        else:
            kernel_assert(
                len(down_shape) == 3 and down_shape == (E, H, I_TP),
                f"down_weight shape {tuple(down_shape)} must match "
                f"[E={E}, H={H}, I_TP={I_TP}] (down_weight_td.orientation=F_BY_K)",
            )
    else:
        kernel_assert(
            len(down_shape) == 3 and down_shape == (E, I_TP // INTERLEAVE_FACTOR, H),
            f"pre-quantized down_weight x4 shape {tuple(down_shape)} must match "
            f"[E={E}, I_TP/4={I_TP // INTERLEAVE_FACTOR}, H={H}] (FP8 [E, I_TP/4, H*4])",
        )

    # Activations: [T, H], BF16 only.
    hidden_states_shape = hidden_states.shape
    kernel_assert(
        len(hidden_states_shape) == 2 and hidden_states_shape == (T, H),
        f"hidden_states shape {tuple(hidden_states_shape)} must match [T={T}, H={H}]",
    )
    kernel_assert(
        hidden_states.dtype in [nl.bfloat16],
        f"hidden_states dtype must be bfloat16, got {hidden_states.dtype}",
    )

    # Routing tensor shapes. In DENSE_MOE the framework has already packed one
    # expert's tokens, so routing tensors are single-entry dummies.
    if not mlp_mode:
        token_position_to_id_shape = token_position_to_id.shape
        block_to_expert_shape = block_to_expert.shape
        if single_expert_dense:
            kernel_assert(
                len(token_position_to_id_shape) == 1 and token_position_to_id_shape[0] == 1,
                "config.execution_mode=ExecutionMode.DENSE_MOE expects dummy token_position_to_id shape [1], "
                f"got {tuple(token_position_to_id_shape)}",
            )
            kernel_assert(
                len(block_to_expert_shape) == 2 and block_to_expert_shape == (1, 1),
                "config.execution_mode=ExecutionMode.DENSE_MOE expects dummy block_to_expert shape [1, 1], "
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

    # Dimension alignment. Outside MLP, block_size was checked first.
    if mlp_mode:
        kernel_assert(
            N in (1, 2) and block_size % 128 == 0,
            "config.execution_mode=ExecutionMode.MLP requires one or two tile-aligned sequence blocks "
            f"(N in (1, 2), block_size a multiple of 128), got N={N}, block_size={block_size}",
        )
    # 1x32 does not depend on how K is tiled, so a 32/64/96 K tail loads as one
    # zero-padded tile. The WRAPX fast DGT loader splits a K tail into 256/128/32-multiple
    # tiles like the quantize kernel, so WRAPX with every BF16 operand on fast DGT also
    # takes multiples of 32. The WRAPX PE-swizzle and legacy DGT loaders only cover
    # multiples of 128.
    align = MX_PARTITION_SIZE if quant_scheme == QuantScheme._1x32 or wrapx_fast_dgt else 128
    align_hint = (
        "" if align == MX_PARTITION_SIZE else " (multiples of 32 need fast_dma_transpose and no PE-swizzle weight)"
    )
    kernel_assert(H % align == 0, f"H={H} must be divisible by {align} with quant_scheme={quant_scheme}{align_hint}")
    kernel_assert(
        I_TP % align == 0, f"I_TP={I_TP} must be divisible by {align} with quant_scheme={quant_scheme}{align_hint}"
    )
    # SHARD_ON_BLOCK gives each core whole blocks. A single block is split across both
    # cores when it halves into whole tiles; the dynamic scheduler also takes one that
    # does not.
    single_block = N == 1 and (can_split_block(block_size) or (num_valid_tokens is not None and single_expert_dense))
    kernel_assert(
        N >= LNC_CORES or single_block,
        f"SHARD_ON_BLOCK requires N>={LNC_CORES} so each core owns a block, "
        f"got N={N} (T={T}, block_size={block_size}). "
        f"A single block must be a multiple of {LNC_CORES * 128} rows so it halves into whole tiles, "
        "or use num_valid_tokens with config.execution_mode=ExecutionMode.DENSE_MOE.",
    )
    if single_expert_dense:
        kernel_assert(
            E == 1,
            f"a dense config.execution_mode (DENSE_MOE or MLP) requires exactly one expert weight, got E={E}",
        )
        kernel_assert(
            T % block_size == 0,
            "a dense config.execution_mode (DENSE_MOE or MLP) requires T to be divisible by block_size, "
            f"got T={T}, block_size={block_size}",
        )

    if num_valid_tokens is not None:
        kernel_assert(
            len(num_valid_tokens.shape) == 1 and num_valid_tokens.shape[0] == 1,
            f"num_valid_tokens shape {tuple(num_valid_tokens.shape)} must be [1]",
        )
        kernel_assert(
            num_valid_tokens.dtype == nl.int32,
            f"num_valid_tokens dtype must be int32, got {num_valid_tokens.dtype}",
        )

    for name, bias, expected_shape in (
        ("gate_and_up_proj_bias", gate_and_up_proj_bias, (E, 2, I_TP)),
        ("down_proj_bias", down_proj_bias, (E, H)),
    ):
        if bias is not None:
            kernel_assert(
                tuple(bias.shape) == expected_shape,
                f"{name} shape {tuple(bias.shape)} must be {list(expected_shape)}",
            )
            kernel_assert(
                bias.dtype == hidden_states.dtype,
                f"{name} dtype must match hidden_states ({hidden_states.dtype}), got {bias.dtype}",
            )

    return T, H, I_TP, E, N
