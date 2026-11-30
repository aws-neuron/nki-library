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

"""All-expert MoE token generation implementation with MX (microscaling) quantization support."""

import os as _os
from typing import Optional, Union

import nki
import nki.isa as nisa
import nki.language as nl

# PROFILING HACK (opt-in): when set, keep all DLoC decision/condition-check overhead in the trace
# but force the dynamic while-loop to run ZERO iterations (only the static block executes). With
# fake/random profiling weights, token->expert routing is uneven, so one rank can be handed many
# dynamic blocks and every other rank stalls at the EP collective waiting for it -- a load-imbalance
# artifact of the fake weights, NOT the real distribution. With real weights and global T=512, each
# expert sees ~T*K/E = 512*4/128 ~ 16 tokens, which fit the static block, so the dynamic loop is
# effectively never entered. This gate makes the profile reflect that real, balanced, static-only
# case while preserving the per-block condition-check cost that is always paid.
_DLOC_SKIP_DYNAMIC_BLOCKS = bool(_os.environ.get("VLLM_NEURON_MEGA_DLOC_STATIC_ONLY"))
_MOE_W_STATIC_ANCHOR = _os.environ.get("VLLM_NEURON_MEGA_MOE_W_STATIC_ANCHOR", "0") == "1"
# DIAGNOSTIC (accuracy bisect, not a perf feature). Deferring the gate/up weight makes the kernel
# produce all-zero match; deferring only the down weight (MOE_WEIGHTS_UPFRONT=up) passes. The
# deferred up weight is DMA'd at two sites: inside the dynamic fori_loop via HW DGE, and after the
# loop as a plain static DMA. This flag issues the up-weight DMA ONCE before the loop with
# dge_mode.none and suppresses it at both deferred sites. The bytes loaded are identical; only the
# program point and the DMA path change. A pass therefore implicates the in-loop HW DGE DMA, and a
# failure implicates the deferred up weight itself.
_MOE_UPW_PRELOOP = _os.environ.get("VLLM_NEURON_MEGA_MOE_UPW_PRELOOP", "0") == "1"
# DIAGNOSTIC. Overrides the DGE path of the IN-LOOP up-weight DMA only ("hwdge" | "swdge"); the
# in-loop down-weight DMA stays on HW DGE. The up read is strided (partition stride 36864 for 18432
# elements, because gate and up are fused along dim 1) while the down read is contiguous, and only
# the strided one fails in-loop under HW DGE. "swdge" keeps the DMA inside the loop and keeps the
# strided pattern, changing only the descriptor-generation path, so it separates the two.
# dge_mode.none is not usable here: a static input-queue DMA in a fori_loop body is rejected
# (NCC_ISQI001), which is why the pre-loop flag above exists as the non-DGE comparison.
_MOE_UPW_DGE = _os.environ.get("VLLM_NEURON_MEGA_MOE_UPW_DGE", "")
# DIAGNOSTIC. Defers the GATE weight to the compute sites, exactly as the up weight is deferred by
# default. Gate has the SAME strided source pattern as up, but is normally loaded up front and never
# fails. Combined with MOE_WEIGHTS_UPFRONT=up (up loaded up front, down deferred) this gives
# "gate + down in the loop, up up front", which separates "any strided weight DMA in the loop fails"
# from "the up weight specifically fails".
_MOE_DEFER_GATE = _os.environ.get("VLLM_NEURON_MEGA_MOE_DEFER_GATE", "0") == "1"
# DIAGNOSTIC. Issues the deferred UP weight as TWO DMAs over disjoint halves of ONE buffer.
# Separates "number of DMAs in the loop body" from "number of live weight buffers", which
# SPLIT_WEIGHT_LOADS conflates because it allocates one buffer per part.
_MOE_UPW_2DMA = _os.environ.get("VLLM_NEURON_MEGA_MOE_UPW_2DMA", "0") == "1"
# DIAGNOSTIC. Keeps expert_affinities_masked_T_f32_sb live past the dynamic loop.
# Measured: with two deferred weight buffers the allocator places a weight buffer ON TOP of
# that affinity buffer (affinity addr 154368 len 8192 inside weight addr 151520 len 36864),
# while with one deferred buffer it does not (weight at 188384). The reuse is legal only if a
# write-after-read edge orders the in-loop weight DMA after find_routed_nonzero, and that DMA
# carries no dependencies and no waits at all. Extending the live range removes the overlap
# without touching the compiler, so a pass here confirms the overlap is the cause.
_MOE_PIN_AFFINITY = _os.environ.get("VLLM_NEURON_MEGA_MOE_PIN_AFFINITY", "0") == "1"
# Build the static blocks' token position vectors (PE transpose + copy, no DMA) before the dynamic
# loop instead of after it, so the static block's hidden gather can issue right after the loop
# boundary. Only compute moves: a DMA issued before the loop delays the boundary drain.
_MOE_STATIC_POS_EARLY = _os.environ.get("VLLM_NEURON_MEGA_MOE_STATIC_POS_EARLY", "0") == "1"
# VLLM_NEURON_MEGA_FIND_COUNT_ENGINE=<engine> (gpsimd | vector | scalar): issue the routed-count copy and the
# dynamic-block decision compare (both exact: int32 count -> fp32, compare -> 0/1) on that engine instead of
# the compiler's choice (ACT + DVE). gpsimd keeps nonzero -> count -> compare -> iteration-count reduce on one
# in-order queue (no cross-engine semaphore hops) and leaves ACT's last pre-loop instruction off the chain.
_FIND_COUNT_ENGINE = _os.environ.get("VLLM_NEURON_MEGA_FIND_COUNT_ENGINE", "")
# Overflow-block prefetch of the static block's hidden gather (needs MOE_STATIC_POS_EARLY). The static
# block's packed-row gather is also issued inside the dynamic loop body (after the dynamic block's own
# gathers and transposes, so it lands under the dynamic block's matmuls), and the loop body sets a copy of
# the static index vector to -1. After the loop the static gather reads that copy: on ranks that ran the
# loop every index is -1 (oob skip, no data moved, the prefetched rows stay), on ranks that did not it
# holds the real indices. Same rows, same bytes; only when they are loaded changes. Off = trace unchanged.
_MOE_OVF_PREFETCH = _os.environ.get("VLLM_NEURON_MEGA_MOE_OVF_PREFETCH", "0") == "1"
# VLLM_NEURON_MEGA_MOE_STATIC_PRE=aff (DISABLED path, one static block): trace the static block's affinity gather (and
# MOE_ZHT's affinity-column overwrite) BEFORE the overflow loop instead of after it. The hidden rows keep
# MOE_OVF_PREFETCH's in-loop prefetch (they wait for the quant AllGather, the affinities do not). The blocks write
# disjoint output rows and read the same inputs, so the outputs are unchanged. Validated after the imports.
_MOE_STATIC_PRE_RAW = _os.environ.get("VLLM_NEURON_MEGA_MOE_STATIC_PRE", "0")
_MOE_STATIC_PRE_AFF = _MOE_STATIC_PRE_RAW == "aff"

from ...moe_block.moe_block_tkg_utils import _SBUF_USABLE_PER_PARTITION, _dtype_size
from ...quantization.fp8_quantize import pre_combine_dequant_scales, row_quantization, static_quantization
from ...utils.common_types import MoEAllToAllVStrategy, MoELNCShardingStrategy
from ...utils.dma_names import dma_name, inst_name
from ...utils.engine_pin import ref_dge_mode, ref_engine
from ...utils.kernel_assert import kernel_assert
from ...utils.kernel_helpers import div_ceil, get_verified_program_sharding_info
from ...utils.layer_reuse import layer_tensor, scope_layer
from .all_expert_mx_utils import (
    BF16_PER_FP32,
    BF16_PER_INT32,
    FP8_PER_BF16,
    FP8_PER_FP8X4,
    FP8_PER_FP32,
    FP8_PER_INT32,
    FP8X4_TP_VIEW_DTYPE,
    NONZERO_WITH_COUNT_PAD_VAL,
    NUM_H4_FOLDS_PER_COLUMN,
    UINT8_TP_VIEW_DTYPE,
    AllExpertMXDimensions,
    AllExpertMXDynamismConfig,
    AllExpertMXInputTensors,
    AllExpertMXKernelConfig,
    ExpertWeightsSBUF,
    alloc_dummy_scale_tile,
    init_all_expert_mx_configs,
    validate_all_expert_mx_inputs,
)
from .down_projection_mx import (
    _DOWN_PREFETCH_FIFO,
    down_projection_mx,
    load_broadcast_down_weight_scale_bias,
)
from .eplb import (
    eplb_find_loads,
    eplb_reload_own,
    zht_aff_overwrite,
    zht_bounds,
    zht_decide,
    zht_extra_slots,
    zht_layer_on,
    zht_loop_bounds,
)
from .gate_up_projection_mx import (
    clamp_stt_prepare,
    gate_up_projection_mx,
    gate_up_weight_dma_kwargs,
    load_gate_up_weight_scale_bias,
)
from .mlp_parameters import MLPParameters
from .projection_mx_constants import (
    GATE_FUSED_IDX,
    MX_SCALE_DTYPE,
    MXFP8_UNPACKED_PACKED_MAP,
    SBUF_QUADRANT_SIZE,
    SCALE_P_ELEM_PER_QUADRANT,
    SUPPORTED_QMX_OUTPUT_DTYPES,
    UP_FUSED_IDX,
    _q_height,
    _q_width,
)
from .split_weight_sb import SplitWeightSB, dma_weight_sb

kernel_assert(
    _MOE_STATIC_PRE_RAW in ("", "0", "aff"),
    f"VLLM_NEURON_MEGA_MOE_STATIC_PRE must be unset, 0 or aff, got {_MOE_STATIC_PRE_RAW!r}",
)

# Newer NKI (mlir_tracer) rejects duplicate tensor/op names; older NKI de-duplicated them silently by
# appending "_<k>" to the k-th repeat (e.g. dynamic_block_token_indices_hbm_e0_8 for the 9th use). This
# reproduces that renaming exactly, so names -- and anything keyed on them (pins, schedules, profiles) --
# are unchanged across NKI versions. Counter is per base name, reset per trace by _reset_uniq_names().
_UNIQ_NAME_COUNT: dict = {}


def _uniq_name(base: str) -> str:
    k = _UNIQ_NAME_COUNT.get(base, 0)
    _UNIQ_NAME_COUNT[base] = k + 1
    return base if k == 0 else f"{base}_{k}"


def _reset_uniq_names() -> None:
    _UNIQ_NAME_COUNT.clear()
    from .gate_up_projection_mx import _CLAMP_CONST

    _CLAMP_CONST.clear()  # MOE_CLAMP_STT constant tiles (re-created per layer by clamp_stt_prepare)


@nki.jit
def _all_expert_moe_tkg_mx(
    mlp_params: MLPParameters,
    output: nl.NkiTensor,
    output_t_offset: int = 0,
    routed_token_counter: Optional[nl.NkiTensor] = None,
) -> nl.NkiTensor:
    """
    Perform all-expert MoE MLP on input using microscaling format (MX) weights.

    Shards compute on intermediate dimension when run with LNC=2.

    Dimensions:
        B: Batch size
        S: Sequence length
        T: Total number of input tokens (equivalent to B*S)
        H: Hidden dimension size of the model
        I: Intermediate dimension size of the model after tensor parallelism
        E_L: Number of local experts after expert parallelism

    Args:
        mlp_params (MLPParameters): MLPParameters containing all input tensors and configuration, including:
        output (nl.NkiTensor): [min(T, 128), ⌈T/128⌉, H] in SBUF or [T, H] in HBM output tensor.

    Returns:
        output (nl.NkiTensor): [T, H] in HBM or [min(T, 128), ⌈T/128⌉, H] in SBUF, Output tensor with MoE results.

    Pseudocode:
        # Step 1: Load and quantize input (skipped if hidden_input_scale provided)
        input_quant, input_scale = layout_adapter(input)

        # Step 2: Process each expert sequentially
        for expert_idx in range(E_L):
            # Load expert weights
            gate_w, up_w, down_w = load_one_expert(expert_idx)

            # --- Static algorithm (is_all_expert_dynamic=False) ---
            # Compute gate/up projection and activation
            act = gate_up_projection(input_quant, gate_w, up_w)

            # Compute down projection with affinity scaling
            expert_out = down_projection(act, down_w)
            if affinity_scaling_mode == POST_SCALE:
                expert_out *= expert_affinities[expert_idx]

            # Accumulate results
            if expert_idx == 0:
                output = expert_out
            else:
                output += expert_out

            # --- Dynamic algorithm (is_all_expert_dynamic=True) ---
            # Find indices of tokens routed to this expert
            routed_indices, dynamic_decision = nonzero_with_count(expert_affinities[expert_idx])

            # Compute static blocks (always executed)
            for block_idx in range(n_static_blocks):
                block_input = gather(input, routed_indices[block_idx])
                block_out = expert_mlp(block_input, gate_w, up_w, down_w)
                scatter(output, routed_indices[block_idx], block_out)

            # Compute dynamic blocks (skipped at runtime if no routed tokens)
            dynamic_block_idx = 0
            while dynamic_decision[dynamic_block_idx]:
                block_input = gather(input, routed_indices[n_static_blocks + dynamic_block_idx])
                block_out = expert_mlp(block_input, gate_w, up_w, down_w)
                scatter(output, routed_indices[n_static_blocks + dynamic_block_idx], block_out)
                dynamic_block_idx += 1
    """

    # Initialize configs and validate inputs
    input_tensors, kernel_cfg, dims, dynamism_cfg = init_all_expert_mx_configs(
        mlp_params=mlp_params,
        output=output,
    )
    validate_all_expert_mx_inputs(input_tensors, kernel_cfg, dims, dynamism_cfg)

    # Dispatch to expert MLP implementation
    if dynamism_cfg.is_all_expert_dynamic:
        kernel_assert(not kernel_cfg.is_static_quant, "STATIC_MX is not supported with dynamic all-expert mode")
        kernel_assert(not kernel_cfg.is_row_quant, "ROW_MX is not supported with dynamic all-expert mode")
        """
        The DLoC currently have the restriction that both PNC in LNC=2 must
        execute the same control flow logic.

        When shard on I, we would need to pay the DLoC overhead for each expert, while
        shard on E, we would need to pay the DLoC overhead E_L // 2, half that of shard-on-I.
        The trade off is that each core would load twice the amount of weight than shard-on-I.

        The DLoC loop's overhead is around 15us at the moment, making shard on E more efficient.
        """

        if (dims.E_L % 2 == 0) and dims.T >= 128:
            # Force reinitialize with SHARD_E
            input_tensors, kernel_cfg, dims, dynamism_cfg = init_all_expert_mx_configs(
                mlp_params=mlp_params, output=output, sharding_strategy=MoELNCShardingStrategy.SHARD_E
            )
            _all_expert_mx_dynamic_shard_on_E(
                input_tensors=input_tensors,
                kernel_cfg=kernel_cfg,
                dims=dims,
                dynamism_cfg=dynamism_cfg,
                routed_token_counter=routed_token_counter,
            )
        else:
            _all_expert_mx_dynamic_shard_on_I(
                input_tensors=input_tensors,
                kernel_cfg=kernel_cfg,
                dims=dims,
                dynamism_cfg=dynamism_cfg,
                routed_token_counter=routed_token_counter,
            )
    elif kernel_cfg.is_static_quant:
        # STATIC_MX keeps bf16 in SBUF, per-expert quantization in the loop (no pre-quantization).
        # TODO: For E_L=1, optimize by using pre-quantization.

        # If T is too large for SHARD_I, force SHARD_T.
        needs_shard_on_T = _static_mx_needs_shard_t(
            dims.T,
            dims.H,
            dims.E_L,
            dims.I,
            input_tensors.gate_up_weights.dtype,
            input_tensors.hidden_input.dtype,
        )
        if dims.sharding_strategy == MoELNCShardingStrategy.SHARD_I and needs_shard_on_T:
            input_tensors, kernel_cfg, dims, _ = init_all_expert_mx_configs(
                mlp_params=mlp_params, output=output, sharding_strategy=MoELNCShardingStrategy.SHARD_T
            )
        _all_expert_static_mx(
            input_tensors=input_tensors,
            kernel_cfg=kernel_cfg,
            dims=dims,
            output_t_offset=output_t_offset,
        )
    else:
        _all_expert_mx_and_row_mx(
            input_tensors=input_tensors,
            kernel_cfg=kernel_cfg,
            dims=dims,
            output_t_offset=output_t_offset,
        )

    return output


def _all_expert_mx_and_row_mx(
    input_tensors: AllExpertMXInputTensors,
    kernel_cfg: AllExpertMXKernelConfig,
    dims: AllExpertMXDimensions,
    output_t_offset: int = 0,
) -> nl.NkiTensor:
    """
    Static all-expert MoE computation without dynamic loop on chip (DLoC).

    Processes all experts sequentially, computing MLP(all tokens) for each expert
    before moving to the next. This is preferred for small batch sizes where
    dynamic control flow overhead (nonzero_with_count, indirect DMAs, and dynamic
    branch checking) would exceed the potential savings from skipping unrouted blocks.
    For reference, with GPT-OSS and EP-only sharding, the crossover is around
    T=128-256, but the optimal threshold is model-dependent and should be tuned
    for peak performance.

    Args:
        input_tensors (AllExpertMXInputTensors): Tensor parameters.
        kernel_cfg (AllExpertMXKernelConfig): Scalar parameters.
        dims (AllExpertMXDimensions): Dimension parameters.

    Returns:
        nl.NkiTensor: Output tensor with MoE computation results.
    """

    # Step 1: Process inputs
    # Step 1.1: Optional load + swizzle + QMX hidden states
    if kernel_cfg.input_in_sbuf:
        # Input is already swizzled + MX quantized upstream (SBUF or pre-quantized HBM)
        if dims.sharding_strategy == MoELNCShardingStrategy.SHARD_T:
            T_load = dims.T_local
            if input_tensors.hidden_input.buffer != nl.sbuf:
                # Pre-quantized HBM: DMA copy T-shard to SBUF
                n_h512 = input_tensors.hidden_input.shape[1]
                input_quant_sb = nl.ndarray(
                    (dims.pmax, n_h512, T_load), dtype=input_tensors.hidden_input.dtype, buffer=nl.sbuf
                )
                input_scale_sb = nl.ndarray((dims.pmax, n_h512, T_load), dtype=nl.uint8, buffer=nl.sbuf)
                nisa.dma_copy(
                    dst=input_quant_sb,
                    src=input_tensors.hidden_input[:, :, nl.ds(dims.T_offset, T_load)],
                    name=dma_name("mx_input_quant_load"),
                )
                nisa.dma_copy(
                    dst=input_scale_sb,
                    src=input_tensors.hidden_input_scale[:, :, nl.ds(dims.T_offset, T_load)],
                    name=dma_name("mx_input_scale_load"),
                )
            else:
                input_quant_sb = input_tensors.hidden_input[:, :, nl.ds(dims.T_offset, T_load)]
                input_scale_sb = input_tensors.hidden_input_scale[:, :, nl.ds(dims.T_offset, T_load)]
        else:
            if input_tensors.hidden_input.buffer != nl.sbuf:
                # Pre-quantized HBM: DMA copy T_physical to padded SBUF buffer
                n_h512 = input_tensors.hidden_input.shape[1]
                input_quant_sb = nl.ndarray(
                    (dims.pmax, n_h512, dims.T), dtype=input_tensors.hidden_input.dtype, buffer=nl.sbuf
                )
                input_scale_sb = nl.ndarray(
                    (dims.pmax, n_h512, dims.T),
                    dtype=input_tensors.hidden_input_scale.dtype,
                    buffer=nl.sbuf,
                )
                nisa.dma_copy(
                    dst=input_quant_sb[:, :, : dims.T_physical],
                    src=input_tensors.hidden_input,
                    name=dma_name("mx_input_quant_load"),
                )
                nisa.dma_copy(
                    dst=input_scale_sb[:, :, : dims.T_physical],
                    src=input_tensors.hidden_input_scale,
                    name=dma_name("mx_input_scale_load"),
                )
            else:
                if dims.T_physical < dims.T:
                    n_h512 = input_tensors.hidden_input.shape[1]
                    input_quant_sb = nl.ndarray(
                        (dims.pmax, n_h512, dims.T), dtype=input_tensors.hidden_input.dtype, buffer=nl.sbuf
                    )
                    input_scale_sb = nl.ndarray(
                        (dims.pmax, n_h512, dims.T), dtype=input_tensors.hidden_input_scale.dtype, buffer=nl.sbuf
                    )
                    nisa.tensor_copy(
                        dst=input_quant_sb[:, :, : dims.T_physical],
                        src=input_tensors.hidden_input,
                        name=inst_name("mx_input_quant_pad_copy"),
                    )
                    nisa.tensor_copy(
                        dst=input_scale_sb[:, :, : dims.T_physical],
                        src=input_tensors.hidden_input_scale,
                        name=inst_name("mx_input_scale_pad_copy"),
                    )
                else:
                    input_quant_sb = input_tensors.hidden_input
                    input_scale_sb = input_tensors.hidden_input_scale

            # Zero-pad trailing T rows if T was padded
            if dims.T_physical < dims.T:
                nisa.memset(input_quant_sb[:, :, dims.T_physical :], 0, name=inst_name("mx_input_quant_pad_memset"))
                nisa.memset(input_scale_sb[:, :, dims.T_physical :], 0, name=inst_name("mx_input_scale_pad_memset"))
    else:
        input_quant_sb, input_scale_sb = _layout_adapter_qmx_hbm(
            input=input_tensors.hidden_input,
            dims=dims,
        )

    # ROW_MX: hoist a single 2D dummy scale tile [128, free_dim] outside the expert loop
    # instead of allocating per-expert 3D scale buffers [P, n_tiles, F]
    scale_sb = None
    if kernel_cfg.is_row_quant:
        scale_sb = alloc_dummy_scale_tile(free_dim=nl.tile_size.psum_fmax * 2)

    # Step 1.2: View expert_affinities_masked and output_hbm based on sharding decision
    # When output_t_offset > 0 (tiling), pass the full output tensor and let down_projection_mx
    # handle the absolute T offset. When output_t_offset == 0, use the original sliced view.
    hbm_t_offset_for_down_proj = output_t_offset
    if dims.sharding_strategy == MoELNCShardingStrategy.SHARD_T:
        T_eff = dims.T_local
        T_hbm_offset = dims.T_offset
        if output_t_offset > 0:
            output_hbm_view = input_tensors.output
            hbm_t_offset_for_down_proj = output_t_offset + dims.T_offset
        else:
            output_hbm_view = input_tensors.output[nl.ds(dims.T_offset, dims.T_local), :]
        if len(input_tensors.expert_affinities_masked.shape) == 3:
            # 3D tiled layout [pmax, n_T128_tiles, E_L]
            tile_start = T_hbm_offset // dims.pmax
            n_local_tiles = div_ceil(T_eff, dims.pmax)
            expert_affinities_masked_sb = input_tensors.expert_affinities_masked[:, nl.ds(tile_start, n_local_tiles), :]
        else:
            # 2D layout [T, E_L]
            expert_affinities_masked_sb = input_tensors.expert_affinities_masked[nl.ds(T_hbm_offset, T_eff), :]
    else:
        output_hbm_view = input_tensors.output
        if dims.T_physical < dims.T:
            affinities_padded = nl.ndarray(
                (dims.T, input_tensors.expert_affinities_masked.shape[1]),
                dtype=input_tensors.expert_affinities_masked.dtype,
                buffer=nl.sbuf,
            )
            nisa.memset(affinities_padded, 0, name=inst_name("mx_affinities_padded_memset"))
            nisa.dma_copy(
                dst=affinities_padded[: dims.T_physical, :],
                src=input_tensors.expert_affinities_masked,
                name=dma_name("mx_affinities_padded_load"),
            )
            expert_affinities_masked_sb = affinities_padded
        else:
            expert_affinities_masked_sb = input_tensors.expert_affinities_masked

    # Step 2: Allocate output
    output_shape = (dims.tile_T, dims.n_tiles_in_T, dims.H)
    output_sb = nl.ndarray(output_shape, dtype=kernel_cfg.activation_compute_dtype, buffer=nl.sbuf)

    # Step 3: Compute expert MLPs sequentially
    for expert_idx in nl.sequential_range(dims.E_L):
        # Step 3.1: Load weights for this expert
        weights = _load_expert(
            input_tensors=input_tensors,
            kernel_cfg=kernel_cfg,
            dims=dims,
            expert_idx=expert_idx,
        )

        # ROW_MX: override per-expert 3D scale tensors with the shared 2D dummy tile [128, F].
        # matmul callers index as [:, :F] instead of [:, tile_h, slice].
        if kernel_cfg.is_row_quant:
            weights.gate_weight_scale_sb = scale_sb
            weights.up_weight_scale_sb = scale_sb
            weights.down_weight_scale_sb = scale_sb
            weights.dummy_scale_tile_sb = scale_sb

        # Step 3.2: Compute MLP for this expert
        _compute_expert_mlp(
            input_quant=input_quant_sb,
            input_scale=input_scale_sb,
            weights=weights,
            kernel_cfg=kernel_cfg,
            expert_affinities_masked=expert_affinities_masked_sb,
            output_sb=output_sb[...],
            output_hbm=output_hbm_view if (not kernel_cfg.output_in_sbuf) else None,
            expert_idx=expert_idx,
            is_first_expert=(expert_idx == 0),
            is_last_expert=(expert_idx == dims.E_L - 1),
            sharding_strategy=dims.sharding_strategy,
            input_dequant_scale_sb=input_tensors.input_dequant_scale,
            output_t_offset=hbm_t_offset_for_down_proj,
            is_software_quant=kernel_cfg.is_row_quant,
            T_physical=dims.T_physical if dims.T_physical < dims.T else None,
            name_base=f"e{expert_idx}",
        )

    return input_tensors.output


def _all_expert_static_mx(
    input_tensors: AllExpertMXInputTensors,
    kernel_cfg: AllExpertMXKernelConfig,
    dims: AllExpertMXDimensions,
    output_t_offset: int = 0,
) -> nl.NkiTensor:
    """
    Static all-expert MoE computation with per-expert STATIC_MX quantization.

    Unlike _all_expert_mx_static which receives pre-quantized fp8_x4 input,
    this function receives bf16 input and performs swizzle + static_quantization
    per expert inside the loop using that expert's gate_up_in_scale.

    Args:
        input_tensors (AllExpertMXInputTensors): Tensor parameters.
            hidden_input is bf16 [pmax, T, H_free] in SBUF (not pre-quantized).
        kernel_cfg (AllExpertMXKernelConfig): Scalar parameters.
        dims (AllExpertMXDimensions): Dimension parameters.
        output_t_offset (int): T offset for output writes (used in tiling).

    Returns:
        nl.NkiTensor: Output tensor with MoE computation results.
    """
    # Compute dimensions for swizzle
    pmax = dims.pmax
    H_free = dims.H // pmax
    n_H512_tiles = dims.H // (pmax * _q_width)

    # Step 1: Load bf16 input into SBUF [pmax, T_load, H_free]
    # Input arrives as bf16 [pmax, T, H_free] in SBUF or [T, H] in HBM
    if input_tensors.hidden_input.buffer == nl.sbuf:
        if dims.sharding_strategy == MoELNCShardingStrategy.SHARD_T:
            T_load = dims.T_local
            input_bf16_sb = input_tensors.hidden_input[:, nl.ds(dims.T_offset, T_load), :]
        else:
            T_load = dims.T
            if dims.T_physical < dims.T:
                input_bf16_sb = nl.ndarray(
                    (pmax, dims.T, H_free), dtype=input_tensors.hidden_input.dtype, buffer=nl.sbuf
                )
                nisa.tensor_copy(
                    dst=input_bf16_sb[:, : dims.T_physical, :],
                    src=input_tensors.hidden_input,
                    name=inst_name("static_mx_input_pad_copy"),
                )
                nisa.memset(
                    dst=input_bf16_sb[:, dims.T_physical :, :], value=0, name=inst_name("static_mx_input_pad_memset")
                )
            else:
                input_bf16_sb = input_tensors.hidden_input
    else:
        # HBM input [T, H]: DMA copy to SBUF as [pmax, T_load, H_free]
        if dims.sharding_strategy == MoELNCShardingStrategy.SHARD_T:
            T_load = dims.T_local
            input_bf16_sb = nl.ndarray((pmax, T_load, H_free), dtype=input_tensors.hidden_input.dtype, buffer=nl.sbuf)
            # dst[p, t, f] = hidden[t, f*pmax + p]
            nisa.dma_copy(
                dst=input_bf16_sb,
                src=input_tensors.hidden_input.ap(
                    pattern=[[1, pmax], [dims.H, T_load], [pmax, H_free]],
                    offset=dims.T_offset * dims.H,  # start at the T-shard
                ),
                name=dma_name("static_mx_input_load"),
            )
        else:
            T_load = dims.T
            input_bf16_sb = nl.ndarray((pmax, dims.T, H_free), dtype=input_tensors.hidden_input.dtype, buffer=nl.sbuf)
            # dst[p, t, f] = hidden[t, f*pmax + p]
            nisa.dma_copy(
                dst=input_bf16_sb[:, : dims.T_physical, :],
                src=input_tensors.hidden_input.ap(
                    pattern=[[1, pmax], [dims.H, dims.T_physical], [pmax, H_free]],
                    offset=0,
                ),
                name=dma_name("static_mx_input_load"),
            )
            if dims.T_physical < dims.T:
                nisa.memset(
                    dst=input_bf16_sb[:, dims.T_physical :, :],
                    value=0,
                    name=inst_name("static_mx_input_hbm_pad_memset"),
                )

    # Hoist a single 2D dummy scale tile [128, free_dim] outside the expert loop
    scale_sb = alloc_dummy_scale_tile(free_dim=nl.tile_size.psum_fmax * 2)

    # Step 1.2: View expert_affinities_masked and output_hbm based on sharding decision
    hbm_t_offset_for_down_proj = output_t_offset
    if dims.sharding_strategy == MoELNCShardingStrategy.SHARD_T:
        T_eff = dims.T_local
        T_hbm_offset = dims.T_offset
        if output_t_offset > 0:
            output_hbm_view = input_tensors.output
            hbm_t_offset_for_down_proj = output_t_offset + dims.T_offset
        else:
            output_hbm_view = input_tensors.output[nl.ds(dims.T_offset, dims.T_local), :]
        if len(input_tensors.expert_affinities_masked.shape) == 3:
            tile_start = T_hbm_offset // dims.pmax
            n_local_tiles = div_ceil(T_eff, dims.pmax)
            expert_affinities_masked_sb = input_tensors.expert_affinities_masked[:, nl.ds(tile_start, n_local_tiles), :]
        else:
            expert_affinities_masked_sb = input_tensors.expert_affinities_masked[nl.ds(T_hbm_offset, T_eff), :]
    else:
        output_hbm_view = input_tensors.output
        if dims.T_physical < dims.T:
            affinities_padded = nl.ndarray(
                (dims.T, input_tensors.expert_affinities_masked.shape[1]),
                dtype=input_tensors.expert_affinities_masked.dtype,
                buffer=nl.sbuf,
            )
            nisa.memset(affinities_padded, 0, name=inst_name("static_mx_affinities_padded_memset"))
            nisa.dma_copy(
                dst=affinities_padded[: dims.T_physical, :],
                src=input_tensors.expert_affinities_masked,
                name=dma_name("static_mx_affinities_padded_load"),
            )
            expert_affinities_masked_sb = affinities_padded
        else:
            expert_affinities_masked_sb = input_tensors.expert_affinities_masked

    # Step 2: Allocate output
    output_shape = (dims.tile_T, dims.n_tiles_in_T, dims.H)
    output_sb = nl.ndarray(output_shape, dtype=kernel_cfg.activation_compute_dtype, buffer=nl.sbuf)

    # Step 3: Compute expert MLPs sequentially
    for expert_idx in nl.sequential_range(dims.E_L):
        # Step 3.1: Load weights for this expert
        weights = _load_expert(
            input_tensors=input_tensors,
            kernel_cfg=kernel_cfg,
            dims=dims,
            expert_idx=expert_idx,
        )

        # Override per-expert 3D scale tensors with the shared 2D dummy tile [128, F]
        weights.gate_weight_scale_sb = scale_sb
        weights.up_weight_scale_sb = scale_sb
        weights.down_weight_scale_sb = scale_sb
        weights.dummy_scale_tile_sb = scale_sb

        # Step 3.2: Swizzle bf16 input from [pmax, T_load, H_free] → [pmax, n_H512, T_load, q_width]
        swizzled_sb = nl.ndarray((pmax, n_H512_tiles, T_load, _q_width), dtype=input_bf16_sb.dtype, buffer=nl.sbuf)
        for h512_tile_idx in nl.affine_range(n_H512_tiles):
            for q_idx in nl.affine_range(_q_width):
                nisa.tensor_copy(
                    dst=swizzled_sb[:, h512_tile_idx, :, q_idx],
                    src=input_bf16_sb[:, :, q_idx * n_H512_tiles + h512_tile_idx],
                    name=inst_name(f"static_mx_swizzle_copy_e{expert_idx}_h{h512_tile_idx}_q{q_idx}"),
                )

        # Step 3.3: Load per-expert gate_up_in_scale and quantize
        gate_up_in_scale_sb = nl.ndarray((pmax, 1), dtype=nl.float32, buffer=nl.sbuf)
        gate_up_in_view = (
            input_tensors.gate_up_in_scale.select(dim=0, index=expert_idx)
            .broadcast(dim=0, size=pmax)
            .reshape_dim(dim=0, shape=(pmax, 1))
        )
        nisa.dma_copy(
            dst=gate_up_in_scale_sb, src=gate_up_in_view, name=dma_name(f"static_mx_gate_up_in_scale_e{expert_idx}")
        )

        # Flatten swizzled bf16 and apply static_quantization (modifies in-place)
        total_free = n_H512_tiles * T_load * _q_width
        swizzled_flat = swizzled_sb.reshape((pmax, total_free))
        quantized_flat, input_dequant_scale = static_quantization(swizzled_flat, gate_up_in_scale_sb)

        # Cast bf16 → fp8, then reinterpret as fp8_x4
        quantized_fp8 = nl.ndarray(quantized_flat.shape, dtype=nl.float8_e4m3fn, buffer=nl.sbuf)
        nisa.tensor_copy(
            dst=quantized_fp8, src=quantized_flat, name=inst_name(f"static_mx_quant_fp8_copy_e{expert_idx}")
        )
        total_x4 = n_H512_tiles * T_load
        input_quant_sb = nl.ndarray((pmax, total_x4), dtype=nl.float8_e4m3fn_x4, buffer=nl.sbuf)
        nisa.tensor_copy(
            dst=input_quant_sb.view(nl.uint32),
            src=quantized_fp8.view(nl.uint32),
            engine=nisa.vector_engine,
            name=inst_name(f"static_mx_quant_x4_copy_e{expert_idx}"),
        )
        input_quant_sb = input_quant_sb.reshape((pmax, n_H512_tiles, T_load))

        # Dummy 127 MX scales
        input_scale_sb = nl.ndarray((pmax, n_H512_tiles, T_load), dtype=nl.uint8, buffer=nl.sbuf)
        nisa.memset(dst=input_scale_sb, value=127, name=inst_name(f"static_mx_input_scale_memset_e{expert_idx}"))

        # Step 3.4: Compute combined dequant scales (input_dequant * weight_dequant)
        gate_w_dequant_sb = nl.ndarray((pmax, 1), dtype=nl.float32, buffer=nl.sbuf)
        up_w_dequant_sb = nl.ndarray((pmax, 1), dtype=nl.float32, buffer=nl.sbuf)
        down_w_dequant_sb = nl.ndarray((pmax, 1), dtype=nl.float32, buffer=nl.sbuf)
        gate_w_view = input_tensors.gate_up_weights_scale.select(dim=0, index=expert_idx)
        nisa.dma_copy(
            dst=gate_w_dequant_sb,
            src=gate_w_view.slice(dim=0, start=0, end=1).broadcast(dim=0, size=pmax),
            name=dma_name(f"static_mx_gate_w_dequant_e{expert_idx}"),
        )
        nisa.dma_copy(
            dst=up_w_dequant_sb,
            src=gate_w_view.slice(dim=0, start=1, end=2).broadcast(dim=0, size=pmax),
            name=dma_name(f"static_mx_up_w_dequant_e{expert_idx}"),
        )
        down_w_view = (
            input_tensors.down_weights_scale.select(dim=0, index=expert_idx)
            .broadcast(dim=0, size=pmax)
            .reshape_dim(dim=0, shape=(pmax, 1))
        )
        nisa.dma_copy(dst=down_w_dequant_sb, src=down_w_view, name=dma_name(f"static_mx_down_w_dequant_e{expert_idx}"))

        weights.gate_dequant_scale_sb = pre_combine_dequant_scales(input_dequant_scale, gate_w_dequant_sb)
        weights.up_dequant_scale_sb = pre_combine_dequant_scales(input_dequant_scale, up_w_dequant_sb)

        # down: down_in_scale[expert_idx] * down_w_dequant
        down_in_scale_sb = nl.ndarray((pmax, 1), dtype=nl.float32, buffer=nl.sbuf)
        down_in_view = (
            input_tensors.down_in_scale.select(dim=0, index=expert_idx)
            .broadcast(dim=0, size=pmax)
            .reshape_dim(dim=0, shape=(pmax, 1))
        )
        nisa.dma_copy(dst=down_in_scale_sb, src=down_in_view, name=dma_name(f"static_mx_down_in_scale_e{expert_idx}"))
        weights.down_dequant_scale_sb = pre_combine_dequant_scales(down_in_scale_sb, down_w_dequant_sb)

        # Step 3.5: Compute MLP for this expert
        _compute_expert_mlp(
            input_quant=input_quant_sb,
            input_scale=input_scale_sb,
            weights=weights,
            kernel_cfg=kernel_cfg,
            expert_affinities_masked=expert_affinities_masked_sb,
            output_sb=output_sb[...],
            output_hbm=output_hbm_view if (not kernel_cfg.output_in_sbuf) else None,
            expert_idx=expert_idx,
            is_first_expert=(expert_idx == 0),
            is_last_expert=(expert_idx == dims.E_L - 1),
            sharding_strategy=dims.sharding_strategy,
            input_dequant_scale_sb=input_dequant_scale,
            output_t_offset=hbm_t_offset_for_down_proj,
            is_software_quant=True,
            T_physical=dims.T_physical if dims.T_physical < dims.T else None,
            down_in_scale_sb=down_in_scale_sb,
            name_base=f"e{expert_idx}",
        )

    return input_tensors.output


def _accumulate_routed_token_count(counter, routed_token_indices_with_count_sb, T, tag):
    """Instrumentation: add one expert's routed-token count (the count slot after the T token
    indices) to ``counter`` ([1, 1] uint32 SBUF). Not on the default path."""
    count_u32 = nl.ndarray((1, 1), dtype=nl.uint32, buffer=nl.sbuf, name=_uniq_name(f"{tag}_sb"))
    nisa.tensor_copy(
        dst=count_u32, src=routed_token_indices_with_count_sb[0:1, T : T + 1], name=inst_name(f"{tag}_copy")
    )
    nisa.tensor_tensor(dst=counter, data1=counter, data2=count_u32, op=nl.add, name=inst_name(f"{tag}_add"))


def _all_expert_mx_dynamic_shard_on_I(
    input_tensors: AllExpertMXInputTensors,
    kernel_cfg: AllExpertMXKernelConfig,
    dims: AllExpertMXDimensions,
    dynamism_cfg: AllExpertMXDynamismConfig,
    routed_token_counter: Optional[nl.NkiTensor] = None,
) -> nl.NkiTensor:
    """
    All-expert MoE computation with dynamic control flow (DLoC), shard on I dimension.

    Please see the comment at the dispatch logic between shard on I and E for the trade
    offs of different sharding schemes.

    Processes all experts sequentially, with tokens split into blocks for each expert.
    When a block contains routed tokens, we compute MLP(block tokens).
    A portion of the blocks for each expert are dynamically skipped at runtime if none
    of the tokens in a dynamic block are routed to the expert.
    Dynamism can provide performance improvements relative to _all_expert_mx_static
    when T is large. For reference, with GPT-OSS and EP-only sharding, benefits start
    around T=128-256, but the optimal threshold is model-dependent and should be tuned
    for peak performance.

    Args:
        input_tensors (AllExpertMXInputTensors): Tensor parameters.
        kernel_cfg (AllExpertMXKernelConfig): Scalar parameters.
        dims (AllExpertMXDimensions): Dimension parameters.
        dynamism_cfg (AllExpertMXDynamismConfig): Dynamism parameters.

    Returns:
        nl.NkiTensor: Output tensor with MoE computation results.
    """

    # Step 1: Prepare buffers shared across all experts
    # Step 1.1: Memset output to 0, using u32 memset for 2x perf
    # FIXME[perf]: When we have K=1 or E_L=1, we can skip K reduction and reduce I on-chip.
    _, n_prgs, prg_id = get_verified_program_sharding_info()
    # uint32-per-output-row: derived from the output dtype's byte width so the memset covers
    # exactly H*bytes_per_elem bytes/row. For bf16 output this is H//2 (unchanged); for fp8
    # (1-byte) output it is H//4, so we do not stride/write past the (narrower) fp8 output row.
    H_u32 = dims.H * _dtype_size(input_tensors.output.dtype) // 4
    # VLLM_NEURON_MEGA_PREZERO_OUTPUT=1: the layer zeroed the output buffer before attention.
    _prezeroed = _os.environ.get("VLLM_NEURON_MEGA_PREZERO_OUTPUT") == "1"
    zero_sb = None if _prezeroed else nl.ndarray((dims.tile_T, H_u32), dtype=nl.uint32, buffer=nl.sbuf)
    if not _prezeroed:
        nisa.memset(zero_sb, 0, engine=nisa.vector_engine, name=inst_name("dloc_i_output_zero_memset"))
    # On the profile, the dma_copy is being moved around, causing ineffiency,
    # might need to remove this when running E2E.
    with nl.no_reorder():
        for t_tile in nl.sequential_range(0 if _prezeroed else dims.n_tiles_in_T):
            tile_T_actual = min(dims.tile_T, dims.T_local - dims.tile_T * t_tile)
            nisa.dma_copy(
                src=zero_sb[:tile_T_actual, :],
                dst=input_tensors.output.ap(
                    [[H_u32, tile_T_actual], [1, H_u32]],
                    offset=t_tile * dims.tile_T * H_u32,
                    dtype=nl.uint32,
                ),
                dge_mode=nisa.dge_mode.none,
                name=dma_name(f"dloc_i_output_zero_t{t_tile}"),
            )

    # Step 1.2: Arange [0, 1, 2, 3] for token indices broadcast, when input is not prequantized
    # MOE_NO_DEAD_4H: the 4_H-broadcast index path only feeds the bf16 hidden load; a prequant (fp8)
    # hidden_input never reads it. The new NKI keeps the dead iota/STT/transposes, and the GpSimd iota
    # then blocks the in-order GpSimd queue (RS 5L+1 trigger ~4 us late), so skip the whole path.
    # MOE_ZHT implies it.
    _no_dead_4h = _os.environ.get("VLLM_NEURON_MEGA_MOE_NO_DEAD_4H") == "1" or zht_layer_on()
    _skip_4h = _no_dead_4h and _dtype_size(input_tensors.hidden_input.dtype) == 1
    if dynamism_cfg.all_to_all_v_strategy == MoEAllToAllVStrategy.DISABLED:
        # Allocate even when skipped: unnamed SBUF tensors get counter names, so dropping an allocation
        # renumbers later tensors and breaks --sbuf-alloc-file pins.
        arange_4H = nl.ndarray((1, _q_width), dtype=nl.float32, buffer=nl.sbuf)
        if not _skip_4h:
            nisa.iota(arange_4H, [[1, _q_width]], offset=0, name=inst_name("dloc_i_arange_iota"))
    else:
        arange_4H = None

    # Step 1.3: When using A2A-v, copy token indices from input buffer to output buffer
    if dynamism_cfg.all_to_all_v_strategy == MoEAllToAllVStrategy.PACK_OUTPUT_ROWS:
        # When packing output rows, indices are copied with indirection, during index mapping
        output_indices_hbm = _build_output_indices(input_tensors, dims, dynamism_cfg)
    elif dynamism_cfg.all_to_all_v_strategy == MoEAllToAllVStrategy.PRESERVE_ROW_ORDER:
        # When preserving row order, direct copy with sharding on T
        T_local = dims.T // dims.n_prgs
        T_offset = dims.prg_id * T_local
        num_input_fp8_cols = input_tensors.hidden_input.shape[1]
        input_int32_view = (
            input_tensors.hidden_input.slice(dim=0, start=T_offset, end=T_offset + T_local)
            .slice(dim=1, start=num_input_fp8_cols - FP8_PER_INT32, end=num_input_fp8_cols)
            .view(nl.bfloat16)
        )
        output_int32_view = input_tensors.output.slice(dim=0, start=T_offset, end=T_offset + T_local).slice(
            dim=1, start=dims.H, end=dims.H + BF16_PER_INT32
        )
        nisa.dma_copy(
            src=input_int32_view,
            dst=output_int32_view,
            dge_mode=nisa.dge_mode.none,
            name=dma_name("dloc_i_preserve_row_order_copy"),
        )
        output_indices_hbm = None
    else:
        output_indices_hbm = None

    clamp_stt_prepare(kernel_cfg.gate_clamp_lower_limit, kernel_cfg.up_clamp_lower_limit)
    # Process experts in groups of 4 to vectorize the _find_expert_routed_tokens
    for expert_grp in range(div_ceil(dims.E_L, 4)):
        # Step 2.2: (Vectorized) Find indices of tokens routed to current expert group
        # partition 0, 32, 64, 96 contains the results for experts 0-3 respectively.
        routed_token_indices_with_count_sb, dynamic_decision_sb, _aff_sb = _find_expert_routed_tokens(
            input_tensors=input_tensors,
            kernel_cfg=kernel_cfg,
            dims=dims,
            dynamism_cfg=dynamism_cfg,
            expert_4_tile_idx=expert_grp,
        )

        # Step 2: Compute expert MLPs sequentially
        for expert_idx_local in nl.sequential_range(min(4, dims.E_L - 4 * expert_grp)):
            expert_idx = 4 * expert_grp + expert_idx_local
            # Step 2.1: Load expert weights. VLLM_NEURON_MEGA_MOE_WEIGHTS_UPFRONT selects how much
            # is loaded here vs. deferred to the compute sites (dynamic loop via DGE + before the
            # static block, see _dma_expert_weights):
            #   unset (default): gate up front; up + down deferred (original weight-split).
            #   "up":            gate + up up front; down deferred.
            #   "down":          gate + down up front; up deferred.   (DIAGNOSTIC, see below)
            #   "all":           gate + up + down up front; no deferred DMA.
            # "down" exists to fill the one missing cell of the accuracy bisect. The failure needs
            # the up weight deferred, but in every failing run BOTH weights are deferred, so the
            # evidence cannot yet separate "the in-loop up DMA breaks it" from "two weight DMAs in
            # the loop body break it". "down" defers only the up weight and so isolates it.
            _upfront = _os.environ.get("VLLM_NEURON_MEGA_MOE_WEIGHTS_UPFRONT", "")
            kernel_assert(
                _upfront in ("", "up", "down", "all"),
                f"VLLM_NEURON_MEGA_MOE_WEIGHTS_UPFRONT must be unset, 'up', 'down' or 'all', got {_upfront!r}",
            )
            _defer_up = _upfront in ("", "down")
            _defer_down = _upfront in ("", "up")
            # Cross-layer down-weight prefetch (VLLM_NEURON_MEGA_DOWN_W_XLAYER_PREFETCH): when the
            # previous layer already DMA'd this layer's down weight into SBUF (FIFO non-empty), the
            # loader pops that buffer and there is nothing to defer -- even with deferred-down mode.
            if _DOWN_PREFETCH_FIFO:
                _defer_down = False
            # With _MOE_UPW_PRELOOP the up weight is still skipped by _load_expert, but its DMA is
            # issued once before the fori_loop instead of at the two deferred sites.
            _defer_up_at_sites = _defer_up and not _MOE_UPW_PRELOOP
            weights = _load_expert(
                input_tensors=input_tensors,
                kernel_cfg=kernel_cfg,
                dims=dims,
                expert_idx=expert_idx,
                skip_up_weight_dma=_defer_up,
                skip_down_weight_dma=_defer_down,
                skip_gate_weight_dma=_MOE_DEFER_GATE,
            )
            local_routed_token_indices_with_count_sb = nl.ndarray(
                (dims.pmax, dynamism_cfg.T_plus_1), dtype=nl.int32, buffer=nl.sbuf
            )
            nisa.tensor_copy(
                local_routed_token_indices_with_count_sb[0, :],
                routed_token_indices_with_count_sb[expert_idx_local * 32, :],
                name=inst_name(f"dloc_i_local_routed_copy_e{expert_idx}"),
            )
            if routed_token_counter is not None:
                _accumulate_routed_token_count(
                    routed_token_counter,
                    local_routed_token_indices_with_count_sb,
                    dims.T,
                    f"dloc_i_token_count_e{expert_idx}",
                )

            # Step 2.4: Compute dynamic blocks FIRST (moved ahead of the static block).
            # Static and dynamic blocks of an expert write disjoint token positions (static = the
            # first n_static_tokens, dynamic = the rest), so the order between them is numerically
            # neutral.
            # Step 2.4.1: Move index vector to HBM, so that each dynamic block's indices can be indirect reloaded
            n_static_tokens = dynamism_cfg.n_static_blocks * dynamism_cfg.block_size
            n_dynamic_tokens = dynamism_cfg.n_dynamic_blocks * dynamism_cfg.block_size
            # DGE_TBL_PARITY: one index list per layer parity (see core/utils/layer_reuse.py)
            dynamic_block_token_indices_hbm = layer_tensor(
                f"dbti_e{expert_idx}",
                scope_layer(),
                (1, n_dynamic_tokens),
                routed_token_indices_with_count_sb.dtype,
                nl.private_hbm,
                _uniq_name(f'dynamic_block_token_indices_hbm_e{expert_idx}'),
            )
            nisa.dma_copy(
                src=local_routed_token_indices_with_count_sb[0, nl.ds(n_static_tokens, n_dynamic_tokens)],
                dst=dynamic_block_token_indices_hbm[0, :],
                dge_mode=nisa.dge_mode.none,
                name=dma_name(f"dloc_i_dyn_block_indices_store_e{expert_idx}"),
            )
            dynamic_block_token_indices_hbm = dynamic_block_token_indices_hbm.reshape(
                (dynamism_cfg.n_dynamic_blocks, dynamism_cfg.block_size)
            )

            # Step 2.4.2: Number of dynamic iterations for this expert = count of active dynamic
            # blocks. The decision flags are monotonic (1 for blocks [0, count), 0 after), so their
            # sum is the count and a count-based fori_loop is equivalent to the old
            # `while dynamic_decision[idx]`. Mirrors _all_expert_mx_dynamic_shard_on_E.
            dyn_iter_count_sb = nl.ndarray((1, 1), dtype=dynamic_decision_sb.dtype, buffer=nl.sbuf)
            if zht_layer_on():
                # MOE_ZHT: the bounds terms 8 k + 64 inv into the decision row's spare slot, so this reduce yields the
                # packed loop-bounds word (see eplb.zht_bounds)
                zht_bounds(
                    dims, dynamism_cfg, routed_token_indices_with_count_sb, dynamic_decision_sb, f"e{expert_idx}"
                )
            nisa.tensor_reduce(
                dyn_iter_count_sb,
                nl.add,
                dynamic_decision_sb[expert_idx_local * 32 : expert_idx_local * 32 + 1, :],
                axis=1,
                name=inst_name(f"dloc_i_dyn_iter_count_reduce_e{expert_idx}"),
            )
            _zht_bounds = _zht_static_row = None
            if zht_layer_on():
                # MOE_ZHT: the packed loop bounds (reload trip, dynamic lower / upper) and the static row with the
                # hosted block on a taking host (see eplb.py)
                kernel_assert(
                    routed_token_counter is None and not _DLOC_SKIP_DYNAMIC_BLOCKS and dims.E_L == 1,
                    f"MOE_ZHT needs E_L == 1 (got {dims.E_L}) and no DLOC_TOKEN_COUNTER / DLOC_STATIC_ONLY",
                )
                kernel_assert(
                    _MOE_STATIC_POS_EARLY
                    and dynamism_cfg.all_to_all_v_strategy == MoEAllToAllVStrategy.DISABLED
                    and dynamism_cfg.n_static_blocks == 1,
                    "MOE_ZHT needs MOE_STATIC_POS_EARLY (the static positions read the merged static row), the "
                    f"DISABLED all-to-all-v path and one static block (got {dynamism_cfg.n_static_blocks})",
                )
                _zht_bounds, _zht_static_row = zht_decide(
                    dims, dynamism_cfg, routed_token_indices_with_count_sb, dyn_iter_count_sb, f"e{expert_idx}"
                )
            dynamic_iteration_count_reg = None if _zht_bounds is not None else nisa.register_alloc()
            if _zht_bounds is not None:
                pass  # MOE_ZHT: the bounds come from zht_loop_bounds at the loops
            elif _DLOC_SKIP_DYNAMIC_BLOCKS:
                # PROFILING HACK: force zero dynamic iterations (static-only) while keeping the
                # count/index overhead traced. See the module note.
                _dloc_zero_sb = nl.ndarray((1, 1), dtype=dynamic_decision_sb.dtype, buffer=nl.sbuf)
                nisa.memset(_dloc_zero_sb, 0, name=inst_name(f"dloc_i_dyn_skip_zero_memset_e{expert_idx}"))
                nisa.register_load(src=_dloc_zero_sb[0, 0], dst=dynamic_iteration_count_reg)
            else:
                nisa.register_load(src=dyn_iter_count_sb[0, 0], dst=dynamic_iteration_count_reg)

            # Step 2.4.3: Dynamic loop over dynamic blocks. A count-based fori_loop (not a
            # data-dependent while): the loop condition is `idx < count` with idx and count both
            # register-engine values, so there is NO per-iteration SBUF decision read. That removes
            # the compute-engine (TensorCopyDynamicSrc) -> register-engine (load_register) edge that
            # fed the loop CompareAndBranch and made it a cross-engine sync-descendent, which left a
            # SyncInfo on the branch -> neuronx-cc NCC_IEIL008 at expand_inst_late.
            def _dynamic_block_body(dynamic_block_idx):
                # Load the deferred (up and/or down) weights INSIDE the loop (via HW DGE) so the DMA
                # runs only when the dynamic loop executes. HW DGE routes through a DGE queue,
                # permitted in a fori_loop body (a static input-queue DMA is not -- NCC_ISQI001).
                # Nothing to do when everything was loaded up front by _load_expert.
                if _defer_up_at_sites or _defer_down or _MOE_DEFER_GATE:
                    _dma_expert_weights(
                        input_tensors=input_tensors,
                        dims=dims,
                        weights=weights,
                        expert_idx=expert_idx,
                        dma_dge_mode=nisa.dge_mode.hwdge,
                        load_up=_defer_up_at_sites,
                        load_down=_defer_down,
                        name_suffix="_dyn",
                        up_dge_mode=getattr(nisa.dge_mode, _MOE_UPW_DGE) if _MOE_UPW_DGE else None,
                        load_gate=_MOE_DEFER_GATE,
                    )
                _compute_block(
                    input_tensors=input_tensors,
                    kernel_cfg=kernel_cfg,
                    dims=dims,
                    dynamism_cfg=dynamism_cfg,
                    weights=weights,
                    output_local=input_tensors.output,
                    routed_token_indices=dynamic_block_token_indices_hbm,
                    arange_4H=arange_4H,
                    expert_idx=expert_idx,
                    block_idx=dynamic_block_idx,
                    is_dynamic_block=True,
                    output_indices_hbm=output_indices_hbm,
                    after_gathers=_ovf_prefetch,
                )

            if _MOE_UPW_PRELOOP and _defer_up:
                _dma_expert_weights(
                    input_tensors=input_tensors,
                    dims=dims,
                    weights=weights,
                    expert_idx=expert_idx,
                    dma_dge_mode=nisa.dge_mode.none,
                    load_up=True,
                    load_down=False,
                    name_suffix="_preloop",
                )

            _static_pos = {}
            if _MOE_STATIC_POS_EARLY and dynamism_cfg.all_to_all_v_strategy == MoEAllToAllVStrategy.DISABLED:
                for static_block_idx in range(dynamism_cfg.n_static_blocks):
                    _static_pos[static_block_idx] = _get_block_token_position_to_id(
                        dynamism_cfg=dynamism_cfg,
                        # MOE_ZHT: block 0 from the merged static row (own list[0:128] or the hosted block)
                        routed_token_indices=(
                            _zht_static_row
                            if _zht_static_row is not None and static_block_idx == 0
                            else local_routed_token_indices_with_count_sb
                        ),
                        arange_4H=arange_4H,
                        block_idx=static_block_idx,
                        is_dynamic_block=False,
                        name_tag=f"e{expert_idx}_b{static_block_idx}",
                        skip_4h=_skip_4h,
                    )

            # MOE_OVF_PREFETCH: prefetch the static block's hidden rows inside the dynamic loop body.
            _ovf_prefetch = None
            _ovf_static_gather = None
            _static_pre_aff = None
            if _MOE_STATIC_PRE_AFF:
                kernel_assert(
                    _MOE_STATIC_POS_EARLY
                    and dynamism_cfg.all_to_all_v_strategy == MoEAllToAllVStrategy.DISABLED
                    and dynamism_cfg.n_static_blocks == 1
                    and 0 in _static_pos,
                    "MOE_STATIC_PRE=aff needs MOE_STATIC_POS_EARLY, the DISABLED path and one static block, got "
                    f"MOE_STATIC_POS_EARLY={_MOE_STATIC_POS_EARLY}, {dynamism_cfg.all_to_all_v_strategy}, "
                    f"n_static_blocks={dynamism_cfg.n_static_blocks}",
                )
                if _zht_bounds is not None:
                    # the taking host's affinity column must be in place before the static affinity gather
                    zht_aff_overwrite(input_tensors.expert_affinities_masked)
                _static_pre_aff = _load_block_expert_affinities(
                    input_tensors=input_tensors,
                    dims=dims,
                    dynamism_cfg=dynamism_cfg,
                    token_position_to_id_T_sb=_static_pos[0][1],
                    expert_idx=expert_idx,
                    name_tag=f"e{expert_idx}_b0",
                )
            if _MOE_OVF_PREFETCH:
                kernel_assert(
                    _MOE_STATIC_POS_EARLY
                    and dynamism_cfg.all_to_all_v_strategy == MoEAllToAllVStrategy.DISABLED
                    and _dtype_size(input_tensors.hidden_input.dtype) == 1
                    and dynamism_cfg.n_static_blocks == 1
                    and dynamism_cfg.blk_n_T_tiles == 1
                    and 0 in _static_pos,
                    "MOE_OVF_PREFETCH needs MOE_STATIC_POS_EARLY, the prequant (fp8) DISABLED path, "
                    "one static block and one T tile per block",
                )
                _ovf_H_pack = dims.H + dims.H // _q_width
                _ovf_row_w = _ovf_H_pack
                _ovf_compact_w = dims.H + dims.H // (_q_height * _q_width)  # one MX scale per 32 values
                if not dynamism_cfg.prequant_packed_affinity and input_tensors.hidden_input.shape[-1] == _ovf_compact_w:
                    # PQ_SCALE_COMPACT row [T, H + H/32]: gather it into the first H + H/32 columns of the usual
                    # [T, H + H/4] tile; the adapter re-expands the scales in place after this gather.
                    _ovf_row_w = _ovf_compact_w
                _ovf_packed_sb = nl.ndarray(
                    (dynamism_cfg.blk_tile_T, _ovf_H_pack),
                    dtype=input_tensors.hidden_input.dtype,
                    buffer=nl.sbuf,
                )
                _ovf_idx_sb = nl.ndarray(
                    (dynamism_cfg.blk_tile_T, dynamism_cfg.blk_n_T_tiles), dtype=nl.int32, buffer=nl.sbuf
                )
                nisa.tensor_copy(
                    src=_static_pos[0][1],
                    dst=_ovf_idx_sb,
                    engine=ref_engine(nisa.engine.vector),
                    name=inst_name(f"ovf_static_idx_copy_e{expert_idx}"),
                )
                _ovf_row_pitch = dims.H_concat if dynamism_cfg.prequant_packed_affinity else _ovf_row_w

                _ovf_pos_sb = _static_pos[0][1]

                def _ovf_prefetch():
                    # Real indices on every iteration: the tile may share bytes with the dynamic block's
                    # tiles in the pinned allocation, so the last iteration's gather is the one that counts.
                    nisa.dma_copy(
                        src=input_tensors.hidden_input.ap(
                            pattern=[[_ovf_row_pitch, dynamism_cfg.blk_tile_T], [1, _ovf_row_w]],
                            offset=0,
                            vector_offset=_ovf_pos_sb.ap(
                                pattern=[[dynamism_cfg.blk_n_T_tiles, dynamism_cfg.blk_tile_T], [1, 1]],
                                offset=0,
                            ),
                            indirect_dim=0,
                        ),
                        dst=_ovf_packed_sb if _ovf_row_w == _ovf_H_pack else _ovf_packed_sb[:, 0:_ovf_row_w],
                        oob_mode=nisa.oob_mode.skip,
                        dge_mode=nisa.dge_mode.swdge,
                        name=dma_name(f"prequant_block_gather_ovf_e{expert_idx}_b0_t0"),
                    )
                    nisa.memset(
                        _ovf_idx_sb,
                        -1,
                        engine=nisa.vector_engine,
                        name=inst_name(f"ovf_static_idx_mask_e{expert_idx}"),
                    )

                _ovf_static_gather = (_ovf_packed_sb, _ovf_idx_sb)

            if _zht_bounds is not None:
                # MOE_ZHT: 0/1-trip own-weight reload (invalid host only), then the dynamic loop over overflow blocks
                # [k, n_ov) (a home with a valid host skips block 0, which its host runs), then the taking host's
                # affinity column (OOB-skipped everywhere else)
                _zht_reload_n, _zht_lo, _zht_hi = zht_loop_bounds(_zht_bounds)
                nl.fori_loop(0, _zht_reload_n, lambda _i: eplb_reload_own(weights, dims))
                nl.fori_loop(_zht_lo, _zht_hi, _dynamic_block_body)
                if not _MOE_STATIC_PRE_AFF:
                    zht_aff_overwrite(input_tensors.expert_affinities_masked)
            else:
                nl.fori_loop(0, dynamic_iteration_count_reg, _dynamic_block_body)

            if _MOE_PIN_AFFINITY:
                # Trivial read placed AFTER the fori_loop: extends the affinity buffer's live range
                # across the in-loop weight DMA so the allocator cannot reuse its bytes.
                _aff_pin = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(
                    src=_aff_sb[0:1, 0:1],
                    dst=_aff_pin,
                    name=inst_name(f"moe_aff_pin_e{expert_idx}"),
                )

            # Load the deferred (up and/or down) weights for the static blocks. Static block is
            # outside the fori_loop so a plain static DMA is fine. Writes the same shared buffers.
            # Nothing to do when everything was loaded up front by _load_expert.
            if _defer_up_at_sites or _defer_down or _MOE_DEFER_GATE:
                if _MOE_W_STATIC_ANCHOR:
                    # Tie the static-block weight loads to the hidden AllGather: a one-row HWDGE read of
                    # the gathered hidden input on the Sync queue has to wait for the collective, and the
                    # queue issues in order, so the 4.5 MiB weight loads no longer overlap the collective.
                    # The destination is the first 32 bytes of the live up-weight buffer (a dead scratch
                    # tile is eliminated at trace time); the weight DMA below overwrites them (WAW keeps
                    # the order).
                    _anchor_dst = weights.up_weight_sb.reinterpret_cast(input_tensors.hidden_input.dtype)
                    _anchor_dst = _anchor_dst[0:1, 0:1, 0:32] if len(_anchor_dst.shape) == 3 else _anchor_dst[0:1, 0:32]
                    nisa.dma_copy(
                        src=input_tensors.hidden_input.ap(
                            pattern=[[input_tensors.hidden_input.shape[-1], 1], [1, 32]], offset=0
                        ),
                        dst=_anchor_dst,
                        dge_mode=nisa.dge_mode.hwdge,
                        engine=nisa.engine.sync,
                        name=dma_name(f"moe_w_static_anchor_e{expert_idx}"),
                    )
                _dma_expert_weights(
                    input_tensors=input_tensors,
                    dims=dims,
                    weights=weights,
                    expert_idx=expert_idx,
                    dma_dge_mode=nisa.dge_mode.none,
                    load_up=_defer_up_at_sites,
                    load_down=_defer_down,
                    name_suffix="_static",
                    load_gate=_MOE_DEFER_GATE,
                )

            # Step 2.3: Compute static blocks (now after the dynamic loop)
            for static_block_idx in nl.sequential_range(dynamism_cfg.n_static_blocks):
                _compute_block(
                    input_tensors=input_tensors,
                    kernel_cfg=kernel_cfg,
                    dims=dims,
                    dynamism_cfg=dynamism_cfg,
                    weights=weights,
                    output_local=input_tensors.output,
                    routed_token_indices=local_routed_token_indices_with_count_sb,
                    arange_4H=arange_4H,
                    expert_idx=expert_idx,
                    block_idx=static_block_idx,
                    is_dynamic_block=False,
                    output_indices_hbm=output_indices_hbm,
                    precomputed_pos=_static_pos.get(static_block_idx),
                    ovf_static_gather=_ovf_static_gather if static_block_idx == 0 else None,
                    pre_aff=_static_pre_aff if static_block_idx == 0 else None,
                )

    return input_tensors.output


def _all_expert_mx_dynamic_shard_on_E(
    input_tensors: AllExpertMXInputTensors,
    kernel_cfg: AllExpertMXKernelConfig,
    dims: AllExpertMXDimensions,
    dynamism_cfg: AllExpertMXDynamismConfig,
    routed_token_counter: Optional[nl.NkiTensor] = None,
) -> nl.NkiTensor:
    """
    All-expert MoE computation with dynamic control flow (DLoC), shard on expert
    to reduce the number of DLoC loops are invoked to E_L // 2.

    Please see the comment at the dispatch logic between shard on I and E for the trade
    offs of different sharding schemes.

    Processes all experts sequentially, with tokens split into blocks for each expert.
    When a block contains routed tokens, we compute MLP(block tokens).
    A portion of the blocks for each expert are dynamically skipped at runtime if none
    of the tokens in a dynamic block are routed to the expert.
    Dynamism can provide performance improvements relative to _all_expert_mx_static
    when T is large. For reference, with GPT-OSS and EP-only sharding, benefits start
    around T=128-256, but the optimal threshold is model-dependent and should be tuned
    for peak performance.

    Args:
        input_tensors (AllExpertMXInputTensors): Tensor parameters.
        kernel_cfg (AllExpertMXKernelConfig): Scalar parameters.
        dims (AllExpertMXDimensions): Dimension parameters.
        dynamism_cfg (AllExpertMXDynamismConfig): Dynamism parameters.

    Returns:
        nl.NkiTensor: Output tensor with MoE computation results.
    """
    kernel_assert(dims.E_L % 2 == 0, "DLoC shard-on-E requires even number of experts")
    kernel_assert(
        dims.sharding_strategy == MoELNCShardingStrategy.SHARD_E,
        "LOGIC FAULT: sharding config is not set to shard_E while shard_on_E is invoked",
    )

    # Step 1: Prepare buffers shared across all experts
    # Step 1.1: Memset output to 0, using u32 memset for 2x perf
    _, n_prgs, prg_id = get_verified_program_sharding_info()
    # FIXME[perf]: the following buffer zeroing is a conservative, unsharded zeroing for correctness,
    # we might want to shard this to 2 LNC cores if necessary.
    zero_sb = nl.ndarray((dims.tile_T, dims.H // BF16_PER_INT32), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.memset(zero_sb, 0, engine=nisa.vector_engine, name=inst_name("dloc_e_output_zero_memset"))
    with nl.no_reorder():
        for t_tile in nl.sequential_range(dims.n_tiles_in_T):
            tile_T_actual = min(dims.tile_T, dims.T_local - dims.tile_T * t_tile)
            nisa.dma_copy(
                src=zero_sb[:tile_T_actual, :],
                dst=input_tensors.output.ap(
                    [[dims.H // 2, tile_T_actual], [1, dims.H // 2]],
                    offset=t_tile * dims.tile_T * (dims.H // 2),
                    dtype=nl.uint32,
                ),
                dge_mode=nisa.dge_mode.none,
                name=dma_name(f"dloc_e_output_zero_t{t_tile}"),
            )
    nisa.core_barrier(input_tensors.output, cores=[0, 1], name=inst_name("dloc_e_core_barrier"))

    # Step 1.2: Arange [0, 1, 2, 3] for token indices broadcast, when input is not prequantized
    # MOE_NO_DEAD_4H: the 4_H-broadcast index path only feeds the bf16 hidden load; a prequant (fp8)
    # hidden_input never reads it. The new NKI keeps the dead iota/STT/transposes, and the GpSimd iota
    # then blocks the in-order GpSimd queue (RS 5L+1 trigger ~4 us late), so skip the whole path.
    _skip_4h = (
        _os.environ.get("VLLM_NEURON_MEGA_MOE_NO_DEAD_4H") == "1" and _dtype_size(input_tensors.hidden_input.dtype) == 1
    )
    if dynamism_cfg.all_to_all_v_strategy == MoEAllToAllVStrategy.DISABLED:
        # Allocate even when skipped: unnamed SBUF tensors get counter names, so dropping an allocation
        # renumbers later tensors and breaks --sbuf-alloc-file pins.
        arange_4H = nl.ndarray((1, _q_width), dtype=nl.float32, buffer=nl.sbuf)
        if not _skip_4h:
            nisa.iota(arange_4H, [[1, _q_width]], offset=0, name=inst_name("dloc_e_arange_iota"))
    else:
        arange_4H = None

    # Step 1.3: When using A2A-v, copy token indices from input buffer to output buffer
    if dynamism_cfg.all_to_all_v_strategy == MoEAllToAllVStrategy.PACK_OUTPUT_ROWS:
        # When packing output rows, indices are copied with indirection, during index mapping
        output_indices_hbm = _build_output_indices(input_tensors, dims, dynamism_cfg)
    elif dynamism_cfg.all_to_all_v_strategy == MoEAllToAllVStrategy.PRESERVE_ROW_ORDER:
        # When preserving row order, direct copy with sharding on T
        T_local = dims.T // dims.n_prgs
        T_offset = dims.prg_id * T_local
        num_input_fp8_cols = input_tensors.hidden_input.shape[1]
        input_int32_view = (
            input_tensors.hidden_input.slice(dim=0, start=T_offset, end=T_offset + T_local)
            .slice(dim=1, start=num_input_fp8_cols - FP8_PER_INT32, end=num_input_fp8_cols)
            .view(nl.bfloat16)
        )
        output_int32_view = input_tensors.output.slice(dim=0, start=T_offset, end=T_offset + T_local).slice(
            dim=1, start=dims.H, end=dims.H + BF16_PER_INT32
        )
        nisa.dma_copy(
            src=input_int32_view,
            dst=output_int32_view,
            dge_mode=nisa.dge_mode.none,
            name=dma_name("dloc_e_preserve_row_order_copy"),
        )
        output_indices_hbm = None
    else:
        output_indices_hbm = None

    kernel_assert(dims.E_L % n_prgs == 0, "Shard on E DLoC MoE must have E divisible by core count")
    # Process experts in groups of 4 to vectorize the _find_expert_routed_tokens
    for expert_grp in range(div_ceil(dims.E_L, 4)):
        # Step 2.2: (Vectorized) Find indices of tokens routed to current expert group
        # partition 0, 32, 64, 96 contains the results for experts 0-3 respectively.
        routed_token_indices_with_count_sb, dynamic_decision_sb, _aff_sb = _find_expert_routed_tokens(
            input_tensors=input_tensors,
            kernel_cfg=kernel_cfg,
            dims=dims,
            dynamism_cfg=dynamism_cfg,
            expert_4_tile_idx=expert_grp,
        )

        # Compute the number of dynamic iterations
        dynamic_iteration_count_sb = nl.ndarray((dims.pmax, 1), dtype=dynamic_decision_sb.dtype, buffer=nl.sbuf)
        nisa.memset(dynamic_iteration_count_sb, 0, name=inst_name(f"dloc_e_dyn_iter_count_memset_g{expert_grp}"))
        nisa.tensor_reduce(
            dynamic_iteration_count_sb,
            nl.add,
            dynamic_decision_sb,
            axis=1,
            name=inst_name(f"dloc_e_dyn_iter_count_reduce_g{expert_grp}"),
        )
        # Find the maximum number of the iterations.
        # 1. [TODO]perf: this could be done in one instruction for both 2 expert group. We need to reorder the
        # expert to be 0, 2, 1, 3 in the _find_expert_routed_tokens. This is probably not an perf bottleneck.
        # using 2 instructions for now.
        # 2. In addition: tensor_tensor requires the start partiton of operand to align. It is not possible to vectorize the following
        # unless we do split the dynamic_decision_sb into 2 tensors.
        # 3. tensor_scalar does not support Int32
        nisa.tensor_partition_reduce(
            dynamic_iteration_count_sb[0, 0],
            nl.max,
            dynamic_iteration_count_sb[0:33, 0],
            name=inst_name(f"dloc_e_dyn_iter_pmax_reduce0_g{expert_grp}"),
        )
        nisa.tensor_partition_reduce(
            dynamic_iteration_count_sb[64, 0],
            nl.max,
            dynamic_iteration_count_sb[0:97, 0],
            name=inst_name(f"dloc_e_dyn_iter_pmax_reduce1_g{expert_grp}"),
        )

        # Step 2: Compute expert MLPs sequentially.
        # We are sharding on E, in LNC=2, PNC core would take consecutive experts
        current_expert_grp_LNC2_total_count = min(4, dims.E_L - 4 * expert_grp)
        for expert_lnc_grp in nl.sequential_range(current_expert_grp_LNC2_total_count // 2):
            expert_idx = expert_lnc_grp * 2 + prg_id
            global_expert_idx = expert_grp * 4 + expert_idx

            # Step 2.1: Load weights for current expert
            weights = _load_expert(
                input_tensors=input_tensors, kernel_cfg=kernel_cfg, dims=dims, expert_idx=global_expert_idx
            )
            local_routed_token_indices_with_count_sb = nl.ndarray(
                (dims.pmax, dynamism_cfg.T_plus_1), dtype=nl.int32, buffer=nl.sbuf
            )
            nisa.tensor_copy(
                local_routed_token_indices_with_count_sb[0, :],
                routed_token_indices_with_count_sb[expert_idx * 32, :],
                name=inst_name(f"dloc_e_local_routed_copy_e{global_expert_idx}"),
            )
            if routed_token_counter is not None:
                _accumulate_routed_token_count(
                    routed_token_counter,
                    local_routed_token_indices_with_count_sb,
                    dims.T,
                    f"dloc_e_token_count_e{global_expert_idx}",
                )

            # Step 2.4: Compute dynamic blocks FIRST (moved ahead of the static block).
            # Static and dynamic blocks of an expert write disjoint token positions (static = the
            # first n_static_tokens, dynamic = the rest) and is_first/is_last_expert are per-expert,
            # so the order between them is numerically neutral.
            # Step 2.4.1: Move index vector to HBM, so that each dynamic block's indices can be indirect reloaded
            n_static_tokens = dynamism_cfg.n_static_blocks * dynamism_cfg.block_size
            n_dynamic_tokens = dynamism_cfg.n_dynamic_blocks * dynamism_cfg.block_size
            dynamic_block_token_indices_hbm = nl.ndarray(
                (1, n_dynamic_tokens),
                dtype=routed_token_indices_with_count_sb.dtype,
                buffer=nl.private_hbm,
                name=_uniq_name(f'dynamic_block_token_indices_hbm_e{global_expert_idx}'),
            )
            nisa.dma_copy(
                src=local_routed_token_indices_with_count_sb[0, nl.ds(n_static_tokens, n_dynamic_tokens)],
                dst=dynamic_block_token_indices_hbm[0, :],
                dge_mode=nisa.dge_mode.none,
                name=dma_name(f"dloc_e_dyn_block_indices_store_e{global_expert_idx}"),
            )
            dynamic_block_token_indices_hbm = dynamic_block_token_indices_hbm.reshape(
                (dynamism_cfg.n_dynamic_blocks, dynamism_cfg.block_size)
            )

            dynamic_iteration_count_reg = nisa.register_alloc()
            nisa.register_load(src=dynamic_iteration_count_sb[expert_lnc_grp * 64, 0], dst=dynamic_iteration_count_reg)

            # Step 2.4.3: Dynamic loop over dynamic blocks
            def _dynamic_block_body(dynamic_block_idx):
                _compute_block(
                    input_tensors=input_tensors,
                    kernel_cfg=kernel_cfg,
                    dims=dims,
                    dynamism_cfg=dynamism_cfg,
                    weights=weights,
                    output_local=input_tensors.output,
                    routed_token_indices=dynamic_block_token_indices_hbm,
                    arange_4H=arange_4H,
                    expert_idx=global_expert_idx,
                    block_idx=dynamic_block_idx,
                    is_dynamic_block=True,
                    output_indices_hbm=output_indices_hbm,
                    is_first_expert=(global_expert_idx == 0),
                    is_last_expert=((global_expert_idx // n_prgs) == (dims.E_L // 2 - 1)),
                )

            nl.fori_loop(0, dynamic_iteration_count_reg, _dynamic_block_body)

            # Step 2.3: Compute static blocks (now after the dynamic loop)
            for static_block_idx in nl.sequential_range(dynamism_cfg.n_static_blocks):
                _compute_block(
                    input_tensors=input_tensors,
                    kernel_cfg=kernel_cfg,
                    dims=dims,
                    dynamism_cfg=dynamism_cfg,
                    weights=weights,
                    output_local=input_tensors.output,
                    routed_token_indices=local_routed_token_indices_with_count_sb,
                    arange_4H=arange_4H,
                    expert_idx=global_expert_idx,
                    block_idx=static_block_idx,
                    is_dynamic_block=False,
                    output_indices_hbm=output_indices_hbm,
                    is_first_expert=(global_expert_idx == 0),
                    is_last_expert=((global_expert_idx // n_prgs) == (dims.E_L // 2 - 1)),
                )
    return input_tensors.output


def _build_output_indices(input_tensors, dims, dynamism_cfg):
    """
    Build unpermute index mapping and gather sparse input token ids into packed rows in output buffer.

    Args:
        input_tensors (AllExpertMXInputTensors): Tensor parameters.
        dims (AllExpertMXDimensions): Dimension parameters.
        dynamism_cfg (AllExpertMXDynamismConfig): Dynamism parameters.

    Returns:
        output_indices_hbm (nl.NkiTensor): [T, 1], Maps input_position -> unpermuted output position.
    """

    # Step 1: Allocations
    token_indices_sb = nl.ndarray((dims.pmax, dims.T), dtype=nl.int32, buffer=nl.sbuf)
    routed_indices_sb = nl.ndarray((dims.pmax, dynamism_cfg.T_plus_1), dtype=nl.int32, buffer=nl.sbuf)
    iota_sb = nl.ndarray((dims.tile_T, dims.n_tiles_in_T), dtype=nl.int32, buffer=nl.sbuf)
    routed_indices_T_sb = nl.ndarray((dims.tile_T, dims.n_tiles_in_T), dtype=nl.float32, buffer=nl.sbuf)
    routed_indices_T_psum = nl.ndarray((dims.tile_T, dims.n_tiles_in_T), dtype=nl.float32, buffer=nl.psum)
    output_indices_hbm = nl.ndarray((dims.T, 1), dtype=nl.int32, buffer=nl.private_hbm)

    # Step 2: Find indices of routed tokens
    # Step 2.1: Load token_idx from end of input buffer: bitcast fp8[T,4] -> bf1632[T,2] -> reshape [1, T, 2]
    # NOTE: we use bf16 reinterpret because input is not always 4B aligned
    token_idx_col_offset_fp8 = dims.H + dims.H // _q_width + dims.E_L * FP8_PER_BF16
    token_idx_col_offset_bf16 = token_idx_col_offset_fp8 // FP8_PER_BF16
    src_view = (
        input_tensors.hidden_input.view(nl.bfloat16)
        .slice(dim=1, start=token_idx_col_offset_bf16, end=token_idx_col_offset_bf16 + BF16_PER_INT32)
        .expand_dim(dim=0)
    )  # shape (1, T, BF16_PER_INT32) bf16
    dst_view = (
        token_indices_sb.view(nl.bfloat16)
        .reshape_dim(dim=1, shape=(dims.T, BF16_PER_INT32))
        .slice(dim=0, start=0, end=1)
    )  # shape (1, T, BF16_PER_INT32) bf16
    nisa.dma_copy(src=src_view, dst=dst_view, dge_mode=nisa.dge_mode.none, name=dma_name("build_out_idx_token_load"))

    # Step 2.2: Find routed token indices using NonzeroWithCount
    nisa.nonzero_with_count(
        src=token_indices_sb[...],
        padding_val=NONZERO_WITH_COUNT_PAD_VAL,
        dst=routed_indices_sb[...],
        name=inst_name("build_out_idx_nonzero"),
    )

    # Step 3: Build output indicies buffer in private HBM
    # Step 3.1: Build iota [pmax, n_free_tiles]: value[p, f] = p + f * pmax = sequential index 0..T-1
    nisa.iota(
        dst=iota_sb,
        pattern=[[dims.tile_T, dims.n_tiles_in_T]],
        offset=0,
        channel_multiplier=1,
        name=inst_name("build_out_idx_iota"),
    )

    # Step 3.2: Transpose routed_indices_sb[0, 0:T] from [1, T] to [pmax, n_free_tiles] for use as vector_offset
    for tile_T_idx in range(dims.n_tiles_in_T):
        nisa.nc_transpose(
            data=routed_indices_sb.view(nl.float32)[0, nl.ds(dims.tile_T * tile_T_idx, dims.tile_T)],
            dst=routed_indices_T_psum[:, tile_T_idx],
            name=inst_name(f"build_out_idx_routed_transpose_t{tile_T_idx}"),
        )
    nisa.tensor_copy(src=routed_indices_T_psum, dst=routed_indices_T_sb, name=inst_name("build_out_idx_routed_copy"))
    routed_indices_T_int32_sb = routed_indices_T_sb.view(nl.int32)

    # Step 3.3: Scatter iota into output_indices_hbm using routed_positions as vector_offset
    for tile_T_idx in range(dims.n_tiles_in_T):
        nisa.dma_copy(
            src=iota_sb[:, tile_T_idx : tile_T_idx + 1],
            dst=output_indices_hbm.ap(
                pattern=[[1, dims.tile_T], [1, 1]],
                offset=0,
                vector_offset=routed_indices_T_int32_sb.ap(
                    pattern=[[dims.n_tiles_in_T, dims.tile_T], [1, 1]],
                    offset=tile_T_idx,
                ),
                indirect_dim=0,
            ),
            # When a token is not routed to a given expert, vector_offset[token] = -1 and we skip DMA
            oob_mode=nisa.oob_mode.skip,
            dge_mode=nisa.dge_mode.swdge,
            name=dma_name(f"build_out_idx_scatter_t{tile_T_idx}"),
        )

    # Step 4: Gather token indices from input buffer and pack into output buffer
    # Tiles are sharded on T with ping-pong style across NCs for load balancing
    _, n_prgs, prg_id = get_verified_program_sharding_info()
    n_tiles_per_nc = div_ceil(dims.n_tiles_in_T, n_prgs)
    for local_tile_idx in range(n_tiles_per_nc):
        global_tile_idx = n_prgs * local_tile_idx + prg_id
        token_idx_tile_sb = nl.ndarray(
            (dims.tile_T, FP8_PER_INT32), dtype=input_tensors.hidden_input.dtype, buffer=nl.sbuf
        )
        if global_tile_idx < dims.n_tiles_in_T:
            # Initialize to 0 so skipped positions (padding) write 0 to output trailing columns
            # FIXME[perf]: We can potentially skip this memset or move it to GPSIMD
            nisa.memset(
                token_idx_tile_sb,
                0,
                engine=nisa.vector_engine,
                name=inst_name(f"build_out_idx_tokidx_memset_gt{global_tile_idx}"),
            )
            # Gather token indices from input at routed positions for this tile
            nisa.dma_copy(
                src=input_tensors.hidden_input.ap(
                    pattern=[[FP8_PER_INT32, dims.tile_T], [1, FP8_PER_INT32]],
                    offset=token_idx_col_offset_fp8,
                    vector_offset=routed_indices_T_int32_sb.ap(
                        pattern=[[dims.n_tiles_in_T, dims.tile_T], [1, 1]],
                        offset=global_tile_idx,
                    ),
                    indirect_dim=0,
                ),
                dst=token_idx_tile_sb,
                oob_mode=nisa.oob_mode.skip,
                dge_mode=nisa.dge_mode.swdge,
                name=dma_name(f"build_out_idx_gather_gt{global_tile_idx}"),
            )
            # Spill token indices into contiguous rows in output
            nisa.dma_copy(
                src=token_idx_tile_sb.ap(
                    pattern=[[BF16_PER_INT32, dims.tile_T], [1, BF16_PER_INT32]],
                    offset=0,
                    dtype=input_tensors.output.dtype,
                ),
                dst=input_tensors.output[
                    nl.ds(global_tile_idx * dims.tile_T, dims.tile_T), nl.ds(dims.H, BF16_PER_INT32)
                ],
                name=dma_name(f"build_out_idx_spill_gt{global_tile_idx}"),
            )

    return output_indices_hbm


def _find_expert_routed_tokens(input_tensors, kernel_cfg, dims, dynamism_cfg, expert_4_tile_idx):
    """
    Find indices of tokens routed to a specific expert and build dynamic block decision vector,
    in 4 expert increment, i.e. find expert expert_4_tile_idx*4:min(dims.E_L, expert_4_tile_idx+4)

    Args:
        input_tensors (AllExpertMXInputTensors): Tensor parameters.
        kernel_cfg (AllExpertMXKernelConfig): Scalar parameters.
        dims (AllExpertMXDimensions): Dimension parameters.
        dynamism_cfg (AllExpertMXDynamismConfig): Dynamism parameters.
        expert_4_tile_idx (int): Index of the tile of the expert to find routed tokens for.

    Returns:
        routed_token_indices_with_count_sb (nl.NkiTensor): [pmax, T+1], Output from nonzero_with_count in SBUF.
            Partition 0  contains routed token indices with count in final element for expert 0.
            Partition 32 contains routed token indices with count in final element for expert 1.
            Partition 64 and 96 contain results for experts 2 and 3 respectively.
        dynamic_conditions_sb (nl.NkiTensor): [pmax, n_dynamic_blocks+1], Decision vector indicating
            which dynamic blocks need computation. Expert e_id's decision is at partition e_id*32.
            MOE_ZHT_M2 adds three slots (eplb.zht_extra_slots).
    """

    # Allocations
    expert_affinities_masked_T_f32_sb = nl.ndarray((dims.pmax, dims.T), dtype=nl.float32, buffer=nl.sbuf)
    # Zero-init: only partitions e_id*32 are loaded below. The shard-on-E path reduces the
    # per-partition routed-token counts across partition ranges (tensor_partition_reduce over
    # [0:33]/[0:97]) to compute the DLoC iteration count. Unloaded partitions must read 0 so
    # they contribute count=0 to the max; otherwise garbage differs per LNC core, producing
    # divergent dynamic-loop trip counts and an out-of-bounds scalar-DGE indirect access.
    nisa.memset(expert_affinities_masked_T_f32_sb, 0, name=inst_name(f"find_routed_aff_memset_g{expert_4_tile_idx}"))
    routed_token_indices_with_count_sb = nl.ndarray((dims.pmax, dynamism_cfg.T_plus_1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.memset(
        routed_token_indices_with_count_sb[:, dims.T],
        0,
        name=inst_name(f"find_routed_count_memset_g{expert_4_tile_idx}"),
    )
    dynamic_conditions_sb = nl.ndarray(
        (dims.pmax, dynamism_cfg.n_dynamic_blocks_plus_1 + zht_extra_slots()), dtype=nl.int32, buffer=nl.sbuf
    )
    count_nonzero_f32 = nl.ndarray((dims.pmax, 1), dtype=nl.float32, buffer=nl.sbuf)

    actual_iteration = min(4, dims.E_L - expert_4_tile_idx * 4)

    # Load expert affinities from [T, E_L] -> [1, T] with cast to fp32
    from . import moe_tkg_affinity_masking as _aff_mask

    if dynamism_cfg.all_to_all_v_strategy == MoEAllToAllVStrategy.DISABLED and _aff_mask.DIRECT_AFF_EM_SRC is not None:
        # DIRECT_AFF_FIND_EM: this rank's expert, all T tokens, straight from the expert-major gathered
        # buffer (rank r's T_shard values are contiguous) -> [1, T] at partition 0.
        _aff_full, _aff_off, _W, _T_shard, _n_ranks, _col_off, _eng = _aff_mask.DIRECT_AFF_EM_SRC
        kernel_assert(
            actual_iteration == 1 and _n_ranks * _T_shard == dims.T,
            f"DIRECT_AFF_FIND_EM supports E_L == 1 only, got {actual_iteration} experts in this group",
        )
        nisa.dma_copy(
            src=_aff_full.ap(
                pattern=[[_W * dims.T, 1], [_W * _T_shard, _n_ranks], [1, _T_shard]],
                offset=_col_off,
                scalar_offset=_aff_off,
                indirect_dim=1,
            ),
            dst=expert_affinities_masked_T_f32_sb.ap(
                pattern=[[dims.T, 1], [_T_shard, _n_ranks], [1, _T_shard]],
                offset=0,
            ),
            name=dma_name(f"find_routed_affinity_g{expert_4_tile_idx}_e0"),
            dge_mode=nisa.dge_mode.hwdge,
            engine=getattr(nisa.engine, _eng),
        )
        if zht_layer_on():
            # MOE_ZHT: the table's cx expert column -> partition 32
            eplb_find_loads(expert_affinities_masked_T_f32_sb, dims.T, _col_off)
    elif dynamism_cfg.all_to_all_v_strategy == MoEAllToAllVStrategy.DISABLED and _aff_mask.DIRECT_AFF_SRC is not None:
        # DIRECT_AFF_FIND: column (expert_offset + e) of the gathered [T, E] affinities -> [1, T]
        _aff_full, _aff_off = _aff_mask.DIRECT_AFF_SRC
        _E = _aff_full.shape[1]
        for e_id in range(actual_iteration):
            nisa.dma_copy(
                src=_aff_full.ap(
                    pattern=[[_E * dims.T, 1], [_E, dims.T], [1, 1]],
                    offset=expert_4_tile_idx * 4 + e_id,
                    scalar_offset=_aff_off,
                    indirect_dim=1,  # tensor dim (E), as in _slice_affinities_hbm
                ),
                dst=expert_affinities_masked_T_f32_sb[nl.ds(e_id * 32, 1), :],
                name=dma_name(f"find_routed_affinity_g{expert_4_tile_idx}_e{e_id}"),
            )
    elif dynamism_cfg.all_to_all_v_strategy == MoEAllToAllVStrategy.DISABLED:
        for e_id in range(actual_iteration):
            affinity_view = input_tensors.expert_affinities_masked.slice(
                dim=1, start=expert_4_tile_idx * 4 + e_id, end=expert_4_tile_idx * 4 + e_id + 1
            ).reshape((1, dims.T))
            # Load with cast to fp32
            nisa.dma_copy(
                src=affinity_view,
                dst=expert_affinities_masked_T_f32_sb[nl.ds(e_id * 32, 1), :],
                dge_mode=ref_dge_mode(nisa.dge_mode.none),
                name=dma_name(f"find_routed_affinity_g{expert_4_tile_idx}_e{e_id}"),
            )
    else:
        # A2A-v: expert affinities are bitcast as fp8 and located at col offset H + H/4
        # performance note: it is not faster to write a strided access pattern in this case because the stride is too large.
        for e_id in range(actual_iteration):
            affinities_col_offset_bf16 = (dims.H + dims.H // _q_width) // FP8_PER_BF16 + expert_4_tile_idx * 4 + e_id
            affinity_view = (
                input_tensors.hidden_input.view(kernel_cfg.expert_affinities_dtype)
                .slice(dim=1, start=affinities_col_offset_bf16, end=affinities_col_offset_bf16 + 1)
                .reshape((1, dims.T))
            )
            # Load with cast to fp32
            nisa.dma_copy(
                src=affinity_view,
                dst=expert_affinities_masked_T_f32_sb[nl.ds(e_id * 32, 1), :],
                name=dma_name(f"find_routed_affinity_a2av_g{expert_4_tile_idx}_e{e_id}"),
            )

    # Find nonzero indices, with count
    # NOTE: partitions 1, ..., pmax are padding from nonzero_with_count output shape requirement
    nisa.nonzero_with_count(
        src=expert_affinities_masked_T_f32_sb[...],
        padding_val=NONZERO_WITH_COUNT_PAD_VAL,
        dst=routed_token_indices_with_count_sb[...],
        name=inst_name(f"find_routed_nonzero_g{expert_4_tile_idx}"),
    )

    """
    Build boolean dynamic block decision vector per expert, with final element 0 to ensure loop terminates
    when all dynamic blocks are computed. Uses partitions 0, 32, 64, 96 (valid engine start partitions).
    Example: iota=[129, 257, 385, 513], count=[483], less(iota, count)=[1, 1, 1, 0]
    """
    _cnt_kw = dict(engine=getattr(nisa.engine, _FIND_COUNT_ENGINE)) if _FIND_COUNT_ENGINE else {}
    nisa.tensor_copy(
        src=routed_token_indices_with_count_sb[:, dims.T],
        dst=count_nonzero_f32,
        name=inst_name(f"find_routed_count_copy_g{expert_4_tile_idx}"),
        **_cnt_kw,
    )
    # MOE_ZHT: flags for the n_dynamic_blocks overflow blocks only; the last slot (the terminator, always 0) of the own
    # row, and with MOE_ZHT_M2 the three extra slots, are written by eplb.zht_bounds (the packed loop-bounds terms), and
    # no other partition's slots are read
    _zht = zht_layer_on()
    _ncond = dynamism_cfg.n_dynamic_blocks if _zht else dynamism_cfg.n_dynamic_blocks_plus_1
    nisa.iota(
        dst=dynamic_conditions_sb[:, 0:_ncond] if _zht else dynamic_conditions_sb[...],
        pattern=[[dynamism_cfg.block_size, _ncond]],
        offset=dynamism_cfg.n_static_blocks * dynamism_cfg.block_size,
        name=inst_name(f"find_routed_cond_iota_g{expert_4_tile_idx}"),
    )
    nisa.tensor_scalar(
        data=dynamic_conditions_sb[:, 0:_ncond] if _zht else dynamic_conditions_sb[...],
        op0=nl.less,
        operand0=count_nonzero_f32,
        dst=dynamic_conditions_sb[:, 0:_ncond] if _zht else dynamic_conditions_sb[...],
        name=inst_name(f"find_routed_cond_less_g{expert_4_tile_idx}"),
        **_cnt_kw,
    )

    return routed_token_indices_with_count_sb, dynamic_conditions_sb, expert_affinities_masked_T_f32_sb


def _get_block_token_position_to_id(
    dynamism_cfg,
    routed_token_indices,
    arange_4H,
    block_idx,
    is_dynamic_block,
    name_tag=None,
    skip_4h=False,
):
    """
    Build token position-to-ID mapping vectors for a specific block.

    Creates index vectors used for indirect DMAs to load hidden states and spill expert outputs for the current block.

    Args:
        dynamism_cfg (AllExpertMXDynamismConfig): Dynamism parameters.
        routed_token_indices (nl.NkiTensor): Token indices from nonzero_with_count. Shape depends on context:
            - Static blocks: [pmax, T+1] in SBUF, with count in final element
            - Dynamic blocks: [n_dynamic_blocks, block_size] in HBM
        arange_4H (nl.NkiTensor): [1, 4], Arange vector for 4_H broadcast.
        block_idx: Block index. Static: int literal. Dynamic: [1, 1] SBUF tensor.
        is_dynamic_block (bool): Whether this is a dynamic block (affects indexing pattern).

    Returns:
        token_position_to_id_4_H_T_sb (nl.NkiTensor): [blk_tile_T_x4, blk_n_T_x4_tiles], Transposed indices
            with 4_H broadcast for hidden state loading.
        token_position_to_id_T_sb (nl.NkiTensor): [blk_tile_T, blk_n_T_tiles], Transposed indices
            for expert affinity loading and output spilling.
    """

    # Step 1: Allocations
    # Token position to id with 4_H broadcast (hidden load). Always allocated: unnamed SBUF tensors get
    # counter names, so a conditional allocation would rename later tensors and break --sbuf-alloc-file pins.
    _need_4h = arange_4H is not None and not skip_4h  # skip_4h: MOE_NO_DEAD_4H + fp8 prequant input (unread)
    token_position_to_id_4_H_sb = nl.ndarray((1, dynamism_cfg.block_size, _q_width), dtype=nl.int32, buffer=nl.sbuf)
    token_position_to_id_4_H_T_psum = nl.ndarray(
        (dynamism_cfg.blk_tile_T_x4, dynamism_cfg.blk_n_T_x4_tiles), dtype=nl.float32, buffer=nl.psum
    )
    token_position_to_id_4_H_T_sb = nl.ndarray(
        (dynamism_cfg.blk_tile_T_x4, dynamism_cfg.blk_n_T_x4_tiles), dtype=nl.float32, buffer=nl.sbuf
    )

    # Token position to id (expert affinity load + expert MLP out spill)
    token_position_to_id_T_psum = nl.ndarray(
        (dynamism_cfg.blk_tile_T, dynamism_cfg.blk_n_T_tiles), dtype=nl.float32, buffer=nl.psum
    )
    token_position_to_id_T_sb = nl.ndarray(
        (dynamism_cfg.blk_tile_T, dynamism_cfg.blk_n_T_tiles), dtype=nl.float32, buffer=nl.sbuf
    )

    # Step 2: Get indices
    # Dynamic: indirect load indices from HBM [n_dynamic_blocks, block_size] -> SBUF [1, block_size]
    if is_dynamic_block:
        token_position_to_id_sb = nl.ndarray((1, dynamism_cfg.block_size), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(
            src=routed_token_indices.ap(
                pattern=[[dynamism_cfg.block_size, 1], [1, dynamism_cfg.block_size]],
                offset=0,
                scalar_offset=block_idx,
                indirect_dim=0,
            ),
            dst=token_position_to_id_sb,
            dge_mode=nisa.dge_mode.hwdge,
            name=dma_name(f"block_pos_id_indices_load_{name_tag}"),
        )
        indices_src = token_position_to_id_sb
        indices_pattern = [[dynamism_cfg.block_size, 1], [1, dynamism_cfg.block_size], [0, _q_width]]
        indices_offset = 0
    # Static: directly index indices in SBUF
    else:
        indices_src = routed_token_indices
        indices_pattern = [[dynamism_cfg.T_plus_1, 1], [1, dynamism_cfg.block_size], [0, _q_width]]
        indices_offset = dynamism_cfg.block_size * block_idx

    if _need_4h:
        # Step 3: Broadcast indices from [1, block_size] -> [1, block_size, 4] to load interleaved T * 4_H dim
        nisa.scalar_tensor_tensor(
            data=indices_src.ap(
                pattern=indices_pattern,  # step=0 broadcasts across the _q_width dim
                offset=indices_offset,
            ),
            op0=nl.multiply,
            operand0=float(_q_width),  # TensorScalar operand must be f32
            op1=nl.add,
            operand1=arange_4H.ap(
                pattern=[
                    [_q_width, 1],
                    [0, dynamism_cfg.block_size],
                    [1, _q_width],
                ],  # step=0 broadcasts across the block_size dim
                offset=0,
            ),
            dst=token_position_to_id_4_H_sb,
            name=inst_name(f"block_pos_id_bcast_stt_{name_tag}"),
        )

        # Step 4: Transpose 4H broadcast indices
        # Step 4.1: Flatten to [1, block_size * _q_width], reinterpret to fp32 for tranpose
        token_position_to_id_4_H_sb = token_position_to_id_4_H_sb.reshape((1, dynamism_cfg.blk_T_x4))
        token_position_to_id_4_H_sb = token_position_to_id_4_H_sb.view(nl.float32)

        # Step 4.2: PE transpose in fp32, then reinterpret to int32. We do this because PE does not support int32 dtypes.
        for tile_in in range(dynamism_cfg.blk_n_T_x4_tiles):
            nisa.nc_transpose(
                data=token_position_to_id_4_H_sb[
                    0, nl.ds(dynamism_cfg.blk_tile_T_x4 * tile_in, dynamism_cfg.blk_tile_T_x4)
                ],
                dst=token_position_to_id_4_H_T_psum[:, tile_in],
                name=inst_name(f"block_pos_id_4h_transpose_{name_tag}_t{tile_in}"),
            )
        nisa.tensor_copy(
            src=token_position_to_id_4_H_T_psum[...],
            dst=token_position_to_id_4_H_T_sb[...],
            name=inst_name(f"block_pos_id_4h_copy_{name_tag}"),
        )
        token_position_to_id_4_H_T_sb = token_position_to_id_4_H_T_sb.view(nl.int32)
    else:
        token_position_to_id_4_H_T_sb = None

    # Step 5: Transpose non-broadcast indices
    # Step 5.1: Reinterpret to fp32 for transpose
    if not is_dynamic_block:
        token_position_to_id_sb = routed_token_indices[
            0, nl.ds(dynamism_cfg.block_size * block_idx, dynamism_cfg.block_size)
        ]
    token_position_to_id_sb = token_position_to_id_sb.view(nl.float32)

    # Step 5.2: PE transpose in fp32, then reinterpret to int32. We do this because PE does not support int32 dtypes.
    for tile_out in range(dynamism_cfg.blk_n_T_tiles):
        nisa.nc_transpose(
            data=token_position_to_id_sb[0, nl.ds(dynamism_cfg.blk_tile_T * tile_out, dynamism_cfg.blk_tile_T)],
            dst=token_position_to_id_T_psum[:, tile_out],
            name=inst_name(f"block_pos_id_t_transpose_{name_tag}_t{tile_out}"),
        )
    nisa.tensor_copy(
        src=token_position_to_id_T_psum[...],
        dst=token_position_to_id_T_sb[...],
        engine=ref_engine(nisa.engine.vector),
        name=inst_name(f"block_pos_id_t_copy_{name_tag}"),
    )
    token_position_to_id_T_sb = token_position_to_id_T_sb.view(nl.int32)

    return token_position_to_id_4_H_T_sb, token_position_to_id_T_sb


def _get_block_token_position_to_id_a2av(
    dynamism_cfg,
    routed_token_indices,
    block_idx,
    is_dynamic_block,
    name_tag=None,
):
    """
    Build token position-to-ID mapping vector for a specific block (A2A-v variant).

    Like _get_block_token_position_to_id but only creates the T-dimension index vector
    (no 4_H broadcast), since A2A-v loads the concatenated buffer without interleaved T * 4_H layout.

    Args:
        dynamism_cfg (AllExpertMXDynamismConfig): Dynamism parameters.
        routed_token_indices (nl.NkiTensor): Token indices from nonzero_with_count.
        block_idx: Block index. Static: int literal. Dynamic: [1, 1] SBUF tensor.
        is_dynamic_block (bool): Whether this is a dynamic block.

    Returns:
        token_position_to_id_T_sb (nl.NkiTensor): [blk_tile_T, blk_n_T_tiles], Transposed indices
            for indirect loading and output spilling.
    """
    # Token position to id (load + spill)
    token_position_to_id_T_psum = nl.ndarray(
        (dynamism_cfg.blk_tile_T, dynamism_cfg.blk_n_T_tiles), dtype=nl.float32, buffer=nl.psum
    )
    token_position_to_id_T_sb = nl.ndarray(
        (dynamism_cfg.blk_tile_T, dynamism_cfg.blk_n_T_tiles), dtype=nl.float32, buffer=nl.sbuf
    )

    # Load indices to SBUF
    if is_dynamic_block:
        token_position_to_id_sb = nl.ndarray((1, dynamism_cfg.block_size), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(
            src=routed_token_indices.ap(
                pattern=[[dynamism_cfg.block_size, 1], [1, dynamism_cfg.block_size]],
                offset=0,
                scalar_offset=block_idx,
                indirect_dim=0,
            ),
            dst=token_position_to_id_sb,
            dge_mode=nisa.dge_mode.hwdge,
            name=dma_name(f"block_pos_id_a2av_indices_load_{name_tag}"),
        )
    else:
        token_position_to_id_sb = routed_token_indices[
            0, nl.ds(dynamism_cfg.block_size * block_idx, dynamism_cfg.block_size)
        ]

    # Transpose indices, reinterpreting to fp32 since PE doesn't support int32 input
    token_position_to_id_sb = token_position_to_id_sb.view(nl.float32)
    for tile_out in range(dynamism_cfg.blk_n_T_tiles):
        nisa.nc_transpose(
            data=token_position_to_id_sb[0, nl.ds(dynamism_cfg.blk_tile_T * tile_out, dynamism_cfg.blk_tile_T)],
            dst=token_position_to_id_T_psum[:, tile_out],
            name=inst_name(f"block_pos_id_a2av_transpose_{name_tag}_t{tile_out}"),
        )
    nisa.tensor_copy(
        src=token_position_to_id_T_psum[...],
        dst=token_position_to_id_T_sb[...],
        name=inst_name(f"block_pos_id_a2av_copy_{name_tag}"),
    )
    token_position_to_id_T_sb = token_position_to_id_T_sb.view(nl.int32)

    return token_position_to_id_T_sb


def _layout_adapter_qmx_hbm(
    input: nl.NkiTensor,
    dims: AllExpertMXDimensions,
    dynamism_cfg: AllExpertMXDynamismConfig = None,
    input_indices_T_sb: nl.NkiTensor = None,
    output_dtype: nki.dtype = nl.float8_e4m3fn_x4,
    name_tag: str = None,
) -> tuple[nl.NkiTensor, nl.NkiTensor]:
    """
    Load input from HBM, transform tensor into swizzled layout, and perform quantization to MXFP8.

    Args:
        input (nl.NkiTensor): [T, 4_H * H/512 * 16_H * 8_H], Input tensor in HBM.
        dims (AllExpertMXDimensions): Dimension parameters. Uses full-T tiling when input_indices_T_sb is None,
            otherwise uses per-block tiling. Uses dims.t32_tile_offset for T-sharding.
        dynamism_cfg (AllExpertMXDynamismConfig): Dynamism parameters. Required when input_indices_T_sb is provided.
        input_indices_T_sb (nl.NkiTensor): [32_T * 4_H, T/32] Optional indices for indirect load from HBM.
        output_dtype (nki.dtype): MXFP8 dtype to quantize to.

    Returns:
        output_quant_sb (nl.NkiTensor): [16_H * 8_H, H/512, T], Quantized output in SBUF
            (4_H packed in x4 dtype).
        output_scale_sb (nl.NkiTensor): [16_H * 8_H, H/512, T], Scales in SBUF
            (located in leading 4P of each SBUF quadrant).
    """

    # Validate inputs, extract shapes
    is_blockwise = input_indices_T_sb != None
    n_T32_load_tiles = dynamism_cfg.blk_n_T32_tiles if is_blockwise else dims.n_T32_tiles
    T_load = dynamism_cfg.block_size if is_blockwise else dims.T_local
    T_x4_load = dynamism_cfg.blk_tile_T_x4 if is_blockwise else dims.T32_H4
    kernel_assert(
        output_dtype in SUPPORTED_QMX_OUTPUT_DTYPES,
        f"Got {output_dtype=}, expected output_x4_dtype in {SUPPORTED_QMX_OUTPUT_DTYPES}",
    )

    # Shapes + allocations
    # If using blockwise algorithm, flatten T * 4_H dim for indirect load
    n_T32_tiles_global = div_ceil(dims.T, NUM_H4_FOLDS_PER_COLUMN)
    input_hbm_shape = (
        (n_T32_tiles_global * dims.T32_H4, dims.n_H512_tiles, dims.tile_H)
        if is_blockwise
        else (n_T32_tiles_global, dims.T32_H4, dims.n_H512_tiles, dims.tile_H)
    )
    input_sb_shape = (T_x4_load, n_T32_load_tiles, dims.n_H512_tiles, dims.tile_H)
    swizzle_shape = (dims.tile_H, dims.n_H512_tiles, n_T32_load_tiles, T_x4_load)
    out_quantized_shape = (dims.tile_H, dims.n_H512_tiles, T_load)
    input_sb = nl.ndarray(input_sb_shape, dtype=input.dtype, buffer=nl.sbuf)
    input_swizzled_sb = nl.ndarray(swizzle_shape, dtype=input_sb.dtype, buffer=nl.sbuf)
    output_quant_sb = nl.ndarray(out_quantized_shape, dtype=output_dtype, buffer=nl.sbuf)
    output_scale_sb = nl.ndarray(out_quantized_shape, dtype=MX_SCALE_DTYPE, buffer=nl.sbuf)

    # Reshape input
    input = input.reshape(input_hbm_shape)

    # Load interleaved T * 4_H, then transpose to achieve swizzled layout
    for t32_tile_idx in nl.affine_range(n_T32_load_tiles):
        if is_blockwise:
            nisa.dma_copy(
                src=input.ap(
                    pattern=[
                        [dims.n_H512_tiles * dims.tile_H, T_x4_load],
                        [1, 1],
                        [dims.tile_H, dims.n_H512_tiles],
                        [1, dims.tile_H],
                    ],
                    offset=0,
                    vector_offset=input_indices_T_sb.ap(
                        pattern=[[n_T32_load_tiles, T_x4_load], [1, 1]],
                        offset=t32_tile_idx,
                    ),
                    indirect_dim=0,
                ),
                dst=input_sb[:, t32_tile_idx, :, :],
                # When a token is not routed to a given expert, vector_offset[token] = -1 and we skip DMA
                oob_mode=nisa.oob_mode.skip,
                dge_mode=nisa.dge_mode.swdge,
                name=dma_name(f"qmx_block_gather_{name_tag}_t{t32_tile_idx}"),
            )
        else:
            nisa.dma_copy(
                src=input[t32_tile_idx + dims.t32_tile_offset, :, :, :],
                dst=input_sb[:, t32_tile_idx, :, :],
                name=dma_name(f"qmx_input_load_t{t32_tile_idx}"),
            )
        for h512_tile_idx in nl.affine_range(dims.n_H512_tiles):
            input_transposed_psum = nl.ndarray((dims.tile_H, T_x4_load), dtype=input_sb.dtype, buffer=nl.psum)
            nisa.nc_transpose(
                data=input_sb[:, t32_tile_idx, h512_tile_idx, :],
                dst=input_transposed_psum[...],
                name=inst_name(f"qmx_input_transpose_{name_tag}_t{t32_tile_idx}_h{h512_tile_idx}"),
            )
            nisa.tensor_copy(
                src=input_transposed_psum[...],
                dst=input_swizzled_sb[:, h512_tile_idx, t32_tile_idx, :],
                name=inst_name(f"qmx_input_swizzle_copy_{name_tag}_t{t32_tile_idx}_h{h512_tile_idx}"),
            )

    # Quantize to MXFP8
    nisa.quantize_mx(
        src=input_swizzled_sb,
        dst=output_quant_sb,
        dst_scale=output_scale_sb,
        name=inst_name(f"qmx_quantize_{name_tag}"),
    )

    return output_quant_sb, output_scale_sb


def _layout_adapter_a2av_hbm(
    input_tensors: AllExpertMXInputTensors,
    kernel_cfg: AllExpertMXKernelConfig,
    dims: AllExpertMXDimensions,
    dynamism_cfg: AllExpertMXDynamismConfig,
    input_indices_T_sb: nl.NkiTensor,
    expert_idx: Optional[Union[int, nl.NkiTensor]],
    name_tag: str = None,
):
    """
    Load concatenated A2A-v input from HBM, unpack into separate SBUF tensors for expert MLP.

    Input is a concatenated fp8 buffer [T, H_concat] where H_concat = H + H/4 + E_L*2 + 4,
    representing [hidden_quant | hidden_scale | expert_affinities | token_index] bitcast to fp8.

    Args:
        input_tensors (AllExpertMXInputTensors): Contains hidden_input [T, H_concat] in HBM.
        kernel_cfg (AllExpertMXKernelConfig): Kernel configuration (expert_affinities_dtype).
        dims (AllExpertMXDimensions): Dimension parameters (H, H_concat, E_L, tile_H, n_H512_tiles).
        dynamism_cfg (AllExpertMXDynamismConfig): Block tiling parameters (blk_tile_T, blk_n_T_tiles, block_size).
        input_indices_T_sb (nl.NkiTensor): [blk_tile_T, blk_n_T_tiles], Token indices for indirect DMA gather.
        expert_idx (int or nl.NkiTensor): Index of the current expert for affinity extraction.

    Returns:
        input_quant_sb (nl.NkiTensor): [128_H, H/512, T], Quantized hidden states in SBUF (4_H packed in x4 dtype).
        input_scale_sb (nl.NkiTensor): [128_H, H/512, T], MX scales in SBUF (uint8).
        expert_affinities_masked_sb (nl.NkiTensor): [blk_tile_T, blk_n_T_tiles, 1], Per-token expert affinities in fp32.
    """
    # Step 1: shapes, allocations
    input_quant_x4_dtype = MXFP8_UNPACKED_PACKED_MAP[input_tensors.hidden_input.dtype]

    input_quant_sb = nl.ndarray(
        (dims.tile_H, dims.n_H512_tiles, dynamism_cfg.block_size),
        dtype=FP8X4_TP_VIEW_DTYPE,
        buffer=nl.sbuf,
    )
    input_scale_sb = nl.ndarray(
        (dims.tile_H, dims.n_H512_tiles, dynamism_cfg.block_size),
        dtype=UINT8_TP_VIEW_DTYPE,
        buffer=nl.sbuf,
    )
    expert_affinities_masked_sb = nl.ndarray(
        (dynamism_cfg.blk_tile_T, dynamism_cfg.blk_n_T_tiles, 1),
        dtype=nl.float32,
        buffer=nl.sbuf,
    )

    # Step 2: Load entire concatenated buffer, except for global token indices, in tiles of [128_T, H_concat - 4]
    # NOTE[perf]: may be better to do load as a loop and then compute as a loop due to strided TensorCopy
    for tile_T_idx in range(dynamism_cfg.blk_n_T_tiles):
        # Step 2.1: Load indirect
        # NOTE: we need to pad to multiple of 4 for f8->f32 reinterpret
        H_concat_without_indices = dims.H_concat - FP8_PER_INT32
        H_concat_4B_aligned = div_ceil(H_concat_without_indices, FP8_PER_FP32) * FP8_PER_FP32
        input_concat_tile_sb = nl.ndarray(
            (dynamism_cfg.blk_tile_T, H_concat_4B_aligned),
            dtype=input_tensors.hidden_input.dtype,
            buffer=nl.sbuf,
        )
        nisa.dma_copy(
            src=input_tensors.hidden_input.ap(
                pattern=[[dims.H_concat, dynamism_cfg.blk_tile_T], [1, H_concat_4B_aligned]],
                offset=0,
                vector_offset=input_indices_T_sb.ap(
                    pattern=[[dynamism_cfg.blk_n_T_tiles, dynamism_cfg.blk_tile_T], [1, 1]],
                    offset=tile_T_idx,
                ),
                indirect_dim=0,
            ),
            dst=input_concat_tile_sb,
            # When a token is not routed to a given expert, vector_offset[token] = -1 and we skip DMA
            oob_mode=nisa.oob_mode.skip,
            dge_mode=nisa.dge_mode.swdge,
            name=dma_name(f"a2av_block_gather_{name_tag}_t{tile_T_idx}"),
        )

        # Step 2.2: Transpose input_quant from [T, H/512 * 128_H * 4_H] to [128_H, H/512, T] with 4_H packed in dtype
        # Reinterpret f8 -> f32 to preserve 4_H as innermost dim. We reinterpret to f32 since PE transpose does not allow f8x4.
        n_H512_fp32_tiles_per_group = nl.tile_size.psum_fmax // dims.tile_H
        n_H512_fp32_groups = div_ceil(dims.n_H512_tiles, n_H512_fp32_tiles_per_group)
        for H512_group_idx in range(n_H512_fp32_groups):
            n_H512_tiles_actual = min(
                n_H512_fp32_tiles_per_group, dims.n_H512_tiles - (n_H512_fp32_tiles_per_group * H512_group_idx)
            )
            input_quant_tile_psum = nl.ndarray(
                (dims.tile_H, n_H512_tiles_actual, dynamism_cfg.blk_tile_T), dtype=nl.float32, buffer=nl.psum
            )
            for H512_tile_idx in range(n_H512_tiles_actual):
                global_H512_tile_idx = H512_group_idx * n_H512_fp32_tiles_per_group + H512_tile_idx
                nisa.nc_transpose(
                    data=input_concat_tile_sb.ap(
                        pattern=[[H_concat_4B_aligned // FP8_PER_FP8X4, dynamism_cfg.blk_tile_T], [1, dims.tile_H]],
                        offset=global_H512_tile_idx * dims.tile_H,
                        dtype=FP8X4_TP_VIEW_DTYPE,
                    ),
                    dst=input_quant_tile_psum[:, H512_tile_idx, :],
                    name=inst_name(f"a2av_quant_transpose_{name_tag}_t{tile_T_idx}_h{global_H512_tile_idx}"),
                )
            nisa.tensor_copy(
                src=input_quant_tile_psum,
                dst=input_quant_sb[
                    :,
                    nl.ds(H512_group_idx * n_H512_fp32_tiles_per_group, n_H512_tiles_actual),
                    nl.ds(tile_T_idx * dynamism_cfg.blk_tile_T, dynamism_cfg.blk_tile_T),
                ],
                name=inst_name(f"a2av_quant_copy_{name_tag}_t{tile_T_idx}_g{H512_group_idx}"),
            )

        # Step 2.3: Transpose input_scale from [T, H/512 * 128_H] to [128_H, H/512, T]
        # Reinterpret u8 -> f8_e5 since PE transpose does not allow u8.
        fp8_transpose_interleave = FP8_PER_BF16
        n_H512_fp8_tiles_per_group = nl.tile_size.psum_fmax * BF16_PER_FP32 // dims.tile_H
        n_H512_fp8_groups = div_ceil(dims.n_H512_tiles, n_H512_fp8_tiles_per_group)
        for H512_group_idx in range(n_H512_fp8_groups):
            n_H512_tiles_actual = min(
                n_H512_fp8_tiles_per_group, dims.n_H512_tiles - (n_H512_fp8_tiles_per_group * H512_group_idx)
            )
            input_scale_tile_psum = nl.ndarray(
                (dims.tile_H, n_H512_tiles_actual, dynamism_cfg.blk_tile_T, fp8_transpose_interleave),
                dtype=UINT8_TP_VIEW_DTYPE,
                buffer=nl.psum,
            )
            for H512_tile_idx in range(n_H512_tiles_actual):
                global_H512_tile_idx = H512_group_idx * n_H512_fp8_tiles_per_group + H512_tile_idx
                nisa.nc_transpose(
                    data=input_concat_tile_sb.ap(
                        pattern=[[H_concat_4B_aligned, dynamism_cfg.blk_tile_T], [1, dims.tile_H]],
                        offset=dims.H + global_H512_tile_idx * dims.tile_H,
                        dtype=UINT8_TP_VIEW_DTYPE,
                    ),
                    dst=input_scale_tile_psum[:, H512_tile_idx, :, 0],
                    name=inst_name(f"a2av_scale_transpose_{name_tag}_t{tile_T_idx}_h{global_H512_tile_idx}"),
                )
            nisa.tensor_copy(
                src=input_scale_tile_psum[:, :, :, 0],
                dst=input_scale_sb[
                    :,
                    nl.ds(H512_group_idx * n_H512_fp8_tiles_per_group, n_H512_tiles_actual),
                    nl.ds(tile_T_idx * dynamism_cfg.blk_tile_T, dynamism_cfg.blk_tile_T),
                ],
                name=inst_name(f"a2av_scale_copy_{name_tag}_t{tile_T_idx}_g{H512_group_idx}"),
            )

        # Step 2.4: TensorCopy expert affinities, with upcast from bf16 -> fp32. Fp32 is used in down
        # projection to run affinity scaling on ACT.
        hidden_quant_scale_col_offset_fp8 = dims.H + dims.H // _q_width
        affinities_offset_fp8 = dims.E_L * FP8_PER_BF16
        nisa.tensor_copy(
            src=input_concat_tile_sb.ap(
                pattern=[[H_concat_4B_aligned // FP8_PER_BF16, dynamism_cfg.blk_tile_T], [1, 1]],
                offset=hidden_quant_scale_col_offset_fp8 // FP8_PER_BF16 + expert_idx,
                dtype=kernel_cfg.expert_affinities_dtype,
            ),
            dst=expert_affinities_masked_sb[:, tile_T_idx, :],
            name=inst_name(f"a2av_affinity_copy_{name_tag}_t{tile_T_idx}"),
        )

    # Reinterpret quantized hidden states to f8x4 and u8
    input_quant_sb = input_quant_sb.view(input_quant_x4_dtype)
    input_scale_sb = input_scale_sb.view(MX_SCALE_DTYPE)

    return input_quant_sb, input_scale_sb, expert_affinities_masked_sb


def _layout_adapter_prequant_mx_hbm(
    input_tensors: AllExpertMXInputTensors,
    dims: AllExpertMXDimensions,
    dynamism_cfg: AllExpertMXDynamismConfig,
    input_indices_T_sb: nl.NkiTensor,
    name_tag: str = None,
    gather_indices_T_sb: nl.NkiTensor = None,
    packed_tile_sb: nl.NkiTensor = None,
):
    """
    Load pre-quantized MX hidden states from HBM for the DISABLED dynamic (DLoC) path.

    This is the fp8-input twin of _layout_adapter_qmx_hbm: instead of gathering bf16 and
    running quantize_mx per block, it gathers an ALREADY-MX-quantized packed buffer and only
    transposes it into the swizzled layout the expert MLP expects. Unlike _layout_adapter_a2av_hbm,
    it reads only quant + scale (hidden_quant | hidden_scale) and does NOT load affinities -- the
    DISABLED path loads those separately via _load_block_expert_affinities.

    Row pitch: normally H_pack (buffer is exactly [T, H_pack]). When the buffer is a fused
    EP-AllGather output [T, quant | scale | aff] (dynamism_cfg.prequant_packed_affinity), the row
    pitch is dims.H_concat (> H_pack): the indirect gather still reads only the H_pack quant/scale
    columns per token, striding over the trailing affinity columns -- so quant/scale are consumed in
    place with no separate unpack, and affinities flow through the dense masked-affinity path.

        hidden_input : [T, H_pack] fp8,  H_pack = H + H/4  (quant[:, :H] | scale[:, H:H+H/4])
                   or  [T, H_concat] fp8 packed with trailing affinity columns (prequant_packed_affinity)

    Args:
        input_tensors (AllExpertMXInputTensors): Contains hidden_input [T, H_pack] packed fp8 in HBM.
        dims (AllExpertMXDimensions): Dimension parameters (H, tile_H, n_H512_tiles).
        dynamism_cfg (AllExpertMXDynamismConfig): Block tiling parameters (blk_tile_T, blk_n_T_tiles).
        input_indices_T_sb (nl.NkiTensor): [blk_tile_T, blk_n_T_tiles], Token indices for indirect gather.
        gather_indices_T_sb (nl.NkiTensor): Optional index vector used by the gather instead of
            input_indices_T_sb (MOE_OVF_PREFETCH: all -1 when the rows were already gathered).
        packed_tile_sb (nl.NkiTensor): Optional preallocated [blk_tile_T, H_pack] gather destination
            (MOE_OVF_PREFETCH: the tile the dynamic loop body prefetched into). Single T tile only.

    Returns:
        input_quant_sb (nl.NkiTensor): [128_H, H/512, T], Quantized hidden states in SBUF (4_H packed in x4 dtype).
        input_scale_sb (nl.NkiTensor): [128_H, H/512, T], MX scales in SBUF (uint8).
    """
    # H_pack is the packed row pitch (quant H fp8 cols + scale H/4 u8 cols). H is a multiple of
    # 512 so H_pack is a multiple of 4 -> already 4B-aligned for the f8->f32 transpose reinterpret.
    H_pack = dims.H + dims.H // _q_width
    kernel_assert(
        H_pack % FP8_PER_FP32 == 0,
        f"H_pack ({H_pack}) must be a multiple of {FP8_PER_FP32} for the prequant MX transpose",
    )
    # PQ_SCALE_COMPACT: a [T, H + H/32] row carries only the real MX scales (4 per 32-partition quadrant
    # of each 128-partition H tile, see rmsnorm_mx_quantize_tkg). The gather moves H_row bytes per token into
    # the first H_row columns of the usual [T, H_pack] tile, and two same-dtype copies move the scales back to
    # columns H + g*32 + (0..3) in place, the layout the unchanged transposes below read. No new SBUF tensor:
    # the tile keeps its size, so pinned allocations of the full-row build still fit. The tail
    # [H_row, H_pack) is zeroed first: the transposes read every column, and inside the dynamic MoE loop a read
    # of bytes no instruction of the iteration wrote is a loop-carried read (NCC_IGCA108). The zeros and the
    # leftover compact bytes land only in scale partitions that nc_matmul_mx does not read.
    _compact_row = dims.H + dims.H // (_q_height * _q_width)  # one MX scale per 32 values
    _scale_compact = not dynamism_cfg.prequant_packed_affinity and input_tensors.hidden_input.shape[-1] == _compact_row
    H_row = _compact_row if _scale_compact else H_pack
    kernel_assert(H_row % FP8_PER_FP32 == 0, f"prequant row width ({H_row}) must be a multiple of {FP8_PER_FP32}")
    # Row pitch of hidden_input: H_pack for a plain [T, H_pack] buffer, or the full packed width
    # dims.H_concat when affinities are packed after quant/scale (fused EP-AllGather output).
    row_pitch = dims.H_concat if dynamism_cfg.prequant_packed_affinity else H_row
    input_quant_x4_dtype = MXFP8_UNPACKED_PACKED_MAP[input_tensors.hidden_input.dtype]

    input_quant_sb = nl.ndarray(
        (dims.tile_H, dims.n_H512_tiles, dynamism_cfg.block_size),
        dtype=FP8X4_TP_VIEW_DTYPE,
        buffer=nl.sbuf,
    )
    input_scale_sb = nl.ndarray(
        (dims.tile_H, dims.n_H512_tiles, dynamism_cfg.block_size),
        dtype=UINT8_TP_VIEW_DTYPE,
        buffer=nl.sbuf,
    )

    for tile_T_idx in range(dynamism_cfg.blk_n_T_tiles):
        # Step 1: Indirect gather the packed [blk_tile_T, H_pack] rows for this block's tokens.
        if packed_tile_sb is not None:
            kernel_assert(dynamism_cfg.blk_n_T_tiles == 1, "packed_tile_sb supports a single T tile")
            input_packed_tile_sb = packed_tile_sb
        else:
            input_packed_tile_sb = nl.ndarray(
                (dynamism_cfg.blk_tile_T, H_pack),
                dtype=input_tensors.hidden_input.dtype,
                buffer=nl.sbuf,
            )
        if _scale_compact:
            nisa.memset(
                dst=input_packed_tile_sb[:, H_row:H_pack],
                value=0,
                engine=nisa.vector_engine,
                name=inst_name(f"prequant_scale_tail_zero_{name_tag}_t{tile_T_idx}"),
            )
        _gather_idx = input_indices_T_sb if gather_indices_T_sb is None else gather_indices_T_sb
        nisa.dma_copy(
            src=input_tensors.hidden_input.ap(
                pattern=[[row_pitch, dynamism_cfg.blk_tile_T], [1, H_row]],
                offset=0,
                vector_offset=_gather_idx.ap(
                    pattern=[[dynamism_cfg.blk_n_T_tiles, dynamism_cfg.blk_tile_T], [1, 1]],
                    offset=tile_T_idx,
                ),
                indirect_dim=0,
            ),
            dst=input_packed_tile_sb[:, 0:H_row] if _scale_compact else input_packed_tile_sb,
            # When a token is not routed to a given expert, vector_offset[token] = -1 and we skip DMA
            oob_mode=nisa.oob_mode.skip,
            dge_mode=nisa.dge_mode.swdge,
            name=dma_name(f"prequant_block_gather_{name_tag}_t{tile_T_idx}"),
        )

        # Step 2: Transpose input_quant from [T, H/512 * 128_H * 4_H] to [128_H, H/512, T] with 4_H
        # packed in dtype. Reinterpret f8 -> f32 (PE transpose does not allow f8x4).
        n_H512_fp32_tiles_per_group = nl.tile_size.psum_fmax // dims.tile_H
        n_H512_fp32_groups = div_ceil(dims.n_H512_tiles, n_H512_fp32_tiles_per_group)
        for H512_group_idx in range(n_H512_fp32_groups):
            n_H512_tiles_actual = min(
                n_H512_fp32_tiles_per_group, dims.n_H512_tiles - (n_H512_fp32_tiles_per_group * H512_group_idx)
            )
            input_quant_tile_psum = nl.ndarray(
                (dims.tile_H, n_H512_tiles_actual, dynamism_cfg.blk_tile_T), dtype=nl.float32, buffer=nl.psum
            )
            for H512_tile_idx in range(n_H512_tiles_actual):
                global_H512_tile_idx = H512_group_idx * n_H512_fp32_tiles_per_group + H512_tile_idx
                nisa.nc_transpose(
                    data=input_packed_tile_sb.ap(
                        pattern=[[H_pack // FP8_PER_FP8X4, dynamism_cfg.blk_tile_T], [1, dims.tile_H]],
                        offset=global_H512_tile_idx * dims.tile_H,
                        dtype=FP8X4_TP_VIEW_DTYPE,
                    ),
                    dst=input_quant_tile_psum[:, H512_tile_idx, :],
                    name=inst_name(f"prequant_quant_transpose_{name_tag}_t{tile_T_idx}_h{global_H512_tile_idx}"),
                )
            nisa.tensor_copy(
                src=input_quant_tile_psum,
                dst=input_quant_sb[
                    :,
                    nl.ds(H512_group_idx * n_H512_fp32_tiles_per_group, n_H512_tiles_actual),
                    nl.ds(tile_T_idx * dynamism_cfg.blk_tile_T, dynamism_cfg.blk_tile_T),
                ],
                engine=ref_engine(nisa.engine.vector),
                name=inst_name(f"prequant_quant_copy_{name_tag}_t{tile_T_idx}_g{H512_group_idx}"),
            )

        # Step 3: Transpose input_scale from [T, H/512 * 128_H] to [128_H, H/512, T]. The scale
        # occupies cols [H : H+H/4] of the packed row. Reinterpret u8 -> f8_e5 (PE transpose does
        # not allow u8).
        if _scale_compact:
            # Expand in place: compact byte H + 4g + i -> H + 32g + i (g = 0..H/128-1, i = 0..3). g = 0 is already
            # in place. Copy A moves the groups whose destination lies past the compact bytes (32g >= H/32), so its
            # source and destination do not overlap; copy B then moves g = 1..g_a-1, whose destinations overwrite
            # compact bytes that copy A has already read (the WAR dependency orders B after A).
            _n_grp = dims.H // _q_width // SBUF_QUADRANT_SIZE
            _g_a = div_ceil(_n_grp * SCALE_P_ELEM_PER_QUADRANT, SBUF_QUADRANT_SIZE)
            for _g_lo, _g_hi, _tag in ((_g_a, _n_grp, "a"), (1, _g_a, "b")):
                nisa.tensor_copy(
                    dst=input_packed_tile_sb.ap(
                        pattern=[
                            [H_pack, dynamism_cfg.blk_tile_T],
                            [SBUF_QUADRANT_SIZE, _g_hi - _g_lo],
                            [1, SCALE_P_ELEM_PER_QUADRANT],
                        ],
                        offset=dims.H + SBUF_QUADRANT_SIZE * _g_lo,
                        dtype=UINT8_TP_VIEW_DTYPE,
                    ),
                    src=input_packed_tile_sb.ap(
                        pattern=[
                            [H_pack, dynamism_cfg.blk_tile_T],
                            [SCALE_P_ELEM_PER_QUADRANT, _g_hi - _g_lo],
                            [1, SCALE_P_ELEM_PER_QUADRANT],
                        ],
                        offset=dims.H + SCALE_P_ELEM_PER_QUADRANT * _g_lo,
                        dtype=UINT8_TP_VIEW_DTYPE,
                    ),
                    engine=ref_engine(nisa.engine.vector),
                    name=inst_name(f"prequant_scale_expand_{_tag}_{name_tag}_t{tile_T_idx}"),
                )
        fp8_transpose_interleave = FP8_PER_BF16
        n_H512_fp8_tiles_per_group = nl.tile_size.psum_fmax * BF16_PER_FP32 // dims.tile_H
        n_H512_fp8_groups = div_ceil(dims.n_H512_tiles, n_H512_fp8_tiles_per_group)
        for H512_group_idx in range(n_H512_fp8_groups):
            n_H512_tiles_actual = min(
                n_H512_fp8_tiles_per_group, dims.n_H512_tiles - (n_H512_fp8_tiles_per_group * H512_group_idx)
            )
            input_scale_tile_psum = nl.ndarray(
                (dims.tile_H, n_H512_tiles_actual, dynamism_cfg.blk_tile_T, fp8_transpose_interleave),
                dtype=UINT8_TP_VIEW_DTYPE,
                buffer=nl.psum,
            )
            for H512_tile_idx in range(n_H512_tiles_actual):
                global_H512_tile_idx = H512_group_idx * n_H512_fp8_tiles_per_group + H512_tile_idx
                nisa.nc_transpose(
                    data=input_packed_tile_sb.ap(
                        pattern=[[H_pack, dynamism_cfg.blk_tile_T], [1, dims.tile_H]],
                        offset=dims.H + global_H512_tile_idx * dims.tile_H,
                        dtype=UINT8_TP_VIEW_DTYPE,
                    ),
                    dst=input_scale_tile_psum[:, H512_tile_idx, :, 0],
                    name=inst_name(f"prequant_scale_transpose_{name_tag}_t{tile_T_idx}_h{global_H512_tile_idx}"),
                )
            nisa.tensor_copy(
                src=input_scale_tile_psum[:, :, :, 0],
                dst=input_scale_sb[
                    :,
                    nl.ds(H512_group_idx * n_H512_fp8_tiles_per_group, n_H512_tiles_actual),
                    nl.ds(tile_T_idx * dynamism_cfg.blk_tile_T, dynamism_cfg.blk_tile_T),
                ],
                engine=ref_engine(nisa.engine.vector),
                name=inst_name(f"prequant_scale_copy_{name_tag}_t{tile_T_idx}_g{H512_group_idx}"),
            )

    # Reinterpret quantized hidden states to f8x4 and u8
    input_quant_sb = input_quant_sb.view(input_quant_x4_dtype)
    input_scale_sb = input_scale_sb.view(MX_SCALE_DTYPE)

    return input_quant_sb, input_scale_sb


def _load_block_expert_affinities(
    input_tensors, dims, dynamism_cfg, token_position_to_id_T_sb, expert_idx, name_tag=None
):
    """
    Load expert affinities for tokens in a block using indirect DMA.

    Args:
        input_tensors (AllExpertMXInputTensors): Tensor parameters.
        dims (AllExpertMXDimensions): Dimension parameters.
        dynamism_cfg (AllExpertMXDynamismConfig): Dynamism parameters.
        token_position_to_id_T_sb (nl.NkiTensor): [blk_tile_T, blk_n_T_tiles], Token position-to-ID mapping.
        expert_idx (int): Index of the expert to load affinities for.

    Returns:
        expert_affinities_masked_sb (nl.NkiTensor): [blk_tile_T, blk_n_T_tiles, 1], Expert affinities
            for the block's tokens in SBUF.
    """
    # Allocation
    expert_affinities_masked_sb = nl.ndarray(
        (dynamism_cfg.blk_tile_T, dynamism_cfg.blk_n_T_tiles, 1),
        dtype=input_tensors.expert_affinities_masked.dtype,
        buffer=nl.sbuf,
    )

    # Load expert affinities for this block
    for tile_T in range(dynamism_cfg.blk_n_T_tiles):
        nisa.dma_copy(
            src=input_tensors.expert_affinities_masked.ap(
                pattern=[[dims.E_L, dynamism_cfg.blk_tile_T], [1, 1], [1, 1]],
                offset=expert_idx,
                vector_offset=token_position_to_id_T_sb.ap(
                    pattern=[[dynamism_cfg.blk_n_T_tiles, dynamism_cfg.blk_tile_T], [1, 1]],
                    offset=tile_T,
                ),
                indirect_dim=0,
            ),
            # Always use 0 for innermost dim because we load 1x expert's affinities at a time
            dst=expert_affinities_masked_sb[:, tile_T, 0],
            # When a token is not routed to a given expert, vector_offset[token] = -1 and we skip DMA
            oob_mode=nisa.oob_mode.skip,
            dge_mode=nisa.dge_mode.swdge,
            name=dma_name(f"block_affinity_load_{name_tag}_t{tile_T}"),
        )

    return expert_affinities_masked_sb


def _dma_expert_weights(
    input_tensors: AllExpertMXInputTensors,
    dims: AllExpertMXDimensions,
    weights: ExpertWeightsSBUF,
    expert_idx: int,
    dma_dge_mode,
    load_up: bool = True,
    load_down: bool = True,
    name_suffix: str = "",
    up_dge_mode=None,
    load_gate: bool = False,
) -> None:
    """Issue the deferred up and/or down projection WEIGHT DMAs into the pre-allocated SBUF buffers
    (weights.up_weight_sb / weights.down_weight_sb). The buffers + their scale/bias must already be
    set up by _load_expert(skip_up_weight_dma=..., skip_down_weight_dma=...); this defers only the
    weight DMA to the compute site so it can run conditionally (inside the dynamic loop) and/or via
    DGE. load_up / load_down select which of the two deferred DMAs to issue (they must match the
    skip_* flags passed to _load_expert). dma_dge_mode selects the DMA path (e.g.
    nisa.dge_mode.hwdge inside a fori_loop, nisa.dge_mode.none for a static block).
    up_dge_mode (diagnostic) overrides the DMA path for the UP weight only, leaving the down weight
    on dma_dge_mode. The two transfers are not alike: the up read is strided, partition stride 36864
    for 18432 elements, because gate and up are fused along dim 1 and selecting UP_FUSED_IDX skips
    the gate half; the down read is contiguous, stride equal to length. Only the strided one fails
    when issued in-loop through HW DGE, so this parameter isolates the DGE path from the pattern.
    Mirrors the weight-load slicing in load_gate_up_weight_scale_bias / load_broadcast_down_weight_scale_bias.
    """
    # --- gate projection weight (fused gate_up, GATE_FUSED_IDX) -- DIAGNOSTIC path only ---
    # Same strided source pattern as the up weight; deferring it isolates the pattern from the
    # tensor. Mirrors the up branch below exactly.
    if load_gate:
        I_buf_g = dims.I_local_padded if dims.I_local_padded > 0 else dims.I_local
        gate_view = (
            input_tensors.gate_up_weights.select(dim=0, index=expert_idx)
            .select(dim=1, index=GATE_FUSED_IDX)
            .slice(dim=2, start=dims.I_offset, end=dims.I_offset + dims.I_local)
        )
        dma_weight_sb(
            weights.gate_weight_sb,
            gate_view,
            dma_name(f"gu_w_load_e{expert_idx}_{GATE_FUSED_IDX}{name_suffix}"),
            f_cols=dims.I_local if I_buf_g > dims.I_local else None,
            **gate_up_weight_dma_kwargs(GATE_FUSED_IDX, default_dge_mode=dma_dge_mode),
        )

    # --- up projection weight (fused gate_up, UP_FUSED_IDX) ---
    if load_up:
        I_buf = dims.I_local_padded if dims.I_local_padded > 0 else dims.I_local
        needs_padding = I_buf > dims.I_local
        up_view = (
            input_tensors.gate_up_weights.select(dim=0, index=expert_idx)
            .select(dim=1, index=UP_FUSED_IDX)
            .slice(dim=2, start=dims.I_offset, end=dims.I_offset + dims.I_local)
        )
        _up_kw = gate_up_weight_dma_kwargs(
            UP_FUSED_IDX, default_dge_mode=dma_dge_mode if up_dge_mode is None else up_dge_mode
        )
        if _MOE_UPW_2DMA:
            # DIAGNOSTIC. Two DMAs over disjoint halves of the SAME up_weight_sb. Every failing
            # configuration so far has >= 2 in-loop weight DMAs *and* >= 2 live weight buffers
            # (SPLIT_WEIGHT_LOADS allocates one buffer per part), so DMA count and buffer count are
            # conflated. This path raises the DMA count to 2 while keeping ONE buffer, which
            # separates them: a failure implicates DMAs per loop body, a pass implicates live
            # weight buffers (SBUF pressure).
            kernel_assert(
                not isinstance(weights.up_weight_sb, SplitWeightSB),
                "MOE_UPW_2DMA needs a single up-weight buffer; unset SPLIT_WEIGHT_LOADS",
            )
            kernel_assert(dims.I_local % 2 == 0, f"MOE_UPW_2DMA needs an even I_local, got {dims.I_local}")
            _half = dims.I_local // 2
            for _h in range(2):
                _lo = _h * _half
                nisa.dma_copy(
                    src=(
                        input_tensors.gate_up_weights.select(dim=0, index=expert_idx)
                        .select(dim=1, index=UP_FUSED_IDX)
                        .slice(dim=2, start=dims.I_offset + _lo, end=dims.I_offset + _lo + _half)
                    ),
                    dst=weights.up_weight_sb[:, :, _lo : _lo + _half],
                    name=dma_name(f"gu_w_load_e{expert_idx}_{UP_FUSED_IDX}{name_suffix}_h{_h}"),
                    **_up_kw,
                )
        else:
            # VLLM_NEURON_MEGA_UP_W_DMA_ENGINE (if set) pins the engine and forces HW DGE; otherwise
            # the DMA uses dma_dge_mode as given.
            dma_weight_sb(
                weights.up_weight_sb,
                up_view,
                dma_name(f"gu_w_load_e{expert_idx}_{UP_FUSED_IDX}{name_suffix}"),
                f_cols=dims.I_local if needs_padding else None,
                **_up_kw,
            )

    if not load_down:
        return

    # --- down projection weight ---
    I_p_in_hbm = input_tensors.down_weights.shape[1]
    down_view = input_tensors.down_weights.select(dim=0, index=expert_idx).slice(
        dim=1, start=dims.tile_start, end=dims.tile_start + dims.n_I512_tiles_local
    )
    dma_weight_sb(
        weights.down_weight_sb,
        down_view,
        dma_name(f"down_w_load_e{expert_idx}{name_suffix}"),
        p_rows=I_p_in_hbm if I_p_in_hbm < nl.tile_size.pmax else None,
        dge_mode=dma_dge_mode,
    )


def _load_expert(
    input_tensors: AllExpertMXInputTensors,
    kernel_cfg: AllExpertMXKernelConfig,
    dims: AllExpertMXDimensions,
    expert_idx: int,
    skip_up_weight_dma: bool = False,
    skip_down_weight_dma: bool = False,
    skip_gate_weight_dma: bool = False,
) -> ExpertWeightsSBUF:
    """
    Load gate, up, and down projection weight, scale, and bias input_tensors for one expert.

    When skip_up_weight_dma / skip_down_weight_dma / skip_gate_weight_dma is True, the corresponding
    projection WEIGHT DMA is skipped (its SBUF buffer is still allocated and its scale/bias are still
    loaded); the caller issues the deferred weight DMA later at the compute site via
    _dma_expert_weights.

    skip_gate_weight_dma is DIAGNOSTIC. The gate weight has the SAME strided access pattern as the up
    weight (partition stride 36864 for 18432 elements, since gate and up are fused along dim 1), but
    it is normally loaded up front and never fails. Deferring the gate instead of the up weight
    therefore separates "any strided weight DMA issued inside the dynamic loop fails" from
    "something specific to the up weight fails".

    When LNC=2, the loaded input_tensors are sharded on I dimension (tile-based sharding).
    This ensures gate_up and down projections use the same I-sharding strategy.
    For down_bias, we broadcast to [tile_T, H]. When LNC=2, the first half of H is full
    of bias and second half of H is full of zeros on NC0; NC1 is the inverse.

    Args:
        input_tensors (AllExpertMXInputTensors): Tensor parameters.
        kernel_cfg (AllExpertMXKernelConfig): Scalar parameters.
        dims (AllExpertMXDimensions): Dimension parameters.
        expert_idx (int): Expert index to load.

    Returns:
        ExpertWeightsSBUF: Expert weights, scales, and biases in SBUF.
    """

    is_software_quant = kernel_cfg.is_static_quant or kernel_cfg.is_row_quant

    # Load gate projection with tile-based I sharding
    gate_weight_sb, gate_weight_scale_sb, gate_bias_sb = load_gate_up_weight_scale_bias(
        weight=input_tensors.gate_up_weights,
        scale=input_tensors.gate_up_weights_scale,
        bias=input_tensors.gate_up_weights_bias,
        expert_idx=expert_idx,
        gate_or_up_idx=GATE_FUSED_IDX,
        H=dims.H,
        n_I512_tiles_local=dims.n_I512_tiles_local,
        I_local=dims.I_local,
        I_offset=dims.I_offset,
        I_local_padded=dims.I_local_padded,
        skip_scale_load=is_software_quant,
        skip_weight_dma=skip_gate_weight_dma,
    )

    # Load up projection with tile-based I sharding
    up_weight_sb, up_weight_scale_sb, up_bias_sb = load_gate_up_weight_scale_bias(
        weight=input_tensors.gate_up_weights,
        scale=input_tensors.gate_up_weights_scale,
        bias=input_tensors.gate_up_weights_bias,
        expert_idx=expert_idx,
        gate_or_up_idx=UP_FUSED_IDX,
        H=dims.H,
        n_I512_tiles_local=dims.n_I512_tiles_local,
        I_local=dims.I_local,
        I_offset=dims.I_offset,
        I_local_padded=dims.I_local_padded,
        skip_scale_load=is_software_quant,
        skip_weight_dma=skip_up_weight_dma,
    )

    # Load down projection, broadcast down projection bias
    # Pass pre-computed tile_start to ensure alignment with gate_up projection
    down_weight_sb, down_weight_scale_sb, down_bias_sb = load_broadcast_down_weight_scale_bias(
        weight=input_tensors.down_weights,
        scale=input_tensors.down_weights_scale,
        bias=input_tensors.down_weights_bias,
        expert_idx=expert_idx,
        H=dims.H,
        tile_I=nl.tile_size.pmax,
        n_I512_tiles=dims.n_I512_tiles_local,
        tile_offset=dims.tile_start,
        tile_T=dims.tile_T,
        activation_compute_dtype=kernel_cfg.activation_compute_dtype,
        use_PE_bias_broadcast=True,
        sharding_strategy=dims.sharding_strategy,
        skip_scale_load=is_software_quant,
        skip_weight_dma=skip_down_weight_dma,
    )

    # ROW_MX: compute dequant scales per expert
    gate_dequant_scale_sb = None
    up_dequant_scale_sb = None
    down_dequant_scale_sb = None
    if kernel_cfg.is_row_quant:
        # ROW_MX: load per-row weight dequant scales per expert
        # Reuse gate_dequant_scale_sb/up_dequant_scale_sb for weight scales (dispatch on shape downstream)
        pmax = nl.tile_size.pmax

        # gate/up weight scales from [E_L, 2, n_I512*4]
        gate_up_scale_cols = input_tensors.gate_up_weights_scale.shape[2]
        gate_dequant_scale_sb = nl.ndarray((pmax, gate_up_scale_cols), dtype=nl.float32, buffer=nl.sbuf)
        up_dequant_scale_sb = nl.ndarray((pmax, gate_up_scale_cols), dtype=nl.float32, buffer=nl.sbuf)

        # Load gate/up weight dequant scales with partition-dim broadcast
        gate_up_w_view = input_tensors.gate_up_weights_scale.select(dim=0, index=expert_idx)
        nisa.dma_copy(
            dst=gate_dequant_scale_sb,
            src=gate_up_w_view.slice(dim=0, start=0, end=1).broadcast(dim=0, size=pmax),
            name=dma_name(f"row_mx_gate_dequant_scale_e{expert_idx}"),
        )
        nisa.dma_copy(
            dst=up_dequant_scale_sb,
            src=gate_up_w_view.slice(dim=0, start=1, end=2).broadcast(dim=0, size=pmax),
            name=dma_name(f"row_mx_up_dequant_scale_e{expert_idx}"),
        )

        # Load down weight scale with partition-dim broadcast from [E_L, H//_pmax]
        down_scale_cols = input_tensors.down_weights_scale.shape[1]
        down_dequant_scale_sb = nl.ndarray((dims.tile_T, down_scale_cols), dtype=nl.float32, buffer=nl.sbuf)
        down_w_view = (
            input_tensors.down_weights_scale.select(dim=0, index=expert_idx)  # [down_scale_cols]
            .reshape_dim(dim=0, shape=(1, down_scale_cols))  # [1, down_scale_cols]
            .broadcast(dim=0, size=dims.tile_T)  # [tile_T, down_scale_cols]
        )
        nisa.dma_copy(
            dst=down_dequant_scale_sb, src=down_w_view, name=dma_name(f"row_mx_down_dequant_scale_e{expert_idx}")
        )

    return ExpertWeightsSBUF(
        gate_weight_sb=gate_weight_sb,
        up_weight_sb=up_weight_sb,
        down_weight_sb=down_weight_sb,
        gate_weight_scale_sb=gate_weight_scale_sb,
        up_weight_scale_sb=up_weight_scale_sb,
        down_weight_scale_sb=down_weight_scale_sb,
        gate_bias_sb=gate_bias_sb,
        up_bias_sb=up_bias_sb,
        down_bias_sb=down_bias_sb,
        gate_dequant_scale_sb=gate_dequant_scale_sb,
        up_dequant_scale_sb=up_dequant_scale_sb,
        down_dequant_scale_sb=down_dequant_scale_sb,
    )


def _compute_expert_mlp(
    input_quant: nl.NkiTensor,
    input_scale: nl.NkiTensor,
    weights: ExpertWeightsSBUF,
    kernel_cfg: AllExpertMXKernelConfig,
    expert_affinities_masked: nl.NkiTensor,
    output_sb: nl.NkiTensor,
    output_hbm: nl.NkiTensor,
    expert_idx: int,
    is_first_expert: bool,
    is_last_expert: bool,
    sharding_strategy: MoELNCShardingStrategy = MoELNCShardingStrategy.SHARD_I,
    T_offset: int = 0,
    token_position_to_id_T: nl.NkiTensor = None,
    input_dequant_scale_sb: nl.NkiTensor = None,
    output_t_offset: int = 0,
    is_software_quant: bool = False,
    T_physical: int = None,
    down_in_scale_sb: nl.NkiTensor = None,
    name_base: str | None = None,
) -> nl.NkiTensor:
    """
    Compute expert MLP for one block of input.

    Args:
        input_quant (nl.NkiTensor): Quantized input tensor.
        input_scale (nl.NkiTensor): Input scale tensor.
        weights (ExpertWeightsSBUF): Expert weights, scales, and biases in SBUF.
        kernel_cfg (AllExpertMXKernelConfig): Kernel config parameters.
        expert_affinities_masked (nl.NkiTensor): Masked expert affinities.
        output_sb (nl.NkiTensor): Output tensor in SBUF.
        output_hbm (nl.NkiTensor): Output tensor in HBM.
        expert_idx (int): Expert index.
        is_first_expert (bool): Whether the current expert is the first expert.
        is_last_expert (bool): Whether the current expert is the last expert.
        sharding_strategy (MoELNCShardingStrategy): LNC sharding strategy.
        T_offset (int): Offset for T dimension in HBM output.
        token_position_to_id_T (nl.NkiTensor): Token position to ID mapping for blockwise DMA.
        input_dequant_scale_sb (nl.NkiTensor): Optional input dequantization scales for ROW_MX mode.
        is_software_quant (bool): When True, weight scales are 2D [128, F] dummy tiles indexed
            as [:, :slice] instead of the normal 3D [:, tile_idx, slice].
    Returns:
        output_sb: Output tensor in SBUF.
    """

    is_row_quant = kernel_cfg.is_row_quant
    is_static_mx = kernel_cfg.is_static_quant

    # Per-call op-name scope. In the DLoC/blockwise path this is invoked once per block, with all
    # blocks sharing the same expert_idx, so keying per-call names on e{expert_idx} alone collides
    # across blocks. Callers thread a block-unique tag via name_base (e.g. "e{expert_idx}_b{idx}");
    # when None (once-per-expert path) fall back to f"e{expert_idx}" to preserve the original names.
    _op_ns = name_base if name_base is not None else f"e{expert_idx}"

    # Step 1: Compute gate/up projection, projection clamping, activation function, and QMX
    act_quant_sb, act_scale_sb = gate_up_projection_mx(
        input_quant_sb=input_quant,
        input_scale_sb=input_scale,
        gate_weight_sb=weights.gate_weight_sb,
        up_weight_sb=weights.up_weight_sb,
        gate_weight_scale_sb=weights.gate_weight_scale_sb,
        up_weight_scale_sb=weights.up_weight_scale_sb,
        gate_bias_sb=weights.gate_bias_sb,
        up_bias_sb=weights.up_bias_sb,
        gate_clamp_upper_limit=kernel_cfg.gate_clamp_upper_limit,
        gate_clamp_lower_limit=kernel_cfg.gate_clamp_lower_limit,
        up_clamp_upper_limit=kernel_cfg.up_clamp_upper_limit,
        up_clamp_lower_limit=kernel_cfg.up_clamp_lower_limit,
        hidden_act_fn=kernel_cfg.hidden_act_fn,
        activation_compute_dtype=kernel_cfg.activation_compute_dtype,
        gate_dequant_scale=weights.gate_dequant_scale_sb,
        up_dequant_scale=weights.up_dequant_scale_sb,
        input_dequant_scale=input_dequant_scale_sb if is_row_quant else None,
        is_software_quant=is_software_quant,
        name_base=_op_ns,
    )

    # Step 2 (ROW_MX only): row-quantize intermediate gate*up output for down projection
    if is_row_quant:
        # act_quant_sb is bf16 [TILE_I, n_I512_tiles, T, I_4] for ROW_MX
        TILE_I = act_quant_sb.shape[0]
        n_I512_tiles = act_quant_sb.shape[1]
        T_act = act_quant_sb.shape[2]
        I_4 = act_quant_sb.shape[3]

        # Permute [TILE_I, n_I512, T, I_4] → [TILE_I, T, n_I512 * I_4] for per-token quantization
        act_permuted = nl.ndarray((TILE_I, T_act, n_I512_tiles * I_4), dtype=act_quant_sb.dtype, buffer=nl.sbuf)
        for i_tile in nl.affine_range(n_I512_tiles):
            for i_q in nl.affine_range(I_4):
                col = i_tile * I_4 + i_q
                if col % 2 == 0:
                    nisa.activation(
                        dst=act_permuted[:, :T_act, col],
                        data=act_quant_sb[:, i_tile, :T_act, i_q],
                        op=nl.copy,
                        name=inst_name(f"row_mx_act_permute_act_{_op_ns}_i{i_tile}_q{i_q}"),
                    )
                else:
                    nisa.tensor_copy(
                        dst=act_permuted[:, :T_act, col],
                        src=act_quant_sb[:, i_tile, :T_act, i_q],
                        engine=nisa.vector_engine,
                        name=inst_name(f"row_mx_act_permute_copy_{_op_ns}_i{i_tile}_q{i_q}"),
                    )

        quantized_inter, inter_dequant_scale = row_quantization(
            act_permuted,
            output_dtype=nl.float8_e4m3fn,
        )
        # inter_dequant_scale: [TILE_I, T, 1]

        # Swizzle fp8 back to [TILE_I, n_I512, T, I_4] layout, then reinterpret as fp8_x4
        swizzled_fp8 = nl.ndarray((TILE_I, n_I512_tiles, T_act, I_4), dtype=nl.float8_e4m3fn, buffer=nl.sbuf)
        for i_tile in nl.affine_range(n_I512_tiles):
            for i_q in nl.affine_range(I_4):
                col = i_tile * I_4 + i_q
                if col % 2 == 0:
                    nisa.activation(
                        dst=swizzled_fp8[:, i_tile, :T_act, i_q],
                        data=quantized_inter[:, :T_act, col],
                        op=nl.copy,
                        name=inst_name(f"row_mx_swizzle_act_{_op_ns}_i{i_tile}_q{i_q}"),
                    )
                else:
                    nisa.tensor_copy(
                        dst=swizzled_fp8[:, i_tile, :T_act, i_q],
                        src=quantized_inter[:, :T_act, col],
                        engine=nisa.vector_engine,
                        name=inst_name(f"row_mx_swizzle_copy_{_op_ns}_i{i_tile}_q{i_q}"),
                    )

        # Flatten to 2D, view as uint32 (packs 4 fp8 → 1 uint32), then view as fp8_x4
        total_fp8 = n_I512_tiles * T_act * I_4
        total_x4 = n_I512_tiles * T_act
        swizzled_flat = swizzled_fp8.reshape((TILE_I, total_fp8))
        temp_quant = nl.ndarray((TILE_I, total_x4), dtype=nl.float8_e4m3fn_x4, buffer=nl.sbuf)
        nisa.tensor_copy(
            dst=temp_quant.view(nl.uint32),
            src=swizzled_flat.view(nl.uint32),
            engine=nisa.vector_engine,
            name=inst_name(f"row_mx_quant_x4_copy_{_op_ns}"),
        )
        act_quant_sb = temp_quant.reshape((TILE_I, n_I512_tiles, T_act))

        # SW quant: reuse the hoisted 2D dummy scale [128, F] instead of per-tile 3D scale
        act_scale_sb = weights.dummy_scale_tile_sb

    # Step 2 (STATIC_MX only): static-quantize intermediate with down_in_scale before down projection
    elif is_static_mx:
        # act_quant_sb is bf16 [TILE_I, n_I512_tiles, T, I_4] from gate_up_projection_mx
        TILE_I = act_quant_sb.shape[0]
        n_I512_tiles = act_quant_sb.shape[1]
        T_act = act_quant_sb.shape[2]
        I_4 = act_quant_sb.shape[3]

        # Flatten and apply static_quantization (divides by down_in_scale, clips to FP8 range)
        total_free = n_I512_tiles * T_act * I_4
        act_flat = act_quant_sb.reshape((TILE_I, total_free))
        quantized_flat, _ = static_quantization(act_flat, down_in_scale_sb)

        # Cast bf16 to fp8, then reinterpret as fp8_x4
        quantized_fp8 = nl.ndarray(quantized_flat.shape, dtype=nl.float8_e4m3fn, buffer=nl.sbuf)
        nisa.tensor_copy(dst=quantized_fp8, src=quantized_flat, name=inst_name(f"static_mx_inter_fp8_copy_{_op_ns}"))
        total_x4 = n_I512_tiles * T_act
        temp_quant = nl.ndarray((TILE_I, total_x4), dtype=nl.float8_e4m3fn_x4, buffer=nl.sbuf)
        nisa.tensor_copy(
            dst=temp_quant.view(nl.uint32),
            src=quantized_fp8.view(nl.uint32),
            engine=nisa.vector_engine,
            name=inst_name(f"static_mx_inter_x4_copy_{_op_ns}"),
        )
        act_quant_sb = temp_quant.reshape((TILE_I, n_I512_tiles, T_act))

        # Dummy 127 MX scales
        act_scale_sb = weights.dummy_scale_tile_sb

    # Step 3: Compute down projection, expert affinity scaling, expert add, LNC reduction, and SB->HBM spill
    down_projection_mx(
        act_sb=act_quant_sb[...],
        act_scale_sb=act_scale_sb[...],
        weight_sb=weights.down_weight_sb,
        weight_scale_sb=weights.down_weight_scale_sb,
        bias_sb=weights.down_bias_sb,
        expert_affinities_masked_sb=expert_affinities_masked,
        expert_idx=expert_idx,
        out_sb=output_sb,
        out_hbm=output_hbm,
        expert_affinities_scaling_mode=kernel_cfg.expert_affinities_scaling_mode,
        activation_compute_dtype=kernel_cfg.activation_compute_dtype,
        is_first_expert=is_first_expert,
        is_last_expert=is_last_expert,
        sharding_strategy=sharding_strategy,
        T_offset=T_offset,
        token_position_to_id_T=token_position_to_id_T,
        down_dequant_scale=weights.down_dequant_scale_sb,
        down_input_dequant_scale=inter_dequant_scale if is_row_quant else None,
        output_t_offset=output_t_offset,
        is_software_quant=is_software_quant,
        T_physical=T_physical,
        name_base=_op_ns,
    )

    return output_sb


def _compute_block(
    input_tensors,
    kernel_cfg,
    dims,
    dynamism_cfg,
    output_local,
    weights,
    routed_token_indices,
    arange_4H,
    expert_idx,
    block_idx,
    is_dynamic_block,
    output_indices_hbm=None,
    is_first_expert=None,
    is_last_expert=None,
    precomputed_pos=None,
    ovf_static_gather=None,
    after_gathers=None,
    pre_aff=None,
):
    """
    Compute expert MLP for a single block of tokens.

    Builds block index mapping, loads and quantizes hidden states, loads expert affinities, and computes the expert MLP.

    Args:
        input_tensors (AllExpertMXInputTensors): Tensor parameters.
        kernel_cfg (AllExpertMXKernelConfig): Scalar parameters.
        dims (AllExpertMXDimensions): Dimension parameters.
        dynamism_cfg (AllExpertMXDynamismConfig): Dynamism parameters.
        weights (ExpertWeightsSBUF): Expert weights, scales, and biases in SBUF.
        routed_token_indices (nl.NkiTensor): Token indices from nonzero_with_count.
            - Static blocks: [pmax, T+1] in SBUF, with count in final element
            - Dynamic blocks: [n_dynamic_blocks, block_size] in HBM
        arange_4H (nl.NkiTensor): [1, 4], Arange vector for 4_H broadcast.
        expert_idx (int): Index of the current expert.
        block_idx: Block index. Static: int literal. Dynamic: [1, 1] SBUF tensor.
        is_dynamic_block (bool): Whether this is a dynamic block (affects indexing pattern).
        is_first_expert (Optional[bool]): Whether it is the first expert, affect accumulation behaviour,
            computed by is_first_expert=(expert_idx == 0) if not specified
        is_last_expert (Optional[bool]): Whether it is the last expert, affect accumulation behaviour,
            computed by is_last_expert=(expert_idx == dims.E_L - 1) if not specified
        precomputed_pos (Optional[tuple]): (token_position_to_id_4_H_T_sb, token_position_to_id_T_sb)
            already built by _get_block_token_position_to_id; skips building them here.
        ovf_static_gather (Optional[tuple]): (packed_tile_sb, gather_indices_T_sb) for the prequant hidden
            gather (MOE_OVF_PREFETCH static block).
        after_gathers (Optional[callable]): traced right after the block's hidden and affinity gathers
            (MOE_OVF_PREFETCH dynamic block: issues the static block's prefetch gather).
        pre_aff (Optional[nl.NkiTensor]): [blk_tile_T, blk_n_T_tiles, 1], the block's expert affinities, already
            gathered before the overflow loop (MOE_STATIC_PRE=aff static block); skips the affinity gather here.

    Returns:
        None. Results are accumulated into input_tensors.output via _compute_expert_mlp.
    """
    if is_first_expert == None:
        is_first_expert = expert_idx == 0
    if is_last_expert == None:
        is_last_expert = expert_idx == dims.E_L - 1

    # Per-block DMA-name discriminator. block_idx is a runtime tensor for dynamic blocks (the loop
    # body is traced once per expert), so use a constant "dyn" tag there; static blocks carry their
    # compile-time int index. Combined with expert_idx this stays unique across the per-expert /
    # per-block DLoC iterations inside one layer scope.
    _block_tag = f"e{expert_idx}_bdyn" if is_dynamic_block else f"e{expert_idx}_b{block_idx}"

    if dynamism_cfg.all_to_all_v_strategy == MoEAllToAllVStrategy.DISABLED:
        # Build token_position_to_id vectors for load/spill for this block
        if precomputed_pos is not None:
            token_position_to_id_4_H_T_sb, token_position_to_id_T_sb = precomputed_pos
        else:
            token_position_to_id_4_H_T_sb, token_position_to_id_T_sb = _get_block_token_position_to_id(
                dynamism_cfg=dynamism_cfg,
                routed_token_indices=routed_token_indices,
                arange_4H=arange_4H,
                block_idx=block_idx,
                is_dynamic_block=is_dynamic_block,
                name_tag=_block_tag,
                skip_4h=(
                    (_os.environ.get("VLLM_NEURON_MEGA_MOE_NO_DEAD_4H") == "1" or zht_layer_on())
                    and _dtype_size(input_tensors.hidden_input.dtype) == 1
                ),
            )

        # Load hidden states for this block. A 1-byte (fp8) hidden_input means the input is ALREADY
        # MX-quantized with the scale packed alongside it as [T, H_pack] (prequant DLoC path):
        # gather+transpose the packed fp8 rows and skip quantize_mx. A 2-byte (bf16) hidden_input
        # is unquantized: gather bf16 and quantize per block. The prequant adapter uses the per-row
        # (non-4_H-broadcast) index vector.
        if _dtype_size(input_tensors.hidden_input.dtype) == 1:
            input_quant_sb, input_scale_sb = _layout_adapter_prequant_mx_hbm(
                input_tensors=input_tensors,
                dims=dims,
                dynamism_cfg=dynamism_cfg,
                input_indices_T_sb=token_position_to_id_T_sb,
                name_tag=_block_tag,
                packed_tile_sb=ovf_static_gather[0] if ovf_static_gather is not None else None,
                gather_indices_T_sb=ovf_static_gather[1] if ovf_static_gather is not None else None,
            )
        else:
            # Load + quantize hidden states for this block
            input_quant_sb, input_scale_sb = _layout_adapter_qmx_hbm(
                input=input_tensors.hidden_input,
                dims=dims,
                dynamism_cfg=dynamism_cfg,
                input_indices_T_sb=token_position_to_id_4_H_T_sb,
                name_tag=_block_tag,
            )

        # Load expert affinities for this block (MOE_STATIC_PRE=aff: already gathered before the overflow loop)
        expert_affinities_masked_sb = (
            pre_aff
            if pre_aff is not None
            else _load_block_expert_affinities(
                input_tensors=input_tensors,
                dims=dims,
                dynamism_cfg=dynamism_cfg,
                token_position_to_id_T_sb=token_position_to_id_T_sb,
                expert_idx=expert_idx,
                name_tag=_block_tag,
            )
        )
        if after_gathers is not None:
            after_gathers()

    else:
        # Build token_position_to_id vector for load for this block
        token_position_to_id_T_sb = _get_block_token_position_to_id_a2av(
            dynamism_cfg=dynamism_cfg,
            routed_token_indices=routed_token_indices,
            block_idx=block_idx,
            is_dynamic_block=is_dynamic_block,
            name_tag=_block_tag,
        )

        # Load and transpose pre-quantized hidden states for this block
        input_quant_sb, input_scale_sb, expert_affinities_masked_sb = _layout_adapter_a2av_hbm(
            input_tensors=input_tensors,
            kernel_cfg=kernel_cfg,
            dims=dims,
            dynamism_cfg=dynamism_cfg,
            input_indices_T_sb=token_position_to_id_T_sb,
            expert_idx=expert_idx,
            name_tag=_block_tag,
        )

        # Load output indices when output layout must be packed
        if dynamism_cfg.all_to_all_v_strategy == MoEAllToAllVStrategy.PACK_OUTPUT_ROWS:
            spill_indices_sb = nl.ndarray(
                (dynamism_cfg.blk_tile_T, dynamism_cfg.blk_n_T_tiles), dtype=nl.int32, buffer=nl.sbuf
            )
            # Initialize to -1 so that unrouted tokens get skipped when spilling expert MLP output
            nisa.memset(spill_indices_sb, -1, name=inst_name(f"block_spill_indices_memset_{_block_tag}"))
            for tile_T_idx in range(dynamism_cfg.blk_n_T_tiles):
                nisa.dma_copy(
                    src=output_indices_hbm.ap(
                        pattern=[[1, dynamism_cfg.blk_tile_T], [1, 1]],
                        offset=0,
                        vector_offset=token_position_to_id_T_sb.ap(
                            pattern=[[dynamism_cfg.blk_n_T_tiles, dynamism_cfg.blk_tile_T], [1, 1]],
                            offset=tile_T_idx,
                        ),
                        indirect_dim=0,
                    ),
                    dst=spill_indices_sb[:, tile_T_idx : tile_T_idx + 1],
                    # When a token is not routed to a given expert, vector_offset[token] = -1 and we skip DMA
                    oob_mode=nisa.oob_mode.skip,
                    dge_mode=nisa.dge_mode.swdge,
                    name=dma_name(f"block_spill_indices_load_{_block_tag}_t{tile_T_idx}"),
                )
            token_position_to_id_T_sb = spill_indices_sb

    # Allocate SBUF result buffer for MLP(block)
    H_pad = 0 if dynamism_cfg.all_to_all_v_strategy == MoEAllToAllVStrategy.DISABLED else BF16_PER_INT32
    output_shape = (dynamism_cfg.blk_tile_T, dynamism_cfg.blk_n_T_tiles, dims.H + H_pad)
    output_sb = nl.ndarray(output_shape, dtype=kernel_cfg.activation_compute_dtype, buffer=nl.sbuf)
    # Zero output buffer to prevent uninitialized SBUF memory from leaking to HBM
    # for unrouted token positions via the indirect DMA scatter (oob_mode.skip does
    # not fully suppress writes when the source is a sub-tensor view).
    nisa.memset(output_sb, 0, engine=nisa.vector_engine, name=inst_name(f"block_output_memset_{_block_tag}"))

    # Compute expert MLP for this block
    _compute_expert_mlp(
        input_quant=input_quant_sb,
        input_scale=input_scale_sb,
        weights=weights,
        kernel_cfg=kernel_cfg,
        expert_affinities_masked=expert_affinities_masked_sb,
        output_sb=output_sb,
        output_hbm=input_tensors.output if (not kernel_cfg.output_in_sbuf) else None,
        expert_idx=expert_idx,
        is_first_expert=is_first_expert,
        is_last_expert=is_last_expert,
        sharding_strategy=dims.sharding_strategy,
        token_position_to_id_T=token_position_to_id_T_sb,
        name_base=_block_tag,
    )


def _static_mx_needs_shard_t(
    T: int, H: int, E_L: int, I: int, weight_dtype: "nki.dtype", input_dtype: "nki.dtype"
) -> bool:
    """Check if STATIC_MX all-expert bf16 input exceeds SBUF capacity with SHARD_I.

    STATIC_MX keeps bf16 input in SBUF for per-expert quantization. When T is large,
    the bf16 footprint (input + swizzled copy) may exceed SBUF capacity alongside
    weights and output. Returns True if SHARD_T is needed to halve T_local.

    Args:
        T: Total number of tokens (padded to multiple of 4).
        H: Hidden dimension size.
        E_L: Number of local experts.
        I: Intermediate dimension size.
        weight_dtype: Expert weight dtype (e.g., nl.float8_e4m3fn_x4).
        input_dtype: Input/activation dtype (e.g., nl.bfloat16).

    Returns:
        True if the estimated SBUF footprint exceeds capacity and SHARD_T is needed.
    """
    pmax = nl.tile_size.pmax
    H_free = H // pmax
    input_bytes = _dtype_size(input_dtype)
    # STATIC_MX requires trn3 (MX matmul engine), so use trn3 capacity
    sbuf_capacity = _SBUF_USABLE_PER_PARTITION["trn3"]

    # Weight footprint (same as _get_tile_size)
    n_I512 = div_ceil(I, 512)
    n_I512_local = div_ceil(n_I512, 2)  # LNC-2 sharding
    weight_bytes = _dtype_size(weight_dtype)
    weight_per_part = n_I512_local * H * weight_bytes + n_I512_local * H

    # bf16 input + swizzled copy (both live simultaneously during static_quantization)
    _NUM_CONCURRENT_INPUT_BUFFERS = 2
    input_per_part = T * H_free * input_bytes * _NUM_CONCURRENT_INPUT_BUFFERS

    # Affinities (float32) + output accumulator
    n_T128 = div_ceil(T, pmax)
    affinities_per_part = n_T128 * E_L * _dtype_size(nl.float32)
    output_per_part = n_T128 * H * input_bytes

    total_required_mem = weight_per_part + input_per_part + affinities_per_part + output_per_part
    return total_required_mem > sbuf_capacity
