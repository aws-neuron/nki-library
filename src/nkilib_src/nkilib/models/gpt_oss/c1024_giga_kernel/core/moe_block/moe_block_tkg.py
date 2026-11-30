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

"""MoE Block kernel for token generation with RMSNorm, RouterTopK, and Expert MLPs."""

from typing import Optional

import nki
import nki.isa as nisa
import nki.language as nl

from ..moe.moe_tkg.moe_tkg import moe_tkg as _moe_tkg
from ..router_topk.router_topk import XSBLayout_tp102__0, XSBLayout_tp201__2, XSBLayout_tp2013__1
from ..router_topk.router_topk import router_topk as _router_topk
from ..subkernels.rmsnorm_mx_quantize_tkg import rmsnorm_mx_quantize_tkg as _rmsnorm_mx_quantize_tkg
from ..subkernels.rmsnorm_tkg import _rmsnorm_tkg_dloc
from ..subkernels.rmsnorm_tkg import rmsnorm_tkg as _rmsnorm_tkg
from ..utils.common_types import ActFnType, ExpertAffinityScaleMode, MoEBlockIOLayout, RouterActFnType
from ..utils.dma_names import dma_name, inst_name
from ..utils.kernel_assert import kernel_assert
from .moe_block_tkg_utils import (
    ExpertConfig,
    MoEBlockTKGDims,
    QuantizationConfig,
    _get_tile_size,
    _pmax,
    _q_width,
    get_sbuf_tensor_shape,
    parse_moe_block_config,
    validate_moe_block_inputs,
)


@nki.jit
def moe_block_tkg(
    inp: nl.NkiTensor,
    gamma: nl.NkiTensor,
    router_weights: nl.NkiTensor,
    expert_gate_up_weights: nl.NkiTensor,
    expert_down_weights: nl.NkiTensor,
    shared_expert_gate_w: Optional[nl.NkiTensor] = None,
    shared_expert_up_w: Optional[nl.NkiTensor] = None,
    shared_expert_down_w: Optional[nl.NkiTensor] = None,
    expert_gate_up_weights_scale: Optional[nl.NkiTensor] = None,
    expert_down_weights_scale: Optional[nl.NkiTensor] = None,
    router_bias: Optional[nl.NkiTensor] = None,
    expert_gate_up_bias: Optional[nl.NkiTensor] = None,
    expert_down_bias: Optional[nl.NkiTensor] = None,
    shared_expert_gate_bias: Optional[nl.NkiTensor] = None,
    shared_expert_up_bias: Optional[nl.NkiTensor] = None,
    shared_expert_down_bias: Optional[nl.NkiTensor] = None,
    eps: float = 1e-6,
    top_k: int = 1,
    router_act_fn: RouterActFnType = RouterActFnType.SIGMOID,
    router_pre_norm: bool = True,
    norm_topk_prob: bool = False,
    expert_affinities_scaling_mode: ExpertAffinityScaleMode = ExpertAffinityScaleMode.NO_SCALE,
    hidden_act_fn: ActFnType = ActFnType.SiLU,
    hidden_act_scale_factor: Optional[float] = None,
    hidden_act_bias: Optional[float] = None,
    gate_clamp_upper_limit: Optional[float] = None,
    gate_clamp_lower_limit: Optional[float] = None,
    up_clamp_upper_limit: Optional[float] = None,
    up_clamp_lower_limit: Optional[float] = None,
    router_mm_dtype=nl.bfloat16,
    hidden_actual: Optional[int] = None,
    skip_router_logits: bool = False,
    is_all_expert: bool = False,
    rank_id: Optional[nl.NkiTensor] = None,
    residual: Optional[nl.NkiTensor] = None,
    expert_gate_up_input_scale: Optional[nl.NkiTensor] = None,
    expert_down_input_scale: Optional[nl.NkiTensor] = None,
    is_all_expert_dynamic: bool = False,
    block_size: Optional[int] = None,
    inp_layout: MoEBlockIOLayout = MoEBlockIOLayout.B_S_H,
    outp_layout: MoEBlockIOLayout = MoEBlockIOLayout.B_S_H,
    prequant_input: Optional[nl.NkiTensor] = None,
    prequant_scale: Optional[nl.NkiTensor] = None,
    prequant_affinities: Optional[nl.NkiTensor] = None,
    prequant_expert_index: Optional[nl.NkiTensor] = None,
):
    """
    Unified MoE Block kernel for token generation supporting selective-expert and all-expert modes.

    Performs RMSNorm + RouterTopK + (optional) SharedExpert + ExpertMLPs on the input.
    Optimized for token generation with T <= 128 tokens in selective-expert mode, or T divisible
    by 4 for MXFP in all-expert mode. Requires LNC-2 sharding configuration.

    Dimensions:
        B: Batch size
        S: Sequence length
        T: Total number of input tokens (equivalent to B x S)
        H: Hidden dimension size of the model
        I: Intermediate dimension size of the model after tensor parallelism
        E: Number of experts
        K: Top K experts selected for each token

    Args:
        inp (nl.NkiTensor): [B, S, H] or [128, n_prgs, H//128//n_prgs, B×S] depending on inp_layout.
        gamma (nl.NkiTensor): [1, H], Normalization weights on HBM.
        router_weights (nl.NkiTensor): [H, E], Router weights on HBM.
        expert_gate_up_weights (nl.NkiTensor): [E, H, 2, I] for bf16/fp16 OR [E, 128, 2, ceil(H/512), I] for MX,
            Fused gate and up projection weights on HBM.
        expert_down_weights (nl.NkiTensor): [E, I, H] for bf16/fp16 OR [E, I_p, ceil(I/512), H] for MX,
            Down projection weights on HBM. I_p = I//4 if I <= 512 else 128.
        shared_expert_gate_w (nl.NkiTensor): [H, I], Optional gate projection weights for shared expert on HBM.
        shared_expert_up_w (nl.NkiTensor): [H, I], Optional up projection weights for shared expert on HBM.
        shared_expert_down_w (nl.NkiTensor): [I, H], Optional down projection weights for shared expert on HBM.
        expert_gate_up_weights_scale (nl.NkiTensor): [E, 16, 2, ceil(H/512), I], Optional MxFP quantization scales
            for gate and up projection weights. Required when expert_gate_up_weights dtype is MX.
        expert_down_weights_scale (nl.NkiTensor): [E, I_p/8, ceil(I/512), H], Optional MxFP quantization scales
            for down projection weights. Required when expert_down_weights dtype is MX.
        router_bias (nl.NkiTensor): [1, E], Optional bias for router computation.
        expert_gate_up_bias (nl.NkiTensor): [E, 2, I] for non-MX OR [E, I_p, 2, ceil(I/512), 4] for MX,
            Optional fused gate and up projection bias.
        expert_down_bias (nl.NkiTensor): [E, H], Optional down projection bias for expert computation.
        shared_expert_gate_bias (nl.NkiTensor): [1, I], Optional gate projection bias for shared expert. Placeholder.
        shared_expert_up_bias (nl.NkiTensor): [1, I], Optional up projection bias for shared expert. Placeholder.
        shared_expert_down_bias (nl.NkiTensor): [1, H], Optional down projection bias for shared expert. Placeholder.
        eps (float): Epsilon value used in RMSNorm.
        top_k (int): Number of top K experts selected for each token.
        router_act_fn (RouterActFnType): Activation function (softmax/sigmoid) applied on router_logits.
        router_pre_norm (bool): If True, apply softmax/sigmoid before TopK; otherwise after TopK.
        norm_topk_prob (bool): Whether to normalize top-k expert affinity values. Combined with router_pre_norm=True.
        expert_affinities_scaling_mode (ExpertAffinityScaleMode): Enum indicating whether and how to apply
            affinity scales.
        hidden_act_fn (ActFnType): Activation function for expert gate projection (SiLU, GELU, or Swish).
        hidden_act_scale_factor (float): Scaling factor (alpha) for expert activation function. Placeholder.
        hidden_act_bias (float): Scaling bias (beta) for expert activation function. Placeholder.
        gate_clamp_upper_limit (float): Upper bound to clamp expert MLP gate projection results. None to skip.
        gate_clamp_lower_limit (float): Lower bound to clamp expert MLP gate projection results. None to skip.
        up_clamp_upper_limit (float): Upper bound to clamp expert MLP up projection results. None to skip.
        up_clamp_lower_limit (float): Lower bound to clamp expert MLP up projection results. None to skip.
        router_mm_dtype: Dtype for Router matmul (nl.bfloat16, nl.float16, or nl.float32).
            Performs tensor copy cast if different from inp.dtype.
        hidden_actual (int): If specified, use this value for RMSNorm mean calculation instead of H.
            Handles padded hidden dimensions.
        skip_router_logits (bool): Whether to skip returning router logits tensor.
        is_all_expert (bool): If True, use all-expert mode (iterate over local experts).
            If False, use selective-expert mode (iterate over tokens).
        rank_id (nl.NkiTensor): [1, 1], Worker rank for expert sharding. Required when is_all_expert=True.
        residual (nl.NkiTensor): [B, S, H] or [T, H], Optional residual tensor for fused residual add.
            Only supported for MXFP in all_expert mode.
        expert_gate_up_input_scale (nl.NkiTensor, optional): [E_L, 1], Per-tensor FP8 activation dequantization
            scale for gate/up projections. Required for STATIC and STATIC_MX quantization modes.
            When provided together with expert_down_input_scale and MX weights, enables STATIC_MX mode.
        expert_down_input_scale (nl.NkiTensor, optional): [E_L, 1], Per-tensor FP8 activation dequantization
            scale for down projection. Required for STATIC and STATIC_MX quantization modes.
        is_all_expert_dynamic (bool): If True, use dynamic control flow in all-expert mode.
            Only valid when is_all_expert=True. (default: False)
        block_size (int, optional): Block size for dynamic all-expert algorithm. Required when
            is_all_expert_dynamic=True. Must evenly divide T into at least 2 blocks, and be
            divisible by 8 and less than 32, divisible by 32 and less than 128, or divisible by 128.
        inp_layout (MoEBlockIOLayout): Input tensor layout. B_S_H for standard [B, S, H],
            _128_Nprgs_Hfree_T for [128, n_prgs, H//128//n_prgs, B×S]. _128_Nprgs_Hfree_T not
            supported with MX quantization or selective expert with T > 1. Default is B_S_H.
        outp_layout (MoEBlockIOLayout): Output tensor layout. B_S_H for standard [T, H],
            _128_Nprgs_Hfree_T for [128, n_prgs, H//128//n_prgs, T]. _128_Nprgs_Hfree_T not
            supported with MX quantization. Default is B_S_H.

    Returns:
        out (nl.NkiTensor): [T, H] when outp_layout=B_S_H, or [128, n_prgs, H//128//n_prgs, T]
            when outp_layout=_128_Nprgs_Hfree_T. Output tensor of the kernel.
        router_logits (nl.NkiTensor): [T, E], Router logits. Returned when skip_router_logits is False.
        residual_out (nl.NkiTensor): [T, H], Residual output. Returned when residual is provided (all_expert mode).

    Notes:
        - H must be divisible by 128 (partition size) and by 256 (128 * n_prgs for LNC-2)
        - Selective-expert mode: T <= 128
        - All-expert mode with MXFP: T must be divisible by 4
        - All-expert mode without MXFP: T <= 128
        - Shared expert support is not yet implemented
        - hidden_act_scale_factor and hidden_act_bias are placeholders (must be None)

    Pseudocode:
        # Step 1: RMSNorm
        rmsnorm_out = rmsnorm(inp, gamma, eps)

        # Step 2: Router + TopK
        router_logits = rmsnorm_out @ router_weights + router_bias
        expert_affinities = act_fn(router_logits)  # softmax or sigmoid
        expert_index, expert_affinities = topk(expert_affinities, k=top_k)

        # Step 3: (Optional) Shared Expert MLP
        if has_shared_expert:
            shared_out = shared_expert_mlp(rmsnorm_out)

        # Step 4: Expert MLPs
        out = moe_tkg(rmsnorm_out, expert_weights, expert_index, expert_affinities)

        return out, router_logits
    """

    # Parse dimensions and validate inputs
    _T_LAYOUT = MoEBlockIOLayout._128_Nprgs_Hfree_T

    dims, quant_config, expert_config = parse_moe_block_config(
        inp,
        router_weights,
        expert_gate_up_weights,
        shared_expert_gate_w,
        top_k,
        hidden_actual,
        is_all_expert,
        expert_gate_up_weights_scale=expert_gate_up_weights_scale,
        expert_gate_up_input_scale=expert_gate_up_input_scale,
        inp_layout=inp_layout,
    )
    validate_moe_block_inputs(
        dims,
        quant_config,
        expert_config,
        shared_expert_gate_w,
        shared_expert_up_w,
        shared_expert_down_w,
        hidden_act_scale_factor,
        hidden_act_bias,
        router_mm_dtype,
        rank_id,
        residual,
    )

    # Convenience flags
    is_mxfp_all_expert = quant_config.is_moe_weight_mx and expert_config.is_all_expert
    is_dynamic = is_mxfp_all_expert and is_all_expert_dynamic

    # Transposed I/O validation
    if inp_layout == _T_LAYOUT:
        kernel_assert(not is_mxfp_all_expert, "inp_layout=_128_Nprgs_Hfree_T not supported with MX quantization")
        kernel_assert(dims.T <= 128, "inp_layout=_128_Nprgs_Hfree_T not supported with T > 128")
        kernel_assert(
            expert_config.is_all_expert or dims.T <= 1,
            "inp_layout=_128_Nprgs_Hfree_T not supported with selective expert and T > 1",
        )
    if outp_layout == _T_LAYOUT:
        kernel_assert(not is_mxfp_all_expert, "outp_layout=_128_Nprgs_Hfree_T not supported with MX quantization")
        kernel_assert(dims.T <= 128, "outp_layout=_128_Nprgs_Hfree_T not supported with T > 128")

    # Step 1: perform RMSNorm (with optional MX quantization for MXFP all-expert mode)
    # Determine tile size for T-dimension tiling
    E_L = expert_gate_up_weights.shape[0]
    I = expert_gate_up_weights.shape[-1]
    tile_T = _get_tile_size(
        dims.T,
        dims.H,
        E_L,
        I,
        quant_config.is_moe_weight_mx,
        inp.dtype,
        expert_gate_up_weights.dtype,
        is_all_expert_static_mx=quant_config.is_static_quant and expert_config.is_all_expert,
    )
    needs_tiling = tile_T < dims.T

    if not needs_tiling or not quant_config.is_moe_weight_mx:
        # No tiling needed — use original code path unchanged for zero regression
        return _moe_block_tkg_no_t_tiling(
            inp=inp,
            gamma=gamma,
            router_weights=router_weights,
            expert_gate_up_weights=expert_gate_up_weights,
            expert_down_weights=expert_down_weights,
            dims=dims,
            quant_config=quant_config,
            expert_config=expert_config,
            is_mxfp_all_expert=is_mxfp_all_expert,
            is_dynamic=is_dynamic,
            eps=eps,
            router_act_fn=router_act_fn,
            router_pre_norm=router_pre_norm,
            norm_topk_prob=norm_topk_prob,
            expert_affinities_scaling_mode=expert_affinities_scaling_mode,
            hidden_act_fn=hidden_act_fn,
            router_mm_dtype=router_mm_dtype,
            skip_router_logits=skip_router_logits,
            expert_gate_up_weights_scale=expert_gate_up_weights_scale,
            expert_down_weights_scale=expert_down_weights_scale,
            router_bias=router_bias,
            expert_gate_up_bias=expert_gate_up_bias,
            expert_down_bias=expert_down_bias,
            residual=residual,
            gate_clamp_upper_limit=gate_clamp_upper_limit,
            gate_clamp_lower_limit=gate_clamp_lower_limit,
            up_clamp_upper_limit=up_clamp_upper_limit,
            up_clamp_lower_limit=up_clamp_lower_limit,
            rank_id=rank_id,
            expert_gate_up_input_scale=expert_gate_up_input_scale,
            expert_down_input_scale=expert_down_input_scale,
            is_all_expert_dynamic=is_all_expert_dynamic,
            block_size=block_size,
            inp_layout=inp_layout,
            outp_layout=outp_layout,
            prequant_input=prequant_input,
            prequant_scale=prequant_scale,
            prequant_affinities=prequant_affinities,
            prequant_expert_index=prequant_expert_index,
        )

    # --- Tiled path: tile_T < T ---
    # Tile RMSNorm + Router (SBUF OOM), spill pre-quantized output to HBM,
    # then pass full-T HBM tensors to _moe_tkg. The all_expert_mx path accesses
    # the pre-quantized HBM data per-tile via nl.ds() slicing internally.
    num_tiles = (dims.T + tile_T - 1) // tile_T
    total_T = dims.T
    num_H512_tiles = dims.H // (_pmax * _q_width)

    # Pre-allocate full-T HBM tensors
    is_tiled_static_mx = quant_config.is_static_quant
    rmsnorm_quant_hbm = nl.ndarray((_pmax, num_H512_tiles, total_T), dtype=nl.float8_e4m3fn_x4, buffer=nl.shared_hbm)
    rmsnorm_scale_hbm = nl.ndarray((_pmax, num_H512_tiles, total_T), dtype=nl.uint8, buffer=nl.shared_hbm)
    rmsnorm_bf16_hbm = (
        nl.ndarray((total_T, dims.H), dtype=inp.dtype, buffer=nl.shared_hbm) if is_tiled_static_mx else None
    )
    affinities_dtype = nl.float16 if is_dynamic else nl.float32
    expert_affinities_hbm = nl.ndarray((total_T, dims.E), dtype=affinities_dtype, buffer=nl.shared_hbm)
    expert_index_hbm = nl.ndarray((total_T, dims.K), dtype=nl.uint32, buffer=nl.shared_hbm)

    kernel_assert(not quant_config.is_row_quant, "row_quant is not supported with T-tiling")
    input_dequant_scale_sb = None

    # Pre-allocate tile input buffer and reshape input
    inp_2d = inp.reshape((total_T, 1, dims.H))

    for tile_idx in range(num_tiles):
        t_start = tile_idx * tile_T
        cur_tile_T = min(tile_T, total_T - t_start)

        # Per-tile HBM buffer (size varies for remainder tile; NKI HBM allocs are trace-time metadata only)
        inp_tile_buf = nl.ndarray((cur_tile_T, 1, dims.H), dtype=inp.dtype, buffer=nl.shared_hbm)

        # Copy input tile to separate buffer (nl.ds() slices have stride issues in downstream)
        nisa.dma_copy(
            dst=inp_tile_buf,
            src=inp_2d[nl.ds(t_start, cur_tile_T), :, :],
            name=dma_name(f"moe_inp_tile_load_t{tile_idx}"),
        )

        # Re-parse config per tile to get correct tile_dims.T for remainder tile.
        # All other derived values (H_free, K, hidden_actual) are T-independent.
        tile_dims = parse_moe_block_config(
            inp_tile_buf,
            router_weights,
            expert_gate_up_weights,
            None,
            dims.K,
            dims.hidden_actual,
            expert_config.is_all_expert,
            expert_gate_up_weights_scale=expert_gate_up_weights_scale,
            expert_gate_up_input_scale=expert_gate_up_input_scale,
        )[0]

        # RMSNorm per tile (SBUF)
        rmsnorm_out = nl.ndarray((_pmax, cur_tile_T, tile_dims.H_free), dtype=inp.dtype, buffer=nl.sbuf)

        if is_tiled_static_mx:
            _rmsnorm_mx_quantize_tkg(
                input=inp_tile_buf,
                gamma=gamma,
                output=rmsnorm_out,
                output_quant=None,
                output_scale=None,
                residual=None,
                output_residual=None,
                eps=eps,
                hidden_actual=tile_dims.hidden_actual,
                hidden_dim_tp=True,
                gate_up_in_scale=None,
                output_input_dequant_scale=None,
                is_row_quant=False,
                is_static_mx=True,
                output_row_dequant_scale=None,
                skip_output_gather=False,
            )
            # Spill bf16 RMSNorm output [H0=pmax, cur_tile_T, H_free] to HBM [T, H]
            # This matches the access pattern the all-expert static-MX kernel uses
            # to read the input back (partition p at H-stride 1).
            nisa.dma_copy(
                dst=rmsnorm_bf16_hbm.ap(
                    pattern=[[1, _pmax], [dims.H, cur_tile_T], [_pmax, tile_dims.H_free]],
                    offset=t_start * dims.H,
                ),
                src=rmsnorm_out,
                name=dma_name(f"moe_rmsnorm_bf16_spill_t{tile_idx}"),
            )
        else:
            # fused RMSNorm + quantize, spill fp8_x4 to HBM
            quant_shape = (_pmax, num_H512_tiles, cur_tile_T)
            rmsnorm_out_quant = nl.ndarray(quant_shape, dtype=nl.float8_e4m3fn_x4, buffer=nl.sbuf)
            rmsnorm_out_scale = nl.ndarray(quant_shape, dtype=nl.uint8, buffer=nl.sbuf)

            _rmsnorm_mx_quantize_tkg(
                input=inp_tile_buf,
                gamma=gamma,
                output=rmsnorm_out,
                output_quant=rmsnorm_out_quant,
                output_scale=rmsnorm_out_scale,
                residual=None,
                output_residual=None,
                eps=eps,
                hidden_actual=tile_dims.hidden_actual,
                hidden_dim_tp=True,
                gate_up_in_scale=None,
                output_input_dequant_scale=input_dequant_scale_sb,
                is_row_quant=quant_config.is_row_quant,
                output_row_dequant_scale=input_dequant_scale_sb if quant_config.is_row_quant else None,
                skip_output_gather=True,
            )

            # Spill quantized output + scales to HBM at correct T offset
            nisa.dma_copy(
                dst=rmsnorm_quant_hbm[:, :, nl.ds(t_start, cur_tile_T)],
                src=rmsnorm_out_quant,
                name=dma_name(f"moe_rmsnorm_quant_spill_t{tile_idx}"),
            )
            nisa.dma_copy(
                dst=rmsnorm_scale_hbm[:, :, nl.ds(t_start, cur_tile_T)],
                src=rmsnorm_out_scale,
                name=dma_name(f"moe_rmsnorm_scale_spill_t{tile_idx}"),
            )

        # Router per tile
        router_in = rmsnorm_out
        if rmsnorm_out.dtype != router_mm_dtype:
            router_in = nl.ndarray((_pmax, cur_tile_T, tile_dims.H_free), dtype=router_mm_dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=router_in, src=rmsnorm_out, name=inst_name(f"moe_router_in_cast_t{tile_idx}"))

        skip_store_expert_index = expert_config.is_all_expert and not router_pre_norm
        expert_index_tile = expert_index_hbm[nl.ds(t_start, cur_tile_T), :]
        expert_affinities_tile = expert_affinities_hbm[nl.ds(t_start, cur_tile_T), :]

        _router_topk(
            x=router_in,
            w=router_weights,
            w_bias=router_bias,
            router_logits=None,
            expert_affinities=expert_affinities_tile,
            expert_index=expert_index_tile,
            act_fn=router_act_fn,
            k=tile_dims.K,
            x_hbm_layout=0,
            x_sb_layout=XSBLayout_tp201__2,
            router_pre_norm=router_pre_norm,
            norm_topk_prob=norm_topk_prob,
            use_column_tiling=True,
            return_eager_affi=False,
            use_PE_broadcast_w_bias=is_mxfp_all_expert and not is_dynamic,
            shard_on_tokens=True,
            skip_store_expert_index=skip_store_expert_index,
            skip_store_router_logits=True,
        )

    # Expert MLPs with full T
    expert_mlp_input = rmsnorm_bf16_hbm if is_tiled_static_mx else rmsnorm_quant_hbm
    expert_mlp_input_scale = None if is_tiled_static_mx else rmsnorm_scale_hbm
    result = _moe_tkg(
        hidden_input=expert_mlp_input,
        expert_gate_up_weights=expert_gate_up_weights,
        expert_down_weights=expert_down_weights,
        expert_affinities=expert_affinities_hbm,
        expert_index=expert_index_hbm,
        is_all_expert=expert_config.is_all_expert,
        rank_id=rank_id,
        expert_gate_up_bias=expert_gate_up_bias,
        expert_down_bias=expert_down_bias,
        expert_gate_up_weights_scale=expert_gate_up_weights_scale,
        expert_down_weights_scale=expert_down_weights_scale,
        hidden_input_scale=expert_mlp_input_scale,
        expert_gate_up_input_scale=expert_gate_up_input_scale,
        expert_down_input_scale=expert_down_input_scale,
        input_dequant_scale=None if is_tiled_static_mx else input_dequant_scale_sb,
        mask_unselected_experts=router_pre_norm and not norm_topk_prob,
        expert_affinities_scaling_mode=expert_affinities_scaling_mode,
        activation_fn=hidden_act_fn,
        output_dtype=inp.dtype,
        gate_clamp_upper_limit=gate_clamp_upper_limit,
        gate_clamp_lower_limit=gate_clamp_lower_limit,
        up_clamp_upper_limit=up_clamp_upper_limit,
        up_clamp_lower_limit=up_clamp_lower_limit,
        is_all_expert_dynamic=is_all_expert_dynamic,
        block_size=block_size,
    )

    return (result,)


def _moe_block_tkg_no_t_tiling(
    inp: nl.NkiTensor,
    gamma: nl.NkiTensor,
    router_weights: nl.NkiTensor,
    expert_gate_up_weights: nl.NkiTensor,
    expert_down_weights: nl.NkiTensor,
    dims: "MoEBlockTKGDims",
    quant_config: "QuantizationConfig",
    expert_config: "ExpertConfig",
    is_mxfp_all_expert: bool,
    is_dynamic: bool,
    eps: float,
    router_act_fn: RouterActFnType,
    router_pre_norm: bool,
    norm_topk_prob: bool,
    expert_affinities_scaling_mode: ExpertAffinityScaleMode,
    hidden_act_fn: ActFnType,
    router_mm_dtype,
    skip_router_logits: bool,
    expert_gate_up_weights_scale: Optional[nl.NkiTensor] = None,
    expert_down_weights_scale: Optional[nl.NkiTensor] = None,
    router_bias: Optional[nl.NkiTensor] = None,
    expert_gate_up_bias: Optional[nl.NkiTensor] = None,
    expert_down_bias: Optional[nl.NkiTensor] = None,
    residual: Optional[nl.NkiTensor] = None,
    gate_clamp_upper_limit: Optional[float] = None,
    gate_clamp_lower_limit: Optional[float] = None,
    up_clamp_upper_limit: Optional[float] = None,
    up_clamp_lower_limit: Optional[float] = None,
    rank_id: Optional[nl.NkiTensor] = None,
    expert_gate_up_input_scale: Optional[nl.NkiTensor] = None,
    expert_down_input_scale: Optional[nl.NkiTensor] = None,
    is_all_expert_dynamic: bool = False,
    block_size: Optional[int] = None,
    moe_output: Optional[nl.NkiTensor] = None,
    inp_layout: Optional[MoEBlockIOLayout] = None,
    outp_layout: Optional[MoEBlockIOLayout] = None,
    prequant_input: Optional[nl.NkiTensor] = None,
    prequant_scale: Optional[nl.NkiTensor] = None,
    prequant_affinities: Optional[nl.NkiTensor] = None,
    prequant_expert_index: Optional[nl.NkiTensor] = None,
):
    """Single-tile code path — used when no T-tiling is needed (tile_T == T)."""
    _T_LAYOUT = MoEBlockIOLayout._128_Nprgs_Hfree_T

    # Step 1: perform RMSNorm (with optional MX quantization for MXFP all-expert mode)
    rmsnorm_out = nl.ndarray((_pmax, dims.T, dims.H_free), dtype=inp.dtype, buffer=nl.sbuf)
    rmsnorm_out_quant = None
    rmsnorm_out_scale = None
    residual_out = None

    # Caller already ran RMSNorm + MX quantize (e.g. once per token before an EP AllGather,
    # instead of redundantly on every rank over the same gathered tokens). Adopt its buffers
    # and skip both here; the router still needs the bf16 normalized activations, which the
    # caller supplies via `inp` already normalized.
    _prequantized = prequant_input != None and prequant_scale != None

    input_dequant_scale_sb = None  # STATIC_MX: [_pmax, 1], ROW_MX: [_pmax, T, 1]
    if _prequantized and is_mxfp_all_expert and not is_dynamic and not quant_config.is_static_quant:
        # Pre-quantized: adopt the caller's quant/scale buffers. When the caller also supplies
        # affinities it ran the router pre-gather too, so no bf16 activations are needed here
        # at all and the RMSNorm is skipped entirely. Otherwise the router still needs them,
        # which costs a full-T bf16 RMSNorm and measurably loses (arm `pq4`, −9.39%).
        rmsnorm_out_quant = prequant_input
        rmsnorm_out_scale = prequant_scale
        if prequant_affinities == None:
            rmsnorm_out = _rmsnorm_tkg(
                input=inp,
                gamma=gamma,
                output=rmsnorm_out,
                eps=eps,
                hidden_actual=dims.hidden_actual,
                hidden_dim_tp=True,
            )
    elif is_mxfp_all_expert and not is_dynamic and not quant_config.is_static_quant:
        # MXFP all-expert mode (non-dynamic and non-STATIC_MX): use fused RMSNorm + MX/static quantization
        num_H512_tiles = dims.H // (_pmax * _q_width)
        quant_shape = (_pmax, num_H512_tiles, dims.T)
        rmsnorm_out_quant = nl.ndarray(quant_shape, dtype=nl.float8_e4m3fn_x4, buffer=nl.sbuf)
        rmsnorm_out_scale = nl.ndarray(quant_shape, dtype=nl.uint8, buffer=nl.sbuf)
        residual_out = nl.ndarray((dims.T, dims.H), dtype=inp.dtype, buffer=nl.shared_hbm) if residual != None else None

        # Allocate SBUF buffer for input dequant scale
        if quant_config.is_row_quant:
            input_dequant_scale_sb = nl.ndarray((_pmax, dims.T, 1), dtype=nl.float32, buffer=nl.sbuf)

        # Skip unquantized output gather when router_topk shards on tokens — each NC only
        # needs its own T shard of rmsnorm_out. The quantized output gather (Step 5) is still
        # needed for the MLP's SHARD_I path where each NC processes all tokens.
        _rmsnorm_mx_quantize_tkg(
            input=inp,
            gamma=gamma,
            output=rmsnorm_out,
            output_quant=rmsnorm_out_quant,
            output_scale=rmsnorm_out_scale,
            residual=residual,
            output_residual=residual_out,
            eps=eps,
            hidden_actual=dims.hidden_actual,
            hidden_dim_tp=True,
            gate_up_in_scale=None,
            output_input_dequant_scale=input_dequant_scale_sb,
            is_row_quant=quant_config.is_row_quant,
            output_row_dequant_scale=input_dequant_scale_sb if quant_config.is_row_quant else None,
            skip_output_gather=True,
        )
    elif is_mxfp_all_expert and not is_dynamic and quant_config.is_static_quant:
        # STATIC_MX all-expert: RMSNorm + optional residual only, skip pre-quantization.
        # Per-expert quantization happens inside the expert loop (_all_expert_mx_static_quant).
        # TODO: For E_L=1, can optimize by pre-quantizing here (fused RMSNorm+quantize)
        residual_out = nl.ndarray((dims.T, dims.H), dtype=inp.dtype, buffer=nl.shared_hbm) if residual != None else None
        _rmsnorm_mx_quantize_tkg(
            input=inp,
            gamma=gamma,
            output=rmsnorm_out,
            output_quant=None,
            output_scale=None,
            residual=residual,
            output_residual=residual_out,
            eps=eps,
            hidden_actual=dims.hidden_actual,
            hidden_dim_tp=True,
            gate_up_in_scale=None,
            output_input_dequant_scale=None,
            is_row_quant=False,
            is_static_mx=True,
            output_row_dequant_scale=None,
            skip_output_gather=False,
        )
    elif is_mxfp_all_expert and is_dynamic:
        # MXFP all-expert dynamic mode: use DLoC RMSNorm that produces both
        # HBM [T, H] output and on-chip transposed [H0, T, H1] (each core fills its shard)
        rmsnorm_out_hbm = nl.ndarray((dims.T, dims.H), dtype=inp.dtype, buffer=nl.shared_hbm)
        _rmsnorm_tkg_dloc(
            input_hbm=inp,
            gamma=gamma,
            output_hbm=rmsnorm_out_hbm,
            output_sb=rmsnorm_out,
            eps=eps,
            hidden_actual=dims.hidden_actual,
            sync_output=True,
        )
    else:
        # Non-MXFP or selective-expert mode: use standard RMSNorm
        if inp_layout == _T_LAYOUT:
            rmsnorm_out = _rmsnorm_tkg(
                input=inp,
                gamma=gamma,
                output=rmsnorm_out,
                eps=eps,
                hidden_actual=dims.hidden_actual,
                inp_layout=inp_layout,
            )
        else:
            rmsnorm_out = _rmsnorm_tkg(
                input=inp,
                gamma=gamma,
                output=rmsnorm_out,
                eps=eps,
                hidden_actual=dims.hidden_actual,
                hidden_dim_tp=quant_config.is_moe_weight_mx,
                single_core_forced=True
                if (not quant_config.is_moe_weight_mx and not expert_config.is_all_expert and dims.T > 1)
                else False,
            )

    _prerouted = prequant_affinities != None

    router_in = rmsnorm_out
    if not _prerouted and rmsnorm_out.dtype != router_mm_dtype:
        router_in = nl.ndarray((_pmax, dims.T, dims.H_free), dtype=router_mm_dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=router_in, src=rmsnorm_out, name=inst_name("moe_router_in_cast"))

    # Step 2: compute router & topK
    router_logits = None if skip_router_logits else nl.ndarray((dims.T, dims.E), dtype=inp.dtype, buffer=nl.shared_hbm)
    # Selective-load: expert_index in SBUF, always stored (needed for selective loading)
    # All-expert: expert_index in HBM, skip store when not router_pre_norm
    skip_store_expert_index = expert_config.is_all_expert and not router_pre_norm
    expert_index = nl.ndarray(
        get_sbuf_tensor_shape(dims.T, dims.K, is_sbuf=True),
        dtype=nl.uint32,
        buffer=nl.sbuf,
    )
    # For all-expert mode, expert_affinities goes to HBM (moe_tkg handles slicing to local experts)
    # For selective-expert mode, expert_affinities stays in SBUF
    affinities_in_sbuf = not expert_config.is_all_expert
    affinities_dtype = nl.float16 if is_dynamic else nl.float32
    expert_affinities = nl.ndarray(
        get_sbuf_tensor_shape(dims.T, dims.E, is_sbuf=affinities_in_sbuf),
        dtype=affinities_dtype,
        buffer=nl.sbuf if affinities_in_sbuf else nl.shared_hbm,
    )
    expert_affinities_eager = (
        nl.ndarray(get_sbuf_tensor_shape(dims.T, dims.K, is_sbuf=True), dtype=nl.float32, buffer=nl.sbuf)
        if not expert_config.is_all_expert
        else None
    )

    # Determine x_sb_layout based on rmsnorm output layout
    if quant_config.is_moe_weight_mx and not is_dynamic:
        router_x_sb_layout = XSBLayout_tp201__2
    elif is_dynamic or (not expert_config.is_all_expert and dims.T > 1 and inp_layout != _T_LAYOUT):
        router_x_sb_layout = XSBLayout_tp102__0
    else:
        router_x_sb_layout = XSBLayout_tp2013__1

    shard_on_tokens = dims.n_prgs > 1 and is_mxfp_all_expert and dims.T > 1
    if not expert_config.is_all_expert:
        # shard if selective_expert (non mxfp) will be used for >1 tokens
        shard_on_tokens = dims.n_prgs > 1 and dims.T > 1 and (not quant_config.is_moe_weight_mx)

    if _prerouted:
        # Router already ran pre-gather (per-token, so its result is identical); adopt it.
        expert_affinities = prequant_affinities
        if prequant_expert_index != None:
            expert_index = prequant_expert_index
    else:
        router_outputs = _router_topk(
            x=router_in,
            w=router_weights,
            w_bias=router_bias,
            router_logits=router_logits,
            expert_affinities=expert_affinities,
            expert_index=expert_index,
            act_fn=router_act_fn,
            k=dims.K,
            x_hbm_layout=0,
            x_sb_layout=router_x_sb_layout,
            router_pre_norm=router_pre_norm,
            norm_topk_prob=norm_topk_prob,
            use_column_tiling=True,
            # Only needed for selective-expert mxfp mode
            return_eager_affi=not expert_config.is_all_expert and quant_config.is_moe_weight_mx,
            use_PE_broadcast_w_bias=is_mxfp_all_expert and not is_dynamic,
            shard_on_tokens=shard_on_tokens,
            skip_store_expert_index=skip_store_expert_index,
            skip_store_router_logits=skip_router_logits,
        )
        router_logits, expert_index, expert_affinities = router_outputs[0], router_outputs[1], router_outputs[2]
        if not expert_config.is_all_expert and quant_config.is_moe_weight_mx:
            expert_affinities_eager = router_outputs[3].reshape((dims.T, dims.K))

    # Step 3: [Optional] compute shared expert
    if expert_config.has_shared_expert:
        # TODO
        pass

    # Step 4: compute expert MLPs
    expert_mlp_in_scale = (
        rmsnorm_out_scale if (is_mxfp_all_expert and not is_dynamic and not quant_config.is_static_quant) else None
    )
    # Determine if we're using shard_on_T for selective expert
    selective_expert_shard_on_T = not expert_config.is_all_expert and dims.T > 1
    if is_mxfp_all_expert and is_dynamic:
        # Dynamic all-expert: use unquantized HBM tensor; _moe_tkg handles quantization internally
        expert_mlp_in = rmsnorm_out_hbm
    elif is_mxfp_all_expert and quant_config.is_static_quant:
        # STATIC_MX all-expert: pass bf16 for per-expert quantization in the expert loop
        expert_mlp_in = rmsnorm_out
    elif is_mxfp_all_expert:
        # Regular MX all-expert: use pre-quantized SBUF output from fused rmsnorm
        expert_mlp_in = rmsnorm_out_quant
    elif quant_config.is_moe_weight_mx or selective_expert_shard_on_T:
        # MXFP selective-expert or shard_on_T mode: use full rmsnorm output
        expert_mlp_in = rmsnorm_out
    else:
        # Non-MXFP mode without shard_on_T: shard the hidden dimension
        _h_free_shard_offset = dims.prg_id * (dims.H_free // dims.n_prgs)
        expert_mlp_in = nl.ndarray((_pmax, dims.T, dims.H_free_shard), dtype=inp.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(
            dst=expert_mlp_in,
            src=rmsnorm_out[:, :, nl.ds(_h_free_shard_offset, dims.H_free_shard)],
            name=inst_name("moe_hidden_shard_copy"),
        )

    result = _moe_tkg(
        hidden_input=expert_mlp_in,
        expert_gate_up_weights=expert_gate_up_weights,
        expert_down_weights=expert_down_weights,
        expert_affinities=expert_affinities,
        expert_index=expert_index,
        is_all_expert=expert_config.is_all_expert,
        rank_id=rank_id,
        expert_gate_up_bias=expert_gate_up_bias,
        expert_down_bias=expert_down_bias,
        expert_gate_up_weights_scale=expert_gate_up_weights_scale,
        expert_down_weights_scale=expert_down_weights_scale,
        hidden_input_scale=expert_mlp_in_scale,
        expert_gate_up_input_scale=expert_gate_up_input_scale,
        expert_down_input_scale=expert_down_input_scale,
        input_dequant_scale=input_dequant_scale_sb,
        # Only mask when router_topk doesn't perform masking (router_pre_norm=True, norm_topk_prob=False).
        # Otherwise, expert_affinities are already masked by router_topk's scatter operation.
        mask_unselected_experts=router_pre_norm and not norm_topk_prob,
        expert_affinities_eager=expert_affinities_eager if not expert_config.is_all_expert else None,
        expert_affinities_scaling_mode=expert_affinities_scaling_mode,
        activation_fn=hidden_act_fn,
        output_dtype=inp.dtype,
        gate_clamp_upper_limit=gate_clamp_upper_limit,
        gate_clamp_lower_limit=gate_clamp_lower_limit,
        up_clamp_upper_limit=up_clamp_upper_limit,
        up_clamp_lower_limit=up_clamp_lower_limit,
        is_all_expert_dynamic=is_all_expert_dynamic,
        block_size=block_size,
        output_layout=outp_layout,
        output=moe_output,
    )

    # Process and return the output
    outputs = [result]
    if not skip_router_logits:
        outputs.append(router_logits)
    if residual_out != None:
        outputs.append(residual_out)
    return tuple(outputs)
