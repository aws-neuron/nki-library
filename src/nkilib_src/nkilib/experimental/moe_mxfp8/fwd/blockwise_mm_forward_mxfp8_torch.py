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

"""PyTorch reference implementation of the blockwise MoE MXFP8 forward kernel.

It uses a local NumPy golden for the output and the ``gate_up_proj_act_checkpoint_T`` checkpoint.
"""

from typing import Optional

import numpy as np
import torch
from scipy.special import expit

from ....core.utils.kernel_assert import kernel_assert
from ...moe.bwd.moe_bwd_parameters import ActFnType
from ...mxfp_utils.mxfp8_utils._dyn_blocks import (
    BlockSharding,
    first_block_for_offset,
    resolve_blocks,
    tail_sizes_for,
)
from ...mxfp_utils.mxfp8_utils.common_dataclasses import TensorOrientation
from .config import MXFP8MOEFwdConfig


def _silu(x: np.ndarray):
    """silu(x) = x * sigmoid(x)."""
    return x * expit(x)


def _gelu_apprx_sigmoid(x: np.ndarray):
    """Approximate GELU using sigmoid: x * sigmoid(1.702 * x)."""
    return x * (1 / (1 + np.exp(-1.702 * x)))


def _generate_fwd_golden(
    expert_affinities,
    down_proj_weights,
    token_position_to_id,
    block_to_expert,
    gate_and_up_proj_weights,
    hidden_states,
    T,
    H,
    B,
    N,
    E,
    I_TP,
    dtype,
    dma_skip,
    activation_function,
    gate_up_proj_bias,
    down_proj_bias,
    clamp_limits,
    skip_gate_proj: bool = False,
):
    output_np = np.zeros([T + 1, H]).astype(dtype)
    token_position_to_id = token_position_to_id.reshape(N, B)
    gate_up_activations_T = np.zeros([N, 2, I_TP, B]).astype(dtype)
    down_activations = np.zeros([N, B, H]).astype(dtype)

    E_local = gate_and_up_proj_weights.shape[0]
    gate_and_up_proj_weights = gate_and_up_proj_weights.reshape(E_local, H, 2 * I_TP).astype(np.float32)
    down_proj_weights = down_proj_weights.astype(np.float32)

    for b in range(N):
        local_token_position_to_id = token_position_to_id[b, :]
        if dma_skip.skip_token:
            zeros_hidden = np.zeros((1, H)).astype(dtype)
            hidden_states = np.concatenate([hidden_states, zeros_hidden], axis=0)
            zeros_exaf = np.zeros((1, E)).astype(dtype)
            expert_affinities = np.concatenate([expert_affinities, zeros_exaf], axis=0)

        local_hidden_states = hidden_states[local_token_position_to_id[:], :].astype(np.float32)
        expert_idx = block_to_expert[b]
        local_expert_affinities = expert_affinities[local_token_position_to_id, expert_idx].reshape(-1, 1).astype(dtype)

        gate_up_weights = gate_and_up_proj_weights[expert_idx]
        down_weights = down_proj_weights[expert_idx, :, :]

        gate_up_activation = np.matmul(local_hidden_states, gate_up_weights).reshape(B, 2, I_TP)
        gate_activation = gate_up_activation[:, 0, :]
        up_activation = gate_up_activation[:, 1, :]

        if gate_up_proj_bias is not None:
            gate_activation += gate_up_proj_bias[expert_idx, 0, :]
            up_activation += gate_up_proj_bias[expert_idx, 1, :]

        if (
            clamp_limits.non_linear_clamp_lower_limit is not None
            or clamp_limits.non_linear_clamp_upper_limit is not None
        ):
            np.clip(
                gate_activation,
                a_min=clamp_limits.non_linear_clamp_lower_limit,
                a_max=clamp_limits.non_linear_clamp_upper_limit,
                out=gate_activation,
            )
        if clamp_limits.linear_clamp_lower_limit is not None or clamp_limits.linear_clamp_upper_limit is not None:
            np.clip(
                up_activation,
                a_min=clamp_limits.linear_clamp_lower_limit,
                a_max=clamp_limits.linear_clamp_upper_limit,
                out=up_activation,
            )

        gate_up_activations_T[b] = gate_up_activation.transpose(1, 2, 0)

        if skip_gate_proj:
            if activation_function == ActFnType.SiLU:
                intermediate_activation = _silu(up_activation)
            elif activation_function == ActFnType.Swish:
                intermediate_activation = _gelu_apprx_sigmoid(up_activation)
            elif activation_function == ActFnType.SquaredReLU:
                intermediate_activation = np.maximum(up_activation, 0) ** 2
        else:
            if activation_function == ActFnType.SiLU:
                act_res = _silu(gate_activation)
            elif activation_function == ActFnType.Swish:
                act_res = _gelu_apprx_sigmoid(gate_activation)
            elif activation_function == ActFnType.SquaredReLU:
                act_res = np.maximum(gate_activation, 0) ** 2
            intermediate_activation = act_res * up_activation
        down_activation = np.matmul(intermediate_activation, down_weights)

        if down_proj_bias is not None:
            down_activation += down_proj_bias[expert_idx]

        down_activations[b] = down_activation
        scale = down_activation * local_expert_affinities
        output_np[local_token_position_to_id[:], :] += scale.astype(output_np.dtype)

    out_return = output_np[:T, :] if dma_skip.skip_token else output_np
    return out_return, gate_up_activations_T, down_activations


def _dynamic_checkpoint_extent(T, B, num_valid_tokens, num_static_block):
    """Return produced checkpoint blocks and any shortened final-block row count.

    The rows past the static prefix fill whole blocks, then one last block of the
    smallest tail size that holds the rest. A halvable block always shortens that
    last block; otherwise the forward shortens it only when it is unpaired. The
    shortened block's checkpoint rows past its size are not written.
    """
    N = T // B
    schedule = resolve_blocks(
        n_blocks=N,
        block_size=B,
        num_static_block=num_static_block,
        has_dynamic=True,
    )
    valid_tokens = min(max(int(num_valid_tokens), 0), T)
    dynamic_tokens = min(max(0, valid_tokens - schedule.n_static * B), schedule.n_dynamic * B)
    n_whole, rem = divmod(dynamic_tokens, B)
    produced_blocks = schedule.n_static + n_whole + (1 if rem else 0)

    shortened_rows = None
    if rem and (schedule.can_split_halves or n_whole % 2 == 0):
        selected_rows = next(size for size in tail_sizes_for(B) if rem <= size)
        if selected_rows < B:
            shortened_rows = selected_rows
    return produced_blocks, shortened_rows


def _mask_skipped_routed_slots(
    token_position_to_id, B, num_valid_tokens, num_static_block, pad_id, sharding=BlockSharding.SHARD_ON_BLOCK
):
    """``token_position_to_id`` with the slots a routed dynamic block loop skips set to ``pad_id``.

    The loop runs the slot rows below ``num_valid_tokens`` (clamped to the table), the
    last of them in the shortened block that holds them: always under SHARD_ON_FREE (the
    backward), and under SHARD_ON_BLOCK when the block halves or is unpaired.
    """
    n_slots = token_position_to_id.shape[0]
    schedule = resolve_blocks(
        n_blocks=n_slots // B, block_size=B, num_static_block=num_static_block, has_dynamic=True, sharding=sharding
    )
    valid = min(max(int(num_valid_tokens), 0), n_slots)
    dynamic = min(max(0, valid - schedule.n_static * B), schedule.n_dynamic * B)
    n_whole, rem = divmod(dynamic, B)
    end = (schedule.n_static + n_whole) * B
    if rem:
        shorten = sharding == BlockSharding.SHARD_ON_FREE or schedule.can_split_halves or n_whole % 2 == 0
        end += next(size for size in tail_sizes_for(B) if rem <= size) if shorten else B
    masked = token_position_to_id.copy()
    masked[end:] = pad_id
    return masked


def _merge_expert_rows(expert_rows: list, expert_affinities_masked: torch.Tensor) -> torch.Tensor:
    """Each row from the expert with a nonzero affinity on it, else zero, as the kernels merge them."""
    merged = torch.zeros_like(expert_rows[0])
    for rows, affinities in zip(expert_rows, expert_affinities_masked, strict=True):
        merged = torch.where(affinities != 0, rows, merged)
    return merged


def blockwise_mm_fwd_mxfp8_torch_ref(
    hidden_states: torch.Tensor,
    expert_affinities_masked: torch.Tensor,
    gate_up_proj_weight: torch.Tensor,
    down_proj_weight: torch.Tensor,
    token_position_to_id: torch.Tensor,
    block_to_expert: torch.Tensor,
    block_size: int = 4096,
    config: Optional[MXFP8MOEFwdConfig] = None,
    gate_up_weight_scales=None,
    down_weight_scales=None,
    num_valid_tokens: torch.Tensor = None,
    token_offset: torch.Tensor = None,
    gate_and_up_proj_bias: torch.Tensor = None,
    down_proj_bias: torch.Tensor = None,
) -> dict:
    """PyTorch reference for ``blockwise_mm_fwd_mxfp8``.

    The parameter list mirrors ``blockwise_mm_fwd_mxfp8`` exactly so the test
    framework's ``validate_torch_ref_signature`` passes; hardware/quantization-only
    arguments are accepted and intentionally ignored (they do not change the math).
    Only the tensor inputs (including the optional biases) + ``block_size`` and the
    ``config`` fields ``activation_type``, ``skip_dma``, ``execution_mode``, ``bias``,
    ``clamp_limits``, ``checkpoint_config``, ``num_static_block`` (with ``num_valid_tokens``
    or ``token_offset``) and the ``gate_up_weight_td`` / ``down_weight_td`` orientations
    affect the result. The pre-quantized weight scales only mark the weights as
    backward-natural (the pre-quantized test wrapper passes its original weights); the
    remaining hardware/quantization knobs on ``config`` do not change the reference math.

    Rows past ``num_valid_tokens``, or outside the ``token_offset`` window, are
    undefined on device and are not compared. Routed, ``num_valid_tokens`` counts
    ``token_position_to_id`` rows, and the skipped blocks add nothing.

    Returns:
        dict with keys matching the kernel's positional outputs (a checkpoint key
        is present only when its ``checkpoint_config`` save flag is set):
            - output_hidden_states: [T, H]
            - gate_up_proj_act_checkpoint_T: [N, 2, B, I_TP]  (when saved); [E, N, 2, B,
              I_TP] with an [E] token_offset, slots outside each window zero here and
              undefined on device
    """
    if token_offset is not None and token_offset.reshape(-1).shape[0] > 1:
        # Several experts packed back to back: each expert's window, rows merged.
        expert_results = [
            blockwise_mm_fwd_mxfp8_torch_ref(
                hidden_states,
                expert_affinities_masked[expert_idx],
                gate_up_proj_weight[expert_idx : expert_idx + 1],
                down_proj_weight[expert_idx : expert_idx + 1],
                token_position_to_id,
                block_to_expert,
                block_size,
                config,
                gate_up_weight_scales,
                down_weight_scales,
                None if num_valid_tokens is None else num_valid_tokens.reshape(-1)[expert_idx : expert_idx + 1],
                token_offset.reshape(-1)[expert_idx : expert_idx + 1],
                gate_and_up_proj_bias,
                down_proj_bias,
            )
            for expert_idx in range(token_offset.reshape(-1).shape[0])
        ]
        result = {
            "output_hidden_states": _merge_expert_rows(
                [expert_result["output_hidden_states"] for expert_result in expert_results], expert_affinities_masked
            )
        }
        if "gate_up_proj_act_checkpoint_T" in expert_results[0]:
            result["gate_up_proj_act_checkpoint_T"] = torch.stack(
                [expert_result["gate_up_proj_act_checkpoint_T"] for expert_result in expert_results]
            )
        return result
    if config is None:
        config = MXFP8MOEFwdConfig()
    # Pre-quantized scales do not change the reference math (below they only mark the
    # weights backward-natural). The dynamic loop changes which blocks run, not the math.
    _ignored = (gate_up_weight_scales, down_weight_scales)
    del _ignored

    # The only config fields that change the reference math.
    skip_dma = config.skip_dma
    clamp_limits = config.clamp_limits
    checkpoint_config = config.checkpoint_config
    single_expert_dense = config.execution_mode.is_dense
    # [E, 2, I_TP] / [E, H], or None.
    gate_up_bias = gate_and_up_proj_bias.numpy().astype(np.float32) if gate_and_up_proj_bias is not None else None
    down_bias = down_proj_bias.numpy().astype(np.float32) if down_proj_bias is not None else None
    # Same bias contract as the kernel, so a mismatch fails instead of diverging.
    for name, bias_tensor in (("gate_and_up_proj_bias", gate_and_up_proj_bias), ("down_proj_bias", down_proj_bias)):
        kernel_assert(
            (bias_tensor is not None) == config.bias,
            f"{name} must be provided exactly when config.bias=True (config.bias={config.bias})",
        )
    kernel_assert(
        not config.bias or not single_expert_dense,
        f"bias is only supported in routed MoE, got execution_mode={config.execution_mode}",
    )

    hidden_np = hidden_states.numpy()
    expert_aff_np = expert_affinities_masked.numpy()
    gate_up_w_np = gate_up_proj_weight.numpy()
    down_w_np = down_proj_weight.numpy()
    tok_pos_np = token_position_to_id.numpy()
    blk_exp_np = block_to_expert.reshape(-1).numpy()

    T = hidden_np.shape[0]
    H = hidden_np.shape[1]
    E = down_w_np.shape[0]

    # The golden consumes backward-natural weights. Orientation is the source of
    # truth for BF16 inputs, including square H == I_TP shapes where shape cannot
    # distinguish the two layouts. The pre-quantized test wrapper substitutes its
    # original fp32 backward-natural weights while retaining the non-None scales.
    gate_up_orientation = (
        config.gate_up_weight_td.orientation if config.gate_up_weight_td is not None else TensorOrientation.F_BY_K
    )
    down_orientation = (
        config.down_weight_td.orientation if config.down_weight_td is not None else TensorOrientation.F_BY_K
    )
    gate_up_already_backward_natural = (
        gate_up_weight_scales is not None or gate_up_orientation == TensorOrientation.K_BY_F
    )
    down_already_backward_natural = down_weight_scales is not None or down_orientation == TensorOrientation.K_BY_F
    if not gate_up_already_backward_natural:
        gate_up_w_np = np.ascontiguousarray(gate_up_w_np.transpose(0, 3, 2, 1))  # -> [E, H, 2, I_TP]
    I_TP = gate_up_w_np.shape[3]
    if not down_already_backward_natural:
        down_w_np = np.ascontiguousarray(down_w_np.transpose(0, 2, 1))  # -> [E, I_TP, H]
    B = block_size
    N = T // B if single_expert_dense else tok_pos_np.shape[0] // B
    expert_aff_2d = expert_aff_np.reshape(-1, E)
    dtype = hidden_np.dtype

    if single_expert_dense:
        kernel_assert(E == 1, f"a dense config.execution_mode={config.execution_mode} requires one expert, got E={E}")
        kernel_assert(
            T % B == 0,
            f"a dense config.execution_mode={config.execution_mode} requires T to be divisible by block_size, "
            f"got T={T}, block_size={B}",
        )
        kernel_assert(
            tok_pos_np.shape == (1,),
            f"config.execution_mode={config.execution_mode} expects dummy token_position_to_id [1], "
            f"got {tok_pos_np.shape}",
        )
        kernel_assert(
            blk_exp_np.shape == (1,),
            f"config.execution_mode={config.execution_mode} expects dummy block_to_expert [1, 1], "
            f"got {blk_exp_np.shape}",
        )

        hidden_f32 = hidden_np.astype(np.float32)
        gate = hidden_f32 @ gate_up_w_np[0, :, 0, :].astype(np.float32)
        up = hidden_f32 @ gate_up_w_np[0, :, 1, :].astype(np.float32)

        if clamp_limits.non_linear_clamp_upper_limit is not None:
            gate = np.minimum(gate, clamp_limits.non_linear_clamp_upper_limit)
        if clamp_limits.non_linear_clamp_lower_limit is not None:
            gate = np.maximum(gate, clamp_limits.non_linear_clamp_lower_limit)
        if clamp_limits.linear_clamp_upper_limit is not None:
            up = np.minimum(up, clamp_limits.linear_clamp_upper_limit)
        if clamp_limits.linear_clamp_lower_limit is not None:
            up = np.maximum(up, clamp_limits.linear_clamp_lower_limit)

        gate_c = gate.astype(dtype)
        up_c = up.astype(dtype)
        act = _gelu_apprx_sigmoid if config.activation_type == ActFnType.Swish else _silu
        inter = act(gate_c.astype(np.float32)) * up_c.astype(np.float32)
        scaled = (inter * expert_aff_2d[:, 0:1].astype(np.float32)).astype(dtype)
        output_np = (scaled.astype(np.float32) @ down_w_np[0].astype(np.float32)).astype(dtype)

        result = {
            "output_hidden_states": torch.from_numpy(np.ascontiguousarray(output_np)),
        }
        # Each checkpoint is emitted only when its save flag is set (matches the
        # kernel's checkpoint_config gating and the routed path below).
        if checkpoint_config.save_gate_up_proj_act:
            # Blocks the kernel skips are never written; they stay zero so the golden encodes
            # the same "not produced" region the comparator masks off.
            gate_up_activations_T = np.zeros((N, 2, B, I_TP), dtype=dtype)
            produced_blocks = N
            first_block = 0
            if num_valid_tokens is not None:
                produced_blocks, _ = _dynamic_checkpoint_extent(
                    T,
                    B,
                    num_valid_tokens.reshape(-1)[0].item(),
                    config.num_static_block,
                )
            if token_offset is not None:
                offset = int(token_offset.reshape(-1)[0].item())
                if num_valid_tokens is None:
                    produced_blocks = min(config.num_static_block, N)
                    first_block = first_block_for_offset(offset, B, N, produced_blocks)
                else:
                    # The static prefix starts at the block holding the offset; the count
                    # runs from the offset, so the extent counts from that block's first row.
                    n_static = resolve_blocks(N, B, config.num_static_block, has_dynamic=True).n_static
                    first_block = first_block_for_offset(offset, B, N, n_static)
                    produced_blocks, _ = _dynamic_checkpoint_extent(
                        T - first_block * B,
                        B,
                        offset - first_block * B + num_valid_tokens.reshape(-1)[0].item(),
                        config.num_static_block,
                    )
            for block_idx in range(first_block, first_block + produced_blocks):
                start = block_idx * B
                end = start + B
                gate_up_activations_T[block_idx, 0] = gate_c[start:end, :]
                gate_up_activations_T[block_idx, 1] = up_c[start:end, :]
            result["gate_up_proj_act_checkpoint_T"] = torch.from_numpy(np.ascontiguousarray(gate_up_activations_T))
        return result

    if num_valid_tokens is not None:
        # Routed: blocks the dynamic loop skips add nothing, so mark their slots padding.
        tok_pos_np = _mask_skipped_routed_slots(
            tok_pos_np,
            B,
            num_valid_tokens.reshape(-1)[0].item(),
            config.num_static_block,
            -1 if skip_dma.skip_token else T,
        )

    output_np, gate_up_activations_T, _down_activations = _generate_fwd_golden(
        expert_affinities=expert_aff_2d,
        down_proj_weights=down_w_np,
        token_position_to_id=tok_pos_np,
        block_to_expert=blk_exp_np,
        gate_and_up_proj_weights=gate_up_w_np,
        hidden_states=hidden_np,
        T=T,
        H=H,
        B=B,
        N=N,
        E=E,
        I_TP=I_TP,
        dtype=dtype,
        dma_skip=skip_dma,
        activation_function=config.activation_type,
        gate_up_proj_bias=gate_up_bias,
        down_proj_bias=down_bias,
        clamp_limits=clamp_limits,
    )

    # The kernel always returns [T, H]; the shared golden keeps a T+1 sentinel row
    # only when skip_token is False (it returns [T, H] pre-sliced when True), so slice
    # to [:T] here to match the kernel for both skip modes.
    result = {
        "output_hidden_states": torch.from_numpy(np.ascontiguousarray(output_np[:T])),
    }
    # The shared golden emits [N, 2, I_TP, B]; the kernel checkpoint contract is
    # token-major [N, 2, B, I_TP].
    if checkpoint_config.save_gate_up_proj_act:
        gate_up_out = gate_up_activations_T.transpose(0, 1, 3, 2)
        result["gate_up_proj_act_checkpoint_T"] = torch.from_numpy(np.ascontiguousarray(gate_up_out))

    return result
