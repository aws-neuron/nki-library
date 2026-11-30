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

"""PyTorch reference implementation of the blockwise MoE MXFP8 backward kernel."""

from typing import Optional

import torch

from ...moe.bwd.blockwise_mm_backward_torch import blockwise_mm_bwd_torch_ref
from ...moe.bwd.moe_bwd_parameters import (
    AffinityOption,
    SkipMode,
)
from ...mxfp_utils.mxfp8_utils._dyn_blocks import BlockSharding
from ...mxfp_utils.mxfp8_utils.common_dataclasses import TensorOrientation
from ..fwd.blockwise_mm_forward_mxfp8_torch import _mask_skipped_routed_slots, _merge_expert_rows
from .config import MXFP8MOEBwdConfig


def blockwise_mm_bwd_mxfp8_torch_ref(
    hidden_states: torch.Tensor,
    expert_affinities_masked: torch.Tensor,
    gate_up_proj_weight: torch.Tensor,
    down_proj_weight: torch.Tensor,
    token_position_to_id: torch.Tensor,
    block_to_expert: torch.Tensor,
    output_hidden_states_grad: torch.Tensor,
    block_size: int = 4096,
    gate_up_proj_act_checkpoint_T: torch.Tensor = None,
    gate_act_checkpoint_T: torch.Tensor = None,
    intermediate_checkpoint_T: torch.Tensor = None,
    scaled_intermediate_checkpoint_T: torch.Tensor = None,
    down_proj_act_checkpoint=None,
    config: Optional[MXFP8MOEBwdConfig] = None,
    gate_up_weight_scales=None,
    down_weight_scales=None,
    num_valid_tokens=None,
    token_offset=None,
    down_proj_bias: torch.Tensor = None,
    hidden_states_grad_out=None,
    expert_affinities_masked_grad_out=None,
    gate_up_proj_weight_grad_out=None,
    down_proj_weight_grad_out=None,
    gate_and_up_proj_bias_grad_out=None,
    down_proj_bias_grad_out=None,
) -> dict:
    """PyTorch reference for ``blockwise_mm_bwd_mxfp8``.

    Thin wrapper around the BF16 MoE backward golden (``blockwise_mm_bwd_torch_ref``) with
    fixed configuration: AFFINITY_ON_I, skip_token=True.
    The math is identical — only quantization-aware arguments differ.
    The parameter set matches the kernel entry exactly; only ``config``'s
    ``activation_type`` / ``clamp_limits`` / ``bias`` / ``accumulate_hidden_states_grad`` /
    ``execution_mode`` / ``num_static_block`` fields, the ``gate_up_weight_td`` /
    ``down_weight_td`` orientations, and the tensor inputs affect the result. The
    remaining hardware/quantization knobs do not change the reference math.

    ``down_proj_bias`` adds dY . b[expert] to each routed token's affinity gradient:
    the forward scales x @ W_down + b by the affinity (AFFINITY_ON_I).

    The ``*_grad_out`` buffers are the kernel's caller-owned (zeroed) outputs; the
    reference computes the gradients from scratch and ignores them.

    With an [E] token_offset (E > 1) each expert runs over its window, as the kernel
    does: hidden_states_grad sums the experts' rows (each row's owner), the other
    gradients are stacked per expert (expert_affinities_masked_grad [E, T, 1], zero on
    the rows an expert does not own).
    """
    if token_offset is not None and token_offset.reshape(-1).shape[0] > 1:
        expert_results = [
            blockwise_mm_bwd_mxfp8_torch_ref(
                hidden_states=hidden_states,
                expert_affinities_masked=expert_affinities_masked[expert_idx],
                gate_up_proj_weight=gate_up_proj_weight[expert_idx : expert_idx + 1],
                down_proj_weight=down_proj_weight[expert_idx : expert_idx + 1],
                token_position_to_id=token_position_to_id,
                block_to_expert=block_to_expert,
                output_hidden_states_grad=output_hidden_states_grad,
                block_size=block_size,
                gate_up_proj_act_checkpoint_T=gate_up_proj_act_checkpoint_T[expert_idx],
                config=config,
                num_valid_tokens=None
                if num_valid_tokens is None
                else num_valid_tokens.reshape(-1)[expert_idx : expert_idx + 1],
                token_offset=token_offset.reshape(-1)[expert_idx : expert_idx + 1],
                down_proj_bias=down_proj_bias,
            )
            for expert_idx in range(token_offset.reshape(-1).shape[0])
        ]

        def stacked(name):
            return torch.stack([expert_result[name] for expert_result in expert_results])

        # [E, T, 1] mask of the rows each packed expert owns: [token_offset[e], token_offset[e] +
        # num_valid_tokens[e]), or up to the next expert's start (T for the last) without counts.
        T = expert_affinities_masked.shape[1]
        starts = token_offset.reshape(-1).to(torch.int64)
        if num_valid_tokens is not None:
            ends = starts + num_valid_tokens.reshape(-1).to(torch.int64)
        else:
            ends = torch.cat((starts[1:], torch.tensor([T])))
        rows = torch.arange(T)
        owned_rows = ((rows >= starts[:, None]) & (rows < ends[:, None])).unsqueeze(-1)
        return {
            "hidden_states_grad": _merge_expert_rows(
                [expert_result["hidden_states_grad"] for expert_result in expert_results], expert_affinities_masked
            ),
            # Zero outside the rows each expert owns, as the kernel stores it.
            "expert_affinities_masked_grad": torch.where(
                owned_rows,
                stacked("expert_affinities_masked_grad"),
                torch.zeros((), dtype=stacked("expert_affinities_masked_grad").dtype),
            ),
            "gate_up_proj_weight_grad": stacked("gate_up_proj_weight_grad")[:, 0],
            "down_proj_weight_grad": stacked("down_proj_weight_grad")[:, 0],
        }
    if config is None:
        config = MXFP8MOEBwdConfig()
    T = hidden_states.shape[0]
    gate_up_orientation = (
        config.gate_up_weight_td.orientation if config.gate_up_weight_td is not None else TensorOrientation.F_BY_K
    )
    down_orientation = (
        config.down_weight_td.orientation if config.down_weight_td is not None else TensorOrientation.F_BY_K
    )
    if gate_up_weight_scales is None and gate_up_orientation == TensorOrientation.K_BY_F:
        gate_up_proj_weight = gate_up_proj_weight.permute(0, 3, 2, 1).contiguous()
    if down_weight_scales is None and down_orientation == TensorOrientation.K_BY_F:
        down_proj_weight = down_proj_weight.permute(0, 2, 1).contiguous()
    # The public checkpoint contract is token-major [N, 2, B, I_TP], while the
    # shared BF16 golden consumes [N, 2, I_TP, B].
    gate_up_proj_act_checkpoint_T = gate_up_proj_act_checkpoint_T.permute(0, 1, 3, 2).contiguous()
    if config.execution_mode.is_dense:
        # The kernel takes single-entry dummy routing tensors on the dense path and
        # derives every block from the contiguous token order. The shared BF16 golden
        # is routed-only, so materialize the equivalent routing here: the identity
        # token map over N*B == T positions, all blocks on expert 0.
        token_position_to_id = torch.arange(T, dtype=torch.int32)
        block_to_expert_1d = torch.zeros(T // block_size, dtype=torch.int32)
    else:
        block_to_expert_1d = block_to_expert.reshape(-1)
        if num_valid_tokens is not None:
            # Routed: the blocks the dynamic loop skips add nothing, as in the forward.
            token_position_to_id = torch.from_numpy(
                _mask_skipped_routed_slots(
                    token_position_to_id.numpy(),
                    block_size,
                    num_valid_tokens.reshape(-1)[0].item(),
                    config.num_static_block,
                    -1,
                    sharding=BlockSharding.SHARD_ON_FREE,
                )
            )
    # Dense: the dynamic block loop only changes WHICH blocks the kernel computes, not
    # the math. Padding tokens carry zero affinity, so the blocks the kernel skips
    # contribute nothing to the weight gradients, and the reference matches there.
    # Their hidden-states-grad rows are undefined on device, so the comparator comes in
    # masked to num_valid_tokens, or to the token_offset window.
    _ignored = token_offset
    del _ignored
    result = blockwise_mm_bwd_torch_ref(
        hidden_states=hidden_states,
        expert_affinities_masked=expert_affinities_masked,
        gate_up_proj_weight=gate_up_proj_weight,
        down_proj_weight=down_proj_weight,
        gate_up_proj_act_checkpoint_T=gate_up_proj_act_checkpoint_T,
        down_proj_act_checkpoint=None,
        token_position_to_id=token_position_to_id,
        block_to_expert=block_to_expert_1d,
        output_hidden_states_grad=output_hidden_states_grad,
        block_size=block_size,
        skip_dma=SkipMode(True, False),
        affinity_option=AffinityOption.AFFINITY_ON_I,
        activation_type=config.activation_type,
        clamp_limits=config.clamp_limits,
        bias=config.bias,
        is_tensor_update_accumulating=config.accumulate_hidden_states_grad,
    )
    if down_proj_bias is not None:
        E = down_proj_bias.shape[0]
        bias_dot = output_hidden_states_grad.float() @ down_proj_bias.float().T  # [T, E]
        routed = torch.zeros((T, E), dtype=torch.bool)
        block_tokens = token_position_to_id.reshape(-1, block_size).long()
        for block, expert in enumerate(block_to_expert_1d.tolist()):
            tokens = block_tokens[block]
            routed[tokens[(tokens >= 0) & (tokens < T)], expert] = True
        aff_grad = result["expert_affinities_masked_grad"]
        result["expert_affinities_masked_grad"] = (
            (aff_grad.reshape(T, E).float() + bias_dot * routed).reshape(-1, 1).to(aff_grad.dtype)
        )
    return result
