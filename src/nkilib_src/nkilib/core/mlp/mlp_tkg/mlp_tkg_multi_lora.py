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

"""Multi-LoRA for the MLP TKG (decode) kernel: each token's gate/up delta uses its own adapter."""

import nki.isa as nisa
import nki.language as nl

from ...lora.lora_parameters import LoRAParameters, LoRAProjection
from ...lora.lora_routing import _lora_per_token_delta
from ...utils.allocator import SbufManager
from ...utils.common_types import HiddenLayout, QuantizationType
from ...utils.kernel_assert import kernel_assert
from ..mlp_parameters import MLPParameters
from .mlp_tkg_constants import MLPTKGConstantsDimensionSizes


def _compute_tkg_gate_up_lora_bias(
    hidden_sb: nl.NkiTensor,
    params: MLPParameters,
    dims: MLPTKGConstantsDimensionSizes,
    sbm: SbufManager,
    lora: LoRAParameters,
) -> tuple[nl.NkiTensor | None, nl.NkiTensor]:
    """Decode gate/up LoRA bias from the kernel's normalized hidden, for one BxS tile.

    Each token t gets norm(hidden)[t] @ {gate,up}_A[a_t] @ {gate,up}_B[a_t], where norm(hidden) is the
    gate/up projection input (after the optional fused add and normalization). Under LNC each program
    holds only its H shard of that input (features [s * H / n, (s + 1) * H / n), row-blocked within the
    shard), so the shards are exchanged with one sendrecv and assembled into a full [T, H] HBM copy.

    Args:
        hidden_sb (nl.NkiTensor): This program's normalized hidden in SBUF, [H0, H1_shard, T] or
            [H0, T, H1_shard] per ``dims.hidden_layout``.
        params (MLPParameters): MLP parameters; must be non-quantized.
        dims (MLPTKGConstantsDimensionSizes): MLP TKG dimension sizes; at most 2 LNC programs.
        sbm (SbufManager): SBUF manager.
        lora (LoRAParameters): Gate/up LoRA weights with this tile's [T, 1] adapter ids; up LoRA is required.

    Returns:
        tuple[Optional[nl.NkiTensor], nl.NkiTensor]: (gate_bias_hbm, up_bias_hbm), fp32 [T, I] in HBM per
            program; gate_bias_hbm is None without gate LoRA.
    """
    if params.quant_params.quantization_type != QuantizationType.NONE:
        raise NotImplementedError(
            f"MLP LoRA is only supported with quantization_type=NONE, got {params.quant_params.quantization_type}"
        )
    kernel_assert(lora.adapter_ids != None, "MLP LoRA requires adapter_ids, got None")
    kernel_assert(lora.has("up"), "MLP LoRA requires lora_up_A")
    gate_w, up_w = lora.weights("gate"), lora.weights("up")
    H0, T, H1_shard, H = dims.H0, dims.T, dims.H1_shard, dims.H
    num_shards, shard_id = dims.num_shards, dims.shard_id
    kernel_assert(
        H1_shard * num_shards * H0 == H,
        f"MLP LoRA requires H={H} to be evenly sharded across LNC programs, got "
        f"H0={H0} * H1_shard={H1_shard} * num_shards={num_shards}",
    )
    kernel_assert(num_shards <= 2, f"MLP LoRA supports at most 2 LNC programs, got {num_shards}")
    if dims.hidden_layout == HiddenLayout.H0_H1_T:
        local = hidden_sb.reshape((H0, H1_shard, T))
        to_layout = (1, 2, 0)  # [T, H0, H1_shard] -> [H0, H1_shard, T]
    else:
        local = hidden_sb.reshape((H0, T, H1_shard))
        to_layout = (1, 0, 2)  # [T, H0, H1_shard] -> [H0, T, H1_shard]

    src_hbm = nl.ndarray((T, H), dtype=hidden_sb.dtype, buffer=nl.private_hbm)
    shard_view = src_hbm.reshape((T, num_shards, H0, H1_shard))
    nisa.dma_copy(dst=shard_view.select(dim=1, index=shard_id).permute(to_layout), src=local)
    if num_shards > 1:
        other = 1 - shard_id
        remote = sbm.alloc_stack(local.shape, dtype=local.dtype, buffer=nl.sbuf, name="lora_hidden_remote")
        nisa.sendrecv(src=local, dst=remote, send_to_rank=other, recv_from_rank=other, pipe_id=0)
        nisa.dma_copy(dst=shard_view.select(dim=1, index=other).permute(to_layout), src=remote)

    I_lora = up_w.B.shape[2]
    gate_bias_hbm = nl.ndarray((T, I_lora), dtype=nl.float32, buffer=nl.private_hbm)
    up_bias_hbm = nl.ndarray((T, I_lora), dtype=nl.float32, buffer=nl.private_hbm)
    projections = [LoRAProjection(up_w, up_bias_hbm, I_lora)]
    if lora.has("gate"):
        projections.insert(0, LoRAProjection(gate_w, gate_bias_hbm, I_lora))
    _lora_per_token_delta(
        num_tokens=T,
        source=src_hbm,
        feat_in=H,
        projections=projections,
        hidden_dtype=hidden_sb.dtype,
        adapter_ids=lora.adapter_ids,
    )
    return (gate_bias_hbm if lora.has("gate") else None), up_bias_hbm
