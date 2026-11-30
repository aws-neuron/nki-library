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

"""CPU reference for the plain decode step of :func:`glm53_decode_giga_kernel`.

It runs a contiguous layer window (``enable_mtp=False``) over one latent-cache stack: attention, then the
dense MLP on layers 0-2 and the dense two-level block-FP8 MoE on the others, with the kernel's residual
contract and compact layer-axis mapping.
"""

import neuron_dtypes as ndt
import nki.language as nl
import numpy as np

from .attention_block_torch import glm53_dsa_attention_decode_layer_trn2_torch_ref
from .dense_block_torch import (
    glm53_dense_decode_layer_tp_bf16_trn2_torch_ref,
    glm53_dense_decode_layer_tp_fp32_trn2_torch_ref,
)
from .glm53_decode_giga_kernel_config import (
    INDEX_TOPK,
    SPEC,
    is_dense_layer,
    is_full_layer,
    num_dense_layers,
    num_full_layers,
    num_sparse_layers,
)
from .moe_block_torch import glm53_moe_decode_layer_hierarchical_lnc2_torch_ref


def _add_bf16(residual: np.ndarray, delta: np.ndarray, io_dtype) -> np.ndarray:
    """Add two residual-stream tensors and round once to the ABI dtype."""
    total = np.asarray(residual, dtype=np.float32) + np.asarray(
        delta,
        dtype=np.float32,
    )
    return ndt.static_cast(total, io_dtype)


def _finish_mlp_block(
    hidden_after_attention: np.ndarray,
    component_output: np.ndarray,
    *,
    is_dense: bool,
    io_dtype,
) -> np.ndarray:
    """Apply the component-specific residual contract.

    Dense output is already residualized by its component. Sparse output is a
    delta and receives one BF16 residual add.
    """
    if is_dense:
        return ndt.static_cast(component_output, io_dtype)
    return _add_bf16(hidden_after_attention, component_output, io_dtype)


def _view_e4m3_payload(payload: np.ndarray) -> np.ndarray:
    """Reinterpret persisted uint8 bytes as the non-OCP Trn2 E4M3 dtype."""
    array = np.asarray(payload)
    if array.dtype == np.uint8:
        return array.view(nl.float8_e4m3)
    return array


def glm53_decode_giga_kernel_torch_ref(
    x_shard: np.ndarray,
    input_norm_w_all: np.ndarray,
    wq_a_all: np.ndarray,
    wkv_a_all: np.ndarray,
    q_norm_w_all: np.ndarray,
    kv_norm_w_all: np.ndarray,
    wq_b_all: np.ndarray,
    q_absorb_w_all: np.ndarray,
    out_absorb_w_all: np.ndarray,
    o_proj_w_all: np.ndarray,
    cos: np.ndarray,
    sin: np.ndarray,
    idx_wq_b_all: np.ndarray,
    idx_wk_all: np.ndarray,
    idx_k_norm_w_all: np.ndarray,
    idx_k_norm_b_all: np.ndarray,
    idx_weights_proj_all: np.ndarray,
    idx_cos: np.ndarray,
    idx_sin: np.ndarray,
    kv_cache_all: np.ndarray,
    idx_k_cache_all: np.ndarray,
    kv_new_slot_mapping: np.ndarray,
    block_table: np.ndarray,
    positions: np.ndarray,
    idx_new_slot_mapping: np.ndarray,
    idx_positions: np.ndarray,
    key_offset: np.ndarray,
    cp_pos_offset: np.ndarray,
    gamma_all: np.ndarray,
    router_weights_all: np.ndarray,
    router_bias_all: np.ndarray,
    routed_gate_up_weights_all: np.ndarray,
    routed_gate_up_weights_scale_all: np.ndarray,
    routed_down_weights_all: np.ndarray,
    routed_down_weights_scale_all: np.ndarray,
    shared_gate_up_weights_all: np.ndarray,
    shared_gate_up_weights_scale_all: np.ndarray,
    shared_down_weights_all: np.ndarray,
    shared_down_weights_scale_all: np.ndarray,
    dense_gamma_all: np.ndarray,
    dense_gate_weights_all: np.ndarray,
    dense_up_weights_all: np.ndarray,
    dense_down_weights_all: np.ndarray,
    rank_id: np.ndarray,
    token_replica_group,
    cp_replica_group,
    key_replica_group,
    oproj_replica_group,
    tp_replica_group,
    num_layers: int,
    layer_offset: int,
    index_share_period: int,
    index_skip_topk_offset: int,
    cp_degree: int,
    head_shard: int,
    token_shard: int,
    key_size: int,
    num_heads: int,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    kv_lora_rank: int,
    idx_n_heads: int,
    idx_rope_dim: int,
    index_topk: int,
    spec: int,
    softmax_scale: float,
    kv_scale: float,
    rms_norm_eps: float,
    latent_norm_eps: float,
    idx_norm_eps: float,
    ep_size: int,
    top_k: int,
    routed_scaling_factor: float,
    prev_gather_indices: np.ndarray = None,
    full_precision: bool = False,
) -> dict:
    """Reference the exact component dispatch and compact layer-axis mapping."""
    io_dtype = np.float32 if full_precision else x_shard.dtype
    hidden = np.asarray(x_shard, dtype=np.float32) if full_precision else x_shard
    carried_indices = prev_gather_indices
    kv_caches_out = []
    idx_caches_out = []

    for layer in range(num_layers):
        is_full = is_full_layer(
            layer,
            index_share_period,
            index_skip_topk_offset,
            layer_offset,
        )
        full_index = num_full_layers(
            layer,
            index_share_period,
            index_skip_topk_offset,
            layer_offset,
        )
        attn = glm53_dsa_attention_decode_layer_trn2_torch_ref(
            x_shard=hidden,
            input_norm_w=input_norm_w_all[layer],
            wq_a=wq_a_all[layer],
            wkv_a=wkv_a_all[layer],
            q_norm_w=q_norm_w_all[layer],
            kv_norm_w=kv_norm_w_all[layer],
            wq_b=wq_b_all[layer],
            q_absorb_w=q_absorb_w_all[layer],
            out_absorb_w=out_absorb_w_all[layer],
            o_proj_w=o_proj_w_all[layer],
            cos=cos,
            sin=sin,
            idx_wq_b=idx_wq_b_all[full_index] if is_full else None,
            idx_wk=idx_wk_all[full_index] if is_full else None,
            idx_k_norm_w=idx_k_norm_w_all[full_index] if is_full else None,
            idx_k_norm_b=idx_k_norm_b_all[full_index] if is_full else None,
            idx_weights_proj=idx_weights_proj_all[full_index] if is_full else None,
            idx_cos=idx_cos if is_full else None,
            idx_sin=idx_sin if is_full else None,
            kv_cache=np.ascontiguousarray(kv_cache_all[layer]),
            kv_new_slot_mapping=kv_new_slot_mapping,
            block_table=block_table,
            positions=positions,
            idx_k_cache=(np.ascontiguousarray(idx_k_cache_all[full_index]) if is_full else None),
            idx_new_slot_mapping=idx_new_slot_mapping if is_full else None,
            idx_positions=idx_positions if is_full else None,
            key_offset=key_offset if is_full else None,
            cp_pos_offset=cp_pos_offset,
            token_replica_group=token_replica_group,
            cp_replica_group=cp_replica_group,
            key_replica_group=key_replica_group,
            oproj_replica_group=oproj_replica_group,
            cp_degree=cp_degree,
            head_shard=head_shard,
            token_shard=token_shard,
            key_size=key_size,
            num_heads=num_heads,
            qk_nope_head_dim=qk_nope_head_dim,
            qk_rope_head_dim=qk_rope_head_dim,
            kv_lora_rank=kv_lora_rank,
            idx_n_heads=idx_n_heads,
            idx_rope_dim=idx_rope_dim,
            index_topk=index_topk,
            spec=spec,
            softmax_scale=softmax_scale,
            kv_scale=kv_scale,
            input_norm_eps=rms_norm_eps,
            latent_norm_eps=latent_norm_eps,
            idx_norm_eps=idx_norm_eps,
            prev_gather_indices=None if is_full else carried_indices,
            full_precision=full_precision,
        )
        carried_indices = np.asarray(
            attn["gather_indices_out"],
            dtype=np.int32,
        ).reshape(SPEC, INDEX_TOPK)
        kv_caches_out.append(np.asarray(attn["kv_cache"], dtype=kv_cache_all.dtype))
        if is_full:
            idx_caches_out.append(np.asarray(attn["idx_k_cache"], dtype=idx_k_cache_all.dtype))

        hidden = (
            np.asarray(hidden, dtype=np.float32) + np.asarray(attn["attn_out"], dtype=np.float32)
            if full_precision
            else _add_bf16(hidden, attn["attn_out"], io_dtype)
        )
        is_dense = is_dense_layer(layer, layer_offset)
        if is_dense:
            dense_index = num_dense_layers(layer, layer_offset)
            dense_ref = (
                glm53_dense_decode_layer_tp_fp32_trn2_torch_ref
                if full_precision
                else glm53_dense_decode_layer_tp_bf16_trn2_torch_ref
            )
            mlp = dense_ref(
                x_shard=hidden,
                gamma=dense_gamma_all[dense_index],
                gate_weights=dense_gate_weights_all[dense_index],
                up_weights=dense_up_weights_all[dense_index],
                down_weights=dense_down_weights_all[dense_index],
                tp_replica_group=tp_replica_group,
                eps=rms_norm_eps,
            )
        else:
            sparse_index = num_sparse_layers(layer, layer_offset)
            mlp = glm53_moe_decode_layer_hierarchical_lnc2_torch_ref(
                x_shard=hidden,
                gamma=gamma_all[sparse_index],
                router_weights=router_weights_all[sparse_index],
                router_bias=router_bias_all[sparse_index],
                routed_gate_up_weights=_view_e4m3_payload(routed_gate_up_weights_all[sparse_index]),
                routed_gate_up_weights_scale=routed_gate_up_weights_scale_all[sparse_index],
                routed_down_weights=_view_e4m3_payload(routed_down_weights_all[sparse_index]),
                routed_down_weights_scale=routed_down_weights_scale_all[sparse_index],
                shared_gate_up_weights=_view_e4m3_payload(shared_gate_up_weights_all[sparse_index]),
                shared_gate_up_weights_scale=shared_gate_up_weights_scale_all[sparse_index],
                shared_down_weights=_view_e4m3_payload(shared_down_weights_all[sparse_index]),
                shared_down_weights_scale=shared_down_weights_scale_all[sparse_index],
                rank_id=rank_id,
                world=ep_size,
                top_k=top_k,
                eps=rms_norm_eps,
                routed_scaling_factor=routed_scaling_factor,
                full_precision=full_precision,
            )
        hidden = (
            np.asarray(mlp["out"], dtype=np.float32)
            if full_precision and is_dense
            else (
                np.asarray(hidden, dtype=np.float32) + np.asarray(mlp["out"], dtype=np.float32)
                if full_precision
                else _finish_mlp_block(
                    hidden,
                    mlp["out"],
                    is_dense=is_dense,
                    io_dtype=io_dtype,
                )
            )
        )

    idx_stack = np.stack(idx_caches_out) if idx_caches_out else np.asarray(idx_k_cache_all)
    return {
        "out": (np.asarray(hidden, dtype=np.float32) if full_precision else ndt.static_cast(hidden, io_dtype)),
        "kv_cache_all": np.stack(kv_caches_out),
        "idx_k_cache_all": idx_stack,
    }


__all__ = ["glm53_decode_giga_kernel_torch_ref"]
