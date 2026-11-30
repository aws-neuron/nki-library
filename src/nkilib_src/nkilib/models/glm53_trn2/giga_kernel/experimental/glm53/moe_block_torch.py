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

"""Torch reference for the dense two-level MoE layer, :func:`moe_block.glm53_moe_decode_layer_hierarchical_lnc2`.

Per rank, over the same groups as the kernel:

* RMS norm of this rank's rows, then every rank's normed rows on every rank. The kernel gathers across
  nodes and then within the node; one gather over the world in rank order hands each rank the same rows,
  and the ReduceScatter below hands each rank its own rows back, so the order cancels.
* The router (:func:`router_topk_torch_ref`, the kernel's noaux top-k at one group) on every row, its
  affinities rounded to bf16 as the kernel carries them.
* This rank's ``E / world`` experts over every row, weighted by their affinity columns (0 for rows not
  routed to them), and the shared expert: each rank holds a quarter of it as sub-experts and runs it over
  its chip's rows, unweighted.
* The routed partials ReduceScatter over the world and the shared partials over the chip; their sum is
  the layer's delta.
"""

import neuron_dtypes as ndt
import nki.language as nl
import numpy as np
from nki.collectives import ReplicaGroup

from ...core.router.router_topk_torch import router_topk_torch_ref
from ...core.utils.torch_ref_wrapper import torch_ref_wrapper
from ..collectives.distributed_adapter import get_pg
from .collectives_torch import all_gather_rows, reduce_scatter_rows
from .moe_exchange import CHIP_RANKS
from .moe_expert_torch import block_fp8_experts_ref


def glm53_moe_decode_layer_hierarchical_lnc2_torch_ref(
    x_shard: np.ndarray,
    gamma: np.ndarray,
    router_weights: np.ndarray,
    router_bias: np.ndarray,
    routed_gate_up_weights: np.ndarray,
    routed_gate_up_weights_scale: np.ndarray,
    routed_down_weights: np.ndarray,
    routed_down_weights_scale: np.ndarray,
    shared_gate_up_weights: np.ndarray,
    shared_gate_up_weights_scale: np.ndarray,
    shared_down_weights: np.ndarray,
    shared_down_weights_scale: np.ndarray,
    rank_id: np.ndarray,
    world: int,
    top_k: int,
    eps: float,
    routed_scaling_factor: float,
    full_precision: bool = False,
) -> dict:
    """Reference one rank of the dense two-level MoE (see the module docstring).

    Args:
        x_shard: [T, H] this rank's rows.
        routed_*: This rank's ``E / world`` whole experts, block FP8.
        shared_*: This rank's quarter of the shared expert as ``S`` block-FP8 sub-experts.
        rank_id: [1, 1] global rank.
        world (int): Ranks in the launch; the kernel's ``HierarchicalMoeExchange`` world.
        full_precision (bool): fp32 throughout instead of the kernel's bf16 roundings.

    Returns:
        dict: ``{"out": [T, H] MoE delta, "expert_affinities_gathered": [world * T, E]}``.
    """
    ep_pg = get_pg(ReplicaGroup([list(range(world))]))
    chip_pg = get_pg(ReplicaGroup([list(range(start, start + CHIP_RANKS)) for start in range(0, world, CHIP_RANKS)]))
    io_dtype = np.float32 if full_precision else nl.bfloat16
    rank = int(np.asarray(rank_id).reshape(-1)[0])
    experts_local = routed_gate_up_weights.shape[0]

    x = np.asarray(x_shard, dtype=np.float32)
    gamma_fp32 = np.asarray(gamma, dtype=np.float32).reshape(-1)
    normed = ndt.static_cast(x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * gamma_fp32, io_dtype)
    normed_all = all_gather_rows(normed, world, ep_pg)

    rows, experts = normed_all.shape[0], router_weights.shape[-1]
    router = torch_ref_wrapper(router_topk_torch_ref)(
        x=normed_all,
        w=router_weights if not full_precision else np.asarray(router_weights, dtype=np.float32),
        w_bias=np.asarray(router_bias, dtype=np.float32),
        expert_affinities=np.zeros((rows, experts), dtype=np.float32),
        expert_index=np.zeros((rows, top_k), dtype=np.int32),
        k=top_k,
        routed_scaling_factor=routed_scaling_factor,
    )
    affinities = ndt.static_cast(np.asarray(router["expert_affinities"], dtype=np.float32), io_dtype)

    first = rank * experts_local
    routed = block_fp8_experts_ref(
        normed_all,
        routed_gate_up_weights,
        routed_gate_up_weights_scale,
        routed_down_weights,
        routed_down_weights_scale,
        affinities=np.asarray(affinities, dtype=np.float32)[:, first : first + experts_local],
        full_precision=full_precision,
    )
    shared = block_fp8_experts_ref(
        all_gather_rows(normed, CHIP_RANKS, chip_pg),
        shared_gate_up_weights,
        shared_gate_up_weights_scale,
        shared_down_weights,
        shared_down_weights_scale,
        full_precision=full_precision,
    )

    routed_shard = reduce_scatter_rows(ndt.static_cast(routed, io_dtype), world, ep_pg)
    shared_shard = reduce_scatter_rows(ndt.static_cast(shared, io_dtype), CHIP_RANKS, chip_pg)
    return {
        "out": ndt.static_cast(routed_shard + shared_shard, io_dtype),
        "expert_affinities_gathered": affinities,
    }
