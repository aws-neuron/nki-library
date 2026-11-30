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

"""CPU references for the Trn2/LNC2 GLM5.3 dense decode layer."""

import neuron_dtypes as ndt
import nki.language as nl
import numpy as np
import torch

from ..collectives.distributed_adapter import get_pg
from .collectives_torch import all_gather_rows, reduce_scatter_rows

# Shared BF16 arithmetic helpers.


def _bf16_round(value: torch.Tensor) -> torch.Tensor:
    """Round to BF16 while retaining a CPU-friendly FP32 tensor."""
    return value.to(torch.bfloat16).to(torch.float32)


def dense_mlp_local_bf16_cpu(
    hidden: np.ndarray,
    gamma: np.ndarray,
    gate_weights: np.ndarray,
    up_weights: np.ndarray,
    down_weights: np.ndarray,
    eps: float,
) -> np.ndarray:
    """Exact staged reference for RMSNorm, SwiGLU, and local down projection.

    Inputs and stored intermediates are rounded to BF16. Reductions and matmul
    accumulations are FP32, matching the kernel's intended arithmetic staging.
    """
    x = _bf16_round(torch.from_numpy(np.asarray(hidden, dtype=np.float32)))
    gamma_f = _bf16_round(torch.from_numpy(np.asarray(gamma, dtype=np.float32)))
    gate_w = _bf16_round(torch.from_numpy(np.asarray(gate_weights, dtype=np.float32)))
    up_w = _bf16_round(torch.from_numpy(np.asarray(up_weights, dtype=np.float32)))
    down_w = _bf16_round(torch.from_numpy(np.asarray(down_weights, dtype=np.float32)))

    inv_rms = torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + eps)
    normed = _bf16_round(x * inv_rms * gamma_f)
    gate = normed @ gate_w
    up = normed @ up_w
    intermediate = _bf16_round(torch.nn.functional.silu(gate) * up)
    return ndt.static_cast(_bf16_round(intermediate @ down_w).numpy(), nl.bfloat16)


def dense_mlp_local_fp32_cpu(
    hidden: np.ndarray,
    gamma: np.ndarray,
    gate_weights: np.ndarray,
    up_weights: np.ndarray,
    down_weights: np.ndarray,
    eps: float,
) -> np.ndarray:
    """FP32 source reference over the persisted checkpoint values."""
    x = torch.from_numpy(np.asarray(hidden, dtype=np.float32))
    gamma_f = torch.from_numpy(np.asarray(gamma, dtype=np.float32))
    gate_w = torch.from_numpy(np.asarray(gate_weights, dtype=np.float32))
    up_w = torch.from_numpy(np.asarray(up_weights, dtype=np.float32))
    down_w = torch.from_numpy(np.asarray(down_weights, dtype=np.float32))
    inv_rms = torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + eps)
    normed = x * inv_rms * gamma_f
    return ((torch.nn.functional.silu(normed @ gate_w) * (normed @ up_w)) @ down_w).numpy()


# Layer reference.


def glm53_dense_decode_layer_tp_bf16_trn2_torch_ref(
    x_shard: np.ndarray,
    gamma: np.ndarray,
    gate_weights: np.ndarray,
    up_weights: np.ndarray,
    down_weights: np.ndarray,
    tp_replica_group,
    eps: float,
) -> dict:
    """Distributed TP8 reference including the outer BF16 residual add."""
    tp_size = len(tp_replica_group._value[0])
    tp_pg = get_pg(tp_replica_group)
    hidden_tp = all_gather_rows(x_shard, tp_size, tp_pg)
    partial = dense_mlp_local_bf16_cpu(
        hidden_tp,
        gamma,
        gate_weights,
        up_weights,
        down_weights,
        eps,
    )
    reduced = reduce_scatter_rows(partial, tp_size, tp_pg)
    out = _bf16_round(
        torch.from_numpy(np.asarray(x_shard, dtype=np.float32))
        + torch.from_numpy(np.asarray(reduced, dtype=np.float32))
    )
    return {"out": ndt.static_cast(out.numpy(), x_shard.dtype)}


def glm53_dense_decode_layer_tp_fp32_trn2_torch_ref(
    x_shard: np.ndarray,
    gamma: np.ndarray,
    gate_weights: np.ndarray,
    up_weights: np.ndarray,
    down_weights: np.ndarray,
    tp_replica_group,
    eps: float,
) -> dict:
    """Distributed TP8 FP32 source reference including the outer residual."""
    tp_size = len(tp_replica_group._value[0])
    tp_pg = get_pg(tp_replica_group)
    hidden_tp = all_gather_rows(np.asarray(x_shard, dtype=np.float32), tp_size, tp_pg)
    partial = dense_mlp_local_fp32_cpu(
        hidden_tp,
        gamma,
        gate_weights,
        up_weights,
        down_weights,
        eps,
    )
    reduced = reduce_scatter_rows(partial, tp_size, tp_pg)
    return {"out": np.asarray(x_shard, dtype=np.float32) + np.asarray(reduced, dtype=np.float32)}
