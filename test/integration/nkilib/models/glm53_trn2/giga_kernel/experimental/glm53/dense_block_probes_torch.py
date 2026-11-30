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

"""Test-only CPU references for the Trn2/LNC2 GLM5.3 dense layer's rank-local MLP and TP8 probes."""

import neuron_dtypes as ndt
import numpy as np
from nkilib.models.glm53_trn2.giga_kernel.experimental.collectives.distributed_adapter import get_pg
from nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.collectives_torch import (
    all_gather_rows,
    reduce_scatter_rows,
)
from nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.dense_block_torch import (
    dense_mlp_local_bf16_cpu,
)


def glm53_dense_mlp_local_bf16_trn2_torch_ref(
    hidden: np.ndarray,
    gamma: np.ndarray,
    gate_weights: np.ndarray,
    up_weights: np.ndarray,
    down_weights: np.ndarray,
    eps: float,
) -> dict:
    """Reference for ``glm53_dense_mlp_local_bf16_trn2_kernel``."""
    return {
        "out": dense_mlp_local_bf16_cpu(
            hidden,
            gamma,
            gate_weights,
            up_weights,
            down_weights,
            eps,
        )
    }


def glm53_dense_tp8_all_gather_probe_bf16_trn2_torch_ref(
    x_shard: np.ndarray,
    tp_replica_group,
) -> dict:
    """Reference the TP8 all-gather probe."""
    tp_size = len(tp_replica_group._value[0])
    return {
        "out": all_gather_rows(
            x_shard,
            tp_size,
            get_pg(tp_replica_group),
        )
    }


def glm53_dense_tp8_reduce_scatter_probe_bf16_trn2_torch_ref(
    partial_shared: np.ndarray,
    tp_replica_group,
) -> dict:
    """Reference the TP8 reduce-scatter probe."""
    tp_size = len(tp_replica_group._value[0])
    reduced = reduce_scatter_rows(
        partial_shared,
        tp_size,
        get_pg(tp_replica_group),
    )
    return {"out": ndt.static_cast(reduced, partial_shared.dtype)}
