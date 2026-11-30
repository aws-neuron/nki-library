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

"""Test-only kernels for the Trn2/LNC2 GLM5.3 dense layer: the rank-local MLP and TP8 collective probes."""

import nki
import nki.isa as nisa
import nki.language as nl
from nki.collectives import ReplicaGroup
from nkilib.models.glm53_trn2.giga_kernel.core.utils.kernel_assert import kernel_assert
from nkilib.models.glm53_trn2.giga_kernel.core.utils.trace_names import unique_name
from nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.dense_block import (
    _ERROR_PREFIX,
    _LNC_CORES,
    HIDDEN_SIZE,
    T_SHARD,
    TP_TOKENS,
    _local_dense_mlp_sbuf,
    _tp8_all_gather_lnc2,
    _tp8_reduce_scatter_lnc2,
    _validate_lnc2_mlp_tensors,
    _validate_tp_replica_group,
)

# Rank-local MLP.


@nki.jit
def glm53_dense_mlp_local_bf16_trn2_kernel(
    hidden: nl.NkiTensor,
    gamma: nl.NkiTensor,
    gate_weights: nl.NkiTensor,
    up_weights: nl.NkiTensor,
    down_weights: nl.NkiTensor,
    eps: float,
):
    """Testable rank-local RMSNorm+MLP entry with race-free LNC2 assembly.

    Args:
        hidden: ``[T, H]`` BF16.
        gamma: ``[1, H]`` BF16.
        gate_weights: ``[H, I]`` BF16.
        up_weights: ``[H, I]`` BF16.
        down_weights: ``[I, H]`` BF16.
        eps: RMSNorm epsilon.

    Returns:
        ``[T, H]`` BF16 in shared HBM. Program ``p`` writes only columns
        ``[p*H/2:(p+1)*H/2)``.
    """
    _validate_lnc2_mlp_tensors(
        hidden=hidden,
        gamma=gamma,
        gate_weights=gate_weights,
        up_weights=up_weights,
        down_weights=down_weights,
    )
    T, H = hidden.shape
    H_per_program = H // len(_LNC_CORES)
    program_id = nl.program_id(0)

    local_out = _local_dense_mlp_sbuf(
        hidden=hidden,
        gamma=gamma,
        gate_weights=gate_weights,
        up_weights=up_weights,
        down_weights=down_weights,
        eps=eps,
    )
    out = nl.ndarray(
        (T, H),
        dtype=nl.bfloat16,
        buffer=nl.shared_hbm,
        name=unique_name("dense_mlp_local_out"),
    )
    nisa.dma_copy(
        dst=out.slice(
            dim=1,
            start=program_id * H_per_program,
            end=(program_id + 1) * H_per_program,
        ),
        src=local_out,
    )
    nisa.core_barrier(data=out, cores=_LNC_CORES)
    return out


# Probe helpers.


def _copy_hbm_2d(*, src: nl.NkiTensor, dst: nl.NkiTensor) -> None:
    """Copy a 2D HBM view through this program's SBUF."""
    rows, columns = src.shape
    transfer_sb = nl.ndarray((rows, columns), dtype=src.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=transfer_sb, src=src)
    nisa.dma_copy(dst=dst, src=transfer_sb)


def _validate_collective_probe(
    *,
    tensor: nl.NkiTensor,
    expected_shape: tuple[int, int],
    tensor_name: str,
    tp_replica_group: ReplicaGroup,
) -> None:
    """Validate an LNC2 probe's shape, dtype, and TP8 topology."""
    kernel_assert(
        nl.program_ndim() == 1 and nl.num_programs(axes=0) == 2,
        f"{_ERROR_PREFIX} requires a one-dimensional n_programs=2 launch",
    )
    kernel_assert(
        nisa.get_nc_version() == nisa.nc_version.gen3,
        f"{_ERROR_PREFIX} targets Trn2/NeuronCore-v3",
    )
    kernel_assert(tensor.shape == expected_shape, f"{_ERROR_PREFIX} {tensor_name} must have shape {expected_shape}")
    kernel_assert(tensor.dtype == nl.bfloat16, f"{_ERROR_PREFIX} {tensor_name} must be BF16")
    _validate_tp_replica_group(tp_replica_group)


# Collective probes.


@nki.jit
def glm53_dense_tp8_all_gather_probe_bf16_trn2_kernel(
    x_shard: nl.NkiTensor,
    tp_replica_group: ReplicaGroup,
):
    """Expose the production TP8 all-gather result through shared HBM."""
    _validate_collective_probe(
        tensor=x_shard,
        expected_shape=(T_SHARD, HIDDEN_SIZE),
        tensor_name="x_shard",
        tp_replica_group=tp_replica_group,
    )
    hidden_shared = _tp8_all_gather_lnc2(
        x_shard=x_shard,
        tp_replica_group=tp_replica_group,
    )
    program_id = nl.program_id(0)
    H_per_program = HIDDEN_SIZE // len(_LNC_CORES)
    observed_shared = nl.ndarray(
        (TP_TOKENS, HIDDEN_SIZE),
        dtype=nl.bfloat16,
        buffer=nl.shared_hbm,
        name=unique_name("dense_hidden_observed"),
    )
    observed_local = nl.ndarray(
        (TP_TOKENS, H_per_program),
        dtype=nl.bfloat16,
        buffer=nl.sbuf,
    )
    hidden_slice = hidden_shared.slice(
        dim=1,
        start=program_id * H_per_program,
        end=(program_id + 1) * H_per_program,
    )
    observed_slice = observed_shared.slice(
        dim=1,
        start=program_id * H_per_program,
        end=(program_id + 1) * H_per_program,
    )
    nisa.dma_copy(dst=observed_local, src=hidden_slice)
    nisa.dma_copy(dst=observed_slice, src=observed_local)
    nisa.core_barrier(data=observed_shared, cores=_LNC_CORES)
    return observed_shared


@nki.jit
def glm53_dense_tp8_reduce_scatter_probe_bf16_trn2_kernel(
    partial_shared: nl.NkiTensor,
    tp_replica_group: ReplicaGroup,
):
    """Expose the production TP8 reduce-scatter result through shared HBM."""
    _validate_collective_probe(
        tensor=partial_shared,
        expected_shape=(TP_TOKENS, HIDDEN_SIZE),
        tensor_name="partial_shared",
        tp_replica_group=tp_replica_group,
    )
    reduced_shared = _tp8_reduce_scatter_lnc2(
        partial_shared=partial_shared,
        tp_replica_group=tp_replica_group,
    )
    program_id = nl.program_id(0)
    H_per_program = HIDDEN_SIZE // len(_LNC_CORES)
    observed_shared = nl.ndarray(
        (T_SHARD, HIDDEN_SIZE),
        dtype=nl.bfloat16,
        buffer=nl.shared_hbm,
        name=unique_name("dense_reduced_observed"),
    )
    _copy_hbm_2d(
        src=reduced_shared.slice(
            dim=1,
            start=program_id * H_per_program,
            end=(program_id + 1) * H_per_program,
        ),
        dst=observed_shared.slice(
            dim=1,
            start=program_id * H_per_program,
            end=(program_id + 1) * H_per_program,
        ),
    )
    nisa.core_barrier(data=observed_shared, cores=_LNC_CORES)
    return observed_shared
