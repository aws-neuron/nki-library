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

"""The GLM5.3 dense decode layer for Trn2/LNC2.

Each rank holds ``T`` BF16 token rows (two at CP4, one at CP8). A TP8 group gathers its ``8T`` rows,
applies RMSNorm and the rank's 1536-wide SwiGLU shard, reduce-scatters the partial output back to
``T`` rows and adds the residual. Both LNC programs run the collectives on complete program-local SBUF
tensors and publish disjoint hidden-dimension halves through shared HBM.
"""

import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl
from nki.collectives import ReplicaGroup

from ...core.mlp.mlp import mlp
from ...core.mlp.mlp_parameters import TKG_MAX_TOKENS
from ...core.utils.kernel_assert import kernel_assert
from ...core.utils.trace_names import unique_name

# Production dimensions and topology.

_ERROR_PREFIX = "[GLM5.3 Dense Decode TP BF16 Trn2/LNC2 Kernel]"
_LNC_CORES = (0, 1)
_INPUT_ASSEMBLY_RELAY_PIPE_ID = 9

T_SHARD = 2
"""Token rows per rank at LNC2 CP4; LNC2 CP8 runs one (``T_SHARDS``)."""
T_SHARDS = (1, 2)
TP_SIZE = 8
TP_TOKENS = T_SHARD * TP_SIZE
HIDDEN_SIZE = 6144
INTERMEDIATE_SHARD = 1536
WORLD_RANKS = 128
"""The two-node world: two trn2.48xlarge nodes of 64 LNC2 ranks."""


# Local MLP helpers and kernel.


def _validate_lnc2_mlp_tensors(
    *,
    hidden: nl.NkiTensor,
    gamma: nl.NkiTensor,
    gate_weights: nl.NkiTensor,
    up_weights: nl.NkiTensor,
    down_weights: nl.NkiTensor,
) -> None:
    """Validate the generic local MLP contract used by both kernel entries."""
    T, H = hidden.shape
    I = gate_weights.shape[1]

    kernel_assert(
        nl.program_ndim() == 1 and nl.num_programs(axes=0) == 2,
        f"{_ERROR_PREFIX} requires a one-dimensional n_programs=2 launch",
    )
    kernel_assert(
        nisa.get_nc_version() == nisa.nc_version.gen3,
        f"{_ERROR_PREFIX} targets Trn2/NeuronCore-v3",
    )
    kernel_assert(T > 0 and T <= TKG_MAX_TOKENS, f"{_ERROR_PREFIX} requires 1 <= tokens <= {TKG_MAX_TOKENS}")
    kernel_assert(
        H % (len(_LNC_CORES) * nl.tile_size.pmax) == 0,
        f"{_ERROR_PREFIX} hidden size must be divisible by 256 for LNC2 H-sharding",
    )
    kernel_assert(I > 0 and I % 32 == 0, f"{_ERROR_PREFIX} intermediate size must be positive and 32-aligned")
    kernel_assert(gamma.shape == (1, H), f"{_ERROR_PREFIX} gamma must have shape [1, H]")
    kernel_assert(gate_weights.shape == (H, I), f"{_ERROR_PREFIX} gate weights must have shape [H, I]")
    kernel_assert(up_weights.shape == (H, I), f"{_ERROR_PREFIX} up weights must have shape [H, I]")
    kernel_assert(down_weights.shape == (I, H), f"{_ERROR_PREFIX} down weights must have shape [I, H]")
    kernel_assert(hidden.dtype == nl.bfloat16, f"{_ERROR_PREFIX} hidden must be BF16")
    kernel_assert(gamma.dtype == nl.bfloat16, f"{_ERROR_PREFIX} gamma must be BF16")
    kernel_assert(gate_weights.dtype == nl.bfloat16, f"{_ERROR_PREFIX} gate weights must be BF16")
    kernel_assert(up_weights.dtype == nl.bfloat16, f"{_ERROR_PREFIX} up weights must be BF16")
    kernel_assert(down_weights.dtype == nl.bfloat16, f"{_ERROR_PREFIX} down weights must be BF16")


def _local_dense_mlp_sbuf(
    *,
    hidden: nl.NkiTensor,
    gamma: nl.NkiTensor,
    gate_weights: nl.NkiTensor,
    up_weights: nl.NkiTensor,
    down_weights: nl.NkiTensor,
    eps: float,
) -> nl.NkiTensor:
    """Return this LNC program's disjoint output-H shard in SBUF."""
    return mlp(
        hidden_tensor=hidden.expand_dim(dim=0),
        gate_proj_weights_tensor=gate_weights,
        up_proj_weights_tensor=up_weights,
        down_proj_weights_tensor=down_weights,
        normalization_weights_tensor=gamma,
        output_dtype=nl.bfloat16,
        eps=eps,
    )[0]


# Production validation and TP8 collective helpers.


def _validate_tp_replica_group(tp_replica_group: ReplicaGroup) -> None:
    """Validate one TP8 test group or the two-node world's contiguous TP8 groups."""
    groups = tp_replica_group._value
    world_ranks = sum(len(group) for group in groups)
    expected_groups = [
        list(range(group_start, group_start + TP_SIZE)) for group_start in range(0, world_ranks, TP_SIZE)
    ]

    kernel_assert(
        world_ranks in (TP_SIZE, WORLD_RANKS),
        f"{_ERROR_PREFIX} supports one TP8 test group or the {WORLD_RANKS}-rank two-node world",
    )
    kernel_assert(
        groups == expected_groups,
        f"{_ERROR_PREFIX} TP groups must be contiguous [0..7], [8..15], ..., [120..127]",
    )


def _validate_production_component(
    *,
    x_shard: nl.NkiTensor,
    gamma: nl.NkiTensor,
    gate_weights: nl.NkiTensor,
    up_weights: nl.NkiTensor,
    down_weights: nl.NkiTensor,
    tp_replica_group: ReplicaGroup,
) -> None:
    """Validate frozen production dimensions and exact contiguous TP8 groups."""
    _validate_lnc2_mlp_tensors(
        hidden=x_shard,
        gamma=gamma,
        gate_weights=gate_weights,
        up_weights=up_weights,
        down_weights=down_weights,
    )
    _validate_tp_replica_group(tp_replica_group)

    kernel_assert(
        x_shard.shape[0] in T_SHARDS and x_shard.shape[1] == HIDDEN_SIZE,
        f"{_ERROR_PREFIX} requires x_shard [T, 6144] with T in {T_SHARDS}",
    )
    kernel_assert(
        gate_weights.shape == (HIDDEN_SIZE, INTERMEDIATE_SHARD),
        f"{_ERROR_PREFIX} requires gate weights [6144, 1536]",
    )
    kernel_assert(
        up_weights.shape == (HIDDEN_SIZE, INTERMEDIATE_SHARD),
        f"{_ERROR_PREFIX} requires up weights [6144, 1536]",
    )
    kernel_assert(
        down_weights.shape == (INTERMEDIATE_SHARD, HIDDEN_SIZE),
        f"{_ERROR_PREFIX} requires down weights [1536, 6144]",
    )


def _assemble_full_input_each_program_lnc2(
    *,
    x_shard: nl.NkiTensor,
) -> nl.NkiTensor:
    """Assemble the two lane-owned H/2 slices in each program's SBUF."""
    T = x_shard.shape[0]
    program_id = nl.program_id(0)
    columns_per_program = HIDDEN_SIZE // len(_LNC_CORES)
    owned_start = program_id * columns_per_program
    owned_end = owned_start + columns_per_program
    peer_program = 1 - program_id

    owned_input_sb = nl.ndarray(
        (T, columns_per_program),
        dtype=nl.bfloat16,
        buffer=nl.sbuf,
    )
    peer_input_sb = nl.ndarray(
        (T, columns_per_program),
        dtype=nl.bfloat16,
        buffer=nl.sbuf,
    )
    nisa.dma_copy(
        dst=owned_input_sb,
        src=x_shard[0:T, owned_start:owned_end],
    )
    nisa.sendrecv(
        src=owned_input_sb,
        dst=peer_input_sb,
        send_to_rank=peer_program,
        recv_from_rank=peer_program,
        pipe_id=_INPUT_ASSEMBLY_RELAY_PIPE_ID,
    )

    assembled_input_sb = nl.ndarray(
        (T, HIDDEN_SIZE),
        dtype=nl.bfloat16,
        buffer=nl.sbuf,
    )
    if program_id == 0:
        nisa.tensor_copy(
            dst=assembled_input_sb[0:T, 0:columns_per_program],
            src=owned_input_sb,
        )
        nisa.tensor_copy(
            dst=assembled_input_sb[0:T, columns_per_program:HIDDEN_SIZE],
            src=peer_input_sb,
        )
    else:
        nisa.tensor_copy(
            dst=assembled_input_sb[0:T, 0:columns_per_program],
            src=peer_input_sb,
        )
        nisa.tensor_copy(
            dst=assembled_input_sb[0:T, columns_per_program:HIDDEN_SIZE],
            src=owned_input_sb,
        )
    return assembled_input_sb


def _tp8_all_gather_lnc2(
    *,
    x_shard: nl.NkiTensor,
    tp_replica_group: ReplicaGroup,
) -> nl.NkiTensor:
    """Give both LNC programs a complete TP8 AllGather, gathered in SBUF and returned in private HBM."""
    tp_tokens = x_shard.shape[0] * TP_SIZE
    x_sb = _assemble_full_input_each_program_lnc2(x_shard=x_shard)
    hidden_sb = nl.ndarray((tp_tokens, HIDDEN_SIZE), dtype=nl.bfloat16, buffer=nl.sbuf)
    ncc.all_gather(
        srcs=[x_sb],
        dsts=[hidden_sb],
        replica_group=tp_replica_group,
        collective_dim=0,
    )
    hidden_private = nl.ndarray(
        (tp_tokens, HIDDEN_SIZE),
        dtype=nl.bfloat16,
        buffer=nl.private_hbm,
        name=unique_name("dense_hidden_private"),
    )
    nisa.dma_copy(dst=hidden_private, src=hidden_sb)
    return hidden_private


def _tp8_reduce_scatter_lnc2(
    *,
    partial_shared: nl.NkiTensor,
    tp_replica_group: ReplicaGroup,
) -> nl.NkiTensor:
    """Give both LNC programs a complete TP8 ReduceScatter, reduced in SBUF and returned in private HBM."""
    tp_tokens = partial_shared.shape[0]
    T = tp_tokens // TP_SIZE
    partial_sb = nl.ndarray((tp_tokens, HIDDEN_SIZE), dtype=nl.bfloat16, buffer=nl.sbuf)
    reduced_sb = nl.ndarray((T, HIDDEN_SIZE), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=partial_sb, src=partial_shared)
    ncc.reduce_scatter(
        srcs=[partial_sb],
        dsts=[reduced_sb],
        op=nl.add,
        replica_group=tp_replica_group,
        collective_dim=0,
    )
    reduced_private = nl.ndarray(
        (T, HIDDEN_SIZE),
        dtype=nl.bfloat16,
        buffer=nl.private_hbm,
        name=unique_name("dense_reduced_private"),
    )
    nisa.dma_copy(dst=reduced_private, src=reduced_sb)
    return reduced_private


# Production distributed dense kernel.


@nki.jit
def glm53_dense_decode_layer_tp_bf16_trn2_kernel(
    x_shard: nl.NkiTensor,
    gamma: nl.NkiTensor,
    gate_weights: nl.NkiTensor,
    up_weights: nl.NkiTensor,
    down_weights: nl.NkiTensor,
    tp_replica_group: ReplicaGroup,
    eps: float,
):
    """Run one dense GLM5.3 decode rank with TP8 and the final residual add.

    Production rank ``r`` owns global token rows ``[T*r, T*r+T)``, ``T`` two at
    CP4 and one at CP8. Contiguous TP8 groups therefore gather ``8T`` contiguous
    rows and reduce-scatter the same ``T`` rows back to each rank: ``[[0..7], [8..15], ..., [120..127]]``.

    Args:
        x_shard: Residual stream, ``[T, 6144]`` BF16.
        gamma: Post-attention RMSNorm gamma, ``[1, 6144]`` BF16.
        gate_weights: TP-rank gate shard, ``[6144, 1536]`` BF16.
        up_weights: TP-rank up shard, ``[6144, 1536]`` BF16.
        down_weights: TP-rank down shard, ``[1536, 6144]`` BF16.
        tp_replica_group: Consecutive TP8 groups covering either 8 test ranks
            or all 128 ranks of the two-node world.
        eps: RMSNorm epsilon.

    Returns:
        ``[T, 6144]`` BF16 shared-HBM tensor containing
        ``x_shard + TP8_reduce_scatter(local_dense_partial)``.
    """
    _validate_production_component(
        x_shard=x_shard,
        gamma=gamma,
        gate_weights=gate_weights,
        up_weights=up_weights,
        down_weights=down_weights,
        tp_replica_group=tp_replica_group,
    )
    T = x_shard.shape[0]
    tp_tokens = T * TP_SIZE
    program_id = nl.program_id(0)
    H_per_program = HIDDEN_SIZE // len(_LNC_CORES)

    hidden_tp = _tp8_all_gather_lnc2(
        x_shard=x_shard,
        tp_replica_group=tp_replica_group,
    )

    local_out = _local_dense_mlp_sbuf(
        hidden=hidden_tp,
        gamma=gamma,
        gate_weights=gate_weights,
        up_weights=up_weights,
        down_weights=down_weights,
        eps=eps,
    )

    # The generic MLP returns [8T, 3072] per program. Shared HBM is the only
    # cross-PNC assembly point: each program writes its disjoint H/2 slice.
    partial_tp_shared = nl.ndarray(
        (tp_tokens, HIDDEN_SIZE),
        dtype=nl.bfloat16,
        buffer=nl.shared_hbm,
        name=unique_name("dense_partial_shared"),
    )
    nisa.dma_copy(
        dst=partial_tp_shared.slice(
            dim=1,
            start=program_id * H_per_program,
            end=(program_id + 1) * H_per_program,
        ),
        src=local_out,
    )
    nisa.core_barrier(data=partial_tp_shared, cores=_LNC_CORES)

    reduced_shard = _tp8_reduce_scatter_lnc2(
        partial_shared=partial_tp_shared,
        tp_replica_group=tp_replica_group,
    )

    # Each PNC adds and stores only its owned H/2. The shared output is complete
    # only after both disjoint writes reach the barrier.
    out = nl.ndarray(
        (T, HIDDEN_SIZE),
        dtype=nl.bfloat16,
        buffer=nl.shared_hbm,
        name=unique_name("dense_decode_out"),
    )
    residual_sb = nl.ndarray((T, H_per_program), dtype=nl.bfloat16, buffer=nl.sbuf)
    reduced_sb = nl.ndarray((T, H_per_program), dtype=nl.bfloat16, buffer=nl.sbuf)
    sum_sb = nl.ndarray((T, H_per_program), dtype=nl.bfloat16, buffer=nl.sbuf)
    owned_start = program_id * H_per_program
    owned_end = (program_id + 1) * H_per_program
    nisa.dma_copy(
        dst=residual_sb,
        src=x_shard.slice(dim=1, start=owned_start, end=owned_end),
    )
    nisa.dma_copy(
        dst=reduced_sb,
        src=reduced_shard.slice(dim=1, start=owned_start, end=owned_end),
    )
    nisa.tensor_tensor(dst=sum_sb, data1=residual_sb, data2=reduced_sb, op=nl.add)
    nisa.dma_copy(
        dst=out.slice(dim=1, start=owned_start, end=owned_end),
        src=sum_sb,
    )
    nisa.core_barrier(data=out, cores=_LNC_CORES)
    return out
