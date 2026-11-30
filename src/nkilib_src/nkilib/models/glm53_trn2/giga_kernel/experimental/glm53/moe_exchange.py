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

"""Replica groups and rank arithmetic of the Trn2 LNC2 two-node dense two-level MoE.

===========  ====================================  =========
group        ranks in one group                    member
===========  ====================================  =========
inter-node   ``[l, l + 64]``                       node
chip         ``[4 c, 4 c + 1, 4 c + 2, 4 c + 3]``  chip rank
===========  ====================================  =========

The node group (``[64 n, 64 n + 64)``) is the MoE exchange's own.
"""

import nki.isa as nisa
import nki.language as nl
from nki.collectives import ReplicaGroup

from ...core.utils.kernel_assert import kernel_assert

_ERROR_PREFIX = "[GLM5.3 MoE hierarchical exchange]"

NODE_RANKS = 64
"""LNC2 ranks per Trn2 node."""
CHIP_RANKS = 4
"""LNC2 ranks per Trn2 chip."""
SUPPORTED_NODES = (2,)


def hierarchical_replica_groups(world: int) -> tuple[ReplicaGroup, ReplicaGroup]:
    """The inter-node and chip replica groups of an LNC2 world.

    Args:
        world (int): LNC2 ranks in the launch, ``NODE_RANKS`` per node.

    Returns:
        tuple: ``(inter_node, chip)``.
    """
    nodes = world // NODE_RANKS
    kernel_assert(
        nodes * NODE_RANKS == world and nodes in SUPPORTED_NODES,
        f"{_ERROR_PREFIX} needs {SUPPORTED_NODES} nodes of {NODE_RANKS} LNC2 ranks, got world {world}",
    )
    inter_node = ReplicaGroup([[node * NODE_RANKS + local for node in range(nodes)] for local in range(NODE_RANKS)])
    chip = ReplicaGroup([list(range(start, start + CHIP_RANKS)) for start in range(0, world, CHIP_RANKS)])
    return inter_node, chip


def rank_scalar(rank_id: nl.NkiTensor, shift: int, scale: int = 1) -> nl.NkiTensor:
    """``(rank >> shift) * scale`` as a [1, 1] uint32 SBUF value."""
    rank_sb = nl.ndarray((1, 1), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.dma_copy(dst=rank_sb, src=rank_id[0:1, 0:1], dge_mode=nisa.dge_mode.none)
    if shift == 0 and scale == 1:
        # No Vector op: one would sit in the in-order Vector queue until this DMA lands, and the
        # scheduler can place it between the router's instructions.
        return rank_sb
    out = nl.ndarray((1, 1), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=out, data=rank_sb, op0=nl.right_shift, operand0=shift)
    if scale != 1:
        nisa.tensor_scalar(dst=out, data=out, op0=nl.multiply, operand0=scale)
    return out
