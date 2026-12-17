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

"""Trace-time checks for replica group layouts that kernels do not support."""

import os

import nki.isa as nisa

from .kernel_assert import kernel_assert

CROSS_NODE_RING_MAX_BYTES = 512 * 1024
RANKS_PER_NODE_ENV = "NKILIB_RANKS_PER_NODE"


def ranks_per_node_from_env():
    """
    Return the number of collective ranks per node, or None when it is unknown.

    Ranks are numbered node by node, so rank r is on node r // ranks_per_node. Read, in order:
    NKILIB_RANKS_PER_NODE, LOCAL_WORLD_SIZE (torchrun), NEURON_PJRT_PROCESSES_NUM_DEVICES (JAX, used when every
    process has the same device count).

    Returns:
        int or None: Ranks per node, or None when no source is set.
    """
    for key in (RANKS_PER_NODE_ENV, "LOCAL_WORLD_SIZE"):
        val = os.environ.get(key, "").strip()
        if val:
            kernel_assert(val.isdigit() and int(val) > 0, f"{key} must be a positive integer, got {val!r}")
            return int(val)
    counts = [c.strip() for c in os.environ.get("NEURON_PJRT_PROCESSES_NUM_DEVICES", "").split(",") if c.strip()]
    if counts and all(c.isdigit() for c in counts) and len(set(counts)) == 1 and int(counts[0]) > 0:
        return int(counts[0])
    return None


def check_cross_node_ring(nbytes, replica_groups, is_nc_v4, ranks_per_node, message):
    """
    Fail with message when nbytes is above CROSS_NODE_RING_MAX_BYTES and a replica group spans nodes.

    Does nothing when ranks_per_node is None.

    Args:
        nbytes (int): Bytes per ring step.
        replica_groups (tuple): Replica groups of the ring, a tuple of tuples of ranks.
        is_nc_v4 (bool): Whether the target is NeuronCore-v4.
        ranks_per_node (int): Ranks per node, or None when unknown.
        message (str): Error message; the replica group and ranks per node are appended.
    """
    if not is_nc_v4 or ranks_per_node is None or nbytes <= CROSS_NODE_RING_MAX_BYTES:
        return
    for group in replica_groups:
        kernel_assert(
            len(group) <= 2 or len({int(rank) // ranks_per_node for rank in group}) == 1,
            f"{message} Replica group {tuple(group)}, {ranks_per_node} ranks per node "
            f"(set {RANKS_PER_NODE_ENV} if that is wrong).",
        )


def assert_cross_node_ring_supported(nbytes, replica_groups, message):
    """
    Trace-time entry point for kernels: check_cross_node_ring for the trace target and the environment.

    Args:
        nbytes (int): Bytes per ring step.
        replica_groups (tuple): Replica groups of the ring, a tuple of tuples of ranks.
        message (str): Error message; the replica group and ranks per node are appended.
    """
    check_cross_node_ring(
        nbytes=nbytes,
        replica_groups=replica_groups,
        is_nc_v4=nisa.get_nc_version() == nisa.nc_version.gen4,
        ranks_per_node=ranks_per_node_from_env(),
        message=message,
    )
