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

"""PyTorch reference for the GLM5.3 vocab-sharded embedding gather.

The reference deliberately does NOT reproduce the kernel's ``oob_mode.skip`` trick. It builds each
rank's contribution with plain boolean-masked indexing, ALL-GATHERS the contributions in group
order, and sums them -- so the kernel's claim (that an out-of-range index moves no bytes and
therefore leaves the memset zero in place) is something the reference can falsify rather than
restate.

Gathering in GROUP ORDER is also what independently pins ``vocab_base`` and ``seq_base``, the two
rank-variant inputs and the only places a folded Python int would hide. A reference that simply
returned ``global_table[id]`` would pass on the rank that happens to own the id no matter what
those two scalars said.

There is no tolerance story. Exactly one rank contributes a non-zero row and every other
contributes exact zeros, so the reduced result is BIT-IDENTICAL to the table row -- any difference
is a bug, not rounding.
"""

import numpy as np
import torch

from ...experimental.collectives.distributed_adapter import get_pg


def glm53_mtp_embed_gather_torch_ref(
    token_ids: np.ndarray,
    embed_table: np.ndarray,
    vocab_base: np.ndarray,
    seq_base: np.ndarray,
    embed_replica_group=None,
    num_rows: int = 1,
    output_dtype=None,
) -> dict:
    """Reference matching ``glm53_mtp_embed_gather``. Signature matches the kernel.

    Computation:
        ids     = token_ids[seq_base : seq_base + T]
        local   = ids - vocab_base
        mine    = (0 <= local) & (local < V_s)
        mine_x  = embed_table[local] where mine, else 0
        out     = sum over the group of every rank's mine_x

    Dimensions:
        T: rows this rank embeds
        V_s: this rank's vocab slice
        H: hidden size

    Args:
        token_ids: [T_all, 1] int global ids, replicated across the group.
        embed_table: [V_s, H] this rank's vocab slice.
        vocab_base: [1, 1] int32 global id of this rank's row 0.
        seq_base: [1, 1] int32 first ``token_ids`` row this rank wants.
        embed_replica_group: the ReplicaGroup naming every rank that holds part of the vocab.
        num_rows: T.
        output_dtype: output dtype; None means ``embed_table``'s.

    Returns:
        dict with "out": [T, H] the assembled embedding, identical on every rank of the group.
    """
    pg = get_pg(embed_replica_group)

    # Cast in NUMPY, not torch: the collective framework hands the reference raw kernel inputs, so
    # a bf16 array arrives as ml_dtypes.bfloat16, which torch.as_tensor rejects outright.
    table = torch.from_numpy(np.asarray(embed_table, dtype=np.float32))
    V_s, H = table.shape
    T = num_rows

    base = int(np.asarray(vocab_base).reshape(-1)[0])
    start = int(np.asarray(seq_base).reshape(-1)[0])

    ids = torch.from_numpy(np.asarray(token_ids).reshape(-1).astype(np.int64))[start : start + T]
    local = ids - base
    mine = (local >= 0) & (local < V_s)

    # Clamp only to keep the index legal for rows that `mine` then discards. The clamp must NOT be
    # what decides the value: a negative local index is a different rank's id, not row 0.
    contribution = torch.zeros((T, H), dtype=torch.float32)
    rows = table[local.clamp(0, V_s - 1)]
    contribution[mine] = rows[mine]

    world = torch.distributed.get_world_size(group=pg)
    gathered = [torch.zeros_like(contribution) for _ in range(world)]
    torch.distributed.all_gather(gathered, contribution.contiguous(), group=pg)
    assembled = torch.stack(gathered, dim=0).sum(dim=0)

    if output_dtype is None:
        out_np = np.asarray(embed_table).dtype
    elif isinstance(output_dtype, str):
        out_np = np.dtype(output_dtype)
    else:
        out_np = output_dtype
    return {"out": assembled.numpy().astype(out_np)}
