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

"""PyTorch reference for the GLM5.3 MTP draft prologue composition.

Calls the two component references rather than restating their arithmetic, so it cannot agree with
the kernel while disagreeing with the pieces. Both collectives go through the real process group in
GROUP ORDER, which is what makes the rank-variant scalars and this rank's column offset observable.
"""

import numpy as np
import torch

from ...core.mtp_embed.mtp_embed_gather_torch import glm53_mtp_embed_gather_torch_ref
from ...core.mtp_prologue.mtp_prologue_torch import mtp_prologue_torch_ref
from ..collectives.distributed_adapter import get_pg


def glm53_mtp_draft_prologue_trn2_torch_ref(
    token_ids: np.ndarray,
    embed_table: np.ndarray,
    vocab_base: np.ndarray,
    seq_base: np.ndarray,
    previous_hidden: np.ndarray,
    positions: np.ndarray,
    enorm_weights: np.ndarray,
    hnorm_weights: np.ndarray,
    eh_proj_weights: np.ndarray,
    embed_replica_group=None,
    hidden_replica_group=None,
    num_rows: int = 1,
    eps: float = 1e-5,
    output_dtype=None,
) -> dict:
    """Reference matching ``glm53_mtp_draft_prologue_trn2_kernel``. Signature matches the kernel.

    Computation:
        e = all_reduce_add(embed_table[id - vocab_base] or 0, embed_replica_group)
        x = concat(enorm(e * (positions != 0)), hnorm(previous_hidden)) @ eh_proj
        x = all_gather(x, hidden_replica_group, dim=1)

    Returns:
        dict with "out": [T, H] the layer-78 block's x_shard, identical across the hidden group.
    """
    # Cast in NUMPY: bf16 kernel inputs arrive as ml_dtypes.bfloat16, which torch.as_tensor rejects.
    hidden_np = np.asarray(previous_hidden, dtype=np.float32)
    T = num_rows

    embeds = glm53_mtp_embed_gather_torch_ref(
        token_ids=token_ids,
        embed_table=embed_table,
        vocab_base=vocab_base,
        seq_base=seq_base,
        embed_replica_group=embed_replica_group,
        num_rows=T,
        output_dtype=np.float32,
    )["out"]

    # The component reference rounds through bfloat16 itself, mirroring the kernel's staging tiles.
    local = mtp_prologue_torch_ref(
        inputs_embeds=embeds,
        previous_hidden=hidden_np,
        positions=np.asarray(positions),
        enorm_weights=np.asarray(enorm_weights, dtype=np.float32),
        hnorm_weights=np.asarray(hnorm_weights, dtype=np.float32),
        eh_proj_weights=np.asarray(eh_proj_weights, dtype=np.float32),
        eps=eps,
        output_dtype="float32",
    )["out"]

    # A CONCAT, not a sum: each column is already a finished dot product over the full 2H.
    pg = get_pg(hidden_replica_group)
    world = torch.distributed.get_world_size(group=pg)
    gathered = [torch.zeros_like(local) for _ in range(world)]
    torch.distributed.all_gather(gathered, local.contiguous(), group=pg)
    assembled = torch.cat(gathered, dim=1)

    if output_dtype is None:
        out_np = np.asarray(previous_hidden).dtype
    elif isinstance(output_dtype, str):
        out_np = np.dtype(output_dtype)
    else:
        out_np = output_dtype
    return {"out": assembled.numpy().astype(out_np)}
