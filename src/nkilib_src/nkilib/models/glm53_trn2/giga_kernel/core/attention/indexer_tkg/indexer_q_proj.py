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

"""
GLM5.3 DSA indexer: the column-sharded query up-projection.

The first of the indexer kernels, and the only one before the query gather. Column-sharding ``wq_b``
rather than head-sharding it is the whole reason this kernel exists separately: ``q`` is 4096 wide and
only needs GATHERING afterwards, whereas the head axis is REDUCED by the per-head weighted sum, so a
head shard would force an AllReduce of the whole score instead.

No RoPE here. RoPE rotates the leading 64 of each head's 128, and a column shard need not respect
head boundaries, so it runs after the gather -- exactly as the MLA path defers its norms.
"""

import nki
import nki.isa as nisa
import nki.language as nl

from ..mla_tkg.mla_proj_primitives import linear, transpose_into_k_tiles
from .indexer_constants import get_indexer_q_proj_shape


@nki.jit
def indexer_q_proj(
    q_resid: nl.NkiTensor,
    wq_b: nl.NkiTensor,
) -> nl.NkiTensor:
    """
    Project the shared query latent up to this rank's column slice of the indexer query.

    Usage:
        Tuned for: GLM5.3 DSA indexer decode on Trn2, column-sharded wq_b
        Applicable to: any DSA indexer query up-projection sharded on its output width

    Args:
        q_resid (nl.NkiTensor): [T_q, q_lora_rank] @ HBM. The COMPLETE and **NORMALIZED** query latent,
            i.e. ``q_a_layernorm(q_a_proj(x))``. That is ``mla_decode_q_kv_up``'s ``q_latent_normed``
            output, NOT ``mla_decode_down_proj``'s ``q_latent_shard``: the down-projection's output is
            un-normalized, because the norm reduces over the axis it column-shards and so has to wait
            for the AllGather. Passing the un-normalized latent here compiles and runs, and is wrong.
            Complete because the shard splits this kernel's output, not its contraction.
        wq_b (nl.NkiTensor): [q_lora_rank, q_shard] @ HBM. This rank's columns of the indexer query
            up-projection. Its width IS the shard: pass ``index_n_heads * index_head_dim / degree``
            columns for a sharded run, or all of them to run unsharded.

    Returns:
        nl.NkiTensor: [T_q, q_shard] @ HBM. A COLUMN SLICE of the query, not a usable query. The
        caller gathers it to the full ``index_n_heads * index_head_dim`` width before anything else;
        the score kernel asserts it was handed the complete width.

    Notes:
        Deliberately no RoPE and no norm. The reference applies RoPE to the leading ``rope_dim`` of
        each head, and a column shard is not obliged to land on head boundaries, so rotating here
        would rotate whichever columns happened to fall in this slice. The score kernel rotates after
        the gather, on complete heads.

        There is also nothing to normalize: unlike the MLA path's ``q_b``, the indexer's up-projection
        consumes an already-normalized latent and the reference applies no second norm.
    """

    shapes = get_indexer_q_proj_shape(q_resid, wq_b)
    T, q_lora, q_shard = shapes.num_tokens, shapes.q_lora_rank, shapes.q_shard

    q_resid_sbuf = nl.ndarray((nl.tile_size.pmax, q_lora), dtype=shapes.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=q_resid_sbuf[0:T, 0:q_lora], src=q_resid[0:T, 0:q_lora])

    q_resid_tiles_sbuf = transpose_into_k_tiles(q_resid_sbuf[0 : nl.tile_size.pmax, 0:q_lora], T)
    q_shard_sbuf = linear(q_resid_tiles_sbuf, wq_b, T, pe_bands=True)

    # private_hbm: each program hands its own copy to the layer's gather of the column shards.
    q_out = nl.ndarray((T, q_shard), dtype=shapes.dtype, buffer=nl.private_hbm)
    nisa.dma_copy(dst=q_out[0:T, 0:q_shard], src=q_shard_sbuf[0:T, 0:q_shard])

    return q_out
