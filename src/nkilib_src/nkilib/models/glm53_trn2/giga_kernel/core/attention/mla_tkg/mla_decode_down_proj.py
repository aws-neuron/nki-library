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
GLM5.3 MLA decode: the two column-sharded down-projections that open the layer.

Both projections contract the SAME hidden states, so they share one transpose of hidden onto
partitions -- which is the only reason to fuse them into a single kernel. Neither output is usable
yet: each is this rank's column slice, and the caller must AllGather both before the norms can run.
"""

import nki
import nki.isa as nisa
import nki.language as nl

from .mla_decode_constants import F_MAX, P_MAX
from .mla_proj_constants import DownProjShape, get_down_proj_shape
from .mla_proj_primitives import (
    linear,
    load_gamma_broadcast,
    load_weight_columns,
    rmsnorm_inplace,
    transpose_into_k_tiles,
)


@nki.jit
def mla_decode_down_proj(
    hidden_states: nl.NkiTensor,
    wq_a: nl.NkiTensor,
    wkv_a: nl.NkiTensor,
    input_norm_w: nl.NkiTensor | None = None,
    norm_eps: float = 1e-6,
    out_pair_sbuf: nl.NkiTensor | None = None,
) -> tuple[nl.NkiTensor, nl.NkiTensor]:
    """
    Project hidden states down to this rank's column slice of the query latent and the cache row.

    Usage:
        Tuned for: GLM5.3 MLA decode on Trn2, both outputs column-sharded over the attention token group
        Applicable to: any MLA down-projection pair sharded on its output width

    Args:
        hidden_states (nl.NkiTensor): [T, hidden] @ HBM. This step's residual stream, with hidden
            COMPLETE. The column shard splits the projections' outputs, not their contraction, so
            every rank needs the whole hidden width -- which is why the caller AllGathers the
            token-sharded residual stream before calling this.
        wq_a (nl.NkiTensor): [hidden, q_lora_shard] @ HBM. This rank's columns of the query
            down-projection. Its width IS the shard: the decode gigakernel passes ``q_lora_rank`` over
            its token group (256 columns at CP8, 128 at CP4), or pass all of them to run unsharded.
        wkv_a (nl.NkiTensor): [hidden, kv_row_shard] @ HBM. This rank's columns of the KV
            down-projection.
        input_norm_w (nl.NkiTensor | None): [1, hidden] fp32 @ HBM, optional. When given, the layer's
            input RMSNorm is folded into the hidden load. Safe to shard-fold here (unlike the two
            output norms) because it reduces over hidden, which is NOT sharded.
        norm_eps (float): Epsilon for the input RMSNorm.
        out_pair_sbuf (nl.NkiTensor | None): [T, q_lora_shard + kv_row_shard] @ SBUF, optional. When
            given, both projections land here side by side, query latent first, and stay in SBUF:
            the caller's SBUF collective reads them without a round trip through HBM.

    Returns:
        tuple[nl.NkiTensor, nl.NkiTensor]:
            - q_latent_shard [T, q_lora_shard] @ HBM. PARTIAL: AllGather before use.
            - kv_row_shard [T, kv_row_shard] @ HBM. PARTIAL: AllGather before use.

    Notes:
        Neither output is normalized. Both norms reduce over the axis this kernel shards, so applying
        them here would need an AllReduce of the partial sum-of-squares -- strictly more collective
        traffic than gathering the (much narrower) projection output and norming redundantly. The
        second kernel asserts it was handed complete widths so that a forgotten AllGather fails loudly
        rather than silently scaling the norm by the shard degree.

        A narrow shard makes the weight DMA inefficient: below 32 columns a bf16 row is under the
        64-byte minimum transaction and part of every weight read is wasted, which is the reason a very
        fine column shard stops paying for itself.

        With ``out_pair_sbuf`` and a combined width within one PSUM bank, the two projections run as
        one ``[hidden, q + kv]`` pass; otherwise they run as two.
    """

    shapes = get_down_proj_shape(hidden_states, wq_a, wkv_a)
    T = shapes.num_tokens

    hidden_sbuf = _load_hidden(hidden_states, input_norm_w, norm_eps, shapes)

    # Hidden onto partitions once, then reused by both projections.
    hidden_tiles_sbuf = transpose_into_k_tiles(hidden_sbuf, T)

    q, kv = shapes.q_lora_shard, shapes.kv_row_shard
    if out_pair_sbuf is not None and q + kv <= F_MAX and shapes.hidden % P_MAX == 0:
        # Both projections as one [hidden, q + kv] pass: at these widths every matmul is mostly its
        # fixed cost, so one pass over the k-tiles costs about what one of the two did.
        pair_sbuf = linear(hidden_tiles_sbuf, None, T, pe_bands=True, w_tiles_sbuf=load_weight_columns((wq_a, wkv_a)))
        nisa.tensor_copy(dst=out_pair_sbuf[0:T, 0 : q + kv], src=pair_sbuf[0:T, 0 : q + kv])
        return out_pair_sbuf[0:T, 0:q], out_pair_sbuf[0:T, q : q + kv]

    q_latent_sbuf = linear(hidden_tiles_sbuf, wq_a, T, pe_bands=True)
    kv_row_sbuf = linear(hidden_tiles_sbuf, wkv_a, T, pe_bands=True)

    if out_pair_sbuf is not None:
        nisa.tensor_copy(dst=out_pair_sbuf[0:T, 0:q], src=q_latent_sbuf[0:T, 0:q])
        nisa.tensor_copy(dst=out_pair_sbuf[0:T, q : q + kv], src=kv_row_sbuf[0:T, 0:kv])
        return out_pair_sbuf[0:T, 0:q], out_pair_sbuf[0:T, q : q + kv]

    q_latent_out = nl.ndarray((T, shapes.q_lora_shard), dtype=shapes.dtype, buffer=nl.shared_hbm)
    kv_row_out = nl.ndarray((T, shapes.kv_row_shard), dtype=shapes.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=q_latent_out[0:T, 0 : shapes.q_lora_shard], src=q_latent_sbuf[0:T, 0 : shapes.q_lora_shard])
    nisa.dma_copy(dst=kv_row_out[0:T, 0 : shapes.kv_row_shard], src=kv_row_sbuf[0:T, 0 : shapes.kv_row_shard])

    return q_latent_out, kv_row_out


def _load_hidden(
    hidden_states: nl.NkiTensor,
    input_norm_w: nl.NkiTensor | None,
    eps: float,
    shapes: DownProjShape,
) -> nl.NkiTensor:
    """Loads hidden states to SBUF, applying the layer's input RMSNorm when ``input_norm_w`` is given."""

    T, hidden = shapes.num_tokens, shapes.hidden

    hidden_sbuf = nl.ndarray((P_MAX, hidden), dtype=shapes.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=hidden_sbuf[0:T, 0:hidden], src=hidden_states[0:T, 0:hidden], dge_mode=nisa.dge_mode.none)

    if input_norm_w is not None:
        gamma_sbuf = load_gamma_broadcast(input_norm_w, T)
        rmsnorm_inplace(hidden_sbuf[0:P_MAX, 0:hidden], gamma_sbuf, T, eps)

    return hidden_sbuf
