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
GLM5.3 MLA decode: quantize this step's new latent rows into the packed cache layout and scatter them
into the paged cache. Used by ``mla_decode_attention``.
"""

import math

import nki.isa as nisa
import nki.language as nl

from .kv_row_layout import LATENT_DTYPE, LATENT_MAX, latent_write_slices
from .mla_decode_constants import P_MAX, MlaDecodeShape


def quantize_new_rows(
    kv_row_new: nl.NkiTensor,
    kv_scale: float,
    mla: MlaDecodeShape,
) -> nl.NkiTensor:
    """
    Pack this step's logical bf16 rows into the cache's byte layout, quantizing the latent to fp8.

    Returns [P_MAX, kv_row_bytes] uint8 @ SBUF, row ``s * spec + i`` on partition ``s * spec + i``.

    Five Vector ops over ~1,150 elements per partition, ONCE per invocation -- negligible against a
    kernel that issues thousands of PE transposes. The clamp is what makes it safe: the simulator's
    fp32 -> fp8 cast is a plain numpy astype that does not match the hardware conversion, and numpy
    can yield a non-finite encoding for an out-of-range E4M3 value. One non-finite latent would
    poison an entire score row and the whole softmax denominator, so the selected format's finite
    range is enforced rather than assumed.
    """
    n_new, C, R = mla.num_tokens, mla.kv_lora_dim, mla.qk_rope_dim
    row_b = mla.kv_row_bytes
    inv_scale = 1.0 / kv_scale

    src = nl.ndarray((P_MAX, R + C), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=src[0:n_new, 0 : R + C],
        src=kv_row_new.reshape((n_new, R + C))[0:n_new, 0 : R + C],
        dge_mode=nisa.dge_mode.none,
    )

    packed = nl.ndarray((P_MAX, row_b), dtype=nl.uint8, buffer=nl.sbuf)
    # Partitions past n_new are never scattered, but zeroing keeps them finite in every view.
    nisa.memset(dst=packed[0:P_MAX, 0:row_b], value=0.0)
    packed_bf = packed.view(nl.bfloat16)
    packed_f8 = packed.view(LATENT_DTYPE)

    # k_pe, pre-divided by kv_scale so the score matmul's single scalar undoes both halves. Exact in
    # bf16 because kv_scale is required to be a power of two.
    nisa.activation(dst=packed_bf[0:n_new, 0:R], op=nl.copy, data=src[0:n_new, 0:R], scale=inv_scale)

    # Scale and clamp the upper end in one pass over the whole latent.
    tmp = nl.ndarray((P_MAX, C), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=tmp[0:n_new, 0:C],
        data=src[0:n_new, R : R + C],
        op0=nl.multiply,
        operand0=inv_scale,
        op1=nl.minimum,
        operand1=LATENT_MAX,
    )

    # Clamp the lower end and cast to fp8, writing into the PERMUTED byte order. Each op covers 128
    # latent dims at destination stride 2; the offsets come from kv_row_layout so they cannot drift
    # from the reader's expectation.
    for dst_byte, src_dim in latent_write_slices():
        nisa.tensor_scalar(
            dst=packed_f8.slice(1, start=dst_byte, end=dst_byte + 255, step=2)[0:n_new],
            data=tmp[0:n_new, src_dim : src_dim + 128],
            op0=nl.maximum,
            operand0=-LATENT_MAX,
        )
    return packed


def update_kv_cache(
    kv_cache: nl.NkiTensor,
    packed_new: nl.NkiTensor,
    new_slot_mapping: nl.NkiTensor,
    mla: MlaDecodeShape,
) -> None:
    """
    Write this step's packed rows into the paged cache.

    The rows are ALSO appended in band for this step's own scoring, so nothing here is read back by
    the gather below. That is deliberate: an indirect write followed by an indirect read of the same
    HBM tensor with a different index vector has no ordering guarantee this repo relies on anywhere,
    and keeping the sibling keys out of the gather removes the question instead of betting on it.

    A negative slot skips its write, which is how a caller drops a row for a sequence that has no
    token this step.
    """
    n_new = mla.num_tokens
    row_b = mla.kv_row_bytes

    slots_i32 = nl.ndarray((P_MAX, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=slots_i32[0:n_new, 0:1], src=new_slot_mapping.reshape((n_new, 1))[0:n_new, 0:1], dge_mode=nisa.dge_mode.none
    )

    """
    A negative slot must become an explicitly OUT-OF-RANGE row before it reaches the indirect DMA.

    The offset table is unsigned, and casting int32 -> uint32 goes through an fp32 intermediate whose
    integer cast SATURATES rather than wraps -- so -1 would arrive as 0 and this write would clobber
    physical cache row 0 for every row with no home on this rank. Under round-robin block ownership
    that is the common case rather than a corner: the block holding the newest positions belongs to
    exactly one CP rank, so on every other rank ALL of the new rows are homeless.
    """
    # The sentinel must be out of range for the ALLOCATION, not merely for this VIEW.
    #
    # nki bounds an indirect DMA by ``_tensor_shape[_indirect_dim]`` (isa/_advanced.py), and
    # ``_tensor_shape`` is built from ``_storage_shape`` (language/tensor.py), which ``[i]``,
    # ``reshape`` and ``ap`` all propagate from the parent allocation. So when a caller hands this
    # kernel one layer of a stacked cache -- ``kv_cache_all[i]`` in the multi-layer decode kernel --
    # the bound is ``num_layers * num_cache_rows`` and ``mla.oob_row`` is a PERFECTLY VALID index.
    # The write is then not skipped: every homeless row lands in the NEXT layer's cache row 0, and on
    # the last layer one row past the end of the whole tensor. Row 0 is a row the next layer attends
    # to, so this silently corrupts it, and because the scatter is unordered with respect to that
    # layer's gather the damage varies from run to run.
    #
    # ``mla.oob_row`` stays as it is for the GATHER, whose snake table is staged through uint16 and
    # could not hold a stacked bound. Only this scatter needs the wider sentinel.
    storage_rows = int(math.prod(kv_cache._storage_shape)) // row_b
    oob_scatter = max(mla.oob_row, storage_rows)
    invalid = nl.ndarray((P_MAX, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(invalid[0:n_new, 0:1], slots_i32[0:n_new, 0:1], op0=nl.less, operand0=0.0)
    nisa.scalar_tensor_tensor(
        dst=slots_i32[0:n_new, 0:1],
        data=invalid[0:n_new, 0:1],
        op0=nl.multiply,
        operand0=float(oob_scatter),
        op1=nl.maximum,
        operand1=slots_i32[0:n_new, 0:1],
    )
    slots = nl.ndarray((P_MAX, 1), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=slots[0:n_new, 0:1], src=slots_i32[0:n_new, 0:1])

    # Both sides are uint8, so this scatter performs no cast. That matters: the same-dtype guard that
    # protects the batched 2-D indirect form does NOT apply to this 1-D form, and a general dma_copy
    # would silently cast through fp32 -- writing unscaled, unclamped values into the cache.
    cache_rows = kv_cache.reshape((mla.num_cache_rows, row_b))
    nisa.dma_copy(
        dst=cache_rows.ap(
            pattern=[[row_b, n_new], [1, row_b]],
            offset=0,
            vector_offset=slots[0:n_new, 0:1],
            indirect_dim=0,
        ),
        src=packed_new[0:n_new, 0:row_b],
        oob_mode=nisa.oob_mode.skip,
    )
