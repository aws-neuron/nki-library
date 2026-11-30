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
GLM5.3 DSA indexer: the additive key-residency mask, built ONCE per decode step.

``indexer_kv_score`` scores every key of this rank's contiguous cache slice, live or not, and drops the
keys at or beyond this step's base position by ADDING ``-MASK_BOUND`` to them on the way out of PSUM
(see that module for why the range is cut at ``positions[0]`` and why the mask is an add, not a clamp).
The mask depends only on ``positions[0] - key_base``, which is the same for every indexer layer of a
step, so building it inside the score loop -- one ``[T_q, 512]`` compare per chunk on 8 of the Vector
engine's 128 lanes -- would repeat the same computation in every indexer layer of the step.

This kernel builds it once, on all 128 lanes, in the layout the score loop's head sum lands in --
``[128, (num_keys / 128) * num_tokens]`` fp32, element ``[p, tile * num_tokens + t]`` belonging to key
``tile * 128 + p`` (the same value repeated for every token ``t``) -- so the loop DMAs one block of it
and adds it to the head-sum PSUM tile elementwise, on 128 lanes. Bit-identical to the in-loop form: a
kept key adds ``0.0``, a dropped key adds ``-MASK_BOUND`` and rounds back to exactly ``-MASK_BOUND``.
"""

import nki
import nki.isa as nisa
import nki.language as nl

from ...utils.kernel_assert import kernel_assert
from .indexer_constants import MASK_BOUND, P_MAX


@nki.jit
def indexer_residency_mask(
    positions: nl.NkiTensor,
    num_keys: int,
    num_tokens: int,
    key_base: int,
    mask_out: nl.NkiTensor = None,
) -> nl.NkiTensor:
    """
    Build the additive residency mask for one rank's key slice.

    Usage:
        Tuned for: GLM5.3 DSA indexer decode on Trn2, once per step per rank
        Applicable to: any contiguous key shard whose keep threshold is one position

    Args:
        positions (nl.NkiTensor): [>= 1] int32 @ HBM. Absolute position of this step's tokens; only
            element 0 is read, as the base of the step's contiguous token block.
        num_keys (int): Keys in this rank's cache slice. Must be a multiple of ``P_MAX``.
        num_tokens (int): Query rows the score kernel emits; each key's value is repeated per token.
        key_base (int): Global position of local key 0.
        mask_out (nl.NkiTensor): [P_MAX, (num_keys / P_MAX) * num_tokens] fp32 @ HBM to write the mask
            into, or None to allocate it in shared HBM. Caller-owned so that one tensor can stack the
            masks of several sequences.

    Returns:
        nl.NkiTensor: [P_MAX, (num_keys / P_MAX) * num_tokens] fp32 @ HBM, key-major as described in
        the module docstring: ``0.0`` where ``key_base + tile * P_MAX + p < positions[0]``, ``-MASK_BOUND``
        elsewhere: ``mask_out`` when given. shared_hbm so the kernel can also run standalone (a kernel
        output must be shared); it is only ever read by DMA, never by a collective.
    """
    kernel_assert(num_keys % P_MAX == 0, f"num_keys={num_keys} must be a multiple of {P_MAX}")
    kernel_assert(1 <= num_tokens <= P_MAX, f"num_tokens={num_tokens} must be in [1, {P_MAX}]")
    n_tiles = num_keys // P_MAX

    base_i32 = nl.ndarray((P_MAX, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=base_i32[0:P_MAX, 0:1], src=positions[0:1].reshape((1, 1)).broadcast(0, P_MAX))
    base_sbuf = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=base_sbuf, src=base_i32)

    # key_pos[p, tile] = key_base + tile * P_MAX + p: partition = key within its 128-key tile.
    key_pos_i32 = nl.ndarray((P_MAX, n_tiles), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(key_pos_i32, pattern=[[P_MAX, n_tiles]], offset=key_base, channel_multiplier=1)
    key_pos_sbuf = nl.ndarray((P_MAX, n_tiles), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=key_pos_sbuf, src=key_pos_i32)

    # (key_pos >= base) * -MASK_BOUND: exactly 0.0 for a kept key, exactly -MASK_BOUND for a dropped one.
    mask_tile_sbuf = nl.ndarray((P_MAX, n_tiles), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=mask_tile_sbuf,
        data=key_pos_sbuf,
        op0=nl.greater_equal,
        operand0=base_sbuf,
        op1=nl.multiply,
        operand1=-MASK_BOUND,
        engine=nisa.engine.vector,
    )

    # Repeat each tile's column once per token so the loop's eviction is a same-shape add: column
    # tile * num_tokens + t. num_tokens tiny copies of n_tiles elements per partition.
    mask_sbuf = nl.ndarray((P_MAX, n_tiles, num_tokens), dtype=nl.float32, buffer=nl.sbuf)
    for t in range(num_tokens):
        nisa.tensor_copy(dst=mask_sbuf[0:P_MAX, 0:n_tiles, t], src=mask_tile_sbuf)

    mask_add = mask_out
    if mask_add is None:
        mask_add = nl.ndarray((P_MAX, n_tiles * num_tokens), dtype=nl.float32, buffer=nl.shared_hbm)
    kernel_assert(
        tuple(mask_add.shape) == (P_MAX, n_tiles * num_tokens),
        f"mask_out must be ({P_MAX}, {n_tiles * num_tokens}), got {mask_add.shape}",
    )
    nisa.dma_copy(dst=mask_add, src=mask_sbuf.reshape((P_MAX, n_tiles * num_tokens)))
    return mask_add
