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

"""Key + payload network of the bitonic sort kernel: float rows over partitions sorted in one pass, with indices.

This is an exact bitonic sort of fp32 (key, payload) pairs, adapted to the rows over partitions of this kernel.
Every element carries an fp32 key and an fp32
integer payload through one bitonic network; a compare-exchange swaps a pair when key_a > key_b, or when the keys
are equal and payload_a > payload_b. It is exact:
  - keys move by Vector Engine min/max, which return one operand bit for bit (subnormals included); -0.0 and +0.0
    compare equal, so their order follows the payload;
  - payloads move by an add and a subtract of the swap delta: with d = payload_b - payload_a and the swap flag s,
    they become payload_a + s * d and payload_b - s * d. Payloads are integers below 2**22, so this is exact in fp32;
  - the cross-partition steps run on 128 x 128 TensorE transposes, which are bit exact for fp32 on NeuronCore-v3
    and later (not for inf on NeuronCore-v2).

Buffers are [128, W] fp32 SBUF tensors (W = tiles per batch * F) unless noted.
"""

import nki.isa as nisa
import nki.language as nl

from ._bitonic_ops import VECTOR, view_all
from ._bitonic_plan import KV_ORDER_BIT, P_MAX, AccessPattern, FlipSigns, Step, Substage, TransposedSubstages

_ORDER = float(1 << KV_ORDER_BIT)
# Columns transposed into one PSUM tile before its copy back to SBUF (a 2 KB bank of fp32).
_PSUM_GROUP = 512


def kv_choice() -> bool | None:
    """plan_sort's ``kv`` for the current target: the key + payload network needs NeuronCore-v3 or later."""
    return None if nisa.get_nc_version() >= nisa.nc_version.gen3 else False


def payload_order(descending: bool) -> float:
    """Constant added to 2 * position in the payload base: the order flag is preset descending (see encode)."""
    return _ORDER if descending else 0.0


def _contiguous(tile: nl.NkiTensor, access: AccessPattern) -> nl.NkiTensor:
    """All-partition view of the first words of ``tile`` with the shape of a planned access pattern, row-major."""
    counts = [count for _, count in access.pattern]
    pattern = []
    stride = 1
    for count in reversed(counts):
        pattern.append([stride, count])
        stride *= count
    pattern.reverse()
    return tile.ap(pattern=[[tile.get_pattern()[0][0], P_MAX]] + pattern, offset=0)


def _exchange(
    k_src: nl.NkiTensor,
    k_dst: nl.NkiTensor,
    v_src: nl.NkiTensor,
    v_dst: nl.NkiTensor,
    step: Substage,
    scratch: list[nl.NkiTensor],
) -> None:
    """Ascending compare-exchange of the (key, payload) pairs (low, high) of ``step``, from the src buffers into the
    dst buffers. ``scratch`` is three [128, W / 2] fp32 tiles."""
    ka, kb = view_all(k_src, step.low), view_all(k_src, step.high)
    va, vb = view_all(v_src, step.low), view_all(v_src, step.high)
    # The scratch holds one value per pair, shaped like the pair views where they meet them and flat for the steps
    # among scratch tiles only (scalar_tensor_tensor takes at most two free dimensions).
    pairs = 1
    for _, count in step.low.pattern:
        pairs *= count
    greater, equal, delta = (_contiguous(tile, step.low) for tile in scratch)
    flat_greater, flat_equal, flat_delta = (tile[:, 0:pairs] for tile in scratch)
    nisa.tensor_tensor(dst=greater, data1=ka, data2=kb, op=nl.greater, engine=VECTOR)
    nisa.tensor_tensor(dst=equal, data1=ka, data2=kb, op=nl.equal, engine=VECTOR)
    nisa.tensor_tensor(dst=delta, data1=vb, data2=va, op=nl.subtract, engine=VECTOR)
    # tie = delta where the keys are equal and payload_a > payload_b (delta < 0), else 0.
    nisa.scalar_tensor_tensor(
        dst=flat_equal, data=flat_delta, op0=nl.minimum, operand0=0.0, op1=nl.multiply, operand1=flat_equal
    )
    # swap = greater * delta + tie: delta when the pair swaps, else 0.
    nisa.tensor_tensor(dst=flat_greater, data1=flat_greater, data2=flat_delta, op=nl.multiply, engine=VECTOR)
    nisa.tensor_tensor(dst=flat_greater, data1=flat_greater, data2=flat_equal, op=nl.add, engine=VECTOR)
    nisa.tensor_tensor(dst=view_all(v_dst, step.low), data1=va, data2=greater, op=nl.add, engine=VECTOR)
    nisa.tensor_tensor(dst=view_all(v_dst, step.high), data1=vb, data2=greater, op=nl.subtract, engine=VECTOR)
    nisa.tensor_tensor(dst=view_all(k_dst, step.low), data1=ka, data2=kb, op=nl.minimum, engine=VECTOR)
    nisa.tensor_tensor(dst=view_all(k_dst, step.high), data1=ka, data2=kb, op=nl.maximum, engine=VECTOR)


def _transpose(src: nl.NkiTensor, dst: nl.NkiTensor, engine) -> None:
    """dst = src with every 128 x 128 block transposed on TensorE, copied back from PSUM by ``engine``."""
    width = src.shape[1]
    for start in range(0, width, _PSUM_GROUP):
        cols = min(_PSUM_GROUP, width - start)
        staged = nl.ndarray((P_MAX, cols), dtype=nl.float32, buffer=nl.psum)
        for block in range(0, cols, P_MAX):
            nisa.nc_transpose(
                dst=staged[:, block : block + P_MAX],
                data=src[:, start + block : start + block + P_MAX],
                engine=nisa.tensor_engine,
            )
        nisa.tensor_copy(dst=dst[:, start : start + cols], src=staged, engine=engine)


def _flip(buffer: nl.NkiTensor, masks: nl.NkiTensor, col: int) -> None:
    """Negate the partitions of ``buffer`` (fp32) that sign-mask column ``col`` selects (an XOR of the sign bit)."""
    bits = buffer.view(nl.uint32)
    nisa.tensor_scalar(dst=bits, data=bits, op0=nl.bitwise_xor, operand0=masks[:, col : col + 1], engine=VECTOR)


def run_network(
    keys: list[nl.NkiTensor],
    payloads: list[nl.NkiTensor],
    steps: tuple[Step, ...],
    masks: nl.NkiTensor,
    columns: dict[tuple[int, ...], int],
    scratch: list[nl.NkiTensor],
) -> int:
    """Run the key + payload network on keys[0], payloads[0], ping-ponging with keys[1], payloads[1].

    Returns the index of the pair of buffers that holds the result. Transposed steps move both buffers into the
    other pair, run their substages there and move back; keys are copied from PSUM by the Vector Engine and the
    integer payloads by the Scalar Engine, so the two copies overlap.
    """
    cur = 0
    for step in steps:
        if isinstance(step, FlipSigns):
            _flip(keys[cur], masks, columns[step.bits])
            _flip(payloads[cur], masks, columns[step.bits])
        elif isinstance(step, Substage):
            _exchange(keys[cur], keys[1 - cur], payloads[cur], payloads[1 - cur], step, scratch)
            cur = 1 - cur
        elif isinstance(step, TransposedSubstages):
            _transpose(keys[cur], keys[1 - cur], VECTOR)
            _transpose(payloads[cur], payloads[1 - cur], nisa.scalar_engine)
            cur = 1 - cur
            for sub in step.substages:
                _exchange(keys[cur], keys[1 - cur], payloads[cur], payloads[1 - cur], sub, scratch)
                cur = 1 - cur
            _transpose(keys[cur], keys[1 - cur], VECTOR)
            _transpose(payloads[cur], payloads[1 - cur], nisa.scalar_engine)
            cur = 1 - cur
        else:
            raise TypeError(f"the key + payload network has no step {step!r}")
    return cur


def nan_flags(dst: nl.NkiTensor, rows: nl.NkiTensor) -> None:
    """dst (fp32) = 1.0 where the fp32 ``rows`` hold NaN, else 0.0."""
    nisa.tensor_tensor(dst=dst, data1=rows, data2=rows, op=nl.not_equal, engine=VECTOR)


def encode(
    keys: nl.NkiTensor,
    payloads: nl.NkiTensor,
    rows: nl.NkiTensor,
    base: nl.NkiTensor,
    specials: nl.NkiTensor,
    pos_inf: int,
    neg_inf: int,
    descending: bool,
    sign_bits: nl.NkiTensor,
    past: nl.NkiTensor | None,
) -> None:
    """Keys and payloads of a batch, in the order torch.sort gives. ``payloads`` must already hold nan_flags(rows).

    rows: fp32 values (16-bit inputs convert exactly, signed zeros included); base: 2 * position (+ 2**21
    descending, see payload_order); specials: [128, 3] fp32 constants, +inf in column ``pos_inf`` and -inf in
    ``neg_inf``; sign_bits: uint32 scratch; past: uint32 0/1 at positions past the row.

    The key is x + 0.0 ascending (both zeros become +0.0) and 0.0 - x descending; min / max ignore a NaN operand, so
    NaN becomes +inf ascending and -inf descending; past positions get +inf. The payload is 2 * position + sign bit
    + 2**21 * order flag; the flag is set for NaN ascending and for every number descending (so NaN follows +inf
    ascending and precedes it descending), and for every past position (which sort last). Equal keys keep their
    positions, so the result is stable.
    """
    if descending:
        nisa.tensor_scalar(
            dst=keys,
            data=rows,
            op0=nl.subtract,
            operand0=0.0,
            reverse0=True,
            op1=nl.maximum,
            operand1=specials[:, neg_inf : neg_inf + 1],
            engine=VECTOR,
        )
    else:
        nisa.tensor_scalar(
            dst=keys,
            data=rows,
            op0=nl.add,
            operand0=0.0,
            op1=nl.minimum,
            operand1=specials[:, pos_inf : pos_inf + 1],
            engine=VECTOR,
        )
    if past is not None:
        inf = specials.ap(pattern=[[specials.get_pattern()[0][0], P_MAX], [0, keys.shape[1]]], offset=pos_inf)
        nisa.tensor_copy_predicated(dst=keys, src=inf, predicate=past)
        # Order flag: NaN or past ascending; descending the base presets it, and NaN clears it unless past.
        op = nl.greater if descending else nl.maximum
        nisa.tensor_tensor(dst=payloads, data1=payloads, data2=past, op=op, engine=VECTOR)
    nisa.scalar_tensor_tensor(
        dst=payloads,
        data=payloads,
        op0=nl.multiply,
        operand0=-_ORDER if descending else _ORDER,
        op1=nl.add,
        operand1=base,
    )
    nisa.tensor_scalar(dst=sign_bits, data=rows.view(nl.uint32), op0=nl.right_shift, operand0=31, engine=VECTOR)
    nisa.tensor_tensor(dst=payloads, data1=payloads, data2=sign_bits, op=nl.add, engine=VECTOR)


def decode_index(index: nl.NkiTensor, payload_bits: nl.NkiTensor, payloads: nl.NkiTensor, index_bits: int) -> None:
    """index (uint32) = position field of the sorted payloads; payload_bits (uint32) gets the payloads as integers."""
    nisa.tensor_copy(dst=payload_bits, src=payloads, engine=VECTOR)
    nisa.tensor_scalar(
        dst=index,
        data=payload_bits,
        op0=nl.right_shift,
        operand0=1,
        op1=nl.bitwise_and,
        operand1=(1 << index_bits) - 1,
        engine=VECTOR,
    )


def decode_values(values: nl.NkiTensor, keys: nl.NkiTensor, payload_bits: nl.NkiTensor, descending: bool) -> None:
    """Sorted values from the sorted keys and the sign bits of the payloads.

    values: the input dtype (fp32 values may alias keys); keys: fp32, overwritten (negated back descending, with
    the sign bit); payload_bits: uint32 integer payloads, overwritten. Every zero key is +0.0 (encode), so OR-ing
    the element's sign bit restores -0.0 and changes nothing else; 16-bit values then convert back exactly.
    """
    if descending:
        nisa.tensor_scalar(dst=keys, data=keys, op0=nl.subtract, operand0=0.0, reverse0=True, engine=VECTOR)
    nisa.tensor_scalar(
        dst=payload_bits,
        data=payload_bits,
        op0=nl.bitwise_and,
        operand0=1,
        op1=nl.left_shift,
        operand1=31,
        engine=VECTOR,
    )
    key_bits = keys.view(nl.uint32)
    nisa.tensor_tensor(dst=key_bits, data1=key_bits, data2=payload_bits, op=nl.bitwise_or, engine=VECTOR)
    if values is not keys:
        nisa.tensor_copy(dst=values, src=keys, engine=VECTOR)
