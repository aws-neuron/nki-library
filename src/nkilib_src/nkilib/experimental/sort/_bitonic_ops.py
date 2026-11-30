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

"""Device building blocks of the bitonic sort kernel: sortable keys, network words, the network itself and the
gathers that move per-element data between passes. Buffers are [128, W] uint32 SBUF tensors unless noted."""

import nki.isa as nisa
import nki.language as nl

from ._bitonic_plan import (
    DMA_GATHER_COLUMNS,
    GATHER_CHUNK,
    P_MAX,
    QUADRANT,
    AccessPattern,
    CrossSubstage,
    FlipSigns,
    Step,
    Substage,
)

VECTOR = nisa.vector_engine
_SIGN_SHIFT = 31
SIGN_BIT = 0x80000000
ALL_ONES = 0xFFFFFFFF
# 31-bit words below 2**30 map to negative fp32 patterns: w ^ 0xBFFFFFFF sets the sign and inverts the low 30 bits,
# so larger words get smaller magnitudes. Words from 2**30 map to (w - 2**30) + 1, so +0.0 never appears and the
# largest negative word (-0.0) stays below the smallest positive one.
_NEG_WORD_FLIP = 0xBFFFFFFF
_WORD_TOP_SHIFT = 30
_POS_WORD_BIAS = 1 - (1 << 30)
# Packed in-partition gather tables hold two 16-bit entries per uint32 word.
HALF_BITS = 16
HALF_MASK = (1 << HALF_BITS) - 1
_FLOAT_INF = float("inf")


def view_all(buffer: nl.NkiTensor, access: AccessPattern) -> nl.NkiTensor:
    """All-partition view of ``buffer`` with a planned free-axis access pattern."""
    partition_stride = buffer.get_pattern()[0][0]
    pattern = [[partition_stride, P_MAX]] + [[stride, count] for stride, count in access.pattern]
    return buffer.ap(pattern=pattern, offset=access.offset)


def neg_mask(dst: nl.NkiTensor, flags: nl.NkiTensor) -> None:
    """dst (uint32) = 0xFFFFFFFF where flags (uint32 0/1) is 1, else 0."""
    nisa.tensor_scalar(dst=dst.view(nl.int32), data=flags, op0=nl.multiply, operand0=-1.0, engine=VECTOR)


def sortable_key_f32(
    key: nl.NkiTensor, rows: nl.NkiTensor, scratch_a: nl.NkiTensor, scratch_b: nl.NkiTensor, descending: bool
) -> None:
    """key (uint32) = word whose unsigned order is the sort order of the fp32 ``rows``.

    -0 becomes +0, positives get the sign bit set, negatives are inverted, every NaN becomes 0xFFFFFFFF.
    Descending inverts that, so NaN becomes 0 and sorts first.
    """
    nisa.tensor_scalar(dst=key.view(nl.float32), data=rows, op0=nl.add, operand0=0.0, engine=VECTOR)
    nisa.tensor_scalar(dst=scratch_a, data=key, op0=nl.right_shift, operand0=_SIGN_SHIFT, engine=VECTOR)
    neg_mask(scratch_a, scratch_a)
    nisa.tensor_scalar(dst=scratch_a, data=scratch_a, op0=nl.bitwise_or, operand0=SIGN_BIT, engine=VECTOR)
    nisa.tensor_tensor(dst=key, data1=key, data2=scratch_a, op=nl.bitwise_xor, engine=VECTOR)
    nisa.tensor_tensor(dst=scratch_b.view(nl.float32), data1=rows, data2=rows, op=nl.not_equal, engine=VECTOR)
    neg_mask(scratch_b, scratch_b.view(nl.float32))
    nisa.tensor_tensor(dst=key, data1=key, data2=scratch_b, op=nl.bitwise_or, engine=VECTOR)
    if descending:
        nisa.tensor_scalar(dst=key, data=key, op0=nl.bitwise_xor, operand0=ALL_ONES, engine=VECTOR)


def sortable_key_i32(key: nl.NkiTensor, rows: nl.NkiTensor, descending: bool) -> None:
    """key (uint32) = int32 ``rows`` (read as uint32) with the sign bit flipped; descending flips the other bits."""
    flip = (ALL_ONES ^ SIGN_BIT) if descending else SIGN_BIT
    nisa.tensor_scalar(dst=key, data=rows.view(nl.uint32), op0=nl.bitwise_xor, operand0=flip, engine=VECTOR)


def sortable_key_16(
    key: nl.NkiTensor, bits: nl.NkiTensor, values: nl.NkiTensor, scratch: nl.NkiTensor, descending: bool
) -> None:
    """key (uint32) = 16-bit sortable key of bf16 / fp16 elements.

    ``bits`` (uint32) holds each element's 16-bit pattern, ``values`` (fp32) its value. Positives get bit 15 set,
    negatives are inverted, both zeros become the +0 key 0x8000 and every NaN 0xFFFF; descending inverts the key.
    """
    # flip = 0x8000 for positives, 0xFFFF for negatives (sign bit 15).
    nisa.tensor_scalar(dst=scratch, data=bits, op0=nl.right_shift, operand0=15, engine=VECTOR)
    nisa.tensor_scalar(
        dst=scratch,
        data=scratch,
        op0=nl.multiply,
        operand0=float(HALF_MASK ^ 0x8000),
        op1=nl.add,
        operand1=float(0x8000),
        engine=VECTOR,
    )
    nisa.tensor_tensor(dst=key, data1=bits, data2=scratch, op=nl.bitwise_xor, engine=VECTOR)
    # Zeros: key = 0x8000 (values are exact small integers in fp32: key * (1 - z) + 0x8000 * z).
    nisa.tensor_scalar(dst=scratch, data=values, op0=nl.not_equal, operand0=0.0, engine=VECTOR)
    nisa.tensor_tensor(dst=key, data1=key, data2=scratch, op=nl.multiply, engine=VECTOR)
    nisa.tensor_scalar(
        dst=scratch,
        data=scratch,
        op0=nl.multiply,
        operand0=-float(0x8000),
        op1=nl.add,
        operand1=float(0x8000),
        engine=VECTOR,
    )
    nisa.tensor_tensor(dst=key, data1=key, data2=scratch, op=nl.add, engine=VECTOR)
    # NaN (x != x): key = 0xFFFF.
    nisa.tensor_tensor(dst=scratch.view(nl.float32), data1=values, data2=values, op=nl.not_equal, engine=VECTOR)
    nisa.tensor_scalar(
        dst=scratch, data=scratch.view(nl.float32), op0=nl.multiply, operand0=float(HALF_MASK), engine=VECTOR
    )
    nisa.tensor_tensor(dst=key, data1=key, data2=scratch, op=nl.maximum, engine=VECTOR)
    if descending:
        nisa.tensor_scalar(dst=key, data=key, op0=nl.bitwise_xor, operand0=HALF_MASK, engine=VECTOR)


def build_words(
    dst: nl.NkiTensor,
    key: nl.NkiTensor,
    iota: nl.NkiTensor,
    shift: int,
    width: int,
    index_bits: int,
    word_bits: int,
    scratch_a: nl.NkiTensor,
    scratch_b: nl.NkiTensor,
) -> None:
    """dst = network words of one pass: the key digit (key >> shift, ``width`` bits) above the position (iota).

    31-bit words are mapped onto fp32 patterns that keep their order (see _NEG_WORD_FLIP).
    """
    mask = (1 << width) - 1
    nisa.tensor_scalar(
        dst=dst, data=key, op0=nl.right_shift, operand0=shift, op1=nl.bitwise_and, operand1=mask, engine=VECTOR
    )
    nisa.scalar_tensor_tensor(
        dst=dst, data=dst, op0=nl.left_shift, operand0=index_bits, op1=nl.bitwise_or, operand1=iota
    )
    if word_bits <= 30:
        return
    # scratch_a = positive-side pattern (w - 2**30 + 1, exact integer arithmetic on GpSimd).
    nisa.tensor_scalar(
        dst=scratch_a.view(nl.int32),
        data=dst.view(nl.int32),
        op0=nl.multiply,
        operand0=1,
        op1=nl.add,
        operand1=_POS_WORD_BIAS,
        engine=nisa.gpsimd_engine,
    )
    # scratch_b = all ones where w >= 2**30.
    nisa.tensor_scalar(dst=scratch_b, data=dst, op0=nl.right_shift, operand0=_WORD_TOP_SHIFT, engine=VECTOR)
    neg_mask(scratch_b, scratch_b)
    # dst = negative-side pattern, then the positive one where selected.
    nisa.tensor_scalar(dst=dst, data=dst, op0=nl.bitwise_xor, operand0=_NEG_WORD_FLIP, engine=VECTOR)
    nisa.tensor_tensor(dst=scratch_a, data1=scratch_a, data2=dst, op=nl.bitwise_xor, engine=VECTOR)
    nisa.tensor_tensor(dst=scratch_a, data1=scratch_a, data2=scratch_b, op=nl.bitwise_and, engine=VECTOR)
    nisa.tensor_tensor(dst=dst, data1=dst, data2=scratch_a, op=nl.bitwise_xor, engine=VECTOR)


def extract_index(
    dst: nl.NkiTensor,
    words: nl.NkiTensor,
    index_bits: int,
    word_bits: int,
    scratch_a: nl.NkiTensor,
    scratch_b: nl.NkiTensor,
) -> None:
    """dst = position field (low index_bits) of network words, undoing the 31-bit mapping when used."""
    mask = (1 << index_bits) - 1
    if word_bits <= 30:
        nisa.tensor_scalar(dst=dst, data=words, op0=nl.bitwise_and, operand0=mask, engine=VECTOR)
        return
    # Positive patterns hold w - 2**30 + 1: subtract the 1 (GpSimd integer arithmetic), then mask.
    nisa.tensor_scalar(
        dst=scratch_a.view(nl.int32),
        data=words.view(nl.int32),
        op0=nl.multiply,
        operand0=1,
        op1=nl.add,
        operand1=-1,
        engine=nisa.gpsimd_engine,
    )
    nisa.tensor_scalar(dst=scratch_a, data=scratch_a, op0=nl.bitwise_and, operand0=mask, engine=VECTOR)
    # Negative patterns hold the low bits inverted.
    nisa.tensor_scalar(
        dst=dst, data=words, op0=nl.bitwise_and, operand0=mask, op1=nl.bitwise_xor, operand1=mask, engine=VECTOR
    )
    nisa.tensor_scalar(dst=scratch_b, data=words, op0=nl.right_shift, operand0=_SIGN_SHIFT, engine=VECTOR)
    neg_mask(scratch_b, scratch_b)
    # dst = positive-side index, replaced by the negative-side one where the sign bit is set.
    nisa.tensor_tensor(dst=dst, data1=dst, data2=scratch_a, op=nl.bitwise_xor, engine=VECTOR)
    nisa.tensor_tensor(dst=dst, data1=dst, data2=scratch_b, op=nl.bitwise_and, engine=VECTOR)
    nisa.tensor_tensor(dst=dst, data1=dst, data2=scratch_a, op=nl.bitwise_xor, engine=VECTOR)


def build_sign_masks(masks: nl.NkiTensor, columns: dict[tuple[int, ...], int], scratch: nl.NkiTensor) -> None:
    """masks[:, c] (uint32) = 0x80000000 on partitions whose index has an odd count of set bits among the bits that
    ``columns`` maps to column c, else 0. ``scratch`` is a [128, 2] uint32 tile."""
    nisa.iota(scratch[:, 0:1], pattern=[[0, 1]], offset=0, channel_multiplier=1)
    for bits, col in columns.items():
        dst = masks[:, col : col + 1]
        nisa.tensor_scalar(
            dst=dst,
            data=scratch[:, 0:1],
            op0=nl.left_shift,
            operand0=_SIGN_SHIFT - bits[0],
            op1=nl.bitwise_and,
            operand1=SIGN_BIT,
            engine=VECTOR,
        )
        for bit in bits[1:]:
            nisa.tensor_scalar(
                dst=scratch[:, 1:2],
                data=scratch[:, 0:1],
                op0=nl.left_shift,
                operand0=_SIGN_SHIFT - bit,
                op1=nl.bitwise_and,
                operand1=SIGN_BIT,
                engine=VECTOR,
            )
            nisa.tensor_tensor(dst=dst, data1=dst, data2=scratch[:, 1:2], op=nl.bitwise_xor, engine=VECTOR)


def sign_columns(steps: tuple[Step, ...]) -> dict[tuple[int, ...], int]:
    """Column of the sign-mask tile for every distinct FlipSigns step."""
    columns: dict[tuple[int, ...], int] = {}
    for step in steps:
        if isinstance(step, FlipSigns) and step.bits not in columns:
            columns[step.bits] = len(columns)
    return columns


def _partner(partner: nl.NkiTensor, src: nl.NkiTensor, distance: int) -> None:
    """partner[p] = src[p ^ distance] for every partition."""
    if distance < QUADRANT:
        # fp32 views: nki.simulate moves shuffle data through float32, which rounds uint32 words above 2**24.
        nisa.nc_stream_shuffle(
            dst=partner.view(nl.float32),
            src=src.view(nl.float32),
            shuffle_mask=[i ^ distance for i in range(QUADRANT)],
        )
        return
    # Distances of a quadrant or more: copy whole partition blocks (single-input instructions may change quadrant).
    engines = (VECTOR, nisa.scalar_engine)
    n = 0
    for base in range(0, P_MAX, 2 * distance):
        lo, hi = slice(base, base + distance), slice(base + distance, base + 2 * distance)
        nisa.tensor_copy(dst=partner[lo, :], src=src[hi, :], engine=engines[n % 2])
        nisa.tensor_copy(dst=partner[hi, :], src=src[lo, :], engine=engines[(n + 1) % 2])
        n += 2


def run_steps(
    src: nl.NkiTensor,
    dst: nl.NkiTensor,
    partner: nl.NkiTensor | None,
    steps: tuple[Step, ...],
    masks: nl.NkiTensor | None,
    columns: dict[tuple[int, ...], int],
) -> tuple[nl.NkiTensor, nl.NkiTensor]:
    """
    Run the network on the words in ``src`` (uint32, compared as fp32), ping-ponging with ``dst``.

    In-partition steps write the min and max of each pair into the other buffer. Cross-partition steps keep, in
    every partition, min(own, -partner) in place; FlipSigns negates partitions in place. Returns (buffer holding
    the result, the other buffer).
    """
    for step in steps:
        if isinstance(step, Substage):
            src_f32, dst_f32 = src.view(nl.float32), dst.view(nl.float32)
            low, high = view_all(src_f32, step.low), view_all(src_f32, step.high)
            nisa.tensor_tensor(dst=view_all(dst_f32, step.low), data1=low, data2=high, op=nl.minimum, engine=VECTOR)
            nisa.tensor_tensor(dst=view_all(dst_f32, step.high), data1=low, data2=high, op=nl.maximum, engine=VECTOR)
            src, dst = dst, src
        elif isinstance(step, CrossSubstage):
            _partner(partner, src, step.distance)
            nisa.scalar_tensor_tensor(
                dst=src.view(nl.float32),
                data=partner.view(nl.float32),
                op0=nl.multiply,
                operand0=-1.0,
                op1=nl.minimum,
                operand1=src.view(nl.float32),
            )
        else:
            col = columns[step.bits]
            nisa.tensor_scalar(dst=src, data=src, op0=nl.bitwise_xor, operand0=masks[:, col : col + 1], engine=VECTOR)
    return src, dst


def gather_rows(dst: nl.NkiTensor, data: nl.NkiTensor, order: nl.NkiTensor, width: int) -> None:
    """dst[:, g, i] = data[:, g, order[:, g, i]] for i < width, in gathers of at most GATHER_CHUNK indices."""
    for seg in range(dst.shape[1]):
        for chunk_start in range(0, width, GATHER_CHUNK):
            chunk = nl.ds(chunk_start, min(GATHER_CHUNK, width - chunk_start))
            nisa.nc_n_gather(dst=dst[:, seg, chunk], data=data[:, seg, :], indices=order[:, seg, chunk])


def gather_packed(
    dst: nl.NkiTensor,
    table: nl.NkiTensor,
    order: nl.NkiTensor,
    word_index: nl.NkiTensor,
    parity: nl.NkiTensor,
    width: int,
) -> None:
    """
    dst[:, g, i] = entry order[:, g, i] of a table packing two 16-bit entries per word, for i < width.

    Entry 2w sits in the low half of word w and entry 2w+1 in the high half, so the gather reads half as
    many words as an unpacked table; nc_n_gather's cost grows with the table length.
    word_index ([P, g, >= width] uint32) and parity ([P, g, >= width] uint16) are scratch.
    """
    span = (slice(None), slice(None), slice(0, width))
    nisa.tensor_scalar(dst=word_index[span], data=order[span], op0=nl.right_shift, operand0=1, engine=VECTOR)
    # Bit 0 of each entry index, read from the low uint16 half of its word (bitvec ops keep the dtype).
    order_low = order.view(nl.uint16)[:, :, 0 : 2 * width : 2]
    nisa.tensor_scalar(dst=parity[span], data=order_low, op0=nl.bitwise_and, operand0=1, engine=VECTOR)
    gather_rows(dst, table, word_index, width)
    nisa.tensor_scalar(dst=word_index[span], data=dst[span], op0=nl.right_shift, operand0=HALF_BITS, engine=VECTOR)
    nisa.tensor_scalar(dst=dst[span], data=dst[span], op0=nl.bitwise_and, operand0=HALF_MASK, engine=VECTOR)
    nisa.tensor_copy_predicated(dst=dst[span], src=word_index[span], predicate=parity[span])


def dma_gather(
    dst: nl.NkiTensor,
    table: nl.NkiTensor,
    index: nl.NkiTensor,
    staged: nl.NkiTensor,
    transposed: nl.NkiTensor,
    row_elems: int,
) -> None:
    """
    dst[p, f, :] = table[index[p, f], :] for a [128, W] uint32 index tile (W a multiple of 128), by indirect DMA.

    ``table`` is an HBM tensor of rows of ``row_elems`` elements; dst is [128, W * row_elems] in SBUF. A batched
    indirect DMA reads its [128, M] index block column-major and writes rows in order, so each block is staged
    in that order first: a 128 x 128 transpose on the Tensor Engine (exact for 32-bit data on trn2) and four
    copies of 64 x 64. ``staged`` is a [128, 128] uint32 SBUF scratch, ``transposed`` a [128, 128] fp32 PSUM tile.
    """
    cols = DMA_GATHER_COLUMNS
    half = P_MAX // 2
    width = index.shape[1]
    transposed_bits = transposed.view(nl.uint32)
    for base in range(0, width, P_MAX):
        # The Tensor Engine moves the index bits as fp32 patterns (its transpose is bit-accurate on trn2).
        nisa.nc_transpose(
            dst=transposed, data=index[:, base : base + P_MAX].view(nl.float32), engine=nisa.tensor_engine
        )
        # Column b of the block for index columns base + 64c + [0, 64) takes, at partition a,
        # index[2b + a // 64, base + 64c + a % 64] = transposed[64c + a % 64, 2b + a // 64].
        for chunk in range(2):
            rows = slice(chunk * half, (chunk + 1) * half)
            out = staged[:, chunk * cols : (chunk + 1) * cols]
            nisa.tensor_copy(dst=out[0:half, :], src=transposed_bits[rows, 0 : 2 * cols : 2], engine=VECTOR)
            nisa.tensor_copy(
                dst=out[half:P_MAX, :], src=transposed_bits[rows, 1 : 2 * cols : 2], engine=nisa.scalar_engine
            )
        for chunk in range(2):
            col0 = base + chunk * cols
            nisa.dma_copy(
                dst=dst[:, col0 * row_elems : (col0 + cols) * row_elems],
                src=table.ap(
                    pattern=[[row_elems, P_MAX * cols], [1, row_elems]],
                    offset=0,
                    vector_offset=staged[:, chunk * cols : (chunk + 1) * cols],
                    indirect_dim=0,
                ),
            )
