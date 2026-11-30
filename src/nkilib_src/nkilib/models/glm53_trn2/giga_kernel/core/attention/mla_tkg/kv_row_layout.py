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
The packed FP8 latent-KV cache row: the ONLY place that knows its byte layout.

A row is one `uint8` tensor rather than separate latent / scale / rope tensors, because a batched
indirect gather forbids anything else. With a 2-D ``vector_offset`` the DMA requires the source AND
destination to be contiguous and to share a dtype, so a windowed column gather out of a wider row is
illegal on both sides -- every field that must be gathered has to occupy the full physical width of
its own tensor, and it lands in SBUF in exactly the dtype it had in HBM. Splitting the row into
three tensors would mean three indirect DMAs per token, and the 16-byte scale row of the middle one
would sit below the DMA's minimum transfer granule.

    row byte map, ROW_BYTES = 640
        [  0 : 128)   k_pe       bfloat16, 64 elements, pre-divided by kv_scale
        [128 : 640)   kv_latent  Trn2 float8_e4m3, 512 bytes, = latent / kv_scale,
                                 in the PERMUTED byte order below.

640 is a deliberate choice over the 656 that a per-32-block MX scale field would need: 640 % 32 == 0
and 640 % 4 == 0, so a row start is aligned for every view the kernel takes of it, and the byte-128
latent boundary is 2-byte aligned, which is what makes the bf16-view transpose legal.

WHY THERE ARE NO MX SCALES. ``nc_matmul_mx`` reads its scales in a quadrant-scattered layout on the
CONTRACTION partitions, but a gathered cache row necessarily puts its scale bytes on the KEY
partition with the latent in the free axis. Correcting that needs a per-(token, key-tile) transpose
of the scale bytes on top of a four-way quadrant scatter -- expressible, but many thousands of extra
ops per invocation. And ``quantize_mx``'s groups are 8 partitions x 4 free elements, so on a
token-major write tile a group spans EIGHT DIFFERENT TOKENS: it cannot produce a per-row scale at
all without a swizzle whose output then cannot be gathered back. So the cache carries a single
per-tensor scale, which is a kernel argument and costs zero instructions (see the fold sites in
``mla_decode_attention``). E4M3 is a floating format, so its RELATIVE error is scale-invariant across
the latent's dynamic range and a per-row scale would buy very little.
"""

import nki.language as nl

ROPE_BYTES = 128
"""Bytes the k_pe field occupies at the start of a row: qk_rope_dim(64) bfloat16 elements."""

LATENT_BYTES = 512
"""Bytes the kv_latent field occupies: kv_lora_rank(512) one-byte E4M3 elements."""

ROW_BYTES = ROPE_BYTES + LATENT_BYTES
"""Physical width of one packed cache row, in bytes."""

LATENT_DTYPE = nl.float8_e4m3
"""The latent bytes' format: Trn2's float8_e4m3 (bias 7, exponent 15 reserved for infinity/NaN)."""

LATENT_MAX = 240.0
"""
Largest finite float8_e4m3 magnitude: exponent 14, mantissa 7, ``1.111b * 2**7 = 240``.

The write path clamps to +/-this before casting. The clamp is NOT optional: the simulator's
fp32 -> fp8 cast is a plain numpy astype that does not match the hardware conversion, and an
out-of-range value would produce a non-finite encoding. One non-finite latent poisons an entire score
row and the whole softmax denominator. Two ops once per invocation remove the question rather than
betting on hardware saturation.

Clamping also keeps the infinity/NaN encodings out of the packed row. What the clamp does NOT exclude
is a bf16 SUBNORMAL word -- whenever the exponent-bearing byte of a pair is fp8 +/-0, the pair reads
as subnormal and its mantissa field is the partner latent dim's live byte. That is why the transpose
path must be bit-accurate rather than merely value-preserving.
"""


def latent_byte_offset(c: int) -> int:
    """
    Byte offset within a row of latent dimension ``c``, in the permuted order the transpose needs.

    THE PERMUTATION EXISTS TO KEEP THE QUERY LAYOUT UNCHANGED. The kernel builds the feature-major
    latent by PE-transposing the gathered rows, and a PE transpose moves whole 16-BIT words -- so the
    512 fp8 latent bytes are transposed as 256 bfloat16 words, in two 128-column tiles rather than
    four. That halves both the transposes and their PSUM evictions, but it also means partition ``p``
    of transposed chunk ``ci`` naturally receives latent dim ``2 * (128 * j + p) + parity`` rather
    than the ``128 * ci + p`` that the query tile is laid out for.

    Rather than permute the query (a public contract, and a mismatch there is a pure permutation of a
    dot product that stays in range and can pass a loose tolerance), the permutation is absorbed HERE,
    at write time, where the quantize already makes a per-element pass so it costs four strided
    destination slices and nothing else.

    With ``c = 256a + 128b + p`` for ``a, b in {0, 1}`` and ``p in [0, 128)``:

        byte = ROPE_BYTES + 256a + 2p + b

    which is a bijection from [0, 512) onto [ROPE_BYTES, ROW_BYTES). After the bf16-view transpose,
    partition ``p`` of chunk ``ci = 2j + b`` then carries dim ``128 * ci + p`` -- the existing
    contract, so ``q_absorbed`` and ``ctx`` stay byte-identical to the bf16 kernel and the SAME torch
    oracle validates both.

    The mapping is endianness-independent: the writer addresses row bytes and the reader addresses
    fp8 elements of a reinterpretation of those same bytes, so the parity index the writer chooses is
    by construction the parity index the reader sees. Endianness only decides which parity byte holds
    the bf16 exponent, which matters solely to the subnormal analysis in ``LATENT_MAX``.
    """
    a, rem = divmod(c, 256)
    b, p = divmod(rem, 128)
    return ROPE_BYTES + 256 * a + 2 * p + b


def latent_write_slices() -> list[tuple[int, int]]:
    """
    The four ``(dst_byte_start, src_latent_start)`` pairs the write path strides over.

    Each pair covers 128 latent dims: destination bytes ``dst_start, dst_start + 2, ...`` (step 2)
    receive source dims ``src_start .. src_start + 127`` contiguously. Derived from
    ``latent_byte_offset`` rather than restated, so the two cannot drift apart.
    """
    out = []
    for a in range(2):
        for b in range(2):
            src_start = 256 * a + 128 * b
            out.append((latent_byte_offset(src_start), src_start))
    return out
