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
"""``jax.random.normal`` (threefry2x32, JAX's partitionable layout) as an NKI kernel with an on-device loop over
row blocks, bit-exact on JAX's random bit stream, plus a planner for outputs of any rank.

XLA's lowering of threefry unrolls it into many full-shape operations, which makes large outputs slow to compile
and can run the device out of memory."""

from __future__ import annotations

import math
import struct

import nki
import nki.isa as nisa
import nki.language as nl

from ...core.utils.allocator import BufferManager
from ...core.utils.kernel_assert import kernel_assert
from ...core.utils.kernel_helpers import div_ceil, get_ceil_aligned_size, get_program_sharding_info
from ...core.utils.logging import get_logger

# Partition dimension. A Python int: shapes need one, and nl.tile_size.pmax does not resolve on the host.
_P_MAX = 128

# threefry2x32 constants (jax/_src/random/threefry2x32.py)
_ROTATIONS = ((13, 15, 26, 6), (17, 29, 16, 24))
_PARITY = 0x1BD11BDA
_ROUNDS_BLOCKS = 5  # 5 blocks x 4 rounds = 20 rounds
# Key schedule columns: ks0, ks1, ks2, the five per-block injections ks[(b + 2) % 3] + b + 1, and word 8, the word
# that starts x0: ks0 plus the counter's high word.
_KEY_WORDS = 9
_X0_WORD = 8

# bits -> uniform float32 (jax/_src/random/core.py _uniform, float32)
_MANTISSA_SHIFT = 9  # 32 rng bits - 23 mantissa bits
_EXP_ONE = 0x3F800000  # bit pattern of float32 1.0 -> [1, 2)


def _f32(x: float) -> float:
    """Round a Python float to float32 precision (as a Python float)."""
    return struct.unpack("<f", struct.pack("<f", x))[0]


# Uniform range for normal(): u in (nextafter(-1, 0), 1), computed in float32 as JAX/XLA do. It is the float32
# nextafter (0xBF7FFFFF = -0.99999994), not the float64 one.
_LO = struct.unpack("<f", struct.pack("<I", 0xBF7FFFFF))[0]
_HI_MINUS_LO = _f32(1.0 - _LO)  # (1 - lo) rounded to float32
_SQRT2 = _f32(math.sqrt(2.0))

# bfloat16 (8 random bits; see jax.random._uniform): the low byte's top 7 bits become the mantissa of 1.m.
_BF16_MANTISSA_MASK = 0xFE
_BF16_MANTISSA_SHIFT = 15  # bit 1 of the byte to bit 16 of a float32 (bit 0 of a bfloat16 mantissa)
_BF16_LO = -0.99609375  # nextafter_bf16(-1, 0)
_BF16_HI_MINUS_LO = 2.0  # (1 - lo) rounded to bfloat16
_BF16_SQRT2 = 1.4140625  # sqrt(2) rounded to bfloat16
_OUT_DTYPES = {"float32": nl.float32, "bfloat16": nl.bfloat16}

# XLA ErfInv32 (Giles 2010) polynomial coefficients, Horner order (index 0 first).
_ERFINV_W_LT_5 = (
    2.81022636e-08,
    3.43273939e-07,
    -3.5233877e-06,
    -4.39150654e-06,
    0.00021858087,
    -0.00125372503,
    -0.00417768164,
    0.246640727,
    1.50140941,
)
_ERFINV_W_GE_5 = (
    -0.000200214257,
    0.000100950558,
    0.00134934322,
    -0.00367342844,
    0.00573950773,
    -0.0076224613,
    0.00943887047,
    1.00167406,
    2.83297682,
)

# [P_MAX, tile_cols] buffers of one working set at its peak (threefry, erf_inv): uint32 or float32.
_WORKING_SET_TILES = 7
# Byte alignment of [P_MAX, tile_cols] buffers, and per-partition bytes kept for the [P_MAX, <= 9] tiles.
_TILE_ALIGN = 64
_SMALL_TILES_BYTES = 1024


@nki.jit
def random_normal_dynamic_partitionable(
    key: nl.NkiTensor,
    n_rows: int,
    n_cols: int,
    tile_cols: int = 4096,
    buffer_degree: int = 1,
    dtype: str = "float32",
    offset: nl.NkiTensor | None = None,
    row_stride: int | None = None,
) -> nl.NkiTensor:
    """
    ``jax.random.normal(key, (n_rows, n_cols), dtype)`` for threefry keys in JAX's default partitionable layout
    (``jax_threefry_partitionable=True``), or a 2-D block of a larger such tensor, for 128 x 1 to 2**33 and more
    elements (validated on hardware up to 2**33 elements).

    Every random word equals JAX's; bfloat16 output equals XLA:CPU bit for bit, and float32 output differs from it
    only by the rounding of the device erf_inv. The kernel loops over row blocks on device, so its compile time does
    not grow with the row count, and the key is a device input, so one compiled kernel serves every key.

    Dimensions:
        n_rows: Output rows, a positive multiple of 128 below 2**31.
        n_cols: Output columns: a power of two up to 2**24 for a whole tensor (``offset`` and ``row_stride``
            unset), else below 2**24.
        tile_cols: Columns per tile, a divisor of n_cols.

    Args:
        key (nl.NkiTensor): [2] uint32, threefry key data (``jax.random.key_data(key)``), read on device.
        n_rows (int): Number of output rows.
        n_cols (int): Number of output columns.
        tile_cols (int): Free-dim tile width; a power of two for a whole tensor, any divisor of ``n_cols`` for a
            block (e.g. ``tile_cols=3072`` for a 3072-wide block).
        buffer_degree (int): Independent SBUF working sets, rotated across column blocks (1 = none), clamped to
            the number of column blocks.
        dtype (str): Output dtype, "float32" or "bfloat16".
        offset (nl.NkiTensor | None): [2] uint32 (high, low) words of the flat index, in the full tensor, of this
            block's first element, read on device. None for 0.
        row_stride (int | None): Row length of the full tensor (elements between consecutive rows of the block in
            its flat order); None for ``n_cols``.

    Returns:
        out (nl.NkiTensor): [n_rows, n_cols] standard-normal samples in ``dtype``, in shared HBM.

    Notes:
        - Element (r, c) takes the 64-bit counter ``offset + r * row_stride + c``, so a row, column or 2-D shard of
          a tensor is its block of the full tensor. Without ``offset`` and ``row_stride`` the counter's fields are
          OR-ed rather than added (faster).
        - Runs on the programs of the launch grid (LNC=1 or LNC=2), which split the row blocks: each program runs
          the same number of row-block slots, and a slot past the last row block rewrites that block with the same
          values. ``offset`` and ``row_stride`` generate one block of a larger tensor, e.g. one device's shard.
        - ``normal_generation_2d`` plans the call for an output shape of any rank.
        - bfloat16 follows XLA:CPU: a uniform from the random word's low byte, erf_inv in float32 rounded to
          bfloat16, then the product with bfloat16 sqrt(2).
        - Every per-element 32-bit add runs as two 16-bit limb adds on the Vector and Scalar engines; the
          per-row-block counter and key-schedule adds are int32 adds on GpSimd.

    Pseudocode:
        for each element (r, c):
            j = offset + r * row_stride + c                              # 64-bit counter
            w0, w1 = threefry2x32(k0, k1, hi(j), lo(j))
            bits = w0 ^ w1
            if dtype == "float32":
                u01 = bitcast_f32((bits >> 9) | 0x3F800000) - 1.0       # [0, 1)
                lo = nextafter_f32(-1, 0)                                # 0xBF7FFFFF
                u = max(lo, u01 * (1 - lo) + lo)                         # uniform (lo, 1)
                out[r, c] = sqrt(2) * erf_inv(u)                         # XLA ErfInv32 (Giles 2010)
            else:  # bfloat16
                u01 = bitcast_f32(((bits & 0xFE) << 15) | 0x3F800000) - 1.0
                lo = nextafter_bf16(-1, 0)                               # -0.99609375
                u = max(lo, u01 * 2 + lo)
                out[r, c] = bf16(bf16(erf_inv(u)) * bf16(sqrt(2)))
    """
    kernel_assert(dtype in _OUT_DTYPES, f"dtype must be one of {sorted(_OUT_DTYPES)}: {dtype=}")
    kernel_assert(
        tuple(key.shape) == (2,) and key.dtype == nl.uint32, f"key must be [2] uint32, got {key.shape} {key.dtype}"
    )
    if offset is not None:
        kernel_assert(
            tuple(offset.shape) == (2,) and offset.dtype == nl.uint32,
            f"offset must be [2] uint32, got {offset.shape} {offset.dtype}",
        )
    kernel_assert(n_rows > 0 and n_rows % _P_MAX == 0, f"n_rows={n_rows} must be a positive multiple of {_P_MAX}")
    kernel_assert(n_rows < 2**31, f"n_rows={n_rows} must be below 2**31")
    kernel_assert(tile_cols > 0 and n_cols % tile_cols == 0, f"tile_cols={tile_cols} must divide n_cols={n_cols}")
    kernel_assert(buffer_degree >= 1, f"buffer_degree={buffer_degree} must be >= 1")
    general = offset is not None or row_stride is not None
    stride = n_cols if row_stride is None else row_stride
    if general:
        kernel_assert(n_cols <= stride, f"row_stride={row_stride} must be at least n_cols={n_cols}")
        kernel_assert(n_cols < 2**24, f"n_cols={n_cols} must be below 2**24")
        kernel_assert(_P_MAX * stride < 2**31, f"row_stride * 128 = {_P_MAX * stride} must be below 2**31")
    else:
        # The counter's row, partition and column fields must be bit-disjoint in a 32-bit word.
        kernel_assert(_is_pow2(n_cols) and n_cols <= 2**24, f"n_cols={n_cols} must be a power of 2 of at most 2**24")
        kernel_assert(_is_pow2(tile_cols), f"tile_cols={tile_cols} must be a power of 2")

    bf16 = dtype == "bfloat16"
    n_row_blocks = n_rows // _P_MAX
    n_col_blocks = n_cols // tile_cols
    ring_size = min(buffer_degree, n_col_blocks)
    # The counter's high word varies by row block: for an offset, or past 2**32 elements.
    high_varies = general or n_rows * n_cols > 2**32
    # Every program runs slots_per_prg row-block slots (LNC>1 needs the same control flow on every core). Slot s
    # generates row block min(s, n_row_blocks - 1).
    _, n_prgs, prg_id = get_program_sharding_info()
    slots_per_prg = div_ceil(n_row_blocks, n_prgs)
    first_slot = prg_id * slots_per_prg
    padded = slots_per_prg * n_prgs > n_row_blocks

    working_set_bytes = 4 * _WORKING_SET_TILES * tile_cols + (2 * tile_cols if bf16 else 0)
    sbuf_bytes = 4 * tile_cols + ring_size * working_set_bytes + _SMALL_TILES_BYTES
    sbuf_limit = nl.tile_size.sbuf_fmax_bytes
    kernel_assert(
        sbuf_bytes <= sbuf_limit,
        f"{ring_size} working sets of tile_cols={tile_cols} need {sbuf_bytes} B per partition, over the "
        f"{sbuf_limit} B per-partition SBUF limit; reduce tile_cols or buffer_degree",
    )

    out = nl.ndarray((n_rows, n_cols), dtype=_OUT_DTYPES[dtype], buffer=nl.shared_hbm)
    sbm = BufferManager(sb_lower_bound=0, sb_upper_bound=sbuf_limit, logger=get_logger("jax_random_normal"))
    sbm.open_scope(name="jax_random_normal")

    # Column index f of a tile, on every partition.
    colpat = sbm.alloc_stack((_P_MAX, tile_cols), dtype=nl.int32, name="colpat", align=_TILE_ALIGN)
    nisa.iota(colpat, pattern=[[1, tile_cols]], offset=0, channel_multiplier=0)
    key_words, key_limbs = _make_key_schedule(sbm=sbm, key=key)

    # (row_hi, row_lo): partition p's first counter in the current slot's row block, 64-bit. It starts at
    # offset + (first_block * P_MAX + p) * stride and advances by P_MAX * stride per slot, except past the last
    # row block.
    row_step = _P_MAX * stride
    row_hi = sbm.alloc_stack((_P_MAX, 1), dtype=nl.uint32, name="row_hi")
    row_lo = sbm.alloc_stack((_P_MAX, 1), dtype=nl.uint32, name="row_lo")
    row_tmp = [sbm.alloc_stack((_P_MAX, 1), dtype=nl.uint32, name=f"row_tmp{i}") for i in range(3)]
    nisa.memset(row_hi, 0)
    nisa.iota(row_lo.view(nl.int32), pattern=[[0, 1]], offset=0, channel_multiplier=1)
    nisa.tensor_scalar(
        row_lo.view(nl.int32), row_lo.view(nl.int32), op0=nl.multiply, operand0=stride, engine=nisa.engine.gpsimd
    )
    first_block = min(first_slot, n_row_blocks - 1)
    # Unconditional, so every program runs the same instructions.
    _add64(dst=(row_hi, row_lo), a=(row_hi, row_lo), b=first_block * row_step, tmp=row_tmp)
    if offset is not None:
        off = sbm.alloc_stack((_P_MAX, 2), dtype=nl.uint32, name="offset")
        nisa.dma_copy(dst=off, src=offset.ap(pattern=[[0, _P_MAX], [1, 2]]))
        _add64(dst=(row_hi, row_lo), a=(row_hi, row_lo), b=(off[:, 0:1], off[:, 1:2]), tmp=row_tmp)
    if padded:
        # The slot index on every partition, and the advance after the slot: row_step, or 0 from the last row
        # block on, so padding slots repeat it.
        slot = sbm.alloc_stack((_P_MAX, 1), dtype=nl.int32, name="slot")
        advance = sbm.alloc_stack((_P_MAX, 1), dtype=nl.uint32, name="advance")
        zero = sbm.alloc_stack((_P_MAX, 1), dtype=nl.uint32, name="zero")
        nisa.iota(slot, pattern=[[0, 1]], offset=first_slot, channel_multiplier=0)
        nisa.memset(zero, 0)
    if general:
        # Float32 16-bit limbs of row_lo, per-partition operands of the counter's limb adds.
        row_lo_limbs = (
            sbm.alloc_stack((_P_MAX, 1), dtype=nl.float32, name="row_lo_limb_lo"),
            sbm.alloc_stack((_P_MAX, 1), dtype=nl.float32, name="row_lo_limb_hi"),
        )

    def row_block(rb: nisa.NkiScalar) -> None:
        block = nisa.scalar_alu(data1=rb, data2=n_row_blocks - 1, op=nl.minimum) if padded else rb
        if high_varies:
            _set_x0_word(words=key_words, key_limbs=key_limbs, high_col=row_hi)
        if general:
            nisa.tensor_copy(dst=row_lo_limbs[0], src=_lo16(row_lo))
            nisa.tensor_copy(dst=row_lo_limbs[1], src=_hi16(row_lo))
        # A ring of working sets: adjacent column blocks use different buffers, so the scheduler can overlap them.
        sbm.open_scope(interleave_degree=ring_size, name="column_blocks")
        for cb in range(n_col_blocks):
            sbm.open_scope(name="tile")
            # x0: threefry's x0 word, then the random word, the uniform and the float32 normal, in place.
            x0 = sbm.alloc_stack((_P_MAX, tile_cols), dtype=nl.uint32, name=f"x0_{cb}", align=_TILE_ALIGN)
            if bf16:
                out_bf16 = sbm.alloc_stack(
                    (_P_MAX, tile_cols), dtype=nl.bfloat16, name=f"out_bf16_{cb}", align=_TILE_ALIGN
                )

            sbm.open_scope(name="threefry")
            x1 = sbm.alloc_stack((_P_MAX, tile_cols), dtype=nl.uint32, name=f"x1_{cb}", align=_TILE_ALIGN)
            work = {
                name: sbm.alloc_stack((_P_MAX, tile_cols), dtype=nl.uint32, name=f"{name}_{cb}", align=_TILE_ALIGN)
                for name in ("scratch", "lo", "hi")
            }
            x0_carry = None
            if general:
                # Low counter word = row_lo + column, exact, and its carry into the high word.
                x0_carry = sbm.alloc_stack((_P_MAX, tile_cols), dtype=nl.uint32, name=f"carry_{cb}", align=_TILE_ALIGN)
                nisa.tensor_scalar(x1, colpat.view(nl.uint32), op0=nl.add, operand0=float(cb * tile_cols))
                _add_u32_key(dst=x1, a=x1, key_limbs=row_lo_limbs, j=0, work=work)
                nisa.tensor_scalar(x0_carry, work["hi"], op0=nl.right_shift, operand0=16)
            else:
                nisa.tensor_scalar(
                    x1,
                    colpat.view(nl.uint32),
                    op0=nl.bitwise_or,
                    operand0=row_lo,
                    op1=nl.bitwise_or,
                    operand1=cb * tile_cols,
                )
            _threefry2x32(x0=x0, x1=x1, key_limbs=key_limbs, work=work, x0_carry=x0_carry)
            sbm.close_scope()

            result = _normal_from_bits(sbm=sbm, x=x0, bf16=bf16, cb=cb)
            if bf16:
                nisa.tensor_copy(dst=out_bf16, src=result)
                nisa.tensor_scalar(out_bf16, out_bf16, op0=nl.multiply, operand0=_BF16_SQRT2)
                result = out_bf16
            else:
                nisa.tensor_scalar(result, result, op0=nl.multiply, operand0=_SQRT2)
            nisa.dma_copy(
                dst=out[nl.ds(block * _P_MAX, _P_MAX), cb * tile_cols : (cb + 1) * tile_cols],
                src=result,
            )
            sbm.close_scope()
            sbm.increment_section()
        sbm.close_scope()
        if padded:
            nisa.tensor_scalar(advance.view(nl.int32), slot, op0=nl.less, operand0=n_row_blocks - 1)
            nisa.tensor_scalar(
                advance.view(nl.int32),
                advance.view(nl.int32),
                op0=nl.multiply,
                operand0=_i32(row_step),
                engine=nisa.engine.gpsimd,
            )
            _add64(dst=(row_hi, row_lo), a=(row_hi, row_lo), b=(zero, advance), tmp=row_tmp)
            nisa.tensor_scalar(slot, slot, op0=nl.add, operand0=1, engine=nisa.engine.gpsimd)
        else:
            _add64(dst=(row_hi, row_lo), a=(row_hi, row_lo), b=row_step, tmp=row_tmp)

    nl.fori_loop(lower=first_slot, upper=first_slot + slots_per_prg, body_fun=row_block)
    sbm.close_scope()
    return out


def normal_generation_2d(
    shape: int | tuple[int, ...] | list[int], tile_cols: int = 4096, unroll_factor: int = 8192
) -> tuple[int, int, int]:
    """Plan ``jax.random.normal(key, shape)`` for a shape of any rank as one ``random_normal_dynamic_partitionable``
    call.

    Returns ``(n_rows, n_cols, tile_cols)`` of the call whose first ``prod(shape)`` elements, in flat order, are
    the result: the caller reshapes the output to ``shape``, after slicing when ``n_rows * n_cols > prod(shape)``.
    A value depends only on its flat index, so the extra elements are the start of a longer output. An ``offset``
    passed to the call places them in a sharded tensor whose shard is contiguous in flat order.

    Args:
        shape (int | tuple[int, ...] | list[int]): Output shape of any rank, with at least one element. An empty
            output needs no kernel call.
        tile_cols (int): Largest tile width, a power of two; shrunk for small outputs.
        unroll_factor (int): Cap on the generated width, hence on the unrolled column blocks per row block.

    Returns:
        tuple[int, int, int]: (n_rows, n_cols, tile_cols) for random_normal_dynamic_partitionable.
    """
    dims = (shape,) if isinstance(shape, int) else tuple(shape)
    total = math.prod(dims)
    kernel_assert(total > 0, f"shape={shape} has no elements; an empty output needs no kernel call")
    kernel_assert(_is_pow2(tile_cols), f"tile_cols={tile_cols} must be a power of 2")
    while tile_cols > _P_MAX and _P_MAX * tile_cols > total:
        tile_cols = tile_cols // 2
    # Widest power-of-two multiple of tile_cols up to unroll_factor that splits the padded total into whole row
    # blocks; tile_cols itself always does.
    padded = get_ceil_aligned_size(total, _P_MAX * tile_cols)
    width = _floor_pow2(max(tile_cols, unroll_factor))
    while padded % (_P_MAX * width) != 0:
        width = width // 2
    return padded // width, width, tile_cols


def _is_pow2(x: int) -> bool:
    return x > 0 and (x & (x - 1)) == 0


def _floor_pow2(n: int) -> int:
    """Largest power of two <= n (n >= 1)."""
    return 1 << (n.bit_length() - 1)


def _rotate_xor(x1: nl.NkiTensor, x0: nl.NkiTensor, d: int, scratch: nl.NkiTensor) -> None:
    """x1 = rotate_left(x1, d) ^ x0 for uint32 tiles, as two fused Vector ops.

    The two shifted halves of the rotation share no bits, so their OR equals their XOR:
    ``rotl(x1, d) ^ x0 = (x1 << d) ^ ((x1 >> (32 - d)) ^ x0)``.
    """
    nisa.scalar_tensor_tensor(scratch, x1, op0=nl.right_shift, operand0=32 - d, op1=nl.bitwise_xor, operand1=x0)
    nisa.scalar_tensor_tensor(x1, x1, op0=nl.left_shift, operand0=d, op1=nl.bitwise_xor, operand1=scratch)


def _lo16(t: nl.NkiTensor) -> nl.NkiTensor:
    """Low 16-bit halves of a uint32 tile, as a uint16 view."""
    return t.view(nl.uint16)[:, 0 : 2 * t.shape[1] : 2]


def _hi16(t: nl.NkiTensor) -> nl.NkiTensor:
    """High 16-bit halves of a uint32 tile, as a uint16 view."""
    return t.view(nl.uint16)[:, 1 : 2 * t.shape[1] : 2]


def _combine_limbs(
    dst: nl.NkiTensor, lo: nl.NkiTensor, hi: nl.NkiTensor, carry_steps: int, xor_with: nl.NkiTensor | None = None
) -> None:
    """dst = ((hi + floor(lo / 2**16)) << 16) | (lo & 0xFFFF) as uint32, i.e. hi:lo with the carry propagated.

    ``lo`` and ``hi`` are uint32 tiles of exact small integers (lo < 2**18, hi < 2**24); ``carry_steps``
    is the largest possible carry. The carry add runs in float32, exact at these magnitudes, and the
    final shift drops bits above 32, which is the mod 2**32 of the sum. With ``xor_with``, dst is
    the sum XOR that uint32 tile. On exit ``hi`` holds the high limb with the carry, before the mod.
    """
    for c in range(carry_steps):
        nisa.scalar_tensor_tensor(hi, lo, op0=nl.greater_equal, operand0=float((c + 1) << 16), op1=nl.add, operand1=hi)
    if xor_with is None:
        nisa.tensor_scalar(lo, lo, op0=nl.bitwise_and, operand0=0xFFFF)
    else:
        nisa.scalar_tensor_tensor(lo, lo, op0=nl.bitwise_and, operand0=0xFFFF, op1=nl.bitwise_xor, operand1=xor_with)
    nisa.scalar_tensor_tensor(dst, hi, op0=nl.left_shift, operand0=16, op1=nl.bitwise_xor, operand1=lo)


def _add_u32(dst: nl.NkiTensor, a: nl.NkiTensor, b: nl.NkiTensor, work: dict[str, nl.NkiTensor]) -> None:
    """dst = a + b mod 2**32 for uint32 tiles, on the Vector engine in 16-bit limbs."""
    lo, hi = work["lo"], work["hi"]
    nisa.tensor_tensor(lo, _lo16(a), _lo16(b), op=nl.add)
    nisa.tensor_tensor(hi, _hi16(a), _hi16(b), op=nl.add)
    _combine_limbs(dst=dst, lo=lo, hi=hi, carry_steps=1)


def _add_u32_key(
    dst: nl.NkiTensor,
    a: nl.NkiTensor,
    key_limbs: tuple[nl.NkiTensor, nl.NkiTensor],
    j: int,
    work: dict[str, nl.NkiTensor],
    b: nl.NkiTensor | None = None,
    xor_with: nl.NkiTensor | None = None,
) -> None:
    """dst = a + word j (+ b) mod 2**32, XOR ``xor_with`` if given, with ``a`` and ``b`` uint32 tiles.

    ``key_limbs`` = (lo, hi): float32 [P_MAX, n] tiles holding the 16-bit limbs of n per-partition words. Without
    ``b`` the two limb adds are tensor_scalar ops on the Scalar engine. On exit ``work["hi"]`` holds the high limb
    of the sum before the mod, so ``work["hi"] >> 16`` is its carry out.
    """
    lo, hi = work["lo"], work["hi"]
    klo, khi = key_limbs[0][:, j : j + 1], key_limbs[1][:, j : j + 1]
    if b is None:
        nisa.tensor_scalar(lo, _lo16(a), op0=nl.add, operand0=klo, engine=nisa.engine.scalar)
        nisa.tensor_scalar(hi, _hi16(a), op0=nl.add, operand0=khi, engine=nisa.engine.scalar)
        _combine_limbs(dst=dst, lo=lo, hi=hi, carry_steps=1, xor_with=xor_with)
    else:
        nisa.scalar_tensor_tensor(lo, _lo16(a), op0=nl.add, operand0=klo, op1=nl.add, operand1=_lo16(b))
        nisa.scalar_tensor_tensor(hi, _hi16(a), op0=nl.add, operand0=khi, op1=nl.add, operand1=_hi16(b))
        _combine_limbs(dst=dst, lo=lo, hi=hi, carry_steps=2, xor_with=xor_with)


def _i32(v: int) -> int:
    """The int32 with the bits of uint32 ``v``."""
    return v - (1 << 32) if v >= 1 << 31 else v


def _carry_out(dst: nl.NkiTensor, a: nl.NkiTensor, b: nl.NkiTensor | int, s: nl.NkiTensor, t: nl.NkiTensor) -> None:
    """dst = carry out of the uint32 add s = a + b: ((a & b) | ((a | b) & ~s)) >> 31, bit ops on Vector.

    ``b`` is a uint32 tile or a Python int. ``t`` is a scratch tile of dst's shape.
    """
    if isinstance(b, int):
        nisa.tensor_scalar(dst, a, op0=nl.bitwise_and, operand0=b)
        nisa.tensor_scalar(t, a, op0=nl.bitwise_or, operand0=b)
    else:
        nisa.tensor_tensor(dst, a, b, op=nl.bitwise_and)
        nisa.tensor_tensor(t, a, b, op=nl.bitwise_or)
    nisa.scalar_tensor_tensor(t, s, op0=nl.bitwise_xor, operand0=0xFFFFFFFF, op1=nl.bitwise_and, operand1=t)
    nisa.tensor_tensor(dst, dst, t, op=nl.bitwise_or)
    nisa.tensor_scalar(dst, dst, op0=nl.right_shift, operand0=31)


def _add64(
    dst: tuple[nl.NkiTensor, nl.NkiTensor],
    a: tuple[nl.NkiTensor, nl.NkiTensor],
    b: tuple[nl.NkiTensor, nl.NkiTensor] | int,
    tmp: list[nl.NkiTensor],
) -> None:
    """dst = a + b for 64-bit values held as (high, low) uint32 tile pairs of one shape; ``b`` may be a Python
    int. Exact: the low words add as int32 on GpSimd, and the carry is a bit expression. ``tmp`` is three
    scratch tiles of that shape; dst may alias a."""
    (a_hi, a_lo), (d_hi, d_lo) = a, dst
    s, c, t = tmp
    if isinstance(b, int):
        b_hi, b_lo = b >> 32, b & 0xFFFFFFFF
        nisa.tensor_scalar(
            s.view(nl.int32), a_lo.view(nl.int32), op0=nl.add, operand0=_i32(b_lo), engine=nisa.engine.gpsimd
        )
        _carry_out(dst=c, a=a_lo, b=b_lo, s=s, t=t)
        nisa.tensor_scalar(
            d_hi.view(nl.int32), a_hi.view(nl.int32), op0=nl.add, operand0=_i32(b_hi), engine=nisa.engine.gpsimd
        )
    else:
        b_hi, b_lo = b
        nisa.tensor_tensor(s.view(nl.int32), a_lo.view(nl.int32), b_lo.view(nl.int32), op=nl.add)
        _carry_out(dst=c, a=a_lo, b=b_lo, s=s, t=t)
        nisa.tensor_tensor(d_hi.view(nl.int32), a_hi.view(nl.int32), b_hi.view(nl.int32), op=nl.add)
    nisa.tensor_tensor(d_hi.view(nl.int32), d_hi.view(nl.int32), c.view(nl.int32), op=nl.add)
    nisa.tensor_copy(dst=d_lo, src=s)


def _make_key_schedule(sbm: BufferManager, key: nl.NkiTensor) -> tuple[nl.NkiTensor, tuple[nl.NkiTensor, nl.NkiTensor]]:
    """threefry2x32's key schedule from a uint32[2] key in HBM, with its 16-bit limbs.

    Column j of ``words`` holds schedule word j on every partition: k0, k1, k2 = k0 ^ k1 ^ parity, then
    ks[(b + 2) % 3] + (b + 1) for blocks b = 0..4 as exact int32 adds on GpSimd, and word 8 = ks0 (``_X0_WORD``,
    which ``_set_x0_word`` moves by the counter's high word). Returns (words, (lo, hi)): the uint32 [P_MAX, 9] words
    and float32 [P_MAX, 9] tiles of their low / high 16 bits, for per-partition tensor_scalar operands.
    """
    words = sbm.alloc_stack((_P_MAX, _KEY_WORDS), dtype=nl.uint32, name="key_words")
    nisa.dma_copy(dst=words[:, 0:2], src=key.ap(pattern=[[0, _P_MAX], [1, 2]]))

    def col(j: int, dtype: nl.DType = nl.uint32) -> nl.NkiTensor:
        return words.view(dtype)[:, j : j + 1]

    nisa.tensor_tensor(col(2), col(0), col(1), op=nl.bitwise_xor)
    nisa.tensor_scalar(col(2), col(2), op0=nl.bitwise_xor, operand0=_PARITY)
    for block in range(_ROUNDS_BLOCKS):
        nisa.tensor_scalar(
            col(3 + block, nl.int32),
            col((block + 2) % 3, nl.int32),
            op0=nl.add,
            operand0=block + 1,
            engine=nisa.engine.gpsimd,
        )
    nisa.tensor_copy(dst=col(_X0_WORD), src=col(0))
    klo = sbm.alloc_stack((_P_MAX, _KEY_WORDS), dtype=nl.float32, name="key_limb_lo")
    khi = sbm.alloc_stack((_P_MAX, _KEY_WORDS), dtype=nl.float32, name="key_limb_hi")
    nisa.tensor_copy(dst=klo, src=_lo16(words))
    nisa.tensor_copy(dst=khi, src=_hi16(words))
    return words, (klo, khi)


def _set_x0_word(words: nl.NkiTensor, key_limbs: tuple[nl.NkiTensor, nl.NkiTensor], high_col: nl.NkiTensor) -> None:
    """Key word 8 = ks0 + the high counter word in ``high_col`` (uint32 [P_MAX, 1]), exactly, with its limbs."""
    word = words[:, _X0_WORD : _X0_WORD + 1]
    nisa.tensor_tensor(word.view(nl.int32), words[:, 0:1].view(nl.int32), high_col.view(nl.int32), op=nl.add)
    klo, khi = key_limbs
    nisa.tensor_copy(dst=klo[:, _X0_WORD : _X0_WORD + 1], src=_lo16(word))
    nisa.tensor_copy(dst=khi[:, _X0_WORD : _X0_WORD + 1], src=_hi16(word))


def _threefry2x32(
    x0: nl.NkiTensor,
    x1: nl.NkiTensor,
    key_limbs: tuple[nl.NkiTensor, nl.NkiTensor],
    work: dict[str, nl.NkiTensor],
    x0_carry: nl.NkiTensor | None = None,
) -> None:
    """threefry2x32 on the Vector and Scalar engines.

    On entry x1 holds the low counter word; on exit x0 holds the random word, the XOR of the two output words.
    Each 32-bit add is computed in 16-bit limbs (``_add_u32``): GpSimd, the only engine with an exact 32-bit add,
    shares an SBUF read port with the Vector engine and costs more port time per add. Key words index
    ``key_limbs``: ks0, ks1, ks2 = 0, 1, 2 and ks[(b + 2) % 3] + (b + 1) = 3 + b. x0 starts at word 8, ks0 plus
    the high counter word, plus ``x0_carry`` if given (the carry of the low counter word's add into the high word).
    A block's x0 injection folds into the next round's add as one three-input limb add.
    """
    scratch = work["scratch"]
    _add_u32_key(dst=x1, a=x1, key_limbs=key_limbs, j=1, work=work)
    pending = 0  # key word owed to x0 by the previous block's injection
    for block in range(_ROUNDS_BLOCKS):
        rots = _ROTATIONS[block % 2]
        for r in range(4):
            if block == 0 and r == 0:
                _add_u32_key(dst=x0, a=x1, key_limbs=key_limbs, j=_X0_WORD, work=work, b=x0_carry)
            elif r == 0:
                _add_u32_key(dst=x0, a=x0, key_limbs=key_limbs, j=pending, work=work, b=x1)
            else:
                _add_u32(dst=x0, a=x0, b=x1, work=work)
            _rotate_xor(x1=x1, x0=x0, d=rots[r], scratch=scratch)
        pending = (block + 1) % 3
        _add_u32_key(dst=x1, a=x1, key_limbs=key_limbs, j=3 + block, work=work)
    _add_u32_key(dst=x0, a=x0, key_limbs=key_limbs, j=pending, work=work, xor_with=x1)


def _horner(
    out: nl.NkiTensor, acc: nl.NkiTensor, w: nl.NkiTensor, coeffs: tuple[float, ...], factor: nl.NkiTensor
) -> None:
    """out = Horner(coeffs, w) * factor, with ``acc`` as the accumulator (out may alias acc or factor).

    Horner(coeffs, w) is p = coeffs[0]; p = p * w + c for c in coeffs[1:]. With r = p * w each step is one
    scalar_tensor_tensor r = (r + c) * w, which rounds to float32 between its two ops, so the values are those of
    the two-op form.
    """
    nisa.tensor_scalar(acc, w, op0=nl.multiply, operand0=float(coeffs[0]))
    for c in coeffs[1:-1]:
        nisa.scalar_tensor_tensor(acc, acc, op0=nl.add, operand0=float(c), op1=nl.multiply, operand1=w)
    nisa.scalar_tensor_tensor(out, acc, op0=nl.add, operand0=float(coeffs[-1]), op1=nl.multiply, operand1=factor)


def _normal_from_bits(sbm: BufferManager, x: nl.NkiTensor, bf16: bool, cb: int) -> nl.NkiTensor:
    """erf_inv(u) for the uniform u of each random word of uint32 tile ``x``, in place; returns ``x`` as float32.

    The uniform takes the word's top 23 bits, or for bfloat16 output its low byte. erf_inv is XLA's ErfInv32 with
    Kahan's accurate log1p. Its temporaries are allocated in scopes of ``sbm`` that close before this returns.
    """
    if bf16:
        nisa.tensor_scalar(
            x, x, op0=nl.bitwise_and, operand0=_BF16_MANTISSA_MASK, op1=nl.left_shift, operand1=_BF16_MANTISSA_SHIFT
        )
        nisa.tensor_scalar(x, x, op0=nl.bitwise_or, operand0=_EXP_ONE)
        lo, hi_minus_lo = _BF16_LO, _BF16_HI_MINUS_LO
    else:
        nisa.tensor_scalar(x, x, op0=nl.right_shift, operand0=_MANTISSA_SHIFT, op1=nl.bitwise_or, operand1=_EXP_ONE)
        lo, hi_minus_lo = _LO, _HI_MINUS_LO
    u = x.view(nl.float32)
    nisa.tensor_scalar(u, u, op0=nl.subtract, operand0=1.0, op1=nl.multiply, operand1=hi_minus_lo)
    nisa.tensor_scalar(u, u, op0=nl.add, operand0=lo, op1=nl.maximum, operand1=lo)

    def alloc(name: str, dtype: nl.DType = nl.float32) -> nl.NkiTensor:
        return sbm.alloc_stack(u.shape, dtype=dtype, name=f"{name}_{cb}", align=_TILE_ALIGN)

    sbm.open_scope(name="erf_inv")
    # y = -u^2; then y = log1p(y), i.e. -w of ErfInv32.
    y = alloc("y")
    nisa.scalar_tensor_tensor(y, u, op0=nl.multiply, operand0=-1.0, op1=nl.multiply, operand1=u)

    # Kahan: log1p(y) = y * log(1 + y) / ((1 + y) - 1), or y where 1 + y == 1.
    sbm.open_scope(name="log1p")
    t = alloc("log1p_t")
    d = alloc("log1p_d")
    inexact = alloc("log1p_inexact", nl.uint32)
    nisa.tensor_scalar(d, y, op0=nl.add, operand0=1.0, op1=nl.subtract, operand1=1.0)  # (1 + y) - 1
    nisa.activation(t, nl.log, y, bias=1.0)
    nisa.tensor_scalar(inexact, d, op0=nl.not_equal, operand0=0.0)
    # d = 1 where d == 0, so the division is finite; those lanes keep y.
    nisa.scalar_tensor_tensor(d, d, op0=nl.equal, operand0=0.0, op1=nl.add, operand1=d)
    nisa.tensor_tensor(t, y, t, op=nl.multiply)
    nisa.reciprocal(d, d)
    nisa.tensor_tensor(t, t, d, op=nl.multiply)
    nisa.tensor_copy_predicated(dst=y, src=t, predicate=inexact)
    sbm.close_scope()

    # ErfInv32 with w = -y: erf_inv = p_lt(w - 2.5) * u where w < 5, else p_ge(sqrt(w) - 3) * u.
    w_lt = alloc("w_lt")
    w_ge = alloc("w_ge")
    p_lt = alloc("p_lt")
    p_ge = alloc("p_ge")
    use_lt = alloc("use_lt", nl.uint32)
    nisa.tensor_scalar(w_lt, y, op0=nl.multiply, operand0=-1.0, op1=nl.subtract, operand1=2.5)
    nisa.activation(w_ge, nl.sqrt, y, scale=-1.0)
    nisa.tensor_scalar(w_ge, w_ge, op0=nl.subtract, operand0=3.0)
    _horner(out=p_lt, acc=p_lt, w=w_lt, coeffs=_ERFINV_W_LT_5, factor=u)
    _horner(out=u, acc=p_ge, w=w_ge, coeffs=_ERFINV_W_GE_5, factor=u)
    nisa.tensor_scalar(use_lt, y, op0=nl.greater, operand0=-5.0)
    nisa.tensor_copy_predicated(dst=u, src=p_lt, predicate=use_lt)
    sbm.close_scope()
    return u
