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

"""Host checks of the bitonic sort planner: a NumPy model of the planned kernel (both row layouts, every dtype, the
values-only path, per-row lengths, the key + payload network) sorts like torch.sort, every plan fits SBUF, and
sort_supported accepts exactly what the kernel does."""

import importlib
import itertools
import pkgutil
import types

import ml_dtypes
import numpy as np
import pytest
import torch
from nkilib.experimental.sort import _bitonic_lnc
from nkilib.experimental.sort._bitonic_long import (
    LONG_BLOCK_FREE,
    MAX_LONG_PADDED_LEN,
    MAX_LONG_TOTAL,
    _merge_schedule,
    _phases,
    long_layout,
    long_platform,
    long_reason,
    long_schedule,
    sort_route,
)
from nkilib.experimental.sort._bitonic_plan import (
    GATHER_CHUNK,
    KV_MAX_FREE,
    KV_MIN_FREE,
    KV_ORDER_BIT,
    MAX_SPLIT_INDEX_BITS,
    P_MAX,
    AccessPattern,
    CrossSubstage,
    FlipSigns,
    Substage,
    TransposedSubstages,
    build_kv_schedule,
    build_schedule,
    build_split_schedule,
    check_shape,
    choose_digits,
    kv_sbuf_bytes,
    plan_sort,
    platform_sbuf_limit,
    sbuf_bytes,
)
from nkilib.experimental.sort.bitonic_sort import sort_supported
from nkilib.experimental.sort.bitonic_sort_torch import bitonic_sort_torch_ref

_MAX_ROW_LEN = {"trn1": 1 << MAX_SPLIT_INDEX_BITS, "trn2": 1 << MAX_SPLIT_INDEX_BITS, "trn3": 1 << MAX_SPLIT_INDEX_BITS}
_LENGTHS = [1 << e for e in range(1, 14)]
_FLT_MAX = np.finfo(np.float32).max
_FLT_TINY = np.finfo(np.float32).tiny
_SIGN = np.uint32(0x80000000)
_NP_DTYPES = {"float32": np.float32, "bfloat16": ml_dtypes.bfloat16, "float16": np.float16, "int32": np.int32}


def _bits(pattern: int) -> np.float32:
    return np.array([pattern], dtype=np.uint32).view(np.float32)[0]


def _strided(buffer: np.ndarray, access: AccessPattern) -> np.ndarray:
    """NumPy view of a [partitions, words] buffer with a planned access pattern, exactly as the kernel addresses it."""
    shape = (buffer.shape[0],) + tuple(count for _, count in access.pattern)
    strides = (buffer.strides[0],) + tuple(stride * buffer.itemsize for stride, _ in access.pattern)
    return np.lib.stride_tricks.as_strided(buffer[:, access.offset :], shape=shape, strides=strides)


def _model_steps(words: np.ndarray, steps) -> np.ndarray:
    """The kernel's network on [partitions, words] uint32: min/max of in-partition pairs (ping-pong), cross steps
    keep min(own, -partner) in place, FlipSigns negates partitions by local-index parity."""
    src = words.copy()
    dst = np.empty_like(src)
    part = np.arange(src.shape[0])
    for step in steps:
        if isinstance(step, Substage):
            f_src, f_dst = src.view(np.float32), dst.view(np.float32)
            low, high = _strided(f_src, step.low), _strided(f_src, step.high)
            np.minimum(low, high, out=_strided(f_dst, step.low))
            np.maximum(low, high, out=_strided(f_dst, step.high))
            src, dst = dst, src
        elif isinstance(step, CrossSubstage):
            negated = (src[part ^ step.distance] ^ _SIGN).view(np.float32)
            np.minimum(src.view(np.float32), negated, out=src.view(np.float32))
        else:
            src[_odd_parity(part, step.bits)] ^= _SIGN
    return src


def _odd_parity(part: np.ndarray, bits: tuple[int, ...]) -> np.ndarray:
    """Partitions whose index has an odd number of set bits among ``bits``."""
    parity = np.zeros(part.shape, dtype=np.int64)
    for bit in bits:
        parity ^= (part >> bit) & 1
    return parity.astype(bool)


def _model_key(rows: np.ndarray, descending: bool) -> np.ndarray:
    """The kernel's sortable unsigned key of each element (uint32; 16-bit keys for 16-bit dtypes)."""
    if rows.dtype == np.int32:
        key = rows.view(np.uint32) ^ _SIGN
        return ~key if descending else key
    if rows.dtype.itemsize == 2:
        bits = rows.view(np.uint16).astype(np.uint32)
        flip = np.where(bits >> 15, np.uint32(0xFFFF), np.uint32(0x8000))
        key = bits ^ flip
        as_f32 = rows.astype(np.float32)
        key = np.where(as_f32 == 0, np.uint32(0x8000), key)
        key = np.where(np.isnan(as_f32), np.uint32(0xFFFF), key)
        return key ^ np.uint32(0xFFFF) if descending else key
    with np.errstate(over="ignore", invalid="ignore"):
        canonical = (rows + np.float32(0.0)).view(np.uint32)
        sign = canonical >> np.uint32(31)
        flip = (np.uint32(0) - sign) | _SIGN
        key = canonical ^ flip
        key |= np.uint32(0) - np.isnan(rows).astype(np.uint32)
    return ~key if descending else key


def _model_words(digit: np.ndarray, position: np.ndarray, index_bits: int, word_bits: int) -> np.ndarray:
    """Network words: digit above position; 31-bit words mapped onto ordered fp32 patterns."""
    w = (digit.astype(np.uint32) << np.uint32(index_bits)) | position.astype(np.uint32)
    if word_bits <= 30:
        return w
    top = (w >> np.uint32(30)).astype(bool)
    return np.where(top, (w ^ np.uint32(0x40000000)) + np.uint32(1), w ^ np.uint32(0xBFFFFFFF)).astype(np.uint32)


def _model_position(words: np.ndarray, index_bits: int, word_bits: int) -> np.ndarray:
    mask = np.uint32((1 << index_bits) - 1)
    if word_bits <= 30:
        return words & mask
    neg = (words >> np.uint32(31)).astype(bool)
    return np.where(neg, (words & mask) ^ mask, (words - np.uint32(1)) & mask)


def _layout(rows: np.ndarray, plan) -> np.ndarray:
    """[R, L] rows -> the kernel's [partitions, words] buffers, one per tile, as a list."""
    free, parts, rpt = plan.free_len, plan.row_partitions, plan.rows_per_tile
    tiles = []
    for t in range(plan.tiles):
        block = rows[t * rpt : (t + 1) * rpt]
        if block.shape[0] < rpt:
            block = np.concatenate([block, np.zeros((rpt - block.shape[0],) + block.shape[1:], block.dtype)])
        tiles.append(np.ascontiguousarray(block.reshape(rpt * parts, free)))
    return tiles


def _unlayout(tiles: list[np.ndarray], plan, num_rows: int) -> np.ndarray:
    rpt, length = plan.rows_per_tile, plan.padded_len
    return np.concatenate([t.reshape(rpt, length) for t in tiles])[:num_rows]


def _model_sort(
    x: np.ndarray,
    descending: bool,
    values_only: bool = False,
    row_partitions: int | None = None,
    limit: int = 212_984,
    lengths: np.ndarray | None = None,
):
    """Replay the planned kernel on [R, N] rows: (values, indices) or values. Rows are sorted tile by tile.

    Positions at or past a row's length (N without lengths) are past: their keys are all ones before every pass,
    as the rows-over-partitions kernel sets them, and every pass must leave their elements in place.
    """
    num_rows, row_len = x.shape
    dtype = {np.dtype(v): k for k, v in _NP_DTYPES.items()}[x.dtype]
    plan = plan_sort(x.shape, dtype, limit, values_only, row_partitions)
    length, index_bits = plan.padded_len, plan.index_bits
    steps = (
        build_schedule(length, 1)
        if plan.row_partitions == 1
        else build_split_schedule(plan.free_len, plan.row_partitions, 1)
    )
    position = np.broadcast_to(np.arange(length, dtype=np.uint32), (num_rows, length))
    lens = np.full(num_rows, row_len) if lengths is None else np.clip(lengths.astype(np.int64), 0, row_len)
    past = position >= lens[:, None]
    if plan.values_only:
        v = np.full((num_rows, length), np.inf, dtype=np.float32)
        # Past positions take the value that sorts last before NaNs are counted.
        real = np.where(past[:, :row_len], -np.inf if descending else np.inf, x.astype(np.float32))
        nan_count = np.isnan(real).sum(axis=1)
        real = -real if descending else real
        v[:, :row_len] = np.where(np.isnan(real), -np.inf if descending else np.inf, real)
        out = _unlayout([_model_steps(t.view(np.uint32), steps) for t in _layout(v, plan)], plan, num_rows)
        out = out.view(np.float32)[:, :row_len]
        out = -out if descending else out
        for r in range(num_rows):
            if descending:
                out[r, : nan_count[r]] = np.nan
            else:
                out[r, lens[r] - nan_count[r] :] = np.nan
        return np.where(past[:, :row_len], x, out.astype(x.dtype))
    key = np.full((num_rows, length), 0xFFFFFFFF, dtype=np.uint32)
    key[:, :row_len] = _model_key(x, descending)
    if plan.key_bits == 16:
        key[:, row_len:] = 0xFFFF
    payload_index: np.ndarray = position.astype(np.int64)
    shift = 0
    for digit in plan.digits:
        key = np.where(past, np.uint32(0xFFFFFFFF), key)
        d = (key >> np.uint32(shift)) & np.uint32((1 << digit) - 1)
        shift += digit
        words = _model_words(d, position, index_bits, plan.word_bits)
        out = _unlayout([_model_steps(t, steps) for t in _layout(words, plan)], plan, num_rows)
        source = _model_position(out, index_bits, plan.word_bits).astype(np.int64)
        assert np.array_equal(np.sort(source, axis=1), position), "a pass must permute every row"
        assert np.array_equal(source[past], position[past]), "past positions must keep their elements"
        key = np.take_along_axis(key, source, axis=1)
        payload_index = np.take_along_axis(payload_index, source, axis=1)
    idx = payload_index[:, :row_len]
    return np.take_along_axis(x, idx, axis=1), idx


def _bitwise(values: np.ndarray) -> np.ndarray:
    return values.view(np.uint16 if values.dtype.itemsize == 2 else np.uint32)


def _canonical(values: np.ndarray) -> np.ndarray:
    if values.dtype == np.int32:
        return values.view(np.uint32)
    as_f32 = values.astype(np.float32)
    bits = np.where(as_f32 == 0, np.float32(0.0), as_f32).view(np.uint32).copy()
    bits[np.isnan(as_f32)] = 0x7FC00000
    return bits


def _check(
    x: np.ndarray,
    descending: bool,
    values_only: bool = False,
    row_partitions: int | None = None,
    lengths: np.ndarray | None = None,
) -> None:
    rows = torch.from_numpy(x.astype(np.float32) if x.dtype.itemsize == 2 else x)
    ref = bitonic_sort_torch_ref(rows, descending, True, False, None if lengths is None else torch.from_numpy(lengths))
    ref_idx = ref["indices"].numpy().astype(np.int64)
    expected = np.take_along_axis(x, ref_idx, axis=1)
    if values_only:
        got = _model_sort(x, descending, True, row_partitions, lengths=lengths)
        assert np.array_equal(_canonical(got), _canonical(expected))
        return
    values, idx = _model_sort(x, descending, False, row_partitions, lengths=lengths)
    assert np.array_equal(idx, ref_idx), f"shape={x.shape} {x.dtype} descending={descending}: indices differ"
    assert np.array_equal(_bitwise(values), _bitwise(expected))


@pytest.mark.parametrize("tiles", [1, 3])
@pytest.mark.parametrize("padded_len", _LENGTHS)
def test_schedule_pairs_every_word_once(padded_len: int, tiles: int) -> None:
    words = padded_len * tiles
    schedule = build_schedule(padded_len, tiles)
    log_len = padded_len.bit_length() - 1
    assert len(schedule) == log_len * (log_len + 1) // 2
    for step in schedule:
        low, high = step.low.addresses(), step.high.addresses()
        assert len(low) == len(high) == words // 2
        assert sorted(low + high) == list(range(words)), f"substage {step} does not pair every word once"
        for lo, hi in zip(low, high, strict=True):
            assert lo // padded_len == hi // padded_len, "pairs must stay within one row"
            base = lo - lo % step.block
            expected = base + step.block - 1 - (lo - base) if step.mirror else lo + step.distance
            assert hi == expected


@pytest.mark.parametrize("padded_len", [2, 4, 8, 16])
def test_network_sorts_every_zero_one_input(padded_len: int) -> None:
    """0-1 principle: a comparator network sorts every input iff it sorts every 0-1 input."""
    inputs = np.array(list(itertools.product([0.0, 1.0], repeat=padded_len)), dtype=np.float32)
    out = _model_steps(inputs.view(np.uint32), build_schedule(padded_len, 1)).view(np.float32)
    assert np.array_equal(out, np.sort(inputs, axis=1))


@pytest.mark.parametrize("free, parts", [(2, 2), (2, 4), (4, 2), (4, 4), (2, 8), (8, 2)])
def test_split_network_sorts_every_zero_one_input(free: int, parts: int) -> None:
    """The same 0-1 check for rows over partitions, through the sign steps and cross-partition steps. Partner and
    sign rules only look at a partition's index within its row's group, so all rows run as one stack."""
    inputs = np.array(list(itertools.product([0.0, 1.0], repeat=free * parts)), dtype=np.float32)
    steps = build_split_schedule(free, parts, 1)
    out = _model_steps(inputs.reshape(-1, free).view(np.uint32), steps).view(np.float32)
    assert np.array_equal(out.reshape(inputs.shape), np.sort(inputs, axis=1))


@pytest.mark.parametrize("free, parts", [(128, 128), (256, 128), (128, 16), (512, 4)])
def test_split_schedule_shape(free: int, parts: int) -> None:
    """Rows over partitions: log2(F)(log2(F)+1)/2 in-partition stages, log2(P_r) merge stages each with its
    cross-partition steps and an F tail, every partition positive at the end."""
    steps = build_split_schedule(free, parts, 1)
    log_free, log_parts = free.bit_length() - 1, parts.bit_length() - 1
    assert sum(isinstance(s, CrossSubstage) for s in steps) == log_parts * (log_parts + 1) // 2
    assert sum(isinstance(s, Substage) for s in steps) == log_free * (log_free + 1) // 2 + log_parts * log_free
    parity = np.zeros(P_MAX, dtype=bool)
    for step in steps:
        if isinstance(step, FlipSigns):
            parity ^= _odd_parity(np.arange(P_MAX), step.bits)
        if isinstance(step, CrossSubstage):
            assert step.distance < parts
    assert not parity.any()


@pytest.mark.parametrize(
    "key_bits, index_bits, expected",
    [
        (32, 13, (30, (16, 16))),
        (32, 14, (30, (16, 16))),
        (32, 15, (31, (16, 16))),
        (16, 15, (31, (16,))),
        (32, 16, (30, (11, 11, 10))),
        (16, 18, (30, (8, 8))),
        (32, 19, (30, (11, 11, 10))),
    ],
)
def test_choose_digits(key_bits: int, index_bits: int, expected) -> None:
    assert choose_digits(key_bits, index_bits) == expected


def test_signed_words_keep_their_order() -> None:
    """31-bit words mapped onto fp32 patterns: unique, non-NaN, ordered like the words (no +0 / -0 tie)."""
    rng = np.random.default_rng(0)
    w = np.concatenate(
        [
            rng.integers(0, 1 << 31, size=20000, dtype=np.uint32),
            np.array([0, 1, (1 << 30) - 2, (1 << 30) - 1, 1 << 30, (1 << 30) + 1, (1 << 31) - 1], dtype=np.uint32),
        ]
    )
    w = np.unique(w)
    pat = _model_words(w >> np.uint32(15), w & np.uint32(0x7FFF), 15, 31)
    as_f32 = pat.view(np.float32)
    assert not np.isnan(as_f32).any()
    assert np.all(np.diff(as_f32.astype(np.float64)) > 0)
    assert np.array_equal(_model_position(pat, 15, 31), w & np.uint32(0x7FFF))


@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("padded_len", _LENGTHS)
def test_model_sorts_every_length(padded_len: int, descending: bool) -> None:
    rng = np.random.default_rng(padded_len)
    for n in range(1, 3) if padded_len == 2 else (padded_len // 2 + 1, padded_len - 1, padded_len):
        x = (
            rng.standard_normal((3, n)).astype(np.float32)
            if n % 2
            else rng.integers(-4, 4, size=(3, n)).astype(np.float32)
        )
        _check(x, descending, row_partitions=1)


def _special_rows(n: int, rng: np.random.Generator) -> np.ndarray:
    specials = np.array(
        [
            np.nan,
            -np.nan,
            _bits(0x7F800001),
            _bits(0xFFFFFFFF),
            np.inf,
            -np.inf,
            0.0,
            -0.0,
            _bits(1),
            _bits(0x80000001),
            _bits(0x007FFFFF),
            _FLT_TINY,
            -_FLT_TINY,
            _FLT_MAX,
            -_FLT_MAX,
            16777216.0,
            16777218.0,
            1.0,
            -1.0,
        ],
        dtype=np.float32,
    )
    ramp = np.arange(n, dtype=np.float32)
    return np.stack(
        [
            rng.standard_normal(n).astype(np.float32),
            rng.integers(0, 3, size=n).astype(np.float32),
            np.full(n, 2.5, dtype=np.float32),
            ramp,
            ramp[::-1].copy(),
            rng.choice(specials, size=n),
            rng.choice(np.array([0.0, -0.0], dtype=np.float32), size=n),
            rng.choice(np.array([np.nan, _bits(0xFFC00001), 1.0], dtype=np.float32), size=n),
            (
                rng.integers(0, 2**23, size=n, dtype=np.uint32) | (rng.integers(0, 2, size=n, dtype=np.uint32) << 31)
            ).view(np.float32),
        ]
    )


@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("row_len", [1, 2, 3, 5, 31, 64, 100, 1000, 4096])
def test_model_special_values(row_len: int, descending: bool) -> None:
    _check(_special_rows(row_len, np.random.default_rng(row_len)), descending, row_partitions=1)


@pytest.mark.parametrize("values_only", [False, True])
@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("row_len, parts", [(256, 2), (1000, 4), (4096, 32), (32768, 128), (3000, 16), (512, 4)])
def test_model_split_rows(row_len: int, parts: int, descending: bool, values_only: bool) -> None:
    rng = np.random.default_rng(row_len + parts)
    _check(_special_rows(row_len, rng), descending, values_only, parts)


@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("row_len, parts", [(777, 1), (300, 1), (4096, 16), (40000, 128)])
def test_model_16_bit_keys(dtype: str, descending: bool, row_len: int, parts: int) -> None:
    rng = np.random.default_rng(row_len)
    rows = _special_rows(row_len, rng)[[0, 1, 5, 6, 7]]
    with np.errstate(over="ignore", invalid="ignore"):
        x = rows.astype(_NP_DTYPES[dtype])
    _check(x, descending, False, parts)
    _check(x, descending, True, parts)


@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("row_len, parts", [(300, 1), (16384, 128), (5000, 8)])
def test_model_int32_keys(descending: bool, row_len: int, parts: int) -> None:
    rng = np.random.default_rng(row_len)
    near = (
        rng.choice(np.array([1 << 24, -(1 << 24), 1 << 30], dtype=np.int64), size=row_len)
        + rng.integers(0, 3, size=row_len)
    ).astype(np.int32)
    x = np.stack(
        [
            rng.integers(-(2**31), 2**31 - 1, size=row_len, dtype=np.int64).astype(np.int32),
            near,
            rng.integers(0, 64, size=row_len).astype(np.int32),
            rng.choice(np.array([-(2**31), 2**31 - 1, 0, -1], dtype=np.int32), size=row_len),
        ]
    )
    _check(x, descending, False, parts)


@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize(
    "dtype, row_len, parts, values_only",
    [
        ("float32", 777, 1, False),
        ("float32", 777, 1, True),
        ("float32", 3000, 16, False),
        ("float32", 3000, 16, True),
        ("bfloat16", 300, 1, False),
        ("float16", 4096, 16, True),
        ("int32", 1000, 1, False),
        ("int32", 5000, 8, False),
        ("float32", 32768, 128, False),
    ],
)
def test_model_lengths(dtype: str, row_len: int, parts: int, values_only: bool, descending: bool) -> None:
    """Per-row lengths, including 0, N and out-of-range values: positions past a row's length keep their
    elements in every pass, and the rest sorts like torch.sort of the row's prefix."""
    rng = np.random.default_rng(row_len + parts)
    if dtype == "int32":
        x = rng.integers(-4, 4, size=(9, row_len)).astype(np.int32)
    else:
        with np.errstate(over="ignore", invalid="ignore"):
            x = _special_rows(row_len, rng).astype(_NP_DTYPES[dtype])
    lengths = rng.integers(0, row_len + 1, size=x.shape[0])
    lengths[:5] = [0, row_len, 1, -3, row_len + 5]
    _check(x, descending, values_only, parts, lengths.astype(np.int32))


@pytest.mark.parametrize("platform", sorted(_MAX_ROW_LEN))
def test_every_plan_fits_sbuf(platform: str) -> None:
    limit = platform_sbuf_limit(platform)
    lengths = sorted({n for e in range(1, 20) for n in (1 << e, (1 << e) - 1, (1 << e) + 1)} | {1, 3000, 40000})
    for row_len, dtype in itertools.product(
        [n for n in lengths if n <= _MAX_ROW_LEN[platform]], ["float32", "bfloat16"]
    ):
        for num_rows in (1, 8, 127, 129, 4096):
            for values_only in (False, True):
                plan = plan_sort((num_rows, row_len), dtype, limit, values_only)
                assert plan.sbuf_bytes <= limit
                assert plan.sbuf_bytes == sbuf_bytes(
                    plan.padded_len, row_len, plan.tiles_per_batch, plan.row_partitions, plan.key_bits, plan.values_only
                )
                assert 1 <= plan.tiles_per_batch <= plan.tiles
                assert plan.free_len * plan.row_partitions == plan.padded_len
                assert plan.rows_per_tile * plan.row_partitions == P_MAX


def test_long_and_few_rows_spread_over_partitions() -> None:
    """The planner spreads single long rows over all partitions and keeps full tiles of short rows on one each."""
    limit = platform_sbuf_limit("trn2")
    assert plan_sort((1, 32768), "float32", limit).row_partitions == 128
    assert plan_sort((1, 32768), "float32", limit, values_only=True).row_partitions == 128
    assert plan_sort((8, 65536), "float32", limit).row_partitions > 1
    assert plan_sort((4096, 256), "float32", limit).row_partitions == 1
    assert plan_sort((128, 4096), "float32", limit).row_partitions == 1


@pytest.mark.parametrize("platform", sorted(_MAX_ROW_LEN))
def test_sort_supported_boundaries(platform: str) -> None:
    longest = _MAX_ROW_LEN[platform]
    assert sort_supported((1, longest), "float32", platform=platform) == (True, "")
    for descending, stable in itertools.product([False, True], repeat=2):
        assert sort_supported((3, 7), np.float32, descending, stable, platform)[0]
    for dtype in ("bfloat16", "float16", "int32"):
        assert sort_supported((8, 1000), dtype, platform=platform)[0]
    rejected = [
        ((1, longest + 1), "int32"),
        ((1, MAX_LONG_PADDED_LEN + 1), "float32"),
        ((128,), "float32"),
        ((2, 3, 4), "float32"),
        ((0, 8), "float32"),
        ((8, 0), "float32"),
        ((8, 8), "int16"),
        ((8, 8), "float64"),
    ]
    for shape, dtype in rejected:
        ok, reason = sort_supported(shape, dtype, platform=platform)
        assert not ok and reason, f"{shape} {dtype} should be rejected"


def test_rows_over_partitions_stop_at_the_uint32_gather_offsets() -> None:
    """Rows over partitions gather by uint32 offsets into a table of every padded row, so the table holds at most
    2**32 elements; rows on one partition gather within it and take any number of rows."""
    limit = platform_sbuf_limit("trn2")
    longest = 1 << MAX_SPLIT_INDEX_BITS
    assert check_shape((8192, longest), "float32", limit) is None
    for shape in [(8193, longest), (16384, longest)]:
        reason = check_shape(shape, "float32", limit)
        assert reason is not None and "uint32 gather offsets" in reason
        assert sort_supported(shape, "float32") == (False, reason)
    assert check_shape((1 << 20, 8192), "float32", limit) is None
    assert plan_sort((1 << 20, 8192), "float32", limit).row_partitions == 1
    plan = plan_sort((8192, longest), "float32", limit)
    assert plan.tiles * P_MAX * plan.free_len <= 1 << 32


@pytest.mark.parametrize("platform", sorted(_MAX_ROW_LEN))
def test_sort_supported_matches_kernel_check(platform: str) -> None:
    """The kernel validates with check_shape and the SBUF size of its target; sort_supported must agree."""
    limit = platform_sbuf_limit(platform)
    shapes = [(r, n) for r in (1, 128, 300) for n in (1, 2, 1000, 8192, 8193, 16384, 1 << 19, (1 << 19) + 1)]
    for shape, dtype in itertools.product(shapes, ["float32", "float16", "int8", "int32"]):
        ok, reason = sort_supported(shape, dtype, platform=platform)
        kernel_reason = check_shape(shape, dtype, limit)
        takes_long = kernel_reason is not None and platform != "trn1" and long_reason(shape, dtype) is None
        assert ok == (kernel_reason is None or takes_long)
        if kernel_reason is None:
            assert reason == ""
            plan_sort(shape, dtype, limit)
        else:
            with pytest.raises(ValueError):
                plan_sort(shape, dtype, limit)
            if not ok:
                assert reason.startswith(kernel_reason)


@pytest.mark.parametrize("dim", [0, 1, -1])
@pytest.mark.parametrize("descending", [False, True])
def test_torch_wrapper_matches_torch_sort(monkeypatch, dim: int, descending: bool) -> None:
    """The wrapper's reshaping and int64 widening around a stand-in for the device kernel."""
    sort_module = importlib.import_module("nkilib.experimental.sort.bitonic_sort")

    def stand_in(rows, descending=False, stable=False):
        values, idx = torch.sort(rows, dim=-1, descending=descending, stable=True)
        return values, idx.to(torch.int32)

    monkeypatch.setattr(sort_module, "bitonic_sort", stand_in)
    x = torch.from_numpy(np.random.default_rng(1).integers(0, 4, size=(3, 5, 7)).astype(np.float32))
    out = sort_module.bitonic_sort_torch_op(x, dim=dim, descending=descending, stable=True)
    ref = torch.sort(x, dim=dim, descending=descending, stable=True)
    assert out.indices.dtype == torch.int64
    assert torch.equal(out.values, ref.values) and torch.equal(out.indices, ref.indices)


@pytest.mark.parametrize("shape", [(), (0, 5), (5, 0), (2, 0, 3)])
def test_torch_wrapper_returns_torch_sort_for_empty_and_0d_inputs(monkeypatch, shape: tuple[int, ...]) -> None:
    """Nothing to sort: the wrapper returns what torch.sort returns and does not run the kernel."""
    sort_module = importlib.import_module("nkilib.experimental.sort.bitonic_sort")

    def no_kernel(*args, **kwargs):
        raise AssertionError("the kernel ran on an empty or 0-d input")

    monkeypatch.setattr(sort_module, "bitonic_sort", no_kernel)
    x = torch.zeros(shape)
    out = sort_module.bitonic_sort_torch_op(x, dim=-1, descending=True)
    ref = torch.sort(x, dim=-1, descending=True)
    assert out.values.shape == ref.values.shape and out.indices.dtype == torch.int64
    assert torch.equal(out.values, ref.values) and torch.equal(out.indices, ref.indices)


def test_package_exports_survive_importing_every_submodule() -> None:
    """Importing a submodule binds it on the package under its own name, which would replace an export of the same
    name (the tests import the torch reference modules)."""
    package = importlib.import_module("nkilib.experimental.sort")
    for info in pkgutil.iter_modules(package.__path__):
        importlib.import_module(f"{package.__name__}.{info.name}")
    for name in package.__all__:
        assert not isinstance(getattr(package, name), types.ModuleType), f"{name} is shadowed by a submodule"


def test_gather_chunk_is_the_isa_group_width() -> None:
    assert GATHER_CHUNK == 512


# ---------------------------------------------------------------------------------------------------------------
# Key + payload network
# ---------------------------------------------------------------------------------------------------------------

_KV_LIMIT = 212_984
_F32 = np.float32


def _kv_exchange(k_src, k_dst, v_src, v_dst, step) -> None:
    """The kernel's compare-exchange in fp32, instruction by instruction, on strided views."""
    ka, kb = _strided(k_src, step.low), _strided(k_src, step.high)
    va, vb = _strided(v_src, step.low), _strided(v_src, step.high)
    greater = (ka > kb).astype(_F32)
    equal = (ka == kb).astype(_F32)
    delta = (vb - va).astype(_F32)
    equal = (np.minimum(delta, _F32(0.0)) * equal).astype(_F32)
    greater = (greater * delta).astype(_F32)
    greater = (greater + equal).astype(_F32)
    np.add(va, greater, out=_strided(v_dst, step.low))
    np.subtract(vb, greater, out=_strided(v_dst, step.high))
    np.minimum(ka, kb, out=_strided(k_dst, step.low))
    np.maximum(ka, kb, out=_strided(k_dst, step.high))


def _transpose_blocks(buffer: np.ndarray) -> np.ndarray:
    """Every 128 x 128 block of a [128, W] buffer transposed (the TensorE transposes of the kernel)."""
    blocks = buffer.reshape(P_MAX, -1, P_MAX)
    return np.ascontiguousarray(blocks.transpose(2, 1, 0).reshape(P_MAX, -1))


def _model_kv_steps(keys: np.ndarray, payloads: np.ndarray, steps) -> tuple[np.ndarray, np.ndarray]:
    """The kernel's key + payload network on [128, W] fp32 buffers, ping-ponging as run_network does."""
    k = [keys.copy(), np.empty_like(keys)]
    v = [payloads.copy(), np.empty_like(payloads)]
    part = np.arange(P_MAX)
    cur = 0
    for step in steps:
        if isinstance(step, FlipSigns):
            odd = _odd_parity(part, step.bits)
            k[cur].view(np.uint32)[odd] ^= _SIGN
            v[cur].view(np.uint32)[odd] ^= _SIGN
        elif isinstance(step, Substage):
            _kv_exchange(k[cur], k[1 - cur], v[cur], v[1 - cur], step)
            cur = 1 - cur
        else:
            assert isinstance(step, TransposedSubstages)
            k[1 - cur], v[1 - cur] = _transpose_blocks(k[cur]), _transpose_blocks(v[cur])
            cur = 1 - cur
            for sub in step.substages:
                _kv_exchange(k[cur], k[1 - cur], v[cur], v[1 - cur], sub)
                cur = 1 - cur
            k[1 - cur], v[1 - cur] = _transpose_blocks(k[cur]), _transpose_blocks(v[cur])
            cur = 1 - cur
    return k[cur], v[cur]


def _kv_layout(rows: np.ndarray, plan, first_tile: int, batch_tiles: int, fill) -> np.ndarray:
    """Rows of a batch -> the kernel's [128, g * F] layout (_split_load): row r of tile t at partitions
    (r mod rows_per_tile) * P_r + q // F, column g * F + q % F; absent rows are ``fill``."""
    free, parts, rpt = plan.free_len, plan.row_partitions, plan.rows_per_tile
    out = np.full((P_MAX, batch_tiles * free), fill, dtype=rows.dtype)
    for seg in range(batch_tiles):
        row0 = (first_tile + seg) * rpt
        block = rows[row0 : row0 + rpt]
        out[: block.shape[0] * parts, seg * free : (seg + 1) * free] = block.reshape(-1, free)
    return out


def _kv_unlayout(buffer: np.ndarray, plan, first_tile: int, batch_tiles: int, rows: np.ndarray) -> None:
    """Inverse of _kv_layout into ``rows`` (present rows only)."""
    free, parts, rpt = plan.free_len, plan.row_partitions, plan.rows_per_tile
    for seg in range(batch_tiles):
        row0 = (first_tile + seg) * rpt
        present = min(rpt, rows.shape[0] - row0)
        if present > 0:
            rows[row0 : row0 + present] = buffer[: present * parts, seg * free : (seg + 1) * free].reshape(present, -1)


def _model_kv_sort(
    x: np.ndarray, descending: bool, row_partitions: int | None = None, lengths: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Replay of the kernel's key + payload path on [R, N] rows: (values, indices), batch by batch, with the NaN
    fallback gather of every batch that holds a NaN."""
    num_rows, row_len = x.shape
    dtype = {np.dtype(v): k for k, v in _NP_DTYPES.items()}[x.dtype]
    plan = plan_sort(x.shape, dtype, _KV_LIMIT, False, row_partitions, kv=True)
    assert plan.kv
    length = plan.padded_len
    order = _F32(1 << KV_ORDER_BIT)
    lens = np.full(num_rows, row_len) if lengths is None else np.clip(lengths.astype(np.int64), 0, row_len)
    padded = np.zeros((num_rows, length), dtype=x.dtype)
    padded[:, :row_len] = x
    raw = padded.view(np.uint16 if x.dtype.itemsize == 2 else np.uint32).astype(np.uint32)
    sign = raw >> np.uint32(15 if x.dtype.itemsize == 2 else 31)
    with np.errstate(invalid="ignore", over="ignore"):
        xf = padded.astype(np.float32)
        nan = np.isnan(xf)
        if descending:
            # 0.0 - x; max ignores a NaN operand.
            key = np.where(nan, _F32(-np.inf), np.maximum(_F32(0.0) - xf, _F32(-np.inf)))
        else:
            key = np.where(nan, _F32(np.inf), np.minimum(xf + _F32(0.0), _F32(np.inf)))
    position = np.broadcast_to(np.arange(length), (num_rows, length))
    past = position >= lens[:, None]
    key = np.where(past, _F32(np.inf), key).astype(np.float32)
    flag = (nan > past) if descending else (nan | past)
    base = (2 * position).astype(np.float32) + (order if descending else _F32(0.0))
    payload = (flag.astype(np.float32) * (-order if descending else order) + base).astype(np.float32)
    payload = (payload + sign.astype(np.float32)).astype(np.float32)
    out_keys = np.empty_like(key)
    out_payloads = np.empty_like(payload)
    nan_batches = np.zeros(num_rows, dtype=bool)
    for first in range(0, plan.tiles, plan.tiles_per_batch):
        batch = min(plan.tiles_per_batch, plan.tiles - first)
        steps = build_kv_schedule(plan.free_len, plan.row_partitions, batch)
        # Rows past R fill the last tile; the network never pairs words of different rows, so their content does
        # not matter here.
        k = _kv_layout(key, plan, first, batch, _F32(0.0))
        v = _kv_layout(payload, plan, first, batch, _F32(0.0))
        k2, v2 = _model_kv_steps(k, v, steps)
        _kv_unlayout(k2, plan, first, batch, out_keys)
        _kv_unlayout(v2, plan, first, batch, out_payloads)
        rows0 = first * plan.rows_per_tile
        rows1 = min(num_rows, (first + batch) * plan.rows_per_tile)
        nan_batches[rows0:rows1] = nan[rows0:rows1].any()
    ints = out_payloads.astype(np.uint32)
    assert np.array_equal(ints.astype(np.float32), out_payloads), "payloads must stay exact integers"
    index = ((ints >> np.uint32(1)) & np.uint32(length - 1)).astype(np.int64)
    assert np.array_equal(np.sort(index, axis=1), position), "the network must permute every row"
    assert np.array_equal(index[past], position[past]), "past positions must keep their elements"
    with np.errstate(invalid="ignore"):
        vals = (_F32(0.0) - out_keys) if descending else out_keys
    zsign = ints & np.uint32(1)
    if x.dtype.itemsize == 2:
        values = (vals.astype(x.dtype).view(np.uint16) | (zsign.astype(np.uint16) << np.uint16(15))).view(x.dtype)
    else:
        values = (vals.view(np.uint32) | (zsign << np.uint32(31))).view(np.float32)
    values = np.where(past, padded, values)[:, :row_len]
    idx = index[:, :row_len]
    gathered = np.take_along_axis(x, np.minimum(idx, row_len - 1), axis=1)
    values[nan_batches] = gathered[nan_batches]
    return values, idx


def _check_kv(
    x: np.ndarray, descending: bool, row_partitions: int | None = None, lengths: np.ndarray | None = None
) -> None:
    rows = torch.from_numpy(x.astype(np.float32) if x.dtype.itemsize == 2 else x)
    ref = bitonic_sort_torch_ref(rows, descending, True, False, None if lengths is None else torch.from_numpy(lengths))
    ref_idx = ref["indices"].numpy().astype(np.int64)
    values, idx = _model_kv_sort(x, descending, row_partitions, lengths)
    assert np.array_equal(idx, ref_idx), f"shape={x.shape} {x.dtype} descending={descending}: indices differ"
    assert np.array_equal(_bitwise(values), _bitwise(np.take_along_axis(x, ref_idx, axis=1)))


def _kv_semantic_steps(keys: np.ndarray, payloads: np.ndarray, steps, parts: int) -> tuple[np.ndarray, np.ndarray]:
    """The network's meaning on rows of [batch, P_r, F]: TransposedSubstages pair partitions p and p + d."""
    k, v = keys.copy(), payloads.copy()
    part = np.arange(parts)
    for step in steps:
        if isinstance(step, FlipSigns):
            odd = _odd_parity(part, step.bits)
            k[:, odd], v[:, odd] = -k[:, odd], -v[:, odd]
            continue
        if isinstance(step, Substage):
            pairs = [(np.array(step.low.addresses()), np.array(step.high.addresses()), False)]
        else:
            pairs = [
                (
                    np.flatnonzero(part & sub.distance == 0),
                    np.flatnonzero(part & sub.distance == 0) + sub.distance,
                    True,
                )
                for sub in step.substages
            ]
        for lo, hi, cross in pairs:
            take = (np.s_[:, lo, :], np.s_[:, hi, :]) if cross else (np.s_[:, :, lo], np.s_[:, :, hi])
            ka, kb, va, vb = k[take[0]], k[take[1]], v[take[0]], v[take[1]]
            swap = (ka > kb) | ((ka == kb) & (va > vb))
            k[take[0]], k[take[1]] = np.where(swap, kb, ka), np.where(swap, ka, kb)
            v[take[0]], v[take[1]] = np.where(swap, vb, va), np.where(swap, va, vb)
    return k, v


@pytest.mark.parametrize("free, parts", [(2, 2), (2, 4), (4, 2), (4, 4), (2, 8), (8, 2)])
def test_kv_network_sorts_every_zero_one_input(free: int, parts: int) -> None:
    """0-1 principle for the key + payload schedule; the payload (the position) must come out as a stable argsort."""
    n = free * parts
    inputs = np.array(list(itertools.product([0.0, 1.0], repeat=n)), dtype=np.float32)
    steps = build_kv_schedule(free, parts, 1)
    positions = np.broadcast_to(np.arange(n, dtype=np.float32), inputs.shape).reshape(-1, parts, free)
    k, v = _kv_semantic_steps(inputs.reshape(-1, parts, free), positions, steps, parts)
    assert np.array_equal(k.reshape(inputs.shape), np.sort(inputs, axis=1))
    assert np.array_equal(v.reshape(inputs.shape), np.argsort(inputs, axis=1, kind="stable").astype(np.float32))


@pytest.mark.parametrize("tiles", [1, 3])
@pytest.mark.parametrize("free, parts", [(128, 2), (128, 128), (256, 16), (2048, 128), (1024, 4)])
def test_kv_schedule_shape(free: int, parts: int, tiles: int) -> None:
    """log2(L)(log2(L)+1)/2 compare-exchanges, the cross-partition ones transposed, every partition positive at the
    end, and every substage pairing each word once."""
    steps = build_kv_schedule(free, parts, tiles)
    log_len = (free * parts).bit_length() - 1
    log_parts = parts.bit_length() - 1
    cross = [s for s in steps if isinstance(s, TransposedSubstages)]
    assert len(cross) == log_parts
    assert sum(len(s.substages) for s in cross) == log_parts * (log_parts + 1) // 2
    in_part = [s for s in steps if isinstance(s, Substage)]
    assert len(in_part) + sum(len(s.substages) for s in cross) == log_len * (log_len + 1) // 2
    parity = np.zeros(P_MAX, dtype=bool)
    for step in steps:
        if isinstance(step, FlipSigns):
            parity ^= _odd_parity(np.arange(P_MAX), step.bits)
            assert max(step.bits) < log_parts
    assert not parity.any()
    words = free * tiles
    for sub in in_part + [s for c in cross for s in c.substages]:
        low, high = sub.low.addresses(), sub.high.addresses()
        assert sorted(low + high) == list(range(words))
    for c in cross:
        for sub in c.substages:
            assert sub.distance < parts
            for lo in sub.low.addresses():
                assert lo // P_MAX == (lo + sub.distance) // P_MAX, "transposed pairs stay in one 128-block"


@pytest.mark.parametrize("dtype", ["float32", "bfloat16", "float16"])
@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("row_len, parts", [(256, 2), (1000, 8), (4096, 32), (20000, 128), (32768, 128)])
def test_model_kv_special_values(dtype: str, descending: bool, row_len: int, parts: int) -> None:
    """Every special value (NaN payloads, +-inf, +-0, subnormals, ties) through the key + payload network, padded
    and full rows; NaN rows take the fallback gather, the others the values from the sorted keys."""
    rng = np.random.default_rng(row_len + parts)
    rows = _special_rows(row_len, rng)
    if dtype != "float32":
        with np.errstate(over="ignore", invalid="ignore"):
            rows = rows.astype(_NP_DTYPES[dtype])
    for r in range(rows.shape[0]):
        _check_kv(rows[r : r + 1], descending, parts)


@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize(
    "num_rows, row_len, parts",
    [(9, 3000, 32), (130, 300, 4), (8, 4096, 16), (3, 20000, 128), (17, 1024, 2), (5, 200000, 128)],
)
def test_model_kv_batches_and_lengths(num_rows: int, row_len: int, parts: int, descending: bool) -> None:
    """Several rows per tile, batches of tiles and a partial last batch, with and without per-row lengths (0, N, 1,
    out of range); NaN-free rows keep the values from the keys."""
    rng = np.random.default_rng(num_rows * row_len)
    x = rng.integers(-3, 3, size=(num_rows, row_len)).astype(np.float32)
    x[::3] = np.where(x[::3] == 0, np.float32(-0.0), x[::3])
    _check_kv(x, descending, parts)
    lengths = rng.integers(0, row_len + 1, size=num_rows)
    edges = [0, row_len, 1, -3, row_len + 5][:num_rows]
    lengths[: len(edges)] = edges
    _check_kv(x, descending, parts, lengths.astype(np.int32))
    x[1, 7] = np.nan
    _check_kv(x, descending, parts, lengths.astype(np.int32))


@pytest.mark.parametrize(
    "shape, dtype, expected",
    [
        # Measured on trn2 (neuron-bench, bitonic_sort with values and indices): the faster method is chosen.
        ((1, 256), "float32", False),
        ((1, 512), "float32", True),
        ((1, 2048), "float32", True),
        ((1, 16384), "float32", True),
        ((1, 32768), "float32", True),
        ((1, 262144), "float32", True),
        ((8, 4096), "float32", True),
        ((8, 65536), "float32", True),
        ((16, 4096), "float32", True),
        ((32, 2048), "float32", True),
        ((64, 1024), "float32", False),
        ((128, 1024), "float32", False),
        ((128, 4096), "float32", False),
        ((4096, 256), "float32", False),
        ((1, 512), "bfloat16", False),
        ((1, 32768), "bfloat16", False),
        ((2, 32768), "bfloat16", False),
        ((128, 2048), "bfloat16", False),
        ((1, 65536), "bfloat16", True),
        ((1, 262144), "bfloat16", True),
        ((16, 4096), "bfloat16", True),
    ],
)
def test_kv_planner_choice(shape: tuple[int, int], dtype: str, expected: bool) -> None:
    """The key + payload network takes the float shapes where it measured faster, never values only, int32 or
    kv=False."""
    limit = platform_sbuf_limit("trn2")
    assert plan_sort(shape, dtype, limit, kv=None).kv == expected
    assert not plan_sort(shape, dtype, limit, kv=False).kv
    assert not plan_sort(shape, dtype, limit, values_only=True, kv=None).kv
    assert not plan_sort(shape, "int32", limit, kv=None).kv


def test_kv_planner_limits() -> None:
    """Rows of the key + payload network: up to 2**18 elements, F in [128, 2048], partition counts by estimate."""
    limit = platform_sbuf_limit("trn2")
    assert plan_sort((1, 32768), "float32", limit, kv=None).row_partitions == 128
    assert plan_sort((8, 65536), "float32", limit, kv=None).row_partitions == 32
    assert not plan_sort((1, 1 << 19), "float32", limit, kv=None).kv
    with pytest.raises(ValueError):
        plan_sort((1, 1 << 19), "float32", limit, kv=True)
    with pytest.raises(ValueError):
        plan_sort((1, 1 << 15), "int32", limit, kv=True)
    with pytest.raises(ValueError):
        plan_sort((1, 128), "float32", limit, kv=True)


@pytest.mark.parametrize("platform", ["trn2", "trn3"])
def test_every_kv_plan_fits_sbuf(platform: str) -> None:
    limit = platform_sbuf_limit(platform)
    lengths = sorted({n for e in range(8, 19) for n in (1 << e, (1 << e) - 1, (1 << e) + 1)} - {(1 << 18) + 1})
    for row_len, dtype in itertools.product(lengths, ["float32", "bfloat16"]):
        for num_rows in (1, 8, 127, 129, 4096):
            plan = plan_sort((num_rows, row_len), dtype, limit, kv=True)
            assert plan.kv and plan.sbuf_bytes <= limit
            assert plan.sbuf_bytes == kv_sbuf_bytes(
                plan.free_len, plan.tiles_per_batch, plan.row_partitions, 32 if dtype == "float32" else 16
            )
            assert KV_MIN_FREE <= plan.free_len <= KV_MAX_FREE
            assert 1 <= plan.tiles_per_batch <= plan.tiles
            assert plan.free_len * plan.row_partitions == plan.padded_len


def test_long_rows_take_float_rows_past_one_network() -> None:
    """Float rows past 2**19 take the HBM merge on trn2 and later, up to 2**23 padded elements; int32 rows, trn1
    and longer rows stay rejected."""
    longest = 1 << MAX_SPLIT_INDEX_BITS
    for dtype in ("float32", "bfloat16", "float16"):
        for platform in ("trn2", "trn3"):
            assert sort_supported((1, longest + 1), dtype, platform=platform) == (True, "")
            assert sort_supported((3, 1 << 23), dtype, platform=platform) == (True, "")
        assert not sort_supported((1, longest + 1), dtype, platform="trn1")[0]
        ok, reason = sort_supported((1, (1 << 23) + 1), dtype, platform="trn2")
        assert not ok and "limit of long rows" in reason
    ok, reason = sort_supported((1, longest + 1), "int32", platform="trn2")
    assert not ok and "float keys only" in reason


@pytest.mark.parametrize(
    "row_len, blocks",
    [((1 << 19) + 1, 4), (600000, 4), (1 << 20, 4), ((1 << 20) + 1, 8), (1 << 21, 8), (1 << 23, 32)],
)
def test_long_layout_pads_to_a_power_of_two_of_blocks(row_len: int, blocks: int) -> None:
    block, count = long_layout(row_len)
    assert block == P_MAX * LONG_BLOCK_FREE == 1 << 18
    assert count == blocks and block * count >= row_len


def test_long_reason() -> None:
    assert long_reason((2, 1 << 20), "float32") is None
    assert long_reason((1, MAX_LONG_PADDED_LEN), "bfloat16") is None
    for shape, dtype, words in [
        ((1, MAX_LONG_PADDED_LEN + 1), "float32", "limit of long rows"),
        ((1, 1 << 20), "int32", "float keys only"),
        ((1 << 20,), "float32", "2-D"),
        ((8193, 1 << MAX_SPLIT_INDEX_BITS), "float32", "fits one network"),
        ((MAX_LONG_TOTAL // (1 << 20) + 1, 1 << 20), "float32", "limit"),
    ]:
        reason = long_reason(shape, dtype)
        assert reason is not None and words in reason


def test_merge_schedule_is_the_last_stage_of_the_key_payload_network() -> None:
    """A block merge runs the last stage of build_kv_schedule: the cross-partition half-cleaners on transposed
    words, then the in-partition half-cleaners, with no sign flips."""
    full = build_kv_schedule(LONG_BLOCK_FREE, P_MAX, 1)
    merge = _merge_schedule(LONG_BLOCK_FREE)
    last_transposed = max(i for i, step in enumerate(full) if isinstance(step, TransposedSubstages))
    assert merge == full[last_transposed:]
    assert not any(isinstance(step, FlipSigns) for step in merge)


def test_long_rows_reject_lengths_and_share_the_kernels_reason() -> None:
    """sort_supported rejects lengths on a long row, and its reasons are the kernels' (sort_route)."""
    longest = 1 << MAX_SPLIT_INDEX_BITS
    ok, reason = sort_supported((1, longest + 1), "float32", platform="trn2", lengths=True)
    assert not ok and "take no lengths" in reason
    assert sort_supported((1, 1000), "float32", platform="trn2", lengths=True) == (True, "")
    for shape, dtype, words in [
        ((1, longest + 1), "int32", "float keys only"),
        ((1, (1 << 23) + 1), "float32", "limit of long rows"),
    ]:
        reason, long_path = sort_route(shape, dtype, platform_sbuf_limit("trn2"), False, True, False)
        assert not long_path and reason is not None and words in reason
        assert sort_supported(shape, dtype, platform="trn2") == (False, reason)
    assert sort_route((2, 1 << 20), "bfloat16", platform_sbuf_limit("trn2"), True, True, False) == (None, True)
    assert sort_route((2, 1 << 20), "bfloat16", platform_sbuf_limit("trn1"), True, False, False)[1] is False


def _merge_in_place(block: list) -> None:
    """The in-SBUF block merge: half-cleaners at distances C / 2 ... 1, which sort a bitonic block ascending."""
    distance = len(block) // 2
    while distance >= 1:
        for i in range(len(block)):
            if not i & distance and block[i] > block[i + distance]:
                block[i], block[i + distance] = block[i + distance], block[i]
        distance //= 2


def _negated(run: list) -> list:
    return [(-key, -position) for key, position in run]


def _replay_long_row(keys: np.ndarray, block: int, steps: list[tuple] | None = None) -> list:
    """sort_long_rows on (key, position) pairs in numpy, with blocks of ``block`` elements: a block sort is a full
    sort, a held-negated block stores negated pairs, and a merge is the half-cleaner cascade. ``steps`` replaces
    long_schedule's order."""
    blocks = len(keys) // block
    pairs = [(float(k), i) for i, k in enumerate(keys)]
    hbm = [pairs[b * block : (b + 1) * block] for b in range(blocks)]
    for step in long_schedule(blocks) if steps is None else steps:
        if step[0] == "sort":
            _, blk, negate = step
            run = _negated(hbm[blk]) if negate else list(hbm[blk])
            hbm[blk] = sorted(run)
            continue
        _, low, high, negate_low, negate_high, merge = step
        a = _negated(hbm[low]) if negate_low else hbm[low]
        b = _negated(hbm[high]) if negate_high else hbm[high]
        lo = [min(x, y) for x, y in zip(a, b, strict=True)]
        hi = [max(x, y) for x, y in zip(a, b, strict=True)]
        if merge:
            _merge_in_place(lo)
            _merge_in_place(hi)
        hbm[low], hbm[high] = lo, hi
    return [pair for run in hbm for pair in run]


@pytest.mark.parametrize("blocks", [2, 4, 8, 16, 32])
def test_long_schedule_sorts_a_row_of_blocks(blocks: int) -> None:
    """Replaying the block schedule in numpy gives the stable ascending order of (key, position), for every block
    count the long path takes (4 to 32, and 2) and for a block size of 2 and 8 elements."""
    rng = np.random.default_rng(blocks)
    for block in (2, 8):
        for keys in (rng.integers(-3, 4, blocks * block), rng.random(blocks * block), np.zeros(blocks * block)):
            got = _replay_long_row(keys.astype(np.float32), block)
            assert got == sorted((float(k), i) for i, k in enumerate(keys.astype(np.float32)))


def test_long_platform_takes_neuroncore_v3_and_later() -> None:
    assert long_platform("trn2") and long_platform("trn3") and long_platform("trn3_a0")
    assert not long_platform("trn1") and not long_platform("inf2")


def _blocks_of(step: tuple) -> tuple[int, ...]:
    return (step[1],) if step[0] == "sort" else (step[1], step[2])


@pytest.mark.parametrize("blocks", [2, 4, 8, 16, 32])
def test_phases_are_the_schedule_in_steps_on_disjoint_blocks(blocks: int) -> None:
    """The phases two programs share keep the schedule's order, and no two steps of a phase touch the same block,
    so a phase's steps can run on either program between two barriers."""
    phases = _phases(long_schedule(blocks))
    assert [step for phase in phases for step in phase] == long_schedule(blocks)
    for phase in phases:
        touched = [blk for step in phase for blk in _blocks_of(step)]
        assert len(touched) == len(set(touched))
    assert len(phases[0]) == blocks and all(step[0] == "sort" for step in phases[0])


@pytest.mark.parametrize("blocks", [2, 4, 8])
def test_long_row_over_two_programs_sorts_in_any_order_within_a_phase(blocks: int) -> None:
    """Replaying each phase with program 1's steps first (the reverse of the schedule) gives the same order as one
    program does."""
    rng = np.random.default_rng(blocks)
    keys = rng.integers(-3, 4, blocks * 8).astype(np.float32)
    reordered = []
    for phase in _phases(long_schedule(blocks)):
        reordered += [step for i, step in enumerate(phase) if i % 2 == 1] + [
            step for i, step in enumerate(phase) if i % 2 == 0
        ]
    got = _replay_long_row(keys, 8, reordered)
    assert got == sorted((float(k), i) for i, k in enumerate(keys))


@pytest.mark.parametrize(
    "shape, dtype, values_only, lengths, expected",
    [
        ((1, 1 << 15), "float32", False, False, 128),
        ((1, 40000), "float32", False, False, 256),
        ((1, 1 << 18), "bfloat16", False, False, 1024),
        ((1, 1 << 19), "float16", False, False, 1024),
        ((1, (1 << 15) - 1), "float32", False, False, 0),
        ((1, (1 << 19) + 1), "float32", False, False, 0),
        ((1, 1 << 16), "int32", False, False, 0),
        ((1, 1 << 16), "float32", True, False, 0),
        ((1, 1 << 16), "float32", False, True, 0),
        ((2, 1 << 16), "float32", False, False, 0),
    ],
)
def test_split_free_cuts_one_float_row_with_indices(
    shape: tuple[int, int], dtype: str, values_only: bool, lengths: bool, expected: int
) -> None:
    """One float row with indices of 2**15 to 2**19 elements is cut into 2 blocks (4 from 2**19) of F = 128 to 1024
    at LNC=2; every other call is not, and one program never is."""
    assert _bitonic_lnc.split_free(shape, dtype, 2, values_only, lengths) == expected
    assert _bitonic_lnc.split_free(shape, dtype, 1, values_only, lengths) == 0
