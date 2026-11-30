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

"""Planner for the bitonic sort kernel: row layout, compare-exchange schedule, key digits and SBUF budget.
Pure Python, so the kernel (at trace time) and the host tests (NumPy model) share one description of the network.

Two row layouts:
  - one row per partition (row_partitions == 1): up to 128 rows per tile, a row of padded length L on one partition;
  - one row over P_r = 2..128 partitions (row_partitions > 1): element q of a row sits on partition q // F at
    free position q % F, F = L / P_r, and a tile holds 128 / P_r rows on consecutive partition groups.

Rows over partitions are sorted either by key digits (least significant digit passes over packed words, with
gathers between them) or, for float rows that return indices, by one pass of the key + payload network (``kv``):
every element carries an fp32 key and an fp32 integer payload through a single network (see _bitonic_kv.py).
"""

import functools
from dataclasses import dataclass

from ...core.utils.kernel_helpers import div_ceil

P_MAX = 128
# Partitions of one Vector Engine shuffle group: cross-partition moves within it use nc_stream_shuffle.
QUADRANT = 32
_WORD_BYTES = 4
# A network word read as fp32 must be an ordered non-NaN value. Words below 2**30 are non-negative finite
# patterns; 31-bit words also use the negative patterns (see SortPlan.word_bits).
_POSITIVE_WORD_BITS = 30
_SIGNED_WORD_BITS = 31
# Key bits sorted per pass, at most.
DIGIT_BITS = 16
KEY_BITS = 32
# One row per partition: index bits per row, at most (rows of up to 16384 words, also bounded by SBUF).
MAX_INDEX_BITS = _POSITIVE_WORD_BITS - DIGIT_BITS
# Rows over partitions: the network word keeps at least this many digit bits, which bounds the row length.
_MIN_DIGIT_BITS = 12
MAX_SPLIT_INDEX_BITS = _SIGNED_WORD_BITS - _MIN_DIGIT_BITS
# Free-axis words per partition that one instruction stream covers; smaller rows are batched to reach it.
_TARGET_BATCH_WORDS = 4096
# nc_n_gather instruction group width; in-partition gathers are issued in chunks of this many indices.
GATHER_CHUNK = 512
# Indirect DMA gathers (rows over partitions) read their indices as 128 x DMA_GATHER_COLUMNS blocks; 128-column
# blocks hang the DMA queue on trn2.
DMA_GATHER_COLUMNS = 64
# Rows over partitions keep F a multiple of this, so the gather index blocks transpose as 128 x 128 tiles.
SPLIT_FREE_ALIGN = 128
# Rows over partitions gather from an HBM table of every padded row by uint32 offsets (tile | row | position), so
# the table holds at most this many elements.
MAX_TABLE_ELEMENTS = 1 << 32

SUPPORTED_DTYPES = ("float32", "bfloat16", "float16", "int32")
_KEY_BITS_OF = {"float32": 32, "int32": 32, "bfloat16": 16, "float16": 16}
_PLATFORM_NC_VERSION = {"trn1": "gen2", "trn2": "gen3", "trn3": "gen4"}

# Layout cost model (trn2 measurements): a Vector Engine instruction takes about 0.37 us plus 1.04 ns per element
# of each partition for two inputs (0.52 ns for one); an indirect DMA gather 2.9 ns per element; nc_n_gather
# 2.3 us per 512 indices and 512 table entries.
_VE_FIXED_US = 0.37
_VE_TWO_INPUT_US = 1.04e-3
_VE_ONE_INPUT_US = 0.52e-3
_DMA_GATHER_US = 2.9e-3
_N_GATHER_US = 2.3

# Key + payload network (kv): float rows that return indices, F = L / P_r words per partition, F a power of two in
# [KV_MIN_FREE, KV_MAX_FREE] so the cross-partition steps run on 128 x 128 TensorE-transposed blocks; rows of up to
# P_MAX * KV_MAX_FREE = 2**18 elements. NeuronCore-v3 or later: the transposes are bit exact for fp32 there.
KV_DTYPES = ("float32", "bfloat16", "float16")
KV_MIN_FREE = 128
KV_MAX_FREE = 2048
# Payload of an element: 2 * position + sign bit of the element + 2**KV_ORDER_BIT * order flag, an exact fp32
# integer (below 2**22, so every payload difference is exact).
KV_ORDER_BIT = 21
# Vector Engine instructions of one key + payload compare-exchange (over half the words of each partition).
KV_EXCHANGE_INSTRUCTIONS = 10
# Method choice between key digits and the key + payload network, from least-squares fits to neuron-bench device
# times of bitonic_sort (values and indices) on trn2, 60 key + payload and 44 key-digit configs (relative error
# rms 1.2% and 2.3%, max 7%). Key + payload: per Vector Engine instruction, per element of each partition, per
# transposed 128 x 128 block, per batch, per word of a batch, per call.
_KV_INSTRUCTION_US = 0.0809
_KV_ELEMENT_US = 0.97e-3
_KV_BLOCK_US = 0.246
_KV_BATCH_US = 7.80
_KV_WORD_US = 0.0270
_KV_CALL_US = 7.80
# Key digits, refitted on the terms of _estimate_us (which still picks between the two digit layouts): per Vector
# Engine instruction, per element, per nc_n_gather of 512 indices into 512 entries, per element of an indirect DMA
# gather, per batch, per call, and an offset of the one-row-per-partition layout.
_DIGIT_INSTRUCTION_US = 0.1466
_DIGIT_ELEMENT_US = 1.0416e-3
_DIGIT_N_GATHER_US = 2.2215
_DIGIT_DMA_GATHER_US = 3.645e-3
_DIGIT_BATCH_US = 8.31
_DIGIT_CALL_US = 8.31
_DIGIT_ROWS_US = -13.51
# The key + payload network is taken only when its estimate is below the key digits' by more than this share,
# so shapes near the crossover keep the method they had.
_KV_MARGIN = 0.03


@dataclass(frozen=True)
class AccessPattern:
    """Free-axis access pattern of one operand: ``[[stride, count], ...]`` in words plus a start offset."""

    pattern: tuple[tuple[int, int], ...]
    offset: int

    def addresses(self) -> list[int]:
        """Every word address the pattern touches, in access order."""
        addrs = [self.offset]
        for stride, count in self.pattern:
            addrs = [a + i * stride for a in addrs for i in range(count)]
        return addrs


@dataclass(frozen=True)
class Substage:
    """One compare-exchange step within each partition, over a batch of rows (or row segments).

    ``block`` is the merge block size k. A mirror step pairs element t of each k-block with element k-1-t;
    other steps pair i with i + ``distance`` for i with that bit clear. The smaller word of every pair goes
    to ``low``, the larger to ``high``.
    """

    block: int
    distance: int
    mirror: bool
    low: AccessPattern
    high: AccessPattern


@dataclass(frozen=True)
class CrossSubstage:
    """Compare-exchange of every partition with the partition ``distance`` away (local index XOR distance) in its
    row's partition group, at the same free positions. In the polarity domain (see FlipSigns) every partition keeps
    min(own, -partner): the partner of a partition that keeps the minimum is negated, and vice versa."""

    distance: int


@dataclass(frozen=True)
class FlipSigns:
    """Negate the words of every partition whose local index (within its row's group) has an odd number of set
    bits among ``bits``. A negated partition sorts in the opposite direction."""

    bits: tuple[int, ...]


@dataclass(frozen=True)
class TransposedSubstages:
    """Cross-partition compare-exchanges of the key + payload network. The words are transposed in 128 x 128 blocks
    (TensorE), which turns partition p of a block into free position p of the transposed block, so partition
    distance d becomes free-axis distance d; ``substages`` run there (half-cleaners over the transposed words), and
    the words are transposed back."""

    substages: tuple[Substage, ...]


Step = Substage | CrossSubstage | FlipSigns | TransposedSubstages


@dataclass(frozen=True)
class SortPlan:
    """Everything the kernel needs to sort rows of one shape, plus the SBUF estimate it was checked against."""

    num_rows: int
    row_len: int
    padded_len: int
    dtype: str
    key_bits: int
    values_only: bool
    row_partitions: int
    free_len: int
    rows_per_tile: int
    index_bits: int
    word_bits: int
    digits: tuple[int, ...]
    tiles: int
    tiles_per_batch: int
    steps: tuple[Step, ...]
    sbuf_bytes: int
    sbuf_limit: int
    estimate_us: float
    # One pass of the key + payload network (rows over partitions) instead of key digits.
    kv: bool = False

    @property
    def num_passes(self) -> int:
        """Network passes: one per key digit, one for a values-only sort of floats or the key + payload network."""
        return max(1, len(self.digits))

    @property
    def substages(self) -> tuple[Substage, ...]:
        """The in-partition steps (the whole network when each row sits on one partition)."""
        return tuple(s for s in self.steps if isinstance(s, Substage))

    @property
    def padded_fraction(self) -> float:
        """Share of the network's words that are padding."""
        return (self.padded_len - self.row_len) / self.padded_len


def next_pow2(value: int) -> int:
    """Smallest power of two that is >= value (value >= 1)."""
    return 1 << (value - 1).bit_length()


def key_bits_of(dtype: str) -> int:
    """Bits of the sortable key of a supported dtype."""
    return _KEY_BITS_OF[dtype]


def _trim(pattern: list[list[int]]) -> tuple[tuple[int, int], ...]:
    """Drop count-1 dimensions, keeping at least one."""
    kept = tuple((stride, count) for stride, count in pattern if count != 1)
    return kept if kept else ((1, 1),)


def _half_cleaner(block: int, distance: int, seg_len: int, segments: int) -> Substage:
    """Pairs i with i + distance for i with that bit clear, within segments of seg_len words."""
    pattern = _trim([[seg_len, segments], [2 * distance, seg_len // (2 * distance)], [1, distance]])
    return Substage(block, distance, False, AccessPattern(pattern, 0), AccessPattern(pattern, distance))


@functools.lru_cache(maxsize=None)
def build_schedule(padded_len: int, tiles_per_batch: int) -> tuple[Substage, ...]:
    """Bitonic network in mirror form for segments of ``padded_len`` words, ``tiles_per_batch`` per partition.

    Segments sit back to back on each partition (segment g starts at word g * padded_len), so every pattern
    carries the segment dimension first. Every segment ends ascending.
    """
    row = [padded_len, tiles_per_batch]
    steps = []
    block = 2
    while block <= padded_len:
        half = block // 2
        low = AccessPattern(_trim([row, [block, padded_len // block], [1, half]]), 0)
        high = AccessPattern(_trim([row, [block, padded_len // block], [-1, half]]), block - 1)
        steps.append(Substage(block, half, True, low, high))
        distance = block // 4
        while distance >= 1:
            steps.append(_half_cleaner(block, distance, padded_len, tiles_per_batch))
            distance //= 2
        block *= 2
    return tuple(steps)


@functools.lru_cache(maxsize=None)
def build_split_schedule(free_len: int, row_partitions: int, tiles_per_batch: int) -> tuple[Step, ...]:
    """Bitonic network for rows over ``row_partitions`` partitions of ``free_len`` words each.

    The first log2(F) stages sort each partition's F words in mirror form (build_schedule). The later stages
    merge across partitions in the standard bitonic form: stage K (blocks of K partitions) compares partitions
    at distances K/2 ... 1, then merges within each partition (half-cleaners F/2 ... 1). The direction of each
    comparison is a property of the partition, so it is applied as a sign: a partition that must end descending,
    or that keeps the maximum of a cross-partition pair, holds its words negated (FlipSigns), and min/max then
    act in that partition's own direction. The schedule ends with every partition positive and every row
    ascending.
    """
    steps: list[Step] = []
    log_parts = row_partitions.bit_length() - 1
    sign = frozenset()
    if row_partitions > 1:
        sign = frozenset({0})
        steps.append(FlipSigns((0,)))
    steps.extend(build_schedule(free_len, tiles_per_batch))
    for stage in range(1, log_parts + 1):
        direction = frozenset({stage}) if stage < log_parts else frozenset()
        for dist_log in range(stage - 1, -1, -1):
            keeps_max = frozenset({dist_log}) ^ direction
            if sign ^ keeps_max:
                steps.append(FlipSigns(tuple(sorted(sign ^ keeps_max))))
            steps.append(CrossSubstage(1 << dist_log))
            sign = keeps_max
        if sign ^ direction:
            steps.append(FlipSigns(tuple(sorted(sign ^ direction))))
        sign = direction
        distance = free_len // 2
        while distance >= 1:
            steps.append(_half_cleaner(free_len * (1 << stage), distance, free_len, tiles_per_batch))
            distance //= 2
    return tuple(steps)


@functools.lru_cache(maxsize=None)
def build_kv_schedule(free_len: int, row_partitions: int, tiles_per_batch: int) -> tuple[Step, ...]:
    """Key + payload network for rows over ``row_partitions`` partitions of ``free_len`` words each.

    Every compare-exchange is ascending (the smaller (key, payload) pair to the lower position). The first log2(F)
    stages sort each partition's F words in mirror form (build_schedule). Stage K of the merges across partitions
    (blocks of K partitions) runs the cross-partition distances K/2 ... 1 as one TransposedSubstages, then the
    half-cleaners F/2 ... 1 within each partition. A block that must end descending holds its keys and payloads
    negated (FlipSigns, the sign of both is flipped), so the ascending exchanges sort it descending: the
    direction of stage K is bit K of the local partition index (bit 0 for the in-partition stages), and the last
    stage is ascending, so the schedule ends with every partition positive.
    """
    steps: list[Step] = []
    log_parts = row_partitions.bit_length() - 1
    sign = frozenset()
    if row_partitions > 1:
        sign = frozenset({0})
        steps.append(FlipSigns((0,)))
    steps.extend(build_schedule(free_len, tiles_per_batch))
    width = free_len * tiles_per_batch
    for stage in range(1, log_parts + 1):
        direction = frozenset({stage}) if stage < log_parts else frozenset()
        if sign ^ direction:
            steps.append(FlipSigns(tuple(sorted(sign ^ direction))))
        sign = direction
        cross = tuple(_half_cleaner(1 << stage, 1 << dist_log, width, 1) for dist_log in range(stage - 1, -1, -1))
        steps.append(TransposedSubstages(cross))
        distance = free_len // 2
        while distance >= 1:
            steps.append(_half_cleaner(free_len * (1 << stage), distance, free_len, tiles_per_batch))
            distance //= 2
    return tuple(steps)


def choose_digits(key_bits: int, index_bits: int) -> tuple[int, tuple[int, ...]]:
    """(word_bits, digit widths low first) for an LSD sort of key_bits with index_bits of position per word.

    The fewest passes that words of at most 31 bits allow, with digits as even as that pass count permits.
    Words of up to 30 bits are non-negative fp32 patterns; 31-bit words also use the negative patterns.
    """
    avail = min(DIGIT_BITS, _SIGNED_WORD_BITS - index_bits)
    if avail < 1:
        raise ValueError(f"no digit split for {key_bits}-bit keys with {index_bits} index bits")
    passes = div_ceil(key_bits, avail)
    width = div_ceil(key_bits, passes)
    digits = tuple([width] * (passes - 1) + [key_bits - width * (passes - 1)])
    word_bits = _POSITIVE_WORD_BITS if width + index_bits <= _POSITIVE_WORD_BITS else _SIGNED_WORD_BITS
    return word_bits, digits


def _batch_buffer_words(
    free: int, row_len: int, tiles_per_batch: int, row_partitions: int, key_bits: int, values_only: bool
) -> dict[str, int]:
    """Words per partition of each buffer the kernel allocates per batch; the per-row length buffers are always
    counted, so a plan fits with or without lengths."""
    words = free * tiles_per_batch
    segments = tiles_per_batch
    if row_partitions == 1:
        buffers = {
            # Network ping-pong buffers.
            "net_a": words,
            "net_b": words,
            # Sortable key, then its high digit, then the sorted values.
            "key": words,
            # Input rows (DMA target), then the original index of each pass-1 position.
            "index": words,
            # Row lengths as read and as clamped fp32.
            "lengths": 2 * segments,
        }
        if values_only:
            # NaN count and NaN start of each row; 16-bit values are cast back from fp32 into their own buffer.
            buffers.update({"nan_counts": segments, "nan_threshold": segments})
            if key_bits == 16:
                buffers["cast"] = div_ceil(row_len * segments * 16, 32)
        else:
            # Compute-written copy of the input rows that the value gather reads.
            buffers["source"] = div_ceil(row_len * segments * key_bits, 32)
            if key_bits == 16:
                # Zero-extended 16-bit patterns.
                buffers["bits"] = words
        return buffers
    rows_per_tile = P_MAX // row_partitions
    buffers = {
        "net_a": words,
        "net_b": words,
        # Partner words of a cross-partition step.
        "partner": words,
        "key": words,
        "index": words,
        # Position of every word in its row.
        "pos": words,
        # Every row length of the batch on every partition, the one-hot row selector and the picked lengths.
        "lengths": segments * rows_per_tile + 2 * rows_per_tile + 2 * segments + 2,
    }
    if values_only:
        # Per-partition and per-row NaN counts and the NaN start of each row; 16-bit values are cast back.
        buffers["nan_counts"] = 3 * segments
        if key_bits == 16:
            buffers["cast"] = div_ceil(words * 16, 32)
    else:
        # (value bits, original index) of every element, interleaved.
        buffers["payload"] = 2 * words
        if key_bits == 16:
            # Sorted 16-bit values, narrowed from their 32-bit payload words.
            buffers["values_16"] = div_ceil(words * 16, 32)
    return buffers


def _shared_buffer_words(free: int, split: bool, values_only: bool) -> dict[str, int]:
    """Words per partition of the buffers allocated once per kernel."""
    if not split:
        return {"iota": free, "specials": 3}
    shared = {"signs": 16, "row_base": 1, "gather_staged": P_MAX, "sign_scratch": 2}
    if values_only:
        shared.update({"specials": 3, "block_ones": P_MAX, "block_cols": P_MAX, "block_rows": 2})
    return shared


def sbuf_bytes(
    padded_len: int,
    row_len: int,
    tiles_per_batch: int,
    row_partitions: int = 1,
    key_bits: int = 32,
    values_only: bool = False,
) -> int:
    """Per-partition SBUF bytes of the kernel's buffers for one batch."""
    split = row_partitions > 1
    free = padded_len // row_partitions
    batch = sum(_batch_buffer_words(free, row_len, tiles_per_batch, row_partitions, key_bits, values_only).values())
    shared = sum(_shared_buffer_words(free, split, values_only).values())
    return (batch + shared) * _WORD_BYTES


def _kv_buffer_words(free: int, tiles_per_batch: int, row_partitions: int, key_bits: int) -> dict[str, int]:
    """Words per partition of each buffer of the key + payload network; the length buffers are always counted.
    Indices, sorted values and the gather offsets of the NaN fallback reuse the network buffers."""
    words = free * tiles_per_batch
    segments = tiles_per_batch
    rows_per_tile = P_MAX // row_partitions
    return {
        # Keys and payloads, each a ping-pong pair.
        "keys": 2 * words,
        "payloads": 2 * words,
        # Greater, equal and payload difference of a compare-exchange (half the words each).
        "exchange": 3 * (words // 2),
        # Input rows in their dtype (DMA target, read back for positions past a row's length).
        "staging": div_ceil(words * key_bits, 32),
        # As the rows-over-partitions layout: every row length of the batch, the one-hot selector, the picks.
        "lengths": segments * rows_per_tile + 2 * rows_per_tile + 2 * segments + 2,
        # Per-partition NaN flags and the batch's NaN count.
        "nan_flags": 2,
        # Shared: payload base (2 * position, plus the order flag descending) and the positions it is built from,
        # sign masks and their scratch, +-inf / NaN, ones for the partition sum, the row base and staged indices of
        # the fallback gather.
        "payload_base": words,
        "positions": words,
        "signs": 16 + 2,
        "specials": 3,
        "ones": 1,
        "row_base": 1,
        "gather_staged": P_MAX,
    }


def kv_sbuf_bytes(free: int, tiles_per_batch: int, row_partitions: int, key_bits: int) -> int:
    """Per-partition SBUF bytes of a key + payload network plan."""
    return sum(_kv_buffer_words(free, tiles_per_batch, row_partitions, key_bits).values()) * _WORD_BYTES


def platform_sbuf_limit(platform: str) -> int:
    """Usable SBUF bytes per partition for a platform name, read from ``nl.tile_size``."""
    import nki.language as nl
    from nki._backends import _activate_backend

    family = str(getattr(platform, "value", platform)).split("_")[0]
    if family not in _PLATFORM_NC_VERSION:
        raise ValueError(f"unknown platform {platform!r}, expected one of {sorted(_PLATFORM_NC_VERSION)}")

    class _VersionOnlyBackend:
        def get_nc_version(self):
            return _PLATFORM_NC_VERSION[family]

    with _activate_backend(_VersionOnlyBackend()):
        return nl.tile_size.sbuf_fmax_bytes


def _ve_us(instructions: int, elements: int, two_input: bool = True) -> float:
    """Estimated Vector Engine time of ``instructions`` instructions of ``elements`` elements per partition."""
    per = _VE_TWO_INPUT_US if two_input else _VE_ONE_INPUT_US
    return instructions * (_VE_FIXED_US + elements * per)


def _n_gather_us(indices: int, table: int) -> float:
    """Estimated nc_n_gather time of ``indices`` indices into a table of ``table`` entries per partition."""
    return (
        _N_GATHER_US
        * div_ceil(indices, GATHER_CHUNK)
        * max(1.0, table / GATHER_CHUNK)
        * min(1.0, indices / GATHER_CHUNK)
    )


def _estimate_us(
    num_rows: int, padded_len: int, row_partitions: int, passes: int, values_only: bool, batch: int
) -> float:
    """Rough device time of a layout, only used to choose between layouts."""
    log_len = padded_len.bit_length() - 1
    free = padded_len // row_partitions
    log_free = free.bit_length() - 1
    log_parts = log_len - log_free
    tiles = div_ceil(num_rows, P_MAX // row_partitions)
    batches = div_ceil(tiles, batch)
    words = free * batch
    in_part = log_free * (log_free + 1) // 2 + log_parts * log_free
    cross = log_parts * (log_parts + 1) // 2
    # In-partition steps: min and max over half the words. Cross steps: partner move, negated min, sign flip.
    net = _ve_us(2 * in_part, words // 2) + _ve_us(2 * cross, words) + _ve_us(cross + 2 * log_parts, words, False)
    # Key transform, word build and index extraction around each pass.
    per_batch = passes * net + _ve_us(10 * passes + 8, words)
    if not values_only:
        if row_partitions == 1:
            # Digit gathers between passes, index composition and the value gather, per row segment.
            table = padded_len // 2 if padded_len > GATHER_CHUNK else padded_len
            per_batch += (passes + 1) * batch * _n_gather_us(padded_len, table)
        else:
            per_batch += passes * P_MAX * words * _DMA_GATHER_US
    return batches * per_batch


def _split_candidates(padded_len: int) -> list[int]:
    """Partition counts a row of padded_len can span (F a multiple of SPLIT_FREE_ALIGN)."""
    out = []
    parts = 2
    while parts <= P_MAX and padded_len // parts >= SPLIT_FREE_ALIGN:
        out.append(parts)
        parts *= 2
    return out


def _kv_candidates(padded_len: int) -> list[int]:
    """Partition counts of the key + payload network for rows of padded_len (F in [KV_MIN_FREE, KV_MAX_FREE])."""
    return [p for p in _split_candidates(padded_len) if KV_MIN_FREE <= padded_len // p <= KV_MAX_FREE]


def _kv_applies(dtype: str, values_only: bool) -> bool:
    """The key + payload network sorts float rows that return indices."""
    return dtype in KV_DTYPES and not values_only


def _fit_kv_batch(free: int, tiles: int, sbuf_limit: int, row_partitions: int, key_bits: int) -> int:
    """Largest key + payload batch (tiles per instruction stream) that fits SBUF and the target width, at least 1."""
    batch = max(1, min(tiles, _TARGET_BATCH_WORDS // free))
    while batch > 1 and kv_sbuf_bytes(free, batch, row_partitions, key_bits) > sbuf_limit:
        batch -= 1
    return batch


def _batch_sizes(tiles: int, batch: int) -> list[int]:
    """Tiles of every batch, the last one possibly partial."""
    return [min(batch, tiles - first) for first in range(0, tiles, batch)]


def _estimate_kv_us(num_rows: int, padded_len: int, row_partitions: int, batch: int) -> float:
    """Device time of the key + payload network (fitted to trn2 measurements, see _KV_INSTRUCTION_US)."""
    free = padded_len // row_partitions
    total = _KV_CALL_US
    for tiles in _batch_sizes(div_ceil(num_rows, P_MAX // row_partitions), batch):
        words = free * tiles
        steps = build_kv_schedule(free, row_partitions, tiles)
        exchanges = sum(len(s.substages) for s in steps if isinstance(s, TransposedSubstages))
        exchanges += sum(isinstance(s, Substage) for s in steps)
        flips = sum(isinstance(s, FlipSigns) for s in steps)
        merges = sum(isinstance(s, TransposedSubstages) for s in steps)
        # Exchanges over half the words; sign flips of keys and payloads; four transposes per merge stage.
        instructions = KV_EXCHANGE_INSTRUCTIONS * exchanges + 2 * flips
        elements = KV_EXCHANGE_INSTRUCTIONS * exchanges * (words // 2) + 2 * flips * words
        blocks = 4 * merges * (words // P_MAX)
        total += (
            instructions * _KV_INSTRUCTION_US
            + elements * _KV_ELEMENT_US
            + blocks * _KV_BLOCK_US
            + _KV_BATCH_US
            + words * _KV_WORD_US
        )
    return total


def _digits_fit_us(num_rows: int, padded_len: int, row_partitions: int, passes: int, batch: int) -> float:
    """Device time of a key-digit plan with indices, on the terms of _estimate_us refitted to trn2 measurements
    (see _DIGIT_INSTRUCTION_US); compared with _estimate_kv_us to choose the method."""
    log_len = padded_len.bit_length() - 1
    free = padded_len // row_partitions
    log_free = free.bit_length() - 1
    log_parts = log_len - log_free
    in_part = log_free * (log_free + 1) // 2 + log_parts * log_free
    cross = log_parts * (log_parts + 1) // 2
    total = _DIGIT_CALL_US + (_DIGIT_ROWS_US if row_partitions == 1 else 0.0)
    table = padded_len // 2 if padded_len > GATHER_CHUNK else padded_len
    for tiles in _batch_sizes(div_ceil(num_rows, P_MAX // row_partitions), batch):
        words = free * tiles
        instructions = passes * (2 * in_part + 3 * cross + 2 * log_parts) + 10 * passes + 8
        elements = passes * (in_part * words + 2 * cross * words + (cross + 2 * log_parts) * words / 2)
        elements += (10 * passes + 8) * words
        total += instructions * _DIGIT_INSTRUCTION_US + elements * _DIGIT_ELEMENT_US + _DIGIT_BATCH_US
        if row_partitions == 1:
            total += (passes + 1) * tiles * _n_gather_us(padded_len, table) / _N_GATHER_US * _DIGIT_N_GATHER_US
        else:
            total += passes * P_MAX * words * _DIGIT_DMA_GATHER_US
    return total


def _fit_batch(
    free: int,
    row_len: int,
    tiles: int,
    sbuf_limit: int,
    row_partitions: int,
    key_bits: int,
    values_only: bool,
) -> int:
    """Largest batch (tiles per instruction stream) that fits SBUF and the target width, at least 1."""
    batch = max(1, min(tiles, _TARGET_BATCH_WORDS // free))
    padded = free * row_partitions
    while batch > 1 and sbuf_bytes(padded, row_len, batch, row_partitions, key_bits, values_only) > sbuf_limit:
        batch -= 1
    return batch


def _layout_reason(
    padded_len: int, row_len: int, row_partitions: int, key_bits: int, values_only: bool, sbuf_limit: int
) -> str | None:
    """Why a layout cannot sort rows of this length, or None."""
    index_bits = padded_len.bit_length() - 1
    if row_partitions == 1:
        if index_bits > MAX_INDEX_BITS:
            return f"pads to {padded_len}, above the {1 << MAX_INDEX_BITS} limit of one row per partition"
    else:
        if index_bits > MAX_SPLIT_INDEX_BITS:
            return f"pads to {padded_len}, above the {1 << MAX_SPLIT_INDEX_BITS} limit of rows over partitions"
    if not values_only:
        try:
            choose_digits(key_bits, index_bits)
        except ValueError as err:
            return str(err)
    need = sbuf_bytes(padded_len, row_len, 1, row_partitions, key_bits, values_only)
    if need > sbuf_limit:
        return f"needs {need} B of SBUF per partition, above the {sbuf_limit} B available"
    return None


def _table_reason(num_rows: int, padded_len: int, row_partitions: int) -> str | None:
    """Why rows over partitions cannot address the gather table of num_rows rows, or None (one row per partition
    gathers within its partition)."""
    if row_partitions == 1:
        return None
    rows_per_tile = P_MAX // row_partitions
    elements = div_ceil(num_rows, rows_per_tile) * rows_per_tile * padded_len
    if elements > MAX_TABLE_ELEMENTS:
        return (
            f"{num_rows} rows pad to {elements} elements, above the {MAX_TABLE_ELEMENTS} that the uint32 gather "
            "offsets of rows over partitions address"
        )
    return None


def _values_only_effective(dtype: str, values_only: bool) -> bool:
    """A values-only float sort runs one network over the values; int32 always sorts by key digits."""
    return values_only and dtype != "int32"


def check_shape(shape: tuple[int, ...], dtype: str, sbuf_limit: int, values_only: bool = False) -> str | None:
    """Reason the shape cannot be sorted, or None if it can."""
    if len(shape) != 2:
        return f"expected a 2-D tensor [rows, row_len], got shape {tuple(shape)}"
    num_rows, row_len = shape
    if num_rows < 1 or row_len < 1:
        return f"rows and row_len must be >= 1, got shape {tuple(shape)}"
    if dtype not in SUPPORTED_DTYPES:
        return f"dtype {dtype} is not supported, expected one of {SUPPORTED_DTYPES}"
    padded_len = max(2, next_pow2(row_len))
    key_bits = key_bits_of(dtype)
    vo = _values_only_effective(dtype, values_only)
    reasons = []
    for parts in [1] + _split_candidates(padded_len):
        reason = _layout_reason(padded_len, row_len, parts, key_bits, vo, sbuf_limit)
        if reason is None:
            reason = _table_reason(num_rows, padded_len, parts)
        if reason is None:
            return None
        reasons.append(reason)
    return f"row_len={row_len}: {reasons[-1]}"


def plan_sort(
    shape: tuple[int, int],
    dtype: str,
    sbuf_limit: int,
    values_only: bool = False,
    row_partitions: int | None = None,
    kv: bool | None = False,
) -> SortPlan:
    """Plan a sort of ``shape`` rows; raises ValueError with the reason when the shape is not supported.

    The layout with the lowest estimated time is chosen unless ``row_partitions`` forces one. ``kv`` selects the
    method of rows over partitions: False sorts by key digits only, True by the key + payload network only (float
    rows that return indices), None by whichever has the lower estimate (NeuronCore-v3 or later).
    """
    reason = check_shape(shape, dtype, sbuf_limit, values_only)
    if reason is not None:
        raise ValueError(reason)
    num_rows, row_len = shape
    padded_len = max(2, next_pow2(row_len))
    index_bits = padded_len.bit_length() - 1
    key_bits = key_bits_of(dtype)
    vo = _values_only_effective(dtype, values_only)
    if vo:
        word_bits, digits = 32, ()
    else:
        word_bits, digits = choose_digits(key_bits, index_bits)
    passes = max(1, len(digits))
    best = None
    if kv is not True:
        candidates = [1] + _split_candidates(padded_len) if row_partitions is None else [row_partitions]
        for parts in candidates:
            if _layout_reason(padded_len, row_len, parts, key_bits, vo, sbuf_limit) is not None:
                continue
            if _table_reason(num_rows, padded_len, parts) is not None:
                continue
            free = padded_len // parts
            rows_per_tile = P_MAX // parts
            tiles = div_ceil(num_rows, rows_per_tile)
            batch = _fit_batch(free, row_len, tiles, sbuf_limit, parts, key_bits, vo)
            est = _estimate_us(num_rows, padded_len, parts, passes, vo, batch)
            if best is None or est < best[0]:
                best = (est, parts, free, rows_per_tile, tiles, batch, False)
    best_kv = None
    if kv is not False and _kv_applies(dtype, vo):
        candidates = _kv_candidates(padded_len) if row_partitions is None else [row_partitions]
        for parts in candidates:
            free = padded_len // parts
            if parts not in _kv_candidates(padded_len) or kv_sbuf_bytes(free, 1, parts, key_bits) > sbuf_limit:
                continue
            if _table_reason(num_rows, padded_len, parts) is not None:
                continue
            rows_per_tile = P_MAX // parts
            tiles = div_ceil(num_rows, rows_per_tile)
            batch = _fit_kv_batch(free, tiles, sbuf_limit, parts, key_bits)
            est = _estimate_kv_us(num_rows, padded_len, parts, batch)
            if best_kv is None or est < best_kv[0]:
                best_kv = (est, parts, free, rows_per_tile, tiles, batch, True)
    if best_kv is not None:
        if best is None:
            best = best_kv
        else:
            # Both methods on the fitted scale; the digit layout itself was chosen by _estimate_us.
            digits_us = _digits_fit_us(num_rows, padded_len, best[1], passes, best[5])
            if best_kv[0] < (1.0 - _KV_MARGIN) * digits_us:
                best = best_kv
    if best is None:
        method = " with the key + payload network" if kv else ""
        raise ValueError(f"row_partitions={row_partitions} cannot sort rows of {row_len}{method}")
    est, parts, free, rows_per_tile, tiles, batch, use_kv = best
    if use_kv:
        steps = build_kv_schedule(free, parts, batch)
        word_bits, digits = 32, ()
        need = kv_sbuf_bytes(free, batch, parts, key_bits)
    else:
        steps = build_schedule(padded_len, batch) if parts == 1 else build_split_schedule(free, parts, batch)
        need = sbuf_bytes(padded_len, row_len, batch, parts, key_bits, vo)
    return SortPlan(
        num_rows=num_rows,
        row_len=row_len,
        padded_len=padded_len,
        dtype=dtype,
        key_bits=key_bits,
        values_only=vo,
        row_partitions=parts,
        free_len=free,
        rows_per_tile=rows_per_tile,
        index_bits=index_bits,
        word_bits=word_bits,
        digits=digits,
        tiles=tiles,
        tiles_per_batch=batch,
        steps=steps,
        sbuf_bytes=need,
        sbuf_limit=sbuf_limit,
        estimate_us=est,
        kv=use_kv,
    )
