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

"""Device tests of bitonic_sort against torch.sort: permutation, bitwise values, stability, every dtype, rows over
partitions, rows merged through HBM, the values-only path, per-row lengths and rejected calls."""

from typing import Any, final

import nki.language as nl
import numpy as np
import numpy.typing as npt
import pytest
from nkilib.experimental.sort._bitonic_plan import MAX_SPLIT_INDEX_BITS
from nkilib.experimental.sort.bitonic_sort import bitonic_sort
from nkilib.experimental.sort.bitonic_sort_torch import bitonic_sort_torch_ref
from typing_extensions import override

from test.utils.common_dataclasses import (
    CompilerArgs,
    CustomValidator,
    CustomValidatorWithOutputTensorData,
    Platforms,
)
from test.utils.coverage_parametrized_tests import FilterResult
from test.utils.pytest_test_metadata import pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

_FLT_MAX = np.finfo(np.float32).max
_FLT_TINY = np.finfo(np.float32).tiny
_INT_MAX = np.iinfo(np.int32).max
_INT_MIN = np.iinfo(np.int32).min
PATTERNS = [
    "random",
    "duplicates",
    "all_equal",
    "sorted",
    "reversed",
    "sawtooth",
    "nans",
    "infs",
    "zeros",
    "denormals",
    "extremes",
    "large_ints",
    "specials",
]
INT_PATTERNS = ["random", "duplicates", "all_equal", "sorted", "reversed", "near", "small_range", "extremes"]
DTYPES = {"float32": np.float32, "bfloat16": nl.bfloat16, "float16": np.float16, "int32": np.int32}


def _bits(pattern: int) -> np.float32:
    return np.array([pattern], dtype=np.uint32).view(np.float32)[0]


def make_input(num_rows: int, row_len: int, pattern: str, dtype: str = "float32", seed: int = 42) -> np.ndarray:
    """[num_rows, row_len] test rows of one value pattern in ``dtype``."""
    rng = np.random.default_rng(seed)
    shape = (num_rows, row_len)
    ramp = np.broadcast_to(np.arange(row_len, dtype=np.int64), shape)
    if dtype not in DTYPES:
        return rng.integers(-3, 3, size=shape).astype(dtype)
    if dtype == "int32":
        if pattern == "random":
            return rng.integers(_INT_MIN, _INT_MAX, size=shape, dtype=np.int64, endpoint=True).astype(np.int32)
        if pattern == "duplicates":
            return rng.integers(-3, 3, size=shape).astype(np.int32)
        if pattern == "all_equal":
            return np.full(shape, -7, dtype=np.int32)
        if pattern == "sorted":
            return np.ascontiguousarray(ramp - row_len // 2).astype(np.int32)
        if pattern == "reversed":
            return np.ascontiguousarray((ramp - row_len // 2)[:, ::-1]).astype(np.int32)
        if pattern == "near":
            # Keys above 2**24 that differ by 1 (not exact in fp32), both signs.
            base = rng.choice(np.array([1 << 24, -(1 << 24), 1 << 30, -(1 << 30)], dtype=np.int64), size=shape)
            return (base + rng.integers(0, 4, size=shape)).astype(np.int32)
        if pattern == "small_range":
            return rng.integers(0, 64, size=shape).astype(np.int32)
        return rng.choice(
            np.array([_INT_MIN, _INT_MAX, 0, -1, 1, _INT_MIN + 1, _INT_MAX - 1], dtype=np.int32), size=shape
        )
    if pattern == "random":
        x = rng.standard_normal(shape).astype(np.float32)
    elif pattern == "duplicates":
        x = rng.integers(-3, 3, size=shape).astype(np.float32)
    elif pattern == "all_equal":
        x = np.full(shape, 1.5, dtype=np.float32)
    elif pattern == "sorted":
        x = np.ascontiguousarray(ramp).astype(np.float32)
    elif pattern == "reversed":
        x = np.ascontiguousarray(ramp[:, ::-1]).astype(np.float32)
    elif pattern == "sawtooth":
        x = np.ascontiguousarray(ramp % 5).astype(np.float32)
    elif pattern == "ties64":
        # 64 distinct values, so most keys repeat and the position decides their order.
        x = rng.integers(0, 64, size=shape).astype(np.float32)
    elif pattern == "denormals":
        if dtype == "float32":
            mags = rng.integers(0, 2**23, size=shape, dtype=np.uint32)
            return (mags | (rng.integers(0, 2, size=shape, dtype=np.uint32) << 31)).view(np.float32)
        x = rng.choice(np.array([6e-8, -6e-8, 1e-6, -1e-6, 0.0, 3e-5], dtype=np.float32), size=shape)
    else:
        choices = {
            "nans": [np.nan, _bits(0xFFC00001), _bits(0x7F800001), 0.0, 1.0, -1.0],
            "infs": [np.inf, -np.inf, 0.0, 2.0, -2.0],
            "zeros": [0.0, -0.0, 1.0],
            "extremes": [_FLT_MAX, -_FLT_MAX, _FLT_TINY, -_FLT_TINY, np.inf, -np.inf],
            "large_ints": [16777216.0, 16777218.0, 16777220.0, -16777216.0, -16777218.0],
            "specials": [np.nan, -np.nan, np.inf, -np.inf, 0.0, -0.0, _bits(1), _bits(0x80000001), _FLT_MAX, 1.0],
            # Special keys for the key + payload network: no NaN, so the values come back from the sorted
            # keys.
            "kv_specials": [-np.inf, np.inf, -0.0, 0.0, -1.0, 1.0, _FLT_MAX, -1e-38, 1e-40, -1e-40],
        }
        x = rng.choice(np.array(choices[pattern], dtype=np.float32), size=shape)
    with np.errstate(over="ignore"):
        return x.astype(DTYPES[dtype])


def _bit_view(values: np.ndarray) -> np.ndarray:
    return values.view(np.uint16 if values.dtype.itemsize == 2 else np.uint32)


def _canonical(values: np.ndarray) -> np.ndarray:
    """Bits with every NaN as one pattern and -0.0 as +0.0, for comparing values up to ties."""
    if values.dtype == np.int32:
        return values.view(np.uint32)
    as_f32 = values.astype(np.float32)
    bits = np.where(as_f32 == 0, np.float32(0.0), as_f32).view(np.uint32).copy()
    bits[np.isnan(as_f32)] = 0x7FC00000
    return bits


def make_comparator(x: np.ndarray, stable: bool, values_only: bool, bitwise_values: bool = False):
    """Validators: values vs torch.sort up to ties (bit for bit with ``bitwise_values``); with indices, a
    permutation, values == x[indices] bitwise, and torch.sort(stable=True)'s order when stable."""
    seen: dict[str, np.ndarray] = {}
    num_rows, row_len = x.shape
    value_dtype = x.dtype

    def joint_check(logger) -> bool:
        if "values" not in seen or "indices" not in seen:
            return True
        values = seen["values"].reshape(num_rows, row_len)
        idx = seen["indices"].reshape(num_rows, row_len).astype(np.int64)
        if not np.array_equal(np.sort(idx, axis=1), np.broadcast_to(np.arange(row_len), idx.shape)):
            logger("indices are not a permutation of every row")
            return False
        gathered = np.take_along_axis(x, idx, axis=1)
        if not np.array_equal(_bit_view(values), _bit_view(gathered)):
            logger("values differ bitwise from x[indices]")
            return False
        return True

    def comparator(golden, output_tensors):
        golden_values = np.asarray(golden["values"]).astype(value_dtype).reshape(num_rows, row_len)

        class ValuesValidator(CustomValidator):
            @override
            def validate(self, inference_output: npt.NDArray[Any]) -> bool:
                seen["values"] = np.frombuffer(np.asarray(inference_output).tobytes(), dtype=value_dtype)
                got = seen["values"].reshape(num_rows, row_len)
                view = _bit_view if bitwise_values else _canonical
                if not np.array_equal(view(got), view(golden_values)):
                    bad = np.argwhere(view(got) != view(golden_values))[:5]
                    self._print_with_log(f"values differ from torch.sort at {bad.tolist()}")
                    return False
                return joint_check(self._print_with_log)

        validators = {"values": CustomValidatorWithOutputTensorData(ValuesValidator, output_tensors["values"])}
        if values_only:
            return validators
        golden_idx = np.asarray(golden["indices"]).reshape(num_rows, row_len)

        class IndicesValidator(CustomValidator):
            @override
            def validate(self, inference_output: npt.NDArray[Any]) -> bool:
                seen["indices"] = np.asarray(inference_output).view(np.int32)
                got = seen["indices"].reshape(num_rows, row_len)
                if stable and not np.array_equal(got, golden_idx):
                    bad = np.argwhere(got != golden_idx)[:5]
                    self._print_with_log(f"stable indices differ from torch.sort(stable=True) at {bad.tolist()}")
                    return False
                return joint_check(self._print_with_log)

        validators["indices"] = CustomValidatorWithOutputTensorData(IndicesValidator, output_tensors["indices"])
        return validators

    return comparator


def make_lengths(num_rows: int, row_len: int, seed: int = 7) -> np.ndarray:
    """[num_rows] int32 row lengths, random in [0, N]; the first rows take 0, N, 1 and out-of-range values (which
    the kernel clamps). A single row takes about two thirds of N."""
    if num_rows == 1:
        return np.array([max(1, 2 * row_len // 3)], dtype=np.int32)
    rng = np.random.default_rng(seed)
    lengths = rng.integers(0, row_len + 1, size=num_rows)
    edges = [0, row_len, 1, -3, row_len + 5][:num_rows]
    lengths[: len(edges)] = edges
    return lengths.astype(np.int32)


def run_sort_test(
    test_manager: Orchestrator,
    platform_target: Platforms,
    num_rows: int,
    row_len: int,
    pattern: str,
    descending: bool,
    stable: bool,
    dtype: str = "float32",
    values_only: bool = False,
    is_negative_test: bool = False,
    lengths: np.ndarray | None = None,
    lnc: int = 1,
) -> None:
    x = make_input(num_rows, row_len, pattern, dtype)

    def input_generator(test_config):
        inputs = {"x": x, "descending": descending, "stable": stable, "values_only": values_only}
        if lengths is not None:
            inputs["lengths"] = lengths
        return inputs

    def output_tensors(kernel_input):
        out = {"values": np.zeros((num_rows, row_len), dtype=x.dtype)}
        if not values_only:
            out["indices"] = np.zeros((num_rows, row_len), dtype=np.int32)
        return out

    framework = UnitTestFramework(
        test_manager=test_manager,
        kernel_entry=bitonic_sort,
        torch_ref=torch_ref_wrapper(bitonic_sort_torch_ref),
        kernel_input_generator=input_generator,
        output_tensor_descriptor=output_tensors,
    )
    framework.run_test(
        test_config=None,
        compiler_args=CompilerArgs(platform_target=platform_target, logical_nc_config=lnc),
        is_negative_test=is_negative_test,
        # Long float rows gather their values by index, also with values_only, so those values match bit for bit
        # (with indices, values == x[indices] is checked bitwise already).
        custom_comparator=None
        if is_negative_test
        else make_comparator(
            x, stable, values_only, values_only and row_len > 1 << MAX_SPLIT_INDEX_BITS and dtype != "int32"
        ),
    )


def _sweep_filter(num_rows, row_len, pattern, descending, stable):
    if row_len * num_rows > 8192 * 512:
        return FilterResult.REDUNDANT
    return FilterResult.VALID


# fmt: off
FAST_PARAMS = "num_rows, row_len, pattern, descending, stable, dtype, values_only"
FAST_CASES = [
    (128, 4096, "random", False, True, "float32", False),
    (128, 4096, "specials", True, True, "float32", False),
    (127, 3, "nans", True, False, "float32", False),
    # Rows over partitions.
    (1, 32768, "random", False, True, "float32", False),
    (8, 4096, "duplicates", True, True, "float32", False),
    (3, 20000, "specials", False, True, "float32", False),
    # 16-bit and int32 keys.
    (128, 777, "duplicates", False, True, "bfloat16", False),
    (64, 1000, "specials", True, True, "float16", False),
    (128, 300, "near", False, True, "int32", False),
    (1, 16384, "small_range", False, True, "int32", False),
    (2, 32768, "duplicates", True, True, "bfloat16", False),
    # Values only.
    (1, 32768, "specials", False, False, "float32", True),
    (128, 1000, "nans", True, False, "float32", True),
    (4, 8192, "duplicates", True, False, "bfloat16", True),
]
SPLIT_CASES = [
    (1, 32768), (1, 65536), (1, 131072), (2, 16384), (8, 65536), (16, 4096), (5, 3000), (1, 8192), (64, 2048),
]
LENGTHS_PARAMS = "num_rows, row_len, dtype, pattern, descending, values_only"
LENGTHS_CASES = [
    # One row per partition.
    pytest.param(128, 777, "float32", "specials", False, False, marks=pytest.mark.fast),
    (128, 777, "float32", "specials", True, True),
    (129, 300, "bfloat16", "duplicates", True, False),
    (129, 300, "bfloat16", "specials", False, True),
    (64, 1000, "int32", "near", False, False),
    (64, 1000, "int32", "duplicates", True, True),
    # Rows over partitions.
    (3, 20000, "float32", "specials", True, False),
    pytest.param(3, 20000, "float32", "specials", False, True, marks=pytest.mark.fast),
    (8, 4096, "float16", "specials", False, False),
    (8, 4096, "float16", "specials", True, True),
    (1, 32768, "int32", "small_range", False, False),
    (2, 32768, "bfloat16", "duplicates", True, False),
    (1, 32768, "float32", "nans", True, True),
    # Key + payload network, 16-bit keys with NaN (values gathered by index).
    (2, 40000, "float16", "specials", True, False),
    (1, 262144, "bfloat16", "nans", False, False),
]
# Rows the key + payload network sorts: rows over 16 partitions, a 2**14 row (F = 128), a batch of padded rows
# (F = 1024), fp16 rows over 64 partitions and the longest bf16 row (F = 2048); its special keys (ties of 64
# values; +-inf, +-0, +-1, FLT_MAX, -1e-38 and +-1e-40), both directions, with and without per-row lengths.
KV_PARAMS = "num_rows, row_len, dtype, pattern, descending, with_lengths"
KV_SHAPES = [(1, 2048, "float32"), (1, 16384, "float32"), (3, 100000, "float32"), (2, 40000, "float16"),
             (1, 262144, "bfloat16")]
KV_FAST = (2, 40000, "float16", "kv_specials", True, True)
KV_CASES = [pytest.param(*KV_FAST, marks=pytest.mark.fast)] + [
    (*shape, pattern, descending, with_lengths)
    for shape in KV_SHAPES
    for pattern in ("ties64", "kv_specials")
    for descending in (False, True)
    for with_lengths in (False, True)
    if (*shape, pattern, descending, with_lengths) != KV_FAST
]
# Float rows past one network (2**19): blocks of 2**18 merged through HBM. Rows of 2**20 (4 blocks), 600000
# (padded to 4 blocks), 2**21 and 2**22 (more merge levels), 2**23 (the longest), several rows, every float dtype,
# both directions, values only, NaN, +-inf, +-0, denormals and heavy ties.
LONG_PARAMS = "num_rows, row_len, dtype, pattern, descending, values_only"
# Not fast: every long row pads to at least 4 blocks, whose compile needs more than the fast gate's 3 GB.
LONG_CASES = [
    (1, 1 << 20, "float32", "specials", False, False),
    (1, 1 << 20, "float32", "duplicates", True, False),
    (1, 600000, "float32", "specials", False, False),
    (1, 600000, "float32", "nans", True, False),
    (1, 1 << 20, "bfloat16", "specials", True, False),
    (1, 1 << 20, "float16", "nans", False, False),
    (1, 1 << 20, "float32", "specials", False, True),
    (1, 1 << 20, "bfloat16", "duplicates", True, True),
    (3, 700000, "float32", "ties64", False, False),
    (1, 1 << 21, "float32", "random", True, False),
    (1, 1 << 22, "float32", "duplicates", False, False),
    (1, 1 << 23, "float32", "specials", False, False),
    # Gather offsets past 2**24 (rows 16 on).
    (17, 1 << 20, "float32", "duplicates", False, False),
    # One valid element in the third of four blocks (the last all padding), descending, every float dtype.
    (1, (1 << 19) + 1, "float32", "specials", True, False),
    (1, (1 << 19) + 1, "bfloat16", "specials", True, False),
    (1, (1 << 19) + 1, "float16", "specials", True, False),
    # A partial third block of 6144 elements.
    (1, (1 << 19) + 6144, "bfloat16", "duplicates", False, False),
    (1, 1 << 21, "float32", "nans", True, False),
]
# LNC=2. Several rows: each program sorts a contiguous range of rows (the ranges within one row of each other),
# including odd counts, more than one tile per program, and both layouts. One row: float rows with indices of 2**15 elements
# or more are sorted as blocks over both programs (2 blocks, 4 from 2**19, 2**18-element blocks past one network);
# int32 rows, values-only rows, rows with lengths and shorter rows run on program 0.
LNC2_PARAMS = "num_rows, row_len, dtype, pattern, descending, values_only, with_lengths"
LNC2_CASES = [
    pytest.param(2, 16384, "float32", "specials", False, False, False, marks=pytest.mark.fast),
    (5, 3000, "float32", "duplicates", True, False, False),
    (3, 4096, "float32", "nans", False, False, False),
    (257, 2048, "float32", "specials", True, False, False),
    (128, 777, "float32", "specials", True, False, False),
    pytest.param(129, 300, "bfloat16", "specials", False, False, True, marks=pytest.mark.fast),
    (300, 256, "int32", "near", True, False, False),
    (512, 1024, "float32", "nans", False, True, False),
    (64, 8192, "float16", "duplicates", True, False, False),
    (3, 20000, "float32", "specials", False, True, True),
    pytest.param(1, 32768, "float32", "specials", False, False, False, marks=pytest.mark.fast),
    (1, 40000, "float32", "nans", True, False, False),
    (1, 100000, "float32", "nans", True, False, False),
    (1, 131072, "bfloat16", "specials", False, False, False),
    (1, 65536, "bfloat16", "duplicates", False, False, False),
    (1, 262144, "float32", "specials", True, False, False),
    (1, 262144, "float16", "ties64", False, False, False),
    (1, 1 << 19, "float32", "specials", False, False, False),
    pytest.param(1, 16384, "float32", "specials", False, False, False, marks=pytest.mark.fast),
    (1, 32768, "int32", "near", True, False, False),
    (1, 65536, "float32", "nans", True, True, False),
    (1, 32768, "float32", "specials", False, False, True),
    (1, 1 << 20, "float32", "specials", False, False, False),
    (1, 1 << 20, "bfloat16", "nans", True, True, False),
    (2, 1 << 20, "float32", "duplicates", True, False, False),
    (3, 700000, "float32", "ties64", False, False, False),
    (1, 1 << 21, "float32", "random", True, False, False),
]
# fmt: on


@pytest_test_metadata(name="BitonicSort", pytest_marks=["bitonic_sort", "sort"])
@final
class TestBitonicSort:
    """bitonic_sort against torch.sort on every value pattern, dtype, length class, layout, row count and mode."""

    @pytest.mark.fast
    @pytest.mark.parametrize(FAST_PARAMS, FAST_CASES)
    def test_bitonic_sort_fast(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        num_rows: int,
        row_len: int,
        pattern: str,
        descending: bool,
        stable: bool,
        dtype: str,
        values_only: bool,
    ) -> None:
        run_sort_test(test_manager, platform_target, num_rows, row_len, pattern, descending, stable, dtype, values_only)

    @pytest.mark.parametrize("descending", [False, True])
    @pytest.mark.parametrize("stable", [False, True])
    @pytest.mark.parametrize("pattern", PATTERNS)
    def test_bitonic_sort_patterns(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        pattern: str,
        descending: bool,
        stable: bool,
    ) -> None:
        run_sort_test(test_manager, platform_target, 128, 777, pattern, descending, stable)

    @pytest.mark.parametrize("values_only", [False, True])
    @pytest.mark.parametrize("descending", [False, True])
    @pytest.mark.parametrize("dtype", ["bfloat16", "float16", "int32"])
    @pytest.mark.parametrize("num_rows, row_len", [(128, 777), (2, 9000), (1, 32768)])
    def test_bitonic_sort_dtypes(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        num_rows: int,
        row_len: int,
        dtype: str,
        descending: bool,
        values_only: bool,
    ) -> None:
        patterns = INT_PATTERNS if dtype == "int32" else ["duplicates", "specials", "denormals", "random"]
        for pattern in patterns:
            run_sort_test(
                test_manager, platform_target, num_rows, row_len, pattern, descending, True, dtype, values_only
            )

    @pytest.mark.parametrize("values_only", [False, True])
    @pytest.mark.parametrize("descending", [False, True])
    @pytest.mark.parametrize("num_rows, row_len", SPLIT_CASES)
    def test_bitonic_sort_split(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        num_rows: int,
        row_len: int,
        descending: bool,
        values_only: bool,
    ) -> None:
        for pattern in ("duplicates", "specials"):
            run_sort_test(
                test_manager, platform_target, num_rows, row_len, pattern, descending, True, "float32", values_only
            )

    @pytest.mark.parametrize(LENGTHS_PARAMS, LENGTHS_CASES)
    def test_bitonic_sort_lengths(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        num_rows: int,
        row_len: int,
        dtype: str,
        pattern: str,
        descending: bool,
        values_only: bool,
    ) -> None:
        run_sort_test(
            test_manager,
            platform_target,
            num_rows,
            row_len,
            pattern,
            descending,
            True,
            dtype,
            values_only,
            lengths=make_lengths(num_rows, row_len),
        )

    @pytest.mark.parametrize(KV_PARAMS, KV_CASES)
    def test_bitonic_sort_kv(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        num_rows: int,
        row_len: int,
        dtype: str,
        pattern: str,
        descending: bool,
        with_lengths: bool,
    ) -> None:
        """Shapes of the key + payload network with its special keys (no NaN, so the values come back from the
        sorted keys)."""
        lengths = make_lengths(num_rows, row_len) if with_lengths else None
        run_sort_test(
            test_manager, platform_target, num_rows, row_len, pattern, descending, True, dtype, lengths=lengths
        )

    @pytest.mark.parametrize("row_len", [1, 2, 3, 5, 17, 100, 255, 256, 257, 2047, 4096, 5000, 8192])
    @pytest.mark.parametrize("num_rows", [1, 127, 128, 129, 1000])
    def test_bitonic_sort_shapes(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        num_rows: int,
        row_len: int,
    ) -> None:
        if num_rows * row_len > 1000 * 4096:
            pytest.skip("covered by smaller row counts")
        run_sort_test(test_manager, platform_target, num_rows, row_len, "duplicates", False, True)

    @pytest.mark.coverage_parametrize(
        num_rows=[1, 64, 127, 128, 129, 512, 2048],
        row_len=[1, 2, 3, 31, 64, 100, 1024, 3000, 8192],
        pattern=PATTERNS,
        descending=[False, True],
        stable=[False, True],
        filter=_sweep_filter,
        coverage="pairs",
        enable_automatic_boundary_tests=False,
    )
    def test_bitonic_sort_sweep(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        num_rows,
        row_len,
        pattern,
        descending,
        stable,
        is_negative_test_case,
    ) -> None:
        run_sort_test(test_manager, platform_target, num_rows, row_len, pattern, descending, stable)

    @pytest.mark.parametrize(LONG_PARAMS, LONG_CASES)
    def test_bitonic_sort_long(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        num_rows: int,
        row_len: int,
        dtype: str,
        pattern: str,
        descending: bool,
        values_only: bool,
    ) -> None:
        """Rows past one network: values and indices match torch.sort(stable=True), values bitwise x[indices]."""
        run_sort_test(test_manager, platform_target, num_rows, row_len, pattern, descending, True, dtype, values_only)

    @pytest.mark.fast
    def test_bitonic_sort_long_rejects_lengths(self, test_manager: Orchestrator, platform_target: Platforms) -> None:
        run_sort_test(
            test_manager,
            platform_target,
            1,
            (1 << 19) + 1,
            "duplicates",
            False,
            True,
            is_negative_test=True,
            lengths=np.array([1000], dtype=np.int32),
        )

    @pytest.mark.fast
    @pytest.mark.parametrize(
        "num_rows, row_len, dtype",
        [(1, (1 << 19) + 1, "int32"), (1, (1 << 23) + 1, "float32"), (4, 64, "int16")],
    )
    def test_bitonic_sort_rejected(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        num_rows: int,
        row_len: int,
        dtype: str,
    ) -> None:
        run_sort_test(
            test_manager,
            platform_target,
            num_rows,
            row_len,
            "duplicates",
            False,
            True,
            dtype=dtype,
            is_negative_test=True,
        )

    @pytest.mark.parametrize(LNC2_PARAMS, LNC2_CASES)
    def test_bitonic_sort_lnc2(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        num_rows: int,
        row_len: int,
        dtype: str,
        pattern: str,
        descending: bool,
        values_only: bool,
        with_lengths: bool,
    ) -> None:
        """Two programs give one program's results: rows divided between them, or one row's blocks shared."""
        lengths = make_lengths(num_rows, row_len) if with_lengths else None
        run_sort_test(
            test_manager,
            platform_target,
            num_rows,
            row_len,
            pattern,
            descending,
            True,
            dtype,
            values_only,
            lengths=lengths,
            lnc=2,
        )
