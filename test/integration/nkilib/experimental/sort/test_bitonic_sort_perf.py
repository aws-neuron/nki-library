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

"""Benchmark shapes of bitonic_sort and bitonic_argsort, and the selection-sort argsort it replaces at small N, for
profiling.

Correctness is checked as in test_bitonic_sort.py; bench_report.py turns the run's profiles into the results table.
"""

from typing import final

import numpy as np
import pytest
from nkilib.experimental.subkernels.argsort_unstable import argsort_unstable
from nkilib.experimental.subkernels.argsort_unstable_torch import argsort_unstable_torch_ref

from test.integration.nkilib.experimental.sort.test_bitonic_argsort import run_argsort_test
from test.integration.nkilib.experimental.sort.test_bitonic_sort import run_sort_test
from test.utils.common_dataclasses import CompilerArgs, Platforms
from test.utils.pytest_test_metadata import pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

# (rows, row_len, descending, stable, dtype, pattern, values_only): rows on one partition, then rows over partitions
# with every key dtype, then the values-only path.
BENCH_SHAPES = [
    (128, 4096, False, True, "float32", "random", False),
    (128, 4096, False, False, "float32", "random", False),
    (128, 4096, True, True, "float32", "random", False),
    (256, 4096, False, True, "float32", "random", False),
    (4096, 256, False, True, "float32", "random", False),
    (128, 8192, False, True, "float32", "random", False),
    (1, 8192, False, True, "float32", "random", False),
    (8, 4096, False, True, "float32", "random", False),
    (1, 32768, False, True, "float32", "random", False),
    (8, 65536, False, True, "float32", "random", False),
    (1, 131072, True, True, "float32", "random", False),
    (1, 262144, True, True, "bfloat16", "random", False),
    (1, 16384, False, True, "int32", "small_range", False),
    (128, 4096, False, True, "bfloat16", "random", False),
    (128, 4096, False, True, "int32", "random", False),
    (1, 32768, False, False, "float32", "random", True),
    (8, 65536, False, False, "float32", "random", True),
    (1, 131072, True, False, "float32", "random", True),
    (1, 262144, True, False, "bfloat16", "random", True),
    (128, 4096, False, False, "float32", "random", True),
    # Single rows of 2**14 to 2**18 elements, the range of the key + payload network over all 128 partitions.
    (1, 16384, False, True, "float32", "random", False),
    (1, 65536, False, True, "float32", "random", False),
    (1, 131072, False, True, "float32", "random", False),
    (1, 262144, False, True, "float32", "random", False),
]
CROSSOVER_LENGTHS = [8, 16, 32, 64, 128, 256, 512, 1024, 2048]
# Rows of bitonic_argsort (indices only): 2**14 to 2**18 elements, one row.
ARGSORT_LENGTHS = [16384, 32768, 65536, 131072, 262144]


@pytest_test_metadata(name="BitonicSortPerf", pytest_marks=["bitonic_sort", "sort", "perf"])
@final
class TestBitonicSortPerf:
    """Profiles for the bitonic_sort results table and the selection-sort crossover."""

    @pytest.mark.parametrize("num_rows, row_len, descending, stable, dtype, pattern, values_only", BENCH_SHAPES)
    def test_perf_bitonic(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        num_rows: int,
        row_len: int,
        descending: bool,
        stable: bool,
        dtype: str,
        pattern: str,
        values_only: bool,
    ) -> None:
        run_sort_test(test_manager, platform_target, num_rows, row_len, pattern, descending, stable, dtype, values_only)

    @pytest.mark.parametrize("row_len", CROSSOVER_LENGTHS)
    def test_perf_bitonic_single_row(
        self, test_manager: Orchestrator, platform_target: Platforms, row_len: int
    ) -> None:
        run_sort_test(test_manager, platform_target, 1, row_len, "random", False, False)

    @pytest.mark.parametrize("row_len", ARGSORT_LENGTHS)
    def test_perf_argsort_single_row(
        self, test_manager: Orchestrator, platform_target: Platforms, row_len: int
    ) -> None:
        run_argsort_test(test_manager, platform_target, (1, row_len), "float32", "random", False, False)

    @pytest.mark.parametrize("row_len", CROSSOVER_LENGTHS)
    def test_perf_selection_single_row(
        self, test_manager: Orchestrator, platform_target: Platforms, row_len: int
    ) -> None:
        """argsort_unstable: N/8 passes of max8 + match_replace8 over one row (selection sort)."""
        rng = np.random.default_rng(row_len)
        data = rng.permutation(row_len).astype(np.float32).reshape(1, row_len)

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=argsort_unstable,
            torch_ref=torch_ref_wrapper(argsort_unstable_torch_ref),
            kernel_input_generator=lambda test_config: {"data": data, "descending": False},
            output_tensor_descriptor=lambda kernel_input: {"out": np.zeros((1, row_len), dtype=np.int32)},
        )
        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(platform_target=platform_target, logical_nc_config=1),
            rtol=0,
            atol=0,
        )
