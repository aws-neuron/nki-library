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
"""Integration tests for scatter_add_dedup kernel."""

import nki.language as nl
import numpy as np
import pytest
from nkilib_src.nkilib.experimental.misc.scatter_add_dedup import scatter_add_dedup
from nkilib_src.nkilib.experimental.misc.scatter_add_dedup_torch import scatter_add_dedup_torch_ref

from test.utils.common_dataclasses import CompilerArgs, Platforms
from test.utils.pytest_parametrize import pytest_parametrize
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper


def _make_index(pattern, n_rows, k_size):
    """Index patterns that stress different collision structures (all values in [0, n_rows))."""
    if pattern == "distinct_tiles":
        # each 128-index tile is a slice of a permutation, as scatter_add's unique_indices=True requires
        tiles = [np.random.permutation(n_rows)[: min(128, k_size - s)] for s in range(0, k_size, 128)]
        return np.concatenate(tiles)
    if pattern == "token_major":
        # the top_k rows of a token are consecutive: repeats inside every tile
        return np.repeat(np.arange(n_rows), -(-k_size // n_rows))[:k_size]
    if pattern == "sorted_runs":
        return np.sort(np.random.randint(0, n_rows, size=k_size))
    if pattern == "all_equal":
        return np.full(k_size, n_rows // 2)
    return np.random.randint(0, n_rows, size=k_size)  # "random"


def _generate_inputs(n_rows, d_size, k_size, pattern, dtype):
    np.random.seed(7)
    return {
        "input": np.random.randn(n_rows, d_size).astype(dtype),
        "dim": 0,
        "index": _make_index(pattern, n_rows, k_size).astype(np.int32),
        "src": np.random.randn(k_size, d_size).astype(dtype),
    }


def _output_tensors(kernel_input):
    return {"output_0": np.zeros_like(kernel_input["input"])}


# The fast set reaches every branch of the kernel but _copy_rows' copies of more than 16M elements per core, which
# only large tables reach. The simulator skips configs with sizes such as 4096 or 8192 by default, so none is fast.
_FAST = pytest.mark.fast

PARAM_NAMES = "n_rows, d_size, k_size, pattern, dtype, lnc"
TEST_PARAMS = [
    # small tables: one-hot matmuls on TensorE (_plan_scatter_add_dedup's _PATH_ONE_HOT)
    (256, 64, 1024, "random", nl.float32, 1),
    (256, 64, 8192, "random", nl.float32, 2),  # LNC=2: enough tiles to pay for the fold of the two cores' sums
    pytest.param(200, 3, 500, "random", nl.float32, 1, marks=_FAST),  # K is not a multiple of 128, tiny D
    pytest.param(200, 3, 5000, "random", nl.float32, 2, marks=_FAST),
    (64, 80, 1024, "all_equal", nl.float32, 1),  # every source hits one row
    (64, 80, 8192, "all_equal", nl.float32, 2),
    (16, 64, 4096, "random", nl.float32, 2),  # fewer rows than a tile: heavy collisions
    (64, 16, 256, "token_major", nl.float32, 1),
    pytest.param(1000, 1, 20000, "random", nl.bfloat16, 1, marks=_FAST),  # a histogram over eight row blocks
    pytest.param(300, 128, 8000, "random", nl.bfloat16, 2, marks=_FAST),  # a partial row block
    (512, 1024, 2048, "random", nl.bfloat16, 1),  # two 512-column chunks
    pytest.param(512, 1024, 2048, "random", nl.bfloat16, 2, marks=_FAST),
    (256, 2048, 2048, "token_major", nl.bfloat16, 2),  # top_k = 8
    # few fp32 tiles at LNC=2: two buffers, not one-hot
    pytest.param(512, 1024, 1024, "random", nl.float32, 2, marks=_FAST),
    pytest.param(128, 2880, 512, "random", nl.bfloat16, 1, marks=_FAST),  # D not a multiple of 512
    (128, 2880, 4096, "random", nl.bfloat16, 2),
    pytest.param(100, 4095, 100, "random", nl.bfloat16, 2, marks=_FAST),  # one tile: core 1 has none, zeroes its sums
    pytest.param(1000, 64, 8000, "random", nl.float16, 1, marks=_FAST),  # float16, against a float16 iota row
    # narrow rows: read-modify-writes into float32 buffers, index tiles split over the cores at LNC=2
    (4096, 80, 1024, "all_equal", nl.float32, 1),  # two buffers
    (4096, 80, 1024, "all_equal", nl.float32, 2),  # one buffer per core
    (256, 64, 1024, "random", nl.float32, 2),  # few tiles: the one-hot fold would cost more
    pytest.param(64, 80, 1024, "all_equal", nl.float32, 2, marks=_FAST),
    pytest.param(100, 16, 100, "random", nl.float32, 2, marks=_FAST),  # one tile
    pytest.param(128, 1025, 300, "random", nl.float32, 2, marks=_FAST),
    pytest.param(5000, 3, 1500, "random", nl.float32, 1, marks=_FAST),  # K is not a multiple of 128, tiny D
    pytest.param(5000, 3, 1500, "random", nl.float32, 2, marks=_FAST),
    (5000, 3, 1500, "random", nl.float16, 2),  # float16 input and output, float32 buffers
    pytest.param(1, 64, 1024, "random", nl.float32, 2, marks=_FAST),  # one row: core 1 folds no rows
    (2048, 16, 4096, "token_major", nl.float32, 1),
    pytest.param(1000, 65, 3000, "sorted_runs", nl.float32, 2, marks=_FAST),  # odd D
    (4096, 128, 8192, "distinct_tiles", nl.float32, 2),  # distinct indices within every tile
    (1500, 256, 3000, "random", nl.float32, 2),
    (4096, 1025, 600, "random", nl.float32, 2),  # wide but odd D: index tiles split over the cores
    (100000, 64, 1024, "random", nl.float32, 1),  # few tiles over many rows: in place, columns split over the cores
    pytest.param(100000, 64, 1024, "random", nl.float32, 2, marks=_FAST),
    pytest.param(100000, 64, 1024, "random", nl.bfloat16, 2, marks=_FAST),
    (90000, 32, 700, "random", nl.float32, 2),  # K is not a multiple of 128
    # wide rows: accumulated in the input dtype, columns split over the cores at LNC=2
    (512, 1024, 2048, "random", nl.float32, 1),  # two buffers
    (2048, 1024, 4096, "random", nl.bfloat16, 1),
    (2048, 1024, 4096, "random", nl.bfloat16, 2),
    (1024, 4096, 2048, "distinct_tiles", nl.bfloat16, 2),
    pytest.param(512, 2048, 2000, "random", nl.float16, 2, marks=_FAST),  # float16 read-modify-writes, two buffers
    # the plan keeps one private buffer with scratch rows: more than 2048 columns per core, where in place takes one
    # tile at a time
    pytest.param(1000, 4608, 1920, "random", nl.float32, 2, marks=_FAST),
    (1000, 2304, 1920, "random", nl.float32, 1),
    (16384, 512, 512, "random", nl.float32, 1),  # few tiles over many rows: in place, gather + add + scatter
    (16384, 512, 512, "random", nl.float32, 2),
    (8192, 512, 1024, "all_equal", nl.float32, 2),
    (32768, 1024, 1024, "random", nl.bfloat16, 2),
    pytest.param(2048, 2880, 1024, "token_major", nl.bfloat16, 2, marks=_FAST),
    pytest.param(1, 1024, 128, "random", nl.bfloat16, 2, marks=_FAST),  # one row in place: core 1 copies no rows
    # in place, groups of tiles: repeats across the tiles of a group, short last groups and partial last tiles
    (8192, 4096, 640, "sorted_runs", nl.float32, 2),  # 8 KB rows: groups of 2, then 1 tile
    (8192, 4096, 640, "random", nl.float32, 1),  # two column blocks per tile
    (4096, 4096, 300, "all_equal", nl.float32, 2),  # a group of 2, then a partial tile
    (8192, 2048, 900, "token_major", nl.bfloat16, 1),  # groups of 4, the last ending in a 4-index tile
    pytest.param(100000, 64, 1000, "sorted_runs", nl.float32, 2, marks=_FAST),
    pytest.param(100000, 64, 1024, "all_equal", nl.bfloat16, 1, marks=_FAST),
    pytest.param(100000, 64, 300, "random", nl.float32, 1, marks=_FAST),  # fewer full tiles than one group
    (1000, 2048, 1000, "random", nl.float16, 1),  # float16, groups of 4
]

# unique_indices=True, on indices that keep its promise (every 128-index tile a slice of a permutation)
UNIQUE_PARAM_NAMES = "n_rows, d_size, k_size, dtype, lnc"
UNIQUE_TEST_PARAMS = [
    (300, 64, 1000, nl.float32, 2),  # narrow rows, two buffers; K is not a multiple of 128
    (256, 1, 1024, nl.float32, 1),  # one-hot, 4-byte rows
    (512, 256, 2048, nl.bfloat16, 2),  # one-hot
    # the smallest scatter_add test shape: one buffer per core
    pytest.param(128, 512, 256, nl.bfloat16, 2, marks=_FAST),
    pytest.param(512, 1024, 2048, nl.float32, 2, marks=_FAST),  # wide rows, two buffers
    (128, 2880, 512, nl.bfloat16, 2),  # one-hot, D not a multiple of 512
    pytest.param(128, 1025, 300, nl.float32, 2, marks=_FAST),  # wide but odd D: index tiles split over the cores
    (4096, 128, 8192, nl.float32, 1),  # narrow rows, two buffers
    (4096, 128, 8192, nl.float32, 2),
    pytest.param(3000, 64, 1000, nl.float32, 2, marks=_FAST),  # narrow rows, one buffer per core
    # narrow rows, few tiles: in place, columns split over the cores
    pytest.param(65536, 64, 512, nl.float32, 2, marks=_FAST),
    pytest.param(512, 1024, 2048, nl.float32, 1, marks=_FAST),  # wide rows, two buffers
    (2048, 1024, 8192, nl.float32, 2),
    (1024, 4096, 2048, nl.bfloat16, 1),  # wide rows, one buffer: the output itself
    (1024, 4096, 2048, nl.bfloat16, 2),
    (8192, 1024, 256, nl.float32, 1),
    (8192, 1024, 256, nl.float32, 2),
]

# Calls the kernel rejects while tracing: (input and src dtype, index dtype, expected error message fragment)
VALIDATION_ERROR_PARAMS = [
    pytest.param(np.int32, np.int32, "input dtype must be float32, bfloat16 or float16", marks=_FAST, id="input_int32"),
    pytest.param(np.float32, np.uint32, "index dtype must be int32", marks=_FAST, id="index_uint32"),
]


@pytest_test_metadata(name="ScatterAddDedup")
@pytest_marks(["scatter_add_dedup"])
class TestScatterAddDedupKernel:
    """Test class for scatter_add_dedup kernel."""

    @pytest_parametrize(PARAM_NAMES, TEST_PARAMS)
    def test_scatter_add_dedup(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        n_rows,
        d_size,
        k_size,
        pattern,
        dtype,
        lnc,
    ):
        low_precision = dtype != nl.float32

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=scatter_add_dedup,
            torch_ref=torch_ref_wrapper(scatter_add_dedup_torch_ref),
            kernel_input_generator=lambda _: _generate_inputs(n_rows, d_size, k_size, pattern, dtype),
            output_tensor_descriptor=_output_tensors,
        )
        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(
                platform_target=platform_target,
                dump_after_lowering=False,
                logical_nc_config=lnc,
            ),
            atol=2.5e-1 if low_precision else 1e-4,
            rtol=5e-2 if low_precision else 1e-5,
        )

    @pytest_parametrize(UNIQUE_PARAM_NAMES, UNIQUE_TEST_PARAMS)
    def test_scatter_add_dedup_unique_indices(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        n_rows,
        d_size,
        k_size,
        dtype,
        lnc,
    ):
        low_precision = dtype != nl.float32

        def generate_inputs(_):
            kernel_input = _generate_inputs(n_rows, d_size, k_size, "distinct_tiles", dtype)
            kernel_input["unique_indices"] = True
            return kernel_input

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=scatter_add_dedup,
            torch_ref=torch_ref_wrapper(scatter_add_dedup_torch_ref),
            kernel_input_generator=generate_inputs,
            output_tensor_descriptor=_output_tensors,
        )
        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(
                platform_target=platform_target,
                dump_after_lowering=False,
                logical_nc_config=lnc,
            ),
            atol=2.5e-1 if low_precision else 1e-4,
            rtol=5e-2 if low_precision else 1e-5,
        )

    @pytest.mark.parametrize("dtype, index_dtype, error_match", VALIDATION_ERROR_PARAMS)
    def test_scatter_add_dedup_rejects_inputs(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        dtype,
        index_dtype,
        error_match: str,
    ):
        """
        Unsupported dtypes are rejected by input validation. The kernel_assert fires during tracing, which the test
        framework re-raises wrapped in a CompilationException, so this matches on the message.
        """

        def generate_inputs(_):
            kernel_input = _generate_inputs(256, 64, 256, "random", dtype)
            kernel_input["index"] = kernel_input["index"].astype(index_dtype)
            return kernel_input

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=scatter_add_dedup,
            torch_ref=torch_ref_wrapper(scatter_add_dedup_torch_ref),
            kernel_input_generator=generate_inputs,
            output_tensor_descriptor=_output_tensors,
        )
        with pytest.raises(Exception, match=error_match):
            framework.run_test(
                test_config=None,
                compiler_args=CompilerArgs(
                    platform_target=platform_target,
                    dump_after_lowering=False,
                    logical_nc_config=1,
                ),
                atol=1e-4,
                rtol=1e-5,
            )
