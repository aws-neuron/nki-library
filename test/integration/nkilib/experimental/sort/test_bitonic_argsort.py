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

"""Device tests of the bitonic_argsort subkernel against torch.sort(stable=True): data and indices in HBM or in
SBUF, both row layouts and every key dtype."""

from typing import final

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np
import pytest
import torch
from nkilib.experimental.sort._bitonic_plan import platform_sbuf_limit
from nkilib.experimental.sort.bitonic_argsort import bitonic_argsort
from nkilib.experimental.sort.bitonic_argsort_torch import bitonic_argsort_torch_ref

from test.integration.nkilib.experimental.sort.test_bitonic_sort import make_input
from test.utils.common_dataclasses import CompilerArgs, Platforms
from test.utils.pytest_test_metadata import pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper


@nki.jit
def argsort_in_sbuf(data: nl.NkiTensor, descending: bool = False) -> nl.NkiTensor:
    """Load data into SBUF, argsort it there into SBUF indices, and store them."""
    data_sb = nl.ndarray(tuple(data.shape), dtype=data.dtype, buffer=nl.sbuf, name="data_sb")
    nisa.dma_copy(dst=data_sb, src=data)
    indices_sb = bitonic_argsort(data_sb, descending=descending, output_in_sbuf=True)
    out = nl.ndarray(tuple(data.shape), dtype=nl.uint32, buffer=nl.shared_hbm, name="out")
    nisa.dma_copy(dst=out, src=indices_sb)
    return out


def argsort_in_sbuf_torch_ref(data: torch.Tensor, descending: bool = False) -> torch.Tensor:
    """Reference of argsort_in_sbuf (the subkernel's reference with the wrapper's signature)."""
    return bitonic_argsort_torch_ref(data, descending)


@nki.jit
def argsort_to_sbuf(data: nl.NkiTensor, descending: bool = False) -> nl.NkiTensor:
    """Argsort HBM data into SBUF indices ([1, N] for [N] data), and store them."""
    indices_sb = bitonic_argsort(data, descending=descending, output_in_sbuf=True)
    out = nl.ndarray(tuple(data.shape), dtype=nl.uint32, buffer=nl.shared_hbm, name="out")
    nisa.dma_copy(dst=out.reshape(tuple(indices_sb.shape)), src=indices_sb)
    return out


def argsort_to_sbuf_torch_ref(data: torch.Tensor, descending: bool = False) -> torch.Tensor:
    """Reference of argsort_to_sbuf (the subkernel's reference with the wrapper's signature)."""
    return bitonic_argsort_torch_ref(data, descending)


def run_argsort_test(
    test_manager: Orchestrator,
    platform_target: Platforms,
    shape: tuple[int, ...],
    dtype: str,
    pattern: str,
    descending: bool,
    in_sbuf: bool,
    to_sbuf: bool = False,
    lnc: int = 1,
) -> None:
    rows = make_input(1 if len(shape) == 1 else shape[0], shape[-1], pattern, dtype)
    data = rows.reshape(shape)
    if to_sbuf:
        kernel_entry, torch_ref = argsort_to_sbuf, argsort_to_sbuf_torch_ref
    elif in_sbuf:
        kernel_entry, torch_ref = argsort_in_sbuf, argsort_in_sbuf_torch_ref
    else:
        kernel_entry, torch_ref = bitonic_argsort, bitonic_argsort_torch_ref

    framework = UnitTestFramework(
        test_manager=test_manager,
        kernel_entry=kernel_entry,
        torch_ref=torch_ref_wrapper(torch_ref),
        kernel_input_generator=lambda test_config: {"data": data, "descending": descending},
        output_tensor_descriptor=lambda kernel_input: {"out": np.zeros(shape, dtype=np.uint32)},
    )
    framework.run_test(
        test_config=None,
        compiler_args=CompilerArgs(platform_target=platform_target, logical_nc_config=lnc),
        rtol=0,
        atol=0,
    )


# fmt: off
ARGSORT_PARAMS = "shape, dtype, pattern, descending, in_sbuf"
ARGSORT_CASES = [
    # Data and indices in HBM: one row per partition, then rows over partitions.
    ((1, 8192), "float32", "random", False, False),
    ((128, 777), "int32", "near", True, False),
    ((4, 1000), "bfloat16", "duplicates", False, False),
    ((100,), "float32", "duplicates", False, False),
    pytest.param((1, 32768), "float32", "specials", True, False, marks=pytest.mark.fast),
    ((2, 20000), "float16", "duplicates", False, False),
    # Data and indices in SBUF.
    pytest.param((64, 1000), "float32", "specials", False, True, marks=pytest.mark.fast),
    ((128, 300), "int32", "near", True, True),
    pytest.param((1, 16384), "bfloat16", "duplicates", True, True, marks=pytest.mark.fast),
    ((2, 9000), "float32", "random", False, True),
    # Rows past one network, merged through HBM.
    ((1, 1 << 20), "float32", "duplicates", True, False),
    ((1 << 20,), "bfloat16", "specials", False, False),
    ((2, 600000), "float16", "nans", True, False),
    # More than 128 rows with data and indices in HBM.
    ((300, 256), "int32", "near", False, False),
    ((1 << 23,), "float32", "duplicates", True, False),
]
# Data in HBM, indices in SBUF: [N] data gets [1, N] indices; a row of 100 sits on one partition, one of 40000
# spans partitions (its indices come through HBM).
TO_SBUF_PARAMS = "shape, dtype, pattern, descending"
TO_SBUF_CASES = [
    ((100,), "float32", "duplicates", False),
    ((40000,), "float32", "specials", True),
    ((4, 1000), "bfloat16", "random", False),
]
# LNC=2, data and indices in HBM: more than 128 rows, odd row counts, several long rows divided between the
# programs, one row as blocks over both programs (short and long), and a row that program 0 sorts alone.
LNC2_PARAMS = "shape, dtype, pattern, descending"
LNC2_CASES = [
    pytest.param((256, 1024), "float32", "specials", False, marks=pytest.mark.fast),
    ((129, 512), "int32", "near", True),
    ((3, 30000), "bfloat16", "duplicates", False),
    pytest.param((65536,), "float32", "nans", True, marks=pytest.mark.fast),
    ((1, 1 << 19), "float16", "specials", False),
    ((1, 1 << 20), "float32", "duplicates", True),
    pytest.param((1, 8192), "float32", "random", False, marks=pytest.mark.fast),
    ((300, 256), "float32", "duplicates", True),
    ((2, 600000), "float16", "nans", True),
    ((3, 600000), "float32", "specials", False),
]
# fmt: on


@pytest_test_metadata(name="BitonicArgsort", pytest_marks=["bitonic_sort", "sort", "subkernels"])
@final
class TestBitonicArgsort:
    """bitonic_argsort against torch.sort(stable=True) for HBM and SBUF data and outputs."""

    @pytest.mark.parametrize(ARGSORT_PARAMS, ARGSORT_CASES)
    def test_bitonic_argsort(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        shape: tuple[int, ...],
        dtype: str,
        pattern: str,
        descending: bool,
        in_sbuf: bool,
    ) -> None:
        run_argsort_test(test_manager, platform_target, shape, dtype, pattern, descending, in_sbuf)

    @pytest.mark.parametrize(TO_SBUF_PARAMS, TO_SBUF_CASES)
    def test_bitonic_argsort_hbm_to_sbuf(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        shape: tuple[int, ...],
        dtype: str,
        pattern: str,
        descending: bool,
    ) -> None:
        run_argsort_test(test_manager, platform_target, shape, dtype, pattern, descending, False, to_sbuf=True)

    @pytest.mark.fast
    def test_bitonic_argsort_long_rows_reject_sbuf_indices(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
    ) -> None:
        """Rows past one network return their indices in HBM only."""
        data = make_input(1, 1 << 20, "random", "float32")
        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=argsort_to_sbuf,
            kernel_input_generator=lambda test_config: {"data": data, "descending": False},
            trace_only=True,
        )
        with pytest.raises(Exception, match="indices in HBM"):
            framework.run_test(
                test_config=None,
                compiler_args=CompilerArgs(platform_target=platform_target, logical_nc_config=1),
            )

    @pytest.mark.parametrize("in_sbuf", [False, True])
    def test_bitonic_argsort_rejects_sbuf_indices_past_a_partition(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        in_sbuf: bool,
    ) -> None:
        """uint32 indices in SBUF (4 B per element, 8 B with fp32 data in SBUF) one element past the partition size
        are rejected while tracing."""
        row_len = platform_sbuf_limit(platform_target) // (8 if in_sbuf else 4) + 1
        data = make_input(1, row_len, "random", "float32")
        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=argsort_in_sbuf if in_sbuf else argsort_to_sbuf,
            kernel_input_generator=lambda test_config: {"data": data, "descending": False},
            trace_only=True,
        )
        with pytest.raises(Exception, match="indices in SBUF"):
            framework.run_test(
                test_config=None,
                compiler_args=CompilerArgs(platform_target=platform_target, logical_nc_config=1),
            )

    @pytest.mark.parametrize(LNC2_PARAMS, LNC2_CASES)
    def test_bitonic_argsort_lnc2(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        shape: tuple[int, ...],
        dtype: str,
        pattern: str,
        descending: bool,
    ) -> None:
        run_argsort_test(test_manager, platform_target, shape, dtype, pattern, descending, False, lnc=2)

    @pytest.mark.fast
    @pytest.mark.parametrize(
        "lnc, kernel_entry, shape, match",
        [
            (2, argsort_to_sbuf, (4, 1000), "must be in HBM"),
            (1, argsort_to_sbuf, (129, 64), "at most 128 rows with data or indices in SBUF"),
        ],
    )
    def test_bitonic_argsort_sbuf_rejected(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        lnc: int,
        kernel_entry,
        shape: tuple[int, int],
        match: str,
    ) -> None:
        """SBUF indices are rejected at LNC=2, and take at most 128 rows (one per partition)."""
        data = make_input(shape[0], shape[1], "random", "float32")
        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=kernel_entry,
            kernel_input_generator=lambda test_config: {"data": data, "descending": False},
            trace_only=True,
        )
        with pytest.raises(Exception, match=match):
            framework.run_test(
                test_config=None,
                compiler_args=CompilerArgs(platform_target=platform_target, logical_nc_config=lnc),
            )
