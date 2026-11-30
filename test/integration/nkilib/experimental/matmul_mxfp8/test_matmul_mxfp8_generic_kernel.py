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

"""Integration tests for MXFP8 matrix multiplication kernel."""

import json
import os
import random
from typing import Any

import neuron_dtypes as dtype
import nki.language as nl
import numpy as np
import numpy.typing as npt
import pytest
from nkilib.experimental.matmul_mxfp8 import matmul_mxfp8_generic_kernel
from nkilib.experimental.matmul_mxfp8.matmul_mxfp8_torch import matmul_mxfp8_torch_ref
from nkilib.experimental.mxfp_utils.mxfp8_utils.common_dataclasses import TensorOrientation
from nkilib.experimental.quantize_mxfp8.quantize_mxfp8_torch import quantize_block_mxfp8_torch_ref
from typing_extensions import override

from test.integration.nkilib.experimental.matmul_mxfp8 import (
    config_helper,
    constants,
    model_config_reader,
    random_input_generator,
)
from test.integration.nkilib.experimental.matmul_mxfp8 import utils as matmul_utils
from test.utils import common_dataclasses, coverage_parametrized_tests, test_orchestrator
from test.utils.mx_utils import quantize_mx_golden
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.unit_test_framework import UnitTestFramework

"""Golden generation functions for MXFP8 matrix multiplication test validation."""

# Load GPU thresholds once at module level
GPU_THRESHOLD_FILE = os.path.join(os.path.dirname(__file__), "gpu_threshold.json")
GPU_THRESHOLDS = {}
if os.path.exists(GPU_THRESHOLD_FILE):
    with open(GPU_THRESHOLD_FILE, 'r') as file_handle:
        GPU_THRESHOLDS = json.load(file_handle)


def get_mx_max_exp(dst_dtype: Any) -> int:
    """Get maximum exponent value for MX format based on dtype.

    Args:
        dst_dtype: Target float8 dtype (float8_e5m2_x4 or float8_e4m3fn_x4).

    Returns:
        int: Maximum exponent value (14 for E5M2, 7 for E4M3FN).

    Raises:
        AssertionError: If dst_dtype is not supported.
    """
    # subtracted one for TRN3 rounding mode
    MAX_EXP_E5M2 = 15 - 1
    MAX_EXP_E4M3FN = 8 - 1
    max_exp_values = {dtype.float8_e5m2_x4: MAX_EXP_E5M2, dtype.float8_e4m3fn_x4: MAX_EXP_E4M3FN}
    assert dst_dtype in max_exp_values, f"no max exp value provided for {dst_dtype}"
    return max_exp_values.get(dst_dtype)


def get_dists(num: int = 10, edge_rate: float = 0.3, seed: int | None = None):
    """Get random distributions for test input generation.

    Args:
        num: Number of distributions to generate. Default is 10.
        edge_rate: Probability of generating edge case values. Default is 0.3.
        seed: Random seed for reproducibility. Default is None.

    Returns:
        list: List of (distribution_name, json_params) tuples.
    """
    dists = random_input_generator.get_random_distributions(num, None, edge_rate, seed)
    dists = [
        (dist, json.dumps({k: float(f"{v:.3g}") if isinstance(v, float) else v for k, v in param.items()}))
        for (dist, param) in dists
    ]
    return dists


"""Test parameter grids for MXFP8 matrix multiplication tests."""

TESTS_PER_SETUP = 3
SWEEP_NUM_VALUES = 50


def populate_tests(grid):
    """Expand each TestConfig into TESTS_PER_SETUP generated subconfigs.

    If a grid entry has `fast_subset` set, the listed sub-indices (relative
    to that grid entry's autoGenerateRandomSubset output, not flat indices)
    are wrapped with pytest.mark.fast. Per-entry inline marking is stable
    to grid reordering and additions; only seed and TESTS_PER_SETUP changes
    can shift the sub-index assignment.
    """
    res = []
    for conf in grid:
        sub = conf.autoGenerateRandomSubset(TESTS_PER_SETUP)
        fast = getattr(conf, "fast_subset", frozenset())
        for i, t in enumerate(sub):
            if i in fast:
                res.append(pytest.param(t, marks=pytest.mark.fast))
            else:
                res.append(t)
    return res


# Base grid
GRID = [
    config_helper.TestConfig(M=512, K=512, N=512, description="Edge cases - single block", seed=52, fast_subset={1}),
    config_helper.TestConfig(
        M=1024, K=1024, N=512, description="Small matrices, various tile counts", seed=52, fast_subset={2}
    ),
    config_helper.TestConfig(
        M=2048, K=2048, N=2048, description="Medium matrices, different tile counts", seed=52, fast_subset={0}
    ),
    config_helper.TestConfig(
        M=1024, K=2048, N=512, description="Non-square matrices with different tile counts", seed=52
    ),
    config_helper.TestConfig(
        M=512, K=1024, N=1024, description="Non-square matrices with different tile counts", seed=52
    ),
    config_helper.TestConfig(
        M=4096, K=1024, N=2048, description="Non-square matrices with different tile counts", seed=52
    ),
]

# Large grid (excluded from fast suite due to compile time)
GRID_LARGE = [
    config_helper.TestConfig(M=4096, K=8192, N=4096, description="Large matrices", seed=52),
]


GRID_SWEEP_M = [
    config_helper.TestConfig(M=32, K=512, N=256, description="Small M dimension: M=32, K=512, N=256", seed=52),
    config_helper.TestConfig(M=96, K=512, N=4096, description="Small M dimension: M=96, K=512, N=4096", seed=52),
    config_helper.TestConfig(M=384, K=512, N=512, description="Medium M dimension: M=384, K=512, N=512", seed=52),
    config_helper.TestConfig(M=640, K=1024, N=1024, description="Medium M dimension: M=640, K=1024, N=1024", seed=52),
    config_helper.TestConfig(M=1536, K=2048, N=2048, description="Large M dimension: M=1536, K=2048, N=2048", seed=52),
    config_helper.TestConfig(M=3072, K=2048, N=2048, description="Large M dimension: M=3072, K=2048, N=2048", seed=52),
]

GRID_SWEEP_N = [
    config_helper.TestConfig(M=512, K=512, N=256, description="Small N dimension: M=512, K=512, N=256", seed=52),
    config_helper.TestConfig(M=512, K=512, N=768, description="Medium N dimension: M=512, K=512, N=768", seed=52),
    config_helper.TestConfig(M=1024, K=1024, N=1536, description="Medium N dimension: M=1024, K=1024, N=1536", seed=52),
    config_helper.TestConfig(M=2048, K=2048, N=3072, description="Large N dimension: M=2048, K=2048, N=3072", seed=52),
    config_helper.TestConfig(
        M=2048, K=2048, N=6144, description="Very large N dimension: M=2048, K=2048, N=6144", seed=52
    ),
]

GRID_SWEEP_K = [
    config_helper.TestConfig(M=512, K=256, N=512, description="Small K dimension: M=512, K=256, N=512", seed=52),
    config_helper.TestConfig(M=512, K=384, N=512, description="Small K dimension: M=512, K=384, N=512", seed=52),
    config_helper.TestConfig(M=512, K=768, N=512, description="Medium K dimension: M=512, K=768, N=512", seed=52),
    config_helper.TestConfig(M=512, K=1536, N=512, description="Medium K dimension: M=512, K=1536, N=512", seed=52),
    config_helper.TestConfig(M=1024, K=2560, N=1024, description="Large K dimension: M=1024, K=2560, N=1024", seed=52),
    config_helper.TestConfig(M=2048, K=3584, N=2048, description="Large K dimension: M=2048, K=3584, N=2048", seed=52),
]

GRID_ALL_NON_DIVISIBLE = [
    config_helper.TestConfig(M=96, K=1600, N=768, description="Small M, medium K and N: M=96, K=1600, N=768", seed=52),
    config_helper.TestConfig(
        M=640, K=1600, N=3008, description="Medium M, medium K, large N: M=640, K=1600, N=3008", seed=52
    ),
    config_helper.TestConfig(
        M=32, K=1600, N=1600, description="Small M, medium K and N: M=32, K=1600, N=1600", seed=52
    ),
    config_helper.TestConfig(M=128, K=256, N=256, description="Small M and N: M=128, K=256, N=256", seed=52),
]

GRID_PARTIAL_NON_DIVISIBLE = [
    config_helper.TestConfig(M=128, K=1024, N=256, description="Small M and N: M=128, K=1024, N=256", seed=52),
    config_helper.TestConfig(M=4096, K=256, N=256, description="Small M and N: M=4096, K=256, N=256", seed=52),
]

# Fast subset of non-divisible configs to ensure remainder/masking code path
# is covered by -m fast runs (KTK-118)
GRID_NON_DIVISIBLE_FAST = [
    config_helper.TestConfig(M=640, K=1600, N=3008, description="Fast non-divisible: all dims non-aligned", seed=52),
    config_helper.TestConfig(M=4096, K=256, N=256, description="Fast non-divisible: partial non-aligned", seed=52),
]

GRID_PREQUANTIZED = [
    config_helper.TestConfig(
        M=1024,
        K=1024,
        N=1024,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        description="Prequantized: LHS=BF16, RHS=BF16",
        seed=52,
    ),
    config_helper.TestConfig(
        M=1024,
        K=1024,
        N=1024,
        lhs_dtype=constants.MatrixPrecision.MXFP8_X4,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        description="Prequantized: LHS=MXFP8_X4, RHS=BF16",
        seed=52,
    ),
    config_helper.TestConfig(
        M=1024,
        K=1024,
        N=1024,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.MXFP8_X4,
        description="Prequantized: LHS=BF16, RHS=MXFP8_X4",
        seed=52,
    ),
    config_helper.TestConfig(
        M=1024,
        K=1024,
        N=1024,
        lhs_dtype=constants.MatrixPrecision.MXFP8,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        description="Prequantized: LHS=MXFP8, RHS=BF16",
        seed=52,
    ),
    config_helper.TestConfig(
        M=1024,
        K=1024,
        N=1024,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.MXFP8,
        description="Prequantized: LHS=BF16, RHS=MXFP8",
        seed=52,
    ),
    config_helper.TestConfig(
        M=1024,
        K=1024,
        N=1024,
        lhs_dtype=constants.MatrixPrecision.MXFP8_X4,
        rhs_dtype=constants.MatrixPrecision.MXFP8_X4,
        description="Prequantized: LHS=MXFP8_X4, RHS=MXFP8_X4",
        seed=52,
    ),
    config_helper.TestConfig(
        M=1024,
        K=1024,
        N=1024,
        lhs_dtype=constants.MatrixPrecision.MXFP8,
        rhs_dtype=constants.MatrixPrecision.MXFP8,
        description="Prequantized: LHS=MXFP8, RHS=MXFP8",
        seed=52,
    ),
]

GRID_FP8_DTYPES = [
    config_helper.TestConfig(
        M=1024,
        K=1024,
        N=1024,
        lhs_dtype=constants.MatrixPrecision.MXFP8_X4,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        float8_dtype="float8_e5m2",
        description="FP8 E5M2: LHS=MXFP8, RHS=BF16",
        seed=52,
    ),
    config_helper.TestConfig(
        M=1024,
        K=1024,
        N=1024,
        lhs_dtype=constants.MatrixPrecision.MXFP8_X4,
        rhs_dtype=constants.MatrixPrecision.MXFP8_X4,
        float8_dtype="float8_e5m2",
        description="FP8 E5M2: LHS=MXFP8, RHS=MXFP8",
        seed=52,
    ),
    config_helper.TestConfig(
        M=1024,
        K=1024,
        N=1024,
        lhs_dtype=constants.MatrixPrecision.MXFP8,
        rhs_dtype=constants.MatrixPrecision.MXFP8,
        float8_dtype="float8_e5m2",
        description="FP8 E5M2: LHS=MXFP8, RHS=MXFP8",
        seed=52,
    ),
]

GRID_LNC = [
    config_helper.TestConfig(
        M=1024, K=1024, N=3008, run_with_lnc2=True, description="LNC2 enabled: M=1024, K=1024, N=3008", seed=52
    ),
    config_helper.TestConfig(
        M=1024, K=1024, N=2048, run_with_lnc2=False, description="LNC1: M=1024, K=1024, N=2048", seed=52
    ),
]

GRID_PACKED_SCALES = [
    config_helper.TestConfig(
        M=1024,
        K=1024,
        N=1024,
        lhs_dtype=constants.MatrixPrecision.MXFP8,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        output_dtype=constants.MatrixPrecision.FP32,
        description="Packed scales: LHS=MXFP8",
        seed=52,
        tile_k=512,
        enable_scale_packing=True,
        fast_subset={1},
    ),
    config_helper.TestConfig(
        M=1056,
        K=1024,
        N=1024,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.MXFP8,
        output_dtype=constants.MatrixPrecision.FP32,
        description="Packed scales: RHS=MXFP8, non divisible Mgi",
        seed=52,
        tile_k=512,
        enable_scale_packing=True,
        fast_subset={0},
    ),
    config_helper.TestConfig(
        M=2048,
        K=2048,
        N=2112,
        lhs_dtype=constants.MatrixPrecision.MXFP8,
        rhs_dtype=constants.MatrixPrecision.MXFP8,
        output_dtype=constants.MatrixPrecision.FP32,
        description="Packed scales: LHS=MXFP8, RHS=MXFP8, non divisible N",
        seed=52,
        tile_k=512,
        enable_scale_packing=True,
    ),
]

GRID_BF16_SCALE_PACKING = [
    config_helper.TestConfig(
        M=1024,
        K=2048,
        N=1024,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        output_dtype=constants.MatrixPrecision.FP32,
        description="BF16 scale packing: LHS=BF16, RHS=BF16",
        seed=52,
        tile_k=512,
        enable_scale_packing=True,
    ),
    config_helper.TestConfig(
        M=1056,
        K=2048,
        N=1024,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        output_dtype=constants.MatrixPrecision.FP32,
        description="BF16 scale packing: non divisible M",
        seed=52,
        tile_k=512,
        enable_scale_packing=True,
    ),
    config_helper.TestConfig(
        M=2048,
        K=2048,
        N=2112,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        output_dtype=constants.MatrixPrecision.FP32,
        description="BF16 scale packing: non divisible N",
        seed=52,
        tile_k=512,
        enable_scale_packing=True,
    ),
    config_helper.TestConfig(
        M=2048,
        K=640,
        N=2048,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        output_dtype=constants.MatrixPrecision.FP32,
        description="BF16 scale packing: non divisible K",
        seed=52,
        tile_k=512,
        enable_scale_packing=True,
    ),
]

GRID_UNSWIZZLED = [
    config_helper.TestConfig(
        M=512,
        K=512,
        N=512,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=False,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_K=1,
        TILES_IN_BLOCK_M=4,
        TILES_IN_BLOCK_N=1,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="Minimal example ",
        seed=52,
        spill_reload=False,
    ),
    config_helper.TestConfig(
        M=2048,
        K=2048,
        N=2048,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=False,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_K=4,
        TILES_IN_BLOCK_M=4,
        TILES_IN_BLOCK_N=4,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="Square Matrix",
        seed=52,
    ),
    config_helper.TestConfig(
        M=1024,
        K=512,
        N=2048,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=False,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_K=1,
        TILES_IN_BLOCK_M=4,
        TILES_IN_BLOCK_N=1,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="Unswizzled: larger matrices",
        run_with_lnc2=False,
        seed=52,
        spill_reload=False,
    ),
    config_helper.TestConfig(
        M=1024,
        K=512,
        N=2080,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=False,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_K=1,
        TILES_IN_BLOCK_M=4,
        TILES_IN_BLOCK_N=1,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        run_with_lnc2=False,
        description="N Not divisible",
        seed=52,
        spill_reload=False,
    ),
    config_helper.TestConfig(
        M=1216,
        K=1536,
        N=2048,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=False,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_K=1,
        TILES_IN_BLOCK_M=4,
        TILES_IN_BLOCK_N=1,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="M not divisible ",
        run_with_lnc2=False,
        seed=52,
        spill_reload=False,
    ),
    config_helper.TestConfig(
        M=1024,
        K=1536,
        N=2048,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=True,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_K=3,
        TILES_IN_BLOCK_M=4,
        TILES_IN_BLOCK_N=4,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="lhs not swizzled, rhs swizzled",
        seed=52,
        spill_reload=False,
    ),
    config_helper.TestConfig(
        M=1024,
        K=1536,
        N=2048,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=True,
        rhs_is_swizzled=False,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_K=3,
        TILES_IN_BLOCK_M=4,
        TILES_IN_BLOCK_N=4,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="rhs not swizzled, lhs swizzled",
        seed=52,
        spill_reload=False,
    ),
    config_helper.TestConfig(
        M=1024,
        K=1536,
        N=2048,
        lhs_dtype=constants.MatrixPrecision.MXFP8,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=True,
        rhs_is_swizzled=False,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_K=3,
        TILES_IN_BLOCK_M=4,
        TILES_IN_BLOCK_N=4,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="lhs pre quantized, rhs not swizzled",
        seed=52,
        spill_reload=False,
        fast_subset={1},
    ),
    config_helper.TestConfig(
        M=1024,
        K=512,
        N=2048,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=False,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_K=1,
        TILES_IN_BLOCK_M=4,
        TILES_IN_BLOCK_N=1,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="Spill reload",
        run_with_lnc2=False,
        seed=52,
        spill_reload=True,
    ),
    config_helper.TestConfig(
        M=1024,
        K=512,
        N=2048,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=False,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_K=1,
        TILES_IN_BLOCK_M=4,
        TILES_IN_BLOCK_N=1,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="Run with LNC2",
        run_with_lnc2=True,
        seed=52,
        spill_reload=False,
    ),
    config_helper.TestConfig(
        M=1024,
        K=512,
        N=2048,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=False,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_K=1,
        TILES_IN_BLOCK_M=4,
        TILES_IN_BLOCK_N=1,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="Scale Packing",
        run_with_lnc2=False,
        seed=52,
        spill_reload=False,
        enable_scale_packing=True,
    ),
]


GRID_UNSWIZZLED_K_DIV_128 = [
    # K=128 (minimum, no full 512-tiles)
    config_helper.TestConfig(
        M=512,
        K=128,
        N=512,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=False,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_K=1,
        TILES_IN_BLOCK_M=4,
        TILES_IN_BLOCK_N=1,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="Unswizzled K=128 (min, no full tiles)",
        seed=52,
        spill_reload=False,
    ),
    # K=256 (no full 512-tiles, remainder=256)
    config_helper.TestConfig(
        M=512,
        K=256,
        N=512,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=False,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_K=1,
        TILES_IN_BLOCK_M=4,
        TILES_IN_BLOCK_N=1,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="Unswizzled K=256 (no full tiles)",
        seed=52,
        spill_reload=False,
    ),
    # K=384 (no full 512-tiles, remainder=256+128)
    config_helper.TestConfig(
        M=512,
        K=384,
        N=512,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=False,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_K=1,
        TILES_IN_BLOCK_M=4,
        TILES_IN_BLOCK_N=1,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="Unswizzled K=384 (remainder 256+128)",
        seed=52,
        spill_reload=False,
    ),
    # K=640 (1 full 512-tile + 128 remainder)
    config_helper.TestConfig(
        M=512,
        K=640,
        N=512,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=False,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_K=1,
        TILES_IN_BLOCK_M=4,
        TILES_IN_BLOCK_N=1,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="Unswizzled K=640 (1 full + 128 remainder)",
        seed=52,
        spill_reload=False,
    ),
    # K=768 (1 full 512-tile + 256 remainder)
    config_helper.TestConfig(
        M=512,
        K=768,
        N=512,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=False,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_K=1,
        TILES_IN_BLOCK_M=4,
        TILES_IN_BLOCK_N=1,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="Unswizzled K=768 (1 full + 256 remainder)",
        seed=52,
        spill_reload=False,
    ),
    # K=896 (1 full 512-tile + 384 remainder = 256+128)
    config_helper.TestConfig(
        M=1024,
        K=896,
        N=1024,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=False,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_K=1,
        TILES_IN_BLOCK_M=4,
        TILES_IN_BLOCK_N=1,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="Unswizzled K=896 (1 full + 256+128 remainder)",
        seed=52,
        spill_reload=False,
    ),
    # K=1152 (2 full 512-tiles + 128 remainder)
    config_helper.TestConfig(
        M=512,
        K=1152,
        N=512,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=False,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_K=1,
        TILES_IN_BLOCK_M=4,
        TILES_IN_BLOCK_N=1,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="Unswizzled K=1152 (2 full + 128 remainder)",
        seed=52,
        spill_reload=False,
    ),
    # Mixed: LHS unswizzled, RHS swizzled, K not div by 512
    config_helper.TestConfig(
        M=1024,
        K=512 + 384,
        N=2048,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=True,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_K=1,
        TILES_IN_BLOCK_M=4,
        TILES_IN_BLOCK_N=1,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="Unswizzled LHS only, K=896",
        seed=52,
        spill_reload=False,
    ),
    # Non divisible M
    config_helper.TestConfig(
        M=1312,
        K=640,
        N=2048,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=True,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_M=8,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="Unswizzled LHS only, K=640",
        seed=52,
        spill_reload=False,
    ),
    # Non divisible N
    config_helper.TestConfig(
        M=1024,
        K=640,
        N=2368,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=True,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_M=4,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="Unswizzled LHS only, K=640",
        seed=52,
        spill_reload=False,
        fast_subset={1},
    ),
    # Large M and N
    config_helper.TestConfig(
        M=4096,
        K=768,
        N=4096,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=True,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_M=16,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="Unswizzled LHS only, K=640",
        seed=52,
        spill_reload=False,
    ),
    # Large K
    config_helper.TestConfig(
        M=2048,
        K=4224,
        N=4096,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=True,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_M=4,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="Unswizzled LHS only, K=640",
        seed=52,
        spill_reload=False,
    ),
    # Spill reload
    config_helper.TestConfig(
        M=2048,
        K=4224,
        N=4096,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=True,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_M=4,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="Spill reload",
        seed=52,
        spill_reload=True,
    ),
    # Scale packing
    config_helper.TestConfig(
        M=1024,
        K=640,
        N=2368,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=False,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_M=4,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="Enable scale packing",
        enable_scale_packing=True,
    ),
]

GRID_PE_SWIZZLE = [
    config_helper.TestConfig(
        M=512,
        K=512,
        N=512,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=False,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_K=1,
        TILES_IN_BLOCK_M=4,
        TILES_IN_BLOCK_N=1,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="PE swizzle: minimal",
        seed=52,
        load_with_PE_swizzle=True,
    ),
    config_helper.TestConfig(
        M=2048,
        K=2048,
        N=2048,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=False,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_K=4,
        TILES_IN_BLOCK_M=4,
        TILES_IN_BLOCK_N=4,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="PE swizzle: square matrix",
        seed=52,
        load_with_PE_swizzle=True,
        fast_subset={2},
    ),
    config_helper.TestConfig(
        M=1024,
        K=1536,
        N=2048,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=True,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_K=3,
        TILES_IN_BLOCK_M=4,
        TILES_IN_BLOCK_N=4,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="PE swizzle: LHS only, RHS swizzled",
        seed=52,
        load_with_PE_swizzle=True,
    ),
    config_helper.TestConfig(
        M=1024,
        K=768,
        N=2048,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=False,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_K=1,
        TILES_IN_BLOCK_M=4,
        TILES_IN_BLOCK_N=1,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="PE swizzle: K not divisible by 512",
        seed=52,
        load_with_PE_swizzle=True,
    ),
    config_helper.TestConfig(
        M=1024,
        K=384,
        N=512,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=False,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_K=1,
        TILES_IN_BLOCK_M=4,
        TILES_IN_BLOCK_N=1,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="PE swizzle: K=384",
        seed=52,
        load_with_PE_swizzle=True,
    ),
]

GRID_K_BY_F = [
    config_helper.TestConfig(
        M=512,
        K=512,
        N=512,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=False,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_K=1,
        TILES_IN_BLOCK_M=4,
        TILES_IN_BLOCK_N=1,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="K-by-F: both sides",
        seed=52,
        lhs_orientation=TensorOrientation.K_BY_F,
        rhs_orientation=TensorOrientation.K_BY_F,
    ),
    config_helper.TestConfig(
        M=1024,
        K=1024,
        N=2048,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=True,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_K=2,
        TILES_IN_BLOCK_M=4,
        TILES_IN_BLOCK_N=4,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="K-by-F: LHS only, RHS swizzled",
        seed=52,
        lhs_orientation=TensorOrientation.K_BY_F,
    ),
    config_helper.TestConfig(
        M=1024,
        K=768,
        N=1024,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=False,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_K=1,
        TILES_IN_BLOCK_M=4,
        TILES_IN_BLOCK_N=1,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="K-by-F: K remainder 256",
        seed=52,
        lhs_orientation=TensorOrientation.K_BY_F,
        rhs_orientation=TensorOrientation.K_BY_F,
    ),
    # K%512=384
    config_helper.TestConfig(
        M=512,
        K=896,
        N=512,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=False,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_K=1,
        TILES_IN_BLOCK_M=4,
        TILES_IN_BLOCK_N=1,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="K-by-F: K%512=384",
        seed=52,
        lhs_orientation=TensorOrientation.K_BY_F,
        rhs_orientation=TensorOrientation.K_BY_F,
    ),
    # K%512=256
    config_helper.TestConfig(
        M=512,
        K=256,
        N=512,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=False,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_K=1,
        TILES_IN_BLOCK_M=4,
        TILES_IN_BLOCK_N=1,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="K-by-F: K=256 (no full tiles)",
        seed=52,
        lhs_orientation=TensorOrientation.K_BY_F,
        rhs_orientation=TensorOrientation.K_BY_F,
    ),
    # K%512=128
    config_helper.TestConfig(
        M=512,
        K=640,
        N=512,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=False,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_K=1,
        TILES_IN_BLOCK_M=4,
        TILES_IN_BLOCK_N=1,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="K-by-F: K%512=128",
        seed=52,
        lhs_orientation=TensorOrientation.K_BY_F,
        rhs_orientation=TensorOrientation.K_BY_F,
    ),
    # Large shape
    config_helper.TestConfig(
        M=4096,
        K=4096,
        N=3072,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=False,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_K=2,
        TILES_IN_BLOCK_M=4,
        TILES_IN_BLOCK_N=2,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="K-by-F: large 4096x4096x3072",
        seed=52,
        lhs_orientation=TensorOrientation.K_BY_F,
        rhs_orientation=TensorOrientation.K_BY_F,
    ),
    # Partial-F K-by-F: F multiple of 128 but partial vs the 512-wide load-tile (N=768 RHS, M=768 LHS).
    config_helper.TestConfig(
        M=512,
        K=512,
        N=768,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=False,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_K=1,
        TILES_IN_BLOCK_M=4,
        TILES_IN_BLOCK_N=1,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="K-by-F: N%512=256 partial F load-tile",
        seed=52,
        lhs_orientation=TensorOrientation.K_BY_F,
        rhs_orientation=TensorOrientation.K_BY_F,
    ),
    config_helper.TestConfig(
        M=768,
        K=512,
        N=512,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=False,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_K=1,
        TILES_IN_BLOCK_M=4,
        TILES_IN_BLOCK_N=1,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="K-by-F: M%512=256 partial F load-tile",
        seed=52,
        lhs_orientation=TensorOrientation.K_BY_F,
        rhs_orientation=TensorOrientation.K_BY_F,
    ),
    # Sub-128 partial-F K-by-F: F multiple of 8 but not 128, so the loader reads a partial (<128)
    # final sub-tile (N=520 RHS, M=520 LHS).
    config_helper.TestConfig(
        M=512,
        K=512,
        N=520,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=False,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_K=1,
        TILES_IN_BLOCK_M=4,
        TILES_IN_BLOCK_N=1,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="K-by-F: N=520 sub-128 partial F",
        seed=52,
        lhs_orientation=TensorOrientation.K_BY_F,
        rhs_orientation=TensorOrientation.K_BY_F,
        fast_subset={2},
    ),
    config_helper.TestConfig(
        M=520,
        K=512,
        N=512,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=False,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_K=1,
        TILES_IN_BLOCK_M=4,
        TILES_IN_BLOCK_N=1,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="K-by-F: M=520 sub-128 partial F",
        seed=52,
        lhs_orientation=TensorOrientation.K_BY_F,
        rhs_orientation=TensorOrientation.K_BY_F,
    ),
    # NOTE: K-by-F requires F (M for LHS, N for RHS) to be a multiple of MIN_F_FOR_QUANTIZATION (8).
]


def get_output_dtype(conf):
    """Get NKI output dtype from test configuration.

    Args:
        conf: Test configuration object.

    Returns:
        nl.dtype: NKI dtype for output tensor (nl.float32 or nl.bfloat16).

    Raises:
        ValueError: If output dtype is not supported.
    """
    if conf.output_dtype == constants.MatrixPrecision.FP32:
        return nl.float32
    elif conf.output_dtype == constants.MatrixPrecision.BFLOAT16:
        return nl.bfloat16
    elif conf.output_dtype is None:
        return nl.bfloat16
    else:
        raise ValueError(f"Unsupported output dtype: {conf.output_dtype}")


def build_matmul_inputs(conf):
    """Build kernel inputs from test configuration.

    Generates random input tensors, applies swizzling (if configured), and optionally quantizes
    to MXFP8 format based on configuration.

    Args:
        conf: Test configuration object specifying matrix dimensions, dtypes,
            tile sizes, and other kernel parameters.

    Returns:
        dict: kernel_input arguments for kernel execution.
    """
    lhs_fp32, rhs_fp32 = random_input_generator.get_random_inputs(
        {
            "shapes": (conf.M, conf.K, conf.N),
            "dists": conf.dists or ["normal", "normal"],
            "params": conf.params or [{}, {}],
        },
        conf.seed,
    )

    # Create swizzled versions. The quant scheme selects the interleave layout:
    # wrapX scatters a feature's K into four quarters; 1x32 packs four consecutive
    # K values per feature. Pre-quantized operands are quantized from this layout,
    # so it must match the scheme the kernel loads with.
    swizzle = matmul_utils.swizzle_tensor_1x32 if conf.quant_scheme == "1x32" else matmul_utils.swizzle_tensor

    lhs_swizzled = swizzle(lhs_fp32.numpy().astype(nl.bfloat16).T)
    rhs_swizzled = swizzle(rhs_fp32.numpy().astype(nl.bfloat16))

    # For kernel input, use swizzled or unswizzled based on config
    if conf.lhs_is_swizzled:
        lhs = lhs_swizzled
    elif conf.lhs_orientation == TensorOrientation.K_BY_F:
        # K-by-F: [K, M] layout
        lhs = np.ascontiguousarray(lhs_fp32.numpy().astype(nl.bfloat16).T)
    else:
        lhs = lhs_fp32.numpy().astype(nl.bfloat16)

    if conf.rhs_is_swizzled:
        rhs = rhs_swizzled
    elif conf.rhs_orientation == TensorOrientation.K_BY_F:
        # K-by-F: [K, N] layout
        rhs = rhs_fp32.numpy().astype(nl.bfloat16)
    else:
        rhs = np.ascontiguousarray(rhs_fp32.numpy().astype(nl.bfloat16).T)

    float8_dtype_x4 = conf.float8_dtype + "_x4" if not conf.float8_dtype.endswith("_x4") else conf.float8_dtype
    float8_dtype_non_x4 = (
        conf.float8_dtype if not conf.float8_dtype.endswith("_x4") else conf.float8_dtype.replace("_x4", "")
    )
    neuron_float8_dtype_non_x4 = getattr(dtype, float8_dtype_non_x4)
    # quantize_mx_golden keys its internal max-exp/max-val tables on nki.language
    # dtypes, so pass the nl.* x4 dtype here (views below still use neuron_dtypes).
    nl_float8_dtype_x4 = getattr(nl, float8_dtype_x4)
    lhs_scales = None
    rhs_scales = None

    if conf.lhs_dtype == constants.MatrixPrecision.MXFP8 or conf.lhs_dtype == constants.MatrixPrecision.MXFP8_X4:
        lhs_quantized_data, lhs_quantized_scales_packed = quantize_mx_golden(lhs_swizzled, nl_float8_dtype_x4)
        lhs_quantized_scales = matmul_utils.to_hbm_scales(lhs_quantized_scales_packed)
        lhs = lhs_quantized_data
        lhs_scales = lhs_quantized_scales
        if conf.lhs_dtype == constants.MatrixPrecision.MXFP8:
            lhs = lhs.view(neuron_float8_dtype_non_x4)

    if conf.rhs_dtype == constants.MatrixPrecision.MXFP8 or conf.rhs_dtype == constants.MatrixPrecision.MXFP8_X4:
        rhs_quantized_data, rhs_quantized_scales_packed = quantize_mx_golden(rhs_swizzled, nl_float8_dtype_x4)
        rhs_quantized_scales = matmul_utils.to_hbm_scales(rhs_quantized_scales_packed)
        rhs = rhs_quantized_data
        rhs_scales = rhs_quantized_scales
        if conf.rhs_dtype == constants.MatrixPrecision.MXFP8:
            rhs = rhs.view(neuron_float8_dtype_non_x4)

    return {
        "lhs": lhs,
        "rhs": rhs,
        "TILES_IN_BLOCK_M": conf.TILES_IN_BLOCK_M,
        "TILES_IN_BLOCK_N": conf.TILES_IN_BLOCK_N,
        "TILES_IN_BLOCK_K": conf.TILES_IN_BLOCK_K,
        "TILES_IN_LOAD_M": conf.TILES_IN_LOAD_M,
        "TILES_IN_LOAD_N": conf.TILES_IN_LOAD_N,
        "lhs_matmul_tile_shape_logical": (conf.tile_k, conf.tile_m),
        "rhs_matmul_tile_shape_logical": (conf.tile_k, conf.tile_n),
        "block_loop_order": conf.block_loop_order,
        "tile_loop_order": conf.tile_loop_order,
        "output_dtype": get_output_dtype(conf),
        "run_with_lnc2": conf.run_with_lnc2,
        "lhs_scales": lhs_scales,
        "rhs_scales": rhs_scales,
        "float8_dtype": conf.float8_dtype,
        "use_scale_packing": conf.enable_scale_packing,
        "spill_reload": conf.spill_reload,
        "lhs_is_swizzled": conf.lhs_is_swizzled,
        "rhs_is_swizzled": conf.rhs_is_swizzled,
        **({"load_with_PE_swizzle": True} if conf.load_with_PE_swizzle else {}),
        **({"fast_dma_transpose": True} if getattr(conf, 'fast_dma_transpose', False) else {}),
        **(
            {"lhs_orientation": TensorOrientation.K_BY_F}
            if not conf.lhs_is_swizzled and conf.lhs_orientation == TensorOrientation.K_BY_F
            else {}
        ),
        **(
            {"rhs_orientation": TensorOrientation.K_BY_F}
            if not conf.rhs_is_swizzled and conf.rhs_orientation == TensorOrientation.K_BY_F
            else {}
        ),
        **({"lnc_2_shard_rhs": conf.lnc_2_shard_rhs} if conf.lnc_2_shard_rhs is not None else {}),
        "quant_scheme": conf.quant_scheme,
        "psum_copy_in_ratio": conf.psum_copy_in_ratio,
        **(
            {"strided_copy_swizzle_1x32_ratio": conf.strided_copy_swizzle_1x32_ratio}
            if conf.strided_copy_swizzle_1x32_ratio is not None
            else {}
        ),
        **({"disable_dma_transpose": True} if getattr(conf, "disable_dma_transpose", False) else {}),
    }


def _k_tiling_fits_sbuf(k_value, tile_k, tiles_in_block_k):
    """Whether a K tiling fits in SBUF with the smallest M and N blocks.

    SBUF usage only grows with the M and N blocks, so a K tiling that does not fit with the
    smallest ones fits in no configuration.
    """
    return config_helper.TestConfig(
        M=128,
        N=512,
        K=k_value,
        TILES_IN_BLOCK_M=1,
        TILES_IN_BLOCK_N=1,
        TILES_IN_BLOCK_K=tiles_in_block_k,
        TILES_IN_LOAD_M=1,
        TILES_IN_LOAD_N=1,
        tile_m=128,
        tile_n=512,
        tile_k=tile_k,
    ).fits_in_sbuf()


def generate_chain(dimension):
    """Generate test parameter chains for a specific matrix dimension.

    Creates random dimension sizes and corresponding tile configurations for
    parametrized testing.

    Args:
        dimension: Dimension to generate chain for ("M", "N", or "K").

    Returns:
        list: List of tuples containing dimension-specific test parameters:
            - For "M": (M, tile_m, TILES_IN_BLOCK_M, TILES_IN_LOAD_M)
            - For "N": (N, tile_n, TILES_IN_BLOCK_N, TILES_IN_LOAD_N)
            - For "K": (K, tile_k, TILES_IN_BLOCK_K)

    Raises:
        ValueError: If dimension is not "M", "N", or "K".
    """
    chain: list[tuple[int, ...]] = []
    if dimension == "M":
        M_VALUES = random.sample(range(128, 8193, 32), SWEEP_NUM_VALUES)
        for m_value in M_VALUES:
            dummy_config = config_helper.TestConfig(M=m_value, N=1024, K=1024)
            temp = dummy_config._generate_m_dimension_tile_configs()
            temp = [(m_value, *each) for each in temp]
            chain += random.sample(temp, 1)

    elif dimension == "N":
        N_VALUES = random.sample(range(128, 8193, 32), SWEEP_NUM_VALUES)
        for n_value in N_VALUES:
            dummy_config = config_helper.TestConfig(M=1024, N=n_value, K=1024)
            temp = dummy_config._generate_n_dimension_tile_configs()
            temp = [(n_value, *each) for each in temp]
            chain += random.sample(temp, 1)

    elif dimension == "K":
        K_VALUES = random.sample(range(128, 8193, 128), SWEEP_NUM_VALUES)
        for k_value in K_VALUES:
            dummy_config = config_helper.TestConfig(M=1024, N=1024, K=k_value)
            temp = dummy_config._generate_k_dimension_tile_configs()
            temp = [(k_value, *each) for each in temp]
            ((_, tile_k, tiles_in_block_k),) = random.sample(temp, 1)
            # The largest block option rounds K up to a power of two, which may not fit in SBUF
            # in any configuration (e.g. 64 tiles of 128 for K=5120). Halve the block until it
            # fits instead of drawing again, so the other draws keep their values.
            while tiles_in_block_k > 1 and not _k_tiling_fits_sbuf(k_value, tile_k, tiles_in_block_k):
                tiles_in_block_k //= 2
            chain.append((k_value, tile_k, tiles_in_block_k))
    else:
        raise ValueError(f"Unknown dimension: {dimension}")

    return chain


# Number of shape values sampled per dimension for the PE-swizzle sweeps. With
# coverage="singles" the case count is driven by the largest parameter cardinality,
# so this also bounds the sweep length. Kept small (short sweep) per KTK PE-swizzle
# coverage; bump to widen coverage once the short sweeps are green.
PE_SWIZZLE_SWEEP_NUM_VALUES = 8

# TODO: expand divisibility coverage in the F (M/N) dimension. generate_pe_swizzle_chain
# currently constrains M and N to multiples of 512 because the folded PE-swizzle load DMA cannot
# express a partial F-tile (non-512 F shards are rejected by the static bounds checker,
# NCC_IBIR243). K is sampled on the 128 grid for both loaders: wrapX handles a K remainder tile and
# the 1x32 FP32-reinterpret transpose now accepts any tile_k that is a multiple of Q_TILE_K (128).
# Once the loaders gain partial-F-tile support, relax M/N to % 128 so these sweeps cover
# non-tile-aligned F like test_matmul_mxfp8_sweep does. See also filter_pe_swizzle_combinations'
# LNC2 N%1024/M%1024 rule, which exists for the same partial-F-tile reason.


def generate_pe_swizzle_chain(dimension, num_values=PE_SWIZZLE_SWEEP_NUM_VALUES, seed=52, k_multiple_of_512=False):
    """Generate a reduced dimension chain for the PE-swizzle (wrapX / 1x32) sweeps.

    Tile sizes are pinned to the values the unswizzled PE-swizzle load path
    requires so every generated combination survives filter_illegal_combinations
    and the kernel's own asserts instead of being pruned or failing to compile:

      - tile_m=128, TILES_IN_BLOCK_M=4, TILES_IN_LOAD_M=4 (LOAD_M must be <= BLOCK_M
        and BLOCK_M % LOAD_M == 0, and the unswizzled filter requires LOAD_M == 4).
      - tile_n=512, TILES_IN_LOAD_N=1 (unswizzled filter requires LOAD_N == 1);
        TILES_IN_BLOCK_N varies (any value is a multiple of LOAD_N == 1).
      - tile_k=512; TILES_IN_BLOCK_K varies.

    M and N are sampled as multiples of 512 because the folded PE-swizzle load DMA
    cannot express a partial F-tile (a non-512 M/N shard is rejected by the static
    bounds checker, NCC_IBIR243). K is sampled on the 128 grid (unswizzled load only
    requires K % 128 == 0), so non-512-divisible K still provides remainder coverage.
    Each dimension uses its own RNG seed so M, N, and K differ, and the local RNG
    keeps collection deterministic without disturbing generate_chain()'s global sampling.

    Args:
        dimension: Dimension to generate the chain for ("M", "N", or "K").
        num_values: Number of shape values to sample (bounds the sweep length).
        seed: Base seed for the local RNG (offset per dimension for distinct shapes).

    Returns:
        list: chain tuples matching generate_chain()'s layout:
            - "M": (M, tile_m, TILES_IN_BLOCK_M, TILES_IN_LOAD_M)
            - "N": (N, tile_n, TILES_IN_BLOCK_N, TILES_IN_LOAD_N)
            - "K": (K, tile_k, TILES_IN_BLOCK_K)
    """
    chain = []
    if dimension == "M":
        rng = random.Random(seed)
        # tile_m=128, TILES_IN_BLOCK_M=4, TILES_IN_LOAD_M=4 (block covers 512 rows).
        for m_value in rng.sample(range(512, 4609, 512), num_values):
            chain.append((m_value, 128, 4, 4))
    elif dimension == "N":
        rng = random.Random(seed + 1)
        for n_value in rng.sample(range(512, 4609, 512), num_values):
            dummy_config = config_helper.TestConfig(M=1024, N=n_value, K=1024, tile_n=512, TILES_IN_LOAD_N=1)
            temp = dummy_config._generate_n_dimension_tile_configs()
            chain.append((n_value, *rng.choice(temp)))
    elif dimension == "K":
        rng = random.Random(seed + 2)
        # Both loaders accept any tile_k multiple of 128, so sample the 128 grid for non-%512 K.
        k_population = range(512, 4609, 512) if k_multiple_of_512 else range(128, 2561, 128)
        for k_value in rng.sample(k_population, num_values):
            dummy_config = config_helper.TestConfig(M=1024, N=1024, K=k_value, tile_k=512)
            temp = dummy_config._generate_k_dimension_tile_configs()
            chain.append((k_value, *rng.choice(temp)))
    else:
        raise ValueError(f"Unknown dimension: {dimension}")

    return chain


def filter_illegal_combinations(
    m_chain,
    n_chain,
    k_chain,
    lhs_is_swizzled=None,
    rhs_is_swizzled=None,
    lnc_2_shard_rhs=None,
    run_with_lnc2=None,
    lhs_dtype=None,
    rhs_dtype=None,
    enable_scale_packing=None,
    output_dtype=None,
    tile_loop_order=None,
    block_loop_order=None,
    float8_dtype='float8_e4m3fn',
    lhs_dist=None,
    rhs_dist=None,
    spill_reload=None,
) -> coverage_parametrized_tests.FilterResult:
    """Filter out parameter combinations that exceed SBUF capacity.

    Validates that the test configuration fits within Trainium SBUF memory
    constraints before test execution. Supports partial combinations where
    some parameters may be None during incremental coverage sweeps.

    Args:
        m_chain: M dimension parameters (M, tile_m, TILES_IN_BLOCK_M, TILES_IN_LOAD_M).
        n_chain: N dimension parameters (N, tile_n, TILES_IN_BLOCK_N, TILES_IN_LOAD_N).
        k_chain: K dimension parameters (K, tile_k, TILES_IN_BLOCK_K).
        lhs_is_swizzled (bool, optional): Whether LHS matrix uses swizzled layout.
        rhs_is_swizzled (bool, optional): Whether RHS matrix uses swizzled layout.
        lhs_dtype (optional): Left-hand side matrix precision.
        rhs_dtype (optional): Right-hand side matrix precision.
        output_dtype (optional): Output matrix precision.
        tile_loop_order (str, optional): Tile loop iteration order (e.g., "mnk").
        block_loop_order (str, optional): Block loop iteration order (e.g., "mnk").
        float8_dtype (str): Float8 dtype string ("float8_e4m3fn" or "float8_e5m2").
        lhs_dist (optional): LHS distribution parameters (distribution_name, json_params).
        rhs_dist (optional): RHS distribution parameters (distribution_name, json_params).
        run_with_lnc2 (bool, optional): Whether to run with LNC2 enabled.

    Returns:
        FilterResult: VALID if configuration fits in SBUF or combination is partial, INVALID otherwise.
    """
    M, tile_m, TILES_IN_BLOCK_M, TILES_IN_LOAD_M = m_chain
    N, tile_n, TILES_IN_BLOCK_N, TILES_IN_LOAD_N = n_chain
    K, tile_k, TILES_IN_BLOCK_K = k_chain

    # partial combination
    if lhs_is_swizzled is None or rhs_is_swizzled is None:
        return coverage_parametrized_tests.FilterResult.VALID

    # swizzling shape constraints
    valid_for_not_swizzled = True
    if not lhs_is_swizzled:
        valid_for_not_swizzled = (
            valid_for_not_swizzled and K % 128 == 0 and tile_m == 128 and TILES_IN_LOAD_M == 4 and tile_k == 512
        )
    if not rhs_is_swizzled:
        valid_for_not_swizzled = (
            valid_for_not_swizzled and K % 128 == 0 and tile_n == 512 and TILES_IN_LOAD_N == 1 and tile_k == 512
        )
    if not valid_for_not_swizzled:
        return coverage_parametrized_tests.FilterResult.INVALID

    # LNC2 sharding requires at least 2 blocks in the sharded dimension
    if lnc_2_shard_rhs is not None and run_with_lnc2 is not None and run_with_lnc2:
        if not lnc_2_shard_rhs:
            num_blocks_in_m = M // (tile_m * TILES_IN_BLOCK_M) if (tile_m * TILES_IN_BLOCK_M) > 0 else 0
            if num_blocks_in_m < 2:
                return coverage_parametrized_tests.FilterResult.INVALID
        else:
            num_blocks_in_n = N // (tile_n * TILES_IN_BLOCK_N) if (tile_n * TILES_IN_BLOCK_N) > 0 else 0
            if num_blocks_in_n < 2:
                return coverage_parametrized_tests.FilterResult.INVALID

    # Prune early once lhs_dtype, rhs_dtype, and enable_scale_packing are known
    if lhs_dtype is not None and rhs_dtype is not None and enable_scale_packing is not None:
        """
        Pre-quantized MXFP8 with packed scales requires tile_k=512 (tile_k=Q_TILE_K=128)
        because the packed scales format uses Q_TILE_K-sized tile indexing that doesn't
        align with smaller physical tile boundaries in the matmul instruction.
        # TODO(zolcsaki): Clarify tile_k naming — tile_k is the logical tile size parameter
        # passed to the test (e.g., 512), while Q_TILE_K (128) is the physical tile size
        # used by the quantization hardware. They are related by INTERLEAVE_FACTOR.
        """
        if enable_scale_packing and tile_k < 512:
            is_lhs_prequantized = lhs_dtype in (constants.MatrixPrecision.MXFP8, constants.MatrixPrecision.MXFP8_X4)
            is_rhs_prequantized = rhs_dtype in (constants.MatrixPrecision.MXFP8, constants.MatrixPrecision.MXFP8_X4)
            if is_lhs_prequantized or is_rhs_prequantized:
                return coverage_parametrized_tests.FilterResult.INVALID

    if (
        lhs_dtype is None
        or rhs_dtype is None
        or output_dtype is None
        or tile_loop_order is None
        or block_loop_order is None
        or run_with_lnc2 is None
    ):
        return coverage_parametrized_tests.FilterResult.VALID

    config = config_helper.TestConfig(
        M=M,
        N=N,
        K=K,
        TILES_IN_BLOCK_M=TILES_IN_BLOCK_M,
        TILES_IN_BLOCK_N=TILES_IN_BLOCK_N,
        TILES_IN_BLOCK_K=TILES_IN_BLOCK_K,
        TILES_IN_LOAD_M=TILES_IN_LOAD_M,
        TILES_IN_LOAD_N=TILES_IN_LOAD_N,
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=tile_k,
        tile_loop_order=tile_loop_order,
        block_loop_order=block_loop_order,
        run_with_lnc2=run_with_lnc2,
        float8_dtype=float8_dtype,
        lhs_dtype=lhs_dtype,
        rhs_dtype=rhs_dtype,
        lhs_is_swizzled=lhs_is_swizzled,
        rhs_is_swizzled=rhs_is_swizzled,
        output_dtype=output_dtype,
    )

    return (
        coverage_parametrized_tests.FilterResult.VALID
        if config.fits_in_sbuf()
        else coverage_parametrized_tests.FilterResult.INVALID
    )


def _orientation_from_token(token):
    """Map a short orientation node-ID token to a TensorOrientation.

    The 1x32 sweep parametrizes its orientation axes on single-char string tokens
    ("f"/"k") so the parametrized node IDs stay within the path-length limit without a
    special case in the shared test-ID formatter. "k" -> K_BY_F, "f" -> F_BY_K. Any
    non-string value (e.g. None from sweeps that do not parametrize orientation) is
    returned unchanged.
    """
    if isinstance(token, str):
        return TensorOrientation.K_BY_F if token == "k" else TensorOrientation.F_BY_K
    return token


def filter_pe_swizzle_combinations(
    m_chain,
    n_chain,
    k_chain,
    lhs_is_swizzled=None,
    rhs_is_swizzled=None,
    lnc_2_shard_rhs=None,
    run_with_lnc2=None,
    lhs_dtype=None,
    rhs_dtype=None,
    enable_scale_packing=None,
    output_dtype=None,
    tile_loop_order=None,
    block_loop_order=None,
    float8_dtype='float8_e4m3fn',
    lhs_dist=None,
    rhs_dist=None,
    spill_reload=None,
    lhs_orientation=None,
    rhs_orientation=None,
) -> coverage_parametrized_tests.FilterResult:
    """Filter for the PE-swizzle (wrapX / 1x32) sweeps.

    Delegates to filter_illegal_combinations (identical argument order, so partial
    combinations prune in the same order), then adds four PE-swizzle-specific rules:

    1. Prequantized operands (MXFP8 / MXFP8_X4) are pre-swizzled offline, so they must
       carry is_swizzled=True; a prequantized-but-unswizzled operand is nonsensical.
    2. These sweeps target the on-chip PE-swizzle load, which only fires on a BF16
       *unswizzled* operand. Require at least one such operand so every case exercises
       the loader (this also produces the mixed "prequantized + BF16 unswizzled" case
       when the other operand is prequantized-swizzled).
    3. The folded PE-swizzle load DMA cannot express a partial F-tile. Under LNC2 the
       sharded free dim is halved per core, so it must stay a multiple of the 512 load
       tile or the static bounds checker rejects the load (NCC_IBIR243): N % 1024 == 0
       when sharding RHS, M % 1024 == 0 when sharding LHS. Applied conservatively
       regardless of which operand is sharded (never rejects a compilable config).
    4. K-by-F (orientation=TensorOrientation.K_BY_F) is only meaningful for a BF16
       *unswizzled* operand: that is the only layout the PE-swizzle loader consumes as
       K-by-F. On a swizzled/prequantized operand the orientation is layout-irrelevant
       (coerced away), so pairing K-by-F with such an operand would not exercise the
       K-by-F load and is pruned. lhs_orientation / rhs_orientation are None for the
       wrapX sweep (which does not parametrize them), so this rule only fires for the
       1x32 sweep.
    """
    base = filter_illegal_combinations(
        m_chain,
        n_chain,
        k_chain,
        lhs_is_swizzled,
        rhs_is_swizzled,
        lnc_2_shard_rhs,
        run_with_lnc2,
        lhs_dtype,
        rhs_dtype,
        enable_scale_packing,
        output_dtype,
        tile_loop_order,
        block_loop_order,
        float8_dtype,
        lhs_dist,
        rhs_dist,
        spill_reload,
    )
    if base == coverage_parametrized_tests.FilterResult.INVALID:
        return coverage_parametrized_tests.FilterResult.INVALID

    prequant_dtypes = (constants.MatrixPrecision.MXFP8, constants.MatrixPrecision.MXFP8_X4)

    # Rule 1: prequantized operands must be pre-swizzled.
    if lhs_dtype in prequant_dtypes and lhs_is_swizzled is False:
        return coverage_parametrized_tests.FilterResult.INVALID
    if rhs_dtype in prequant_dtypes and rhs_is_swizzled is False:
        return coverage_parametrized_tests.FilterResult.INVALID

    # Rule 2: at least one BF16 unswizzled operand (the one loaded via PE swizzle).
    # Only enforceable once dtypes and swizzled flags are all known (full combination).
    if lhs_dtype is not None and rhs_dtype is not None and lhs_is_swizzled is not None and rhs_is_swizzled is not None:
        lhs_pe_swizzled = lhs_dtype == constants.MatrixPrecision.BFLOAT16 and not lhs_is_swizzled
        rhs_pe_swizzled = rhs_dtype == constants.MatrixPrecision.BFLOAT16 and not rhs_is_swizzled
        if not (lhs_pe_swizzled or rhs_pe_swizzled):
            return coverage_parametrized_tests.FilterResult.INVALID

    # Rule 3: PE-swizzle partial-F-tile constraint under LNC2 sharding (see docstring).
    if run_with_lnc2 and lnc_2_shard_rhs is not None:
        M = m_chain[0]
        N = n_chain[0]
        if lnc_2_shard_rhs and N % 1024 != 0:
            return coverage_parametrized_tests.FilterResult.INVALID
        if not lnc_2_shard_rhs and M % 1024 != 0:
            return coverage_parametrized_tests.FilterResult.INVALID

    # Rule 4: K-by-F only valid on a BF16 unswizzled operand (see docstring). Only
    # enforceable once the operand's dtype and swizzled flag are both known, so
    # partial combinations during AllPairs generation are not pruned prematurely.
    # The 1x32 sweep passes short string tokens ("f"/"k"); normalize them to
    # TensorOrientation here (None from the wrapX sweep is unaffected).
    lhs_orientation = _orientation_from_token(lhs_orientation)
    rhs_orientation = _orientation_from_token(rhs_orientation)
    if lhs_orientation == TensorOrientation.K_BY_F and lhs_dtype is not None and lhs_is_swizzled is not None:
        if not (lhs_dtype == constants.MatrixPrecision.BFLOAT16 and lhs_is_swizzled is False):
            return coverage_parametrized_tests.FilterResult.INVALID
    if rhs_orientation == TensorOrientation.K_BY_F and rhs_dtype is not None and rhs_is_swizzled is not None:
        if not (rhs_dtype == constants.MatrixPrecision.BFLOAT16 and rhs_is_swizzled is False):
            return coverage_parametrized_tests.FilterResult.INVALID

    return coverage_parametrized_tests.FilterResult.VALID


def _mxfp8_comparator(conf, output_dtype, gpu_golden_enabled=False):
    """Return a custom_comparator closure for MXFP8 matmul validation.

    The returned callable receives MXFP8 golden from torch_ref and wraps it
    in a CustomValidator that uses check_correctness as the primary validation.

    When gpu_golden_enabled=True, the validator also performs a supplementary
    GPU threshold check comparing kernel output against FP32 golden. The FP32
    golden is regenerated from conf.seed (same as build_matmul_inputs) because
    FP32 precision is lost during BF16 conversion. This supplementary check
    catches quality regressions in quantization error.
    """

    gpu_golden_threshold = 0
    if gpu_golden_enabled:
        conf_hash = matmul_utils.dict_hash(conf.get_input_gen_config())
        gpu_golden_threshold = GPU_THRESHOLDS.get(conf_hash, 0)

    def comparator(golden_dict, output_tensors):
        golden = golden_dict["out"]

        class _MatmulValidator(common_dataclasses.CustomValidator):
            @override
            def validate(self, inference_output: npt.NDArray[Any]) -> bool:
                reshaped = inference_output.view(dtype=output_dtype).astype(output_dtype).reshape(golden.shape)

                # Primary: CPU MXFP8 golden validation (uses torch_ref output)
                passed, metrics = matmul_utils.check_correctness(reshaped, golden.astype(output_dtype))
                if not passed:
                    self._print_with_log(f"NKI_Ker[0, :5] {reshaped[0, :5]}")
                    self._print_with_log(f"Golden[0, :5] {golden[0, :5]}")
                    self._print_with_log("CPU validation failed")
                    self._print_with_log(f"CPU check statistics: {metrics}")
                    return False

                # Supplementary: GPU FP32 threshold validation
                if gpu_golden_enabled:
                    lhs_fp32, rhs_fp32 = random_input_generator.get_random_inputs(
                        {
                            "shapes": (conf.M, conf.K, conf.N),
                            "dists": conf.dists or ["normal", "normal"],
                            "params": conf.params or [{}, {}],
                        },
                        conf.seed,
                    )
                    fp32_golden = lhs_fp32.numpy() @ rhs_fp32.numpy()
                    trn_threshold = np.linalg.norm(
                        fp32_golden.astype(np.float64) - reshaped.astype(np.float64)
                    ) / np.linalg.norm(fp32_golden.astype(np.float64))
                    gpu_passed = trn_threshold <= gpu_golden_threshold + 3e-3
                    if not gpu_passed:
                        self._print_with_log(f"NKI_Ker[0, :5] {reshaped[0, :5]}")
                        self._print_with_log(f"CPU_FP32[0, :5] {fp32_golden[0, :5]}")
                        self._print_with_log("GPU validation failed")
                        self._print_with_log(f"TRN threshold: {trn_threshold}, GPU threshold: {gpu_golden_threshold}")
                        self._print_with_log(f"Config: {conf.__repr__()}")
                        return False

                return True

        return {
            "out": common_dataclasses.CustomValidatorWithOutputTensorData(
                validator=_MatmulValidator,
                output_ndarray=np.ndarray(shape=(conf.M, conf.N), dtype=output_dtype),
            )
        }

    return comparator


_ABBREVS = {
    "lhs_is_swizzled": "u",
    "rhs_is_swizzled": "v",
    "lhs_dtype": "a",
    "rhs_dtype": "b",
    "output_dtype": "o",
    "tile_loop_order": "t",
    "block_loop_order": "g",
    "float8_dtype": "f",
    "lhs_dist": "x",
    "rhs_dist": "y",
    "m_chain": "m",
    "n_chain": "n",
    "k_chain": "k",
    "spill_reload": "s",
    "enable_scale_packing": "p",
    "psum_copy_in_ratio": "c",
    "lnc_2_shard_rhs": "h",
    "run_with_lnc2": "l",
    "lhs_orientation": "i",
    "rhs_orientation": "j",
}

# TODO: Add quant_scheme=["wrapX", "1x32"] to test_matmul_mxfp8_sweep once pre-quantized/pre-swizzled
# inputs properly bypass the 1x32 quantize path in the load pipeline. Currently, mixed configs
# (e.g., one operand pre-quantized wrapX + other operand BF16 with 1x32) cause OOB compilation errors.

GRID_1X32 = [
    config_helper.TestConfig(
        M=512,
        K=512,
        N=512,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=False,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_K=1,
        TILES_IN_BLOCK_M=4,
        TILES_IN_BLOCK_N=1,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="1x32: minimal",
        seed=52,
        quant_scheme="1x32",
    ),
    config_helper.TestConfig(
        M=2048,
        K=2048,
        N=2048,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=False,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_K=4,
        TILES_IN_BLOCK_M=4,
        TILES_IN_BLOCK_N=4,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="1x32: square matrix",
        seed=52,
        quant_scheme="1x32",
    ),
    config_helper.TestConfig(
        M=1024,
        K=1536,
        N=2048,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=False,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_K=3,
        TILES_IN_BLOCK_M=4,
        TILES_IN_BLOCK_N=4,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="1x32: non-square",
        seed=52,
        quant_scheme="1x32",
    ),
    config_helper.TestConfig(
        M=1216,
        K=1024,
        N=2048,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=False,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_K=2,
        TILES_IN_BLOCK_M=4,
        TILES_IN_BLOCK_N=1,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="1x32: non-divisible M",
        seed=52,
        quant_scheme="1x32",
    ),
    config_helper.TestConfig(
        M=1024,
        K=1024,
        N=2080,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=False,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_K=2,
        TILES_IN_BLOCK_M=4,
        TILES_IN_BLOCK_N=1,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="1x32: non-divisible N",
        run_with_lnc2=False,
        seed=52,
        quant_scheme="1x32",
    ),
    config_helper.TestConfig(
        M=1024,
        K=768,
        N=1024,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=False,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_K=1,
        TILES_IN_BLOCK_M=4,
        TILES_IN_BLOCK_N=1,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="1x32: non-divisible K",
        seed=52,
        quant_scheme="1x32",
    ),
    config_helper.TestConfig(
        M=640,
        K=1536,
        N=3008,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=False,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_K=3,
        TILES_IN_BLOCK_M=4,
        TILES_IN_BLOCK_N=1,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="1x32: all dims non-divisible",
        run_with_lnc2=False,
        seed=52,
        quant_scheme="1x32",
    ),
    config_helper.TestConfig(
        M=4096,
        K=4096,
        N=1536,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=False,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_K=2,
        TILES_IN_BLOCK_M=16,
        TILES_IN_BLOCK_N=3,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="1x32: large shape 4096x4096x1536",
        seed=52,
        quant_scheme="1x32",
    ),
    # K-by-F 1x32 (both operands unswizzled K-by-F): the layout the fused backward feeds.
    config_helper.TestConfig(
        M=512,
        K=512,
        N=512,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=False,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_K=1,
        TILES_IN_BLOCK_M=4,
        TILES_IN_BLOCK_N=1,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="1x32 K-by-F: both sides",
        seed=52,
        quant_scheme="1x32",
        lhs_orientation=TensorOrientation.K_BY_F,
        rhs_orientation=TensorOrientation.K_BY_F,
    ),
    config_helper.TestConfig(
        M=1024,
        K=1536,
        N=2048,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=False,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_K=3,
        TILES_IN_BLOCK_M=4,
        TILES_IN_BLOCK_N=4,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="1x32 K-by-F: non-square",
        seed=52,
        quant_scheme="1x32",
        lhs_orientation=TensorOrientation.K_BY_F,
        rhs_orientation=TensorOrientation.K_BY_F,
    ),
    # K-by-F 1x32 with a sub-128 partial-F operand (N=520 -> RHS free dim not %128).
    config_helper.TestConfig(
        M=512,
        K=512,
        N=520,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=False,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_K=1,
        TILES_IN_BLOCK_M=4,
        TILES_IN_BLOCK_N=1,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="1x32 K-by-F: partial-F N=520",
        run_with_lnc2=False,
        seed=52,
        quant_scheme="1x32",
        lhs_orientation=TensorOrientation.K_BY_F,
        rhs_orientation=TensorOrientation.K_BY_F,
    ),
    # Flexible K: K=2304 (K % 512 != 0) tiles as 4 x 512 + a 256 remainder that load_block
    # loads via the 1x32 path. Mirrors the Qwen3-235B TP4 QKV backward dX contraction.
    config_helper.TestConfig(
        M=512,
        K=2304,
        N=512,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=False,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_K=4,
        TILES_IN_BLOCK_M=4,
        TILES_IN_BLOCK_N=1,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="1x32 flexible-K: K=2304 tile_k=512 (256 remainder)",
        seed=52,
        quant_scheme="1x32",
    ),
    # Flexible K with a K-by-F operand (the layout the fused QKV backward dX phase feeds).
    config_helper.TestConfig(
        M=512,
        K=2304,
        N=512,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=False,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_K=4,
        TILES_IN_BLOCK_M=4,
        TILES_IN_BLOCK_N=1,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="1x32 flexible-K K-by-F: K=2304 tile_k=512 (256 remainder)",
        seed=52,
        quant_scheme="1x32",
        lhs_orientation=TensorOrientation.K_BY_F,
        rhs_orientation=TensorOrientation.K_BY_F,
    ),
    # Flexible K where the 384 remainder splits into a 256 + a 128 sub-tile (K=1920 = 3 x 512 + 384).
    config_helper.TestConfig(
        M=512,
        K=1920,
        N=512,
        lhs_dtype=constants.MatrixPrecision.BFLOAT16,
        rhs_dtype=constants.MatrixPrecision.BFLOAT16,
        lhs_is_swizzled=False,
        rhs_is_swizzled=False,
        tile_m=128,
        tile_n=512,
        tile_k=512,
        TILES_IN_BLOCK_K=4,
        TILES_IN_BLOCK_M=4,
        TILES_IN_BLOCK_N=1,
        TILES_IN_LOAD_M=4,
        TILES_IN_LOAD_N=1,
        description="1x32 flexible-K: K=1920 tile_k=512 (256+128 remainder)",
        seed=52,
        quant_scheme="1x32",
    ),
]


@pytest_test_metadata(name="Matmul MXFP8")
@pytest_marks(["matmul_mxfp8", "mx", "mxfp8"])
@pytest.mark.platforms(exclude=[common_dataclasses.Platforms.TRN1, common_dataclasses.Platforms.TRN2])
class TestMatmulMxfp8GenericKernel:
    def run_matmul_mxfp8_generic_test(
        self,
        test_manager: test_orchestrator.Orchestrator,
        compiler_args: common_dataclasses.CompilerArgs,
        conf: config_helper.TestConfig,
        is_negative_test: bool = False,
        gpu_golden_enabled: bool = True,
    ):
        """Execute MXFP8 matrix multiplication test with specified configuration.

        Args:
            test_manager: Test orchestrator for kernel execution and validation.
            compiler_args: Compiler configuration arguments.
            conf: Test configuration specifying matrix dimensions and parameters.
            is_negative_test: If True, expect the test to fail. Default is False.
            gpu_golden_enabled: If True, validate against GPU golden threshold. Default is True.
        """

        if os.environ.get('TEST_COLLECTION_BENCHMARK') == '1':
            pytest.skip("Benchmark mode - skipping test execution")

        test_manager.collector.set_kernel_params(conf.to_metrics_dict())
        output_dtype = get_output_dtype(conf)

        def input_generator(test_config):
            return build_matmul_inputs(conf)

        def output_tensors(kernel_input):
            return {"out": np.zeros((conf.M, conf.N), dtype=output_dtype)}

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=matmul_mxfp8_generic_kernel.matmul_mxfp8,
            torch_ref=matmul_mxfp8_torch_ref,
            kernel_input_generator=input_generator,
            output_tensor_descriptor=output_tensors,
        )
        framework.run_test(
            test_config=None,
            compiler_args=compiler_args,
            is_negative_test=is_negative_test,
            custom_comparator=_mxfp8_comparator(conf, output_dtype, gpu_golden_enabled),
        )

    @pytest.mark.parametrize("conf", populate_tests(GRID))
    def test_matmul_mxfp8_base_grid(self, test_manager, conf, platform_target):
        """Test basic MXFP8 matrix multiplication functionality.

        Validates kernel correctness on a base grid of matrix sizes including
        small, medium, large, and non-square configurations.
        """
        if not platform_target.is_trn3():
            pytest.skip("MX is only supported on TRN3.")
        compiler_args = common_dataclasses.CompilerArgs(
            logical_nc_config=2 if conf.run_with_lnc2 else 1,
            platform_target=platform_target,
        )
        self.run_matmul_mxfp8_generic_test(test_manager, compiler_args, conf, gpu_golden_enabled=True)

    @pytest.mark.parametrize("conf", populate_tests(GRID_LARGE))
    def test_matmul_mxfp8_base_grid_large(self, test_manager, conf, platform_target):
        """Test MXFP8 matrix multiplication with large matrix configurations."""
        if not platform_target.is_trn3():
            pytest.skip("MX is only supported on TRN3.")
        compiler_args = common_dataclasses.CompilerArgs(
            logical_nc_config=2 if conf.run_with_lnc2 else 1,
            platform_target=platform_target,
        )
        self.run_matmul_mxfp8_generic_test(test_manager, compiler_args, conf, gpu_golden_enabled=True)

    @pytest.mark.parametrize("conf", populate_tests(GRID_NON_DIVISIBLE_FAST))
    def test_matmul_mxfp8_non_divisible_grid_fast(self, test_manager, conf, platform_target):
        """Fast subset of non-divisible grid to cover remainder/masking path (KTK-118)."""
        if not platform_target.is_trn3():
            pytest.skip("MX is only supported on TRN3.")
        compiler_args = common_dataclasses.CompilerArgs(
            logical_nc_config=2 if conf.run_with_lnc2 else 1,
            platform_target=platform_target,
        )
        self.run_matmul_mxfp8_generic_test(test_manager, compiler_args, conf)

    @pytest.mark.parametrize(
        "conf",
        populate_tests(
            GRID_SWEEP_M + GRID_SWEEP_N + GRID_SWEEP_K + GRID_ALL_NON_DIVISIBLE + GRID_PARTIAL_NON_DIVISIBLE
        ),
    )
    def test_matmul_mxfp8_non_divisible_grid(self, test_manager, conf, platform_target):
        """Test MXFP8 matrix multiplication with non-tile-aligned dimensions.

        Validates masking support for matrix dimensions that are not divisible
        by tile sizes, sweeping M, N, and K dimensions independently and in combination.
        """
        if not platform_target.is_trn3():
            pytest.skip("MX is only supported on TRN3.")
        compiler_args = common_dataclasses.CompilerArgs(
            logical_nc_config=2 if conf.run_with_lnc2 else 1,
            platform_target=platform_target,
        )
        self.run_matmul_mxfp8_generic_test(test_manager, compiler_args, conf)

    @pytest.mark.parametrize("conf", populate_tests(GRID_PREQUANTIZED + GRID_FP8_DTYPES))
    def test_matmul_mxfp8_prequantized_grid(self, test_manager, conf, platform_target):
        """Quick validation tests for prequantized inputs."""
        if not platform_target.is_trn3():
            pytest.skip("MX is only supported on TRN3.")
        compiler_args = common_dataclasses.CompilerArgs(
            logical_nc_config=2 if conf.run_with_lnc2 else 1,
            platform_target=platform_target,
        )
        self.run_matmul_mxfp8_generic_test(test_manager, compiler_args, conf)

    @pytest.mark.parametrize("conf", populate_tests(GRID_LNC))
    def test_matmul_mxfp8_lnc_grid(self, test_manager, conf, platform_target):
        """Quick validation tests for different LNC degree."""
        if not platform_target.is_trn3():
            pytest.skip("MX is only supported on TRN3.")
        compiler_args = common_dataclasses.CompilerArgs(
            logical_nc_config=2 if conf.run_with_lnc2 else 1,
            platform_target=platform_target,
        )
        self.run_matmul_mxfp8_generic_test(test_manager, compiler_args, conf)

    @pytest.mark.parametrize("conf", populate_tests(GRID_PACKED_SCALES))
    def test_matmul_mxfp8_packed_scales(self, test_manager, conf, platform_target):
        """Test matmul with pre-quantized packed scales inputs."""
        if not platform_target.is_trn3():
            pytest.skip("MX is only supported on TRN3.")
        compiler_args = common_dataclasses.CompilerArgs(
            logical_nc_config=2 if conf.run_with_lnc2 else 1,
            platform_target=platform_target,
        )
        self.run_matmul_mxfp8_generic_test(test_manager, compiler_args, conf, gpu_golden_enabled=False)

    @pytest.mark.parametrize("conf", populate_tests(GRID_BF16_SCALE_PACKING))
    def test_matmul_mxfp8_bf16_scale_packing(self, test_manager, conf, platform_target):
        """Test matmul with bf16 inputs and scale packing enabled."""
        if not platform_target.is_trn3():
            pytest.skip("MX is only supported on TRN3.")
        compiler_args = common_dataclasses.CompilerArgs(
            logical_nc_config=2 if conf.run_with_lnc2 else 1,
            platform_target=platform_target,
        )
        self.run_matmul_mxfp8_generic_test(test_manager, compiler_args, conf, gpu_golden_enabled=True)

    @pytest.mark.parametrize("conf", populate_tests(GRID_UNSWIZZLED))
    def test_matmul_mxfp8_unswizzled(self, test_manager, conf, platform_target):
        """Test matmul with unswizzled BF16 inputs in [F, K] format."""
        if not platform_target.is_trn3():
            pytest.skip("MX is only supported on TRN3.")
        compiler_args = common_dataclasses.CompilerArgs(
            logical_nc_config=2 if conf.run_with_lnc2 else 1,
            platform_target=platform_target,
        )
        self.run_matmul_mxfp8_generic_test(test_manager, compiler_args, conf, gpu_golden_enabled=True)

    @pytest.mark.parametrize("conf", populate_tests(GRID_UNSWIZZLED_K_DIV_128))
    def test_matmul_mxfp8_unswizzled_k_div_128(self, test_manager, conf, platform_target):
        """Test matmul with unswizzled BF16 inputs where K is divisible by 128 but not 512."""
        if not platform_target.is_trn3():
            pytest.skip("MX is only supported on TRN3.")
        compiler_args = common_dataclasses.CompilerArgs(
            logical_nc_config=2 if conf.run_with_lnc2 else 1,
            platform_target=platform_target,
        )
        self.run_matmul_mxfp8_generic_test(test_manager, compiler_args, conf, gpu_golden_enabled=False)

    @pytest.mark.parametrize("conf", populate_tests(GRID_PE_SWIZZLE))
    def test_matmul_mxfp8_pe_swizzle(self, test_manager, conf, platform_target):
        """Test matmul with unswizzled BF16 inputs using PE swizzle loading instead of DGT."""
        if not platform_target.is_trn3():
            pytest.skip("MX is only supported on TRN3.")
        compiler_args = common_dataclasses.CompilerArgs(
            logical_nc_config=2 if conf.run_with_lnc2 else 1,
            platform_target=platform_target,
        )
        self.run_matmul_mxfp8_generic_test(test_manager, compiler_args, conf, gpu_golden_enabled=False)

    @pytest.mark.parametrize("conf", populate_tests(GRID_K_BY_F))
    def test_matmul_mxfp8_k_by_f(self, test_manager, conf, platform_target):
        """Test matmul with K-by-F unswizzled BF16 inputs (PE swizzle auto-forced)."""
        if not platform_target.is_trn3():
            pytest.skip("MX is only supported on TRN3.")
        compiler_args = common_dataclasses.CompilerArgs(
            logical_nc_config=2 if conf.run_with_lnc2 else 1,
            platform_target=platform_target,
        )
        self.run_matmul_mxfp8_generic_test(test_manager, compiler_args, conf, gpu_golden_enabled=False)

    @pytest.mark.parametrize(
        "conf",
        populate_tests(model_config_reader.qwen3_8b_tp16 + model_config_reader.qwen3_8b_tp4),
    )
    def test_matmul_mxfp8_qwen3_8b_grid(self, test_manager, conf, platform_target):
        """Quick validation tests for different LNC degree."""
        if not platform_target.is_trn3():
            pytest.skip("MX is only supported on TRN3.")
        compiler_args = common_dataclasses.CompilerArgs(
            logical_nc_config=2 if conf.run_with_lnc2 else 1,
            platform_target=platform_target,
        )
        self.run_matmul_mxfp8_generic_test(test_manager, compiler_args, conf, gpu_golden_enabled=True)

    @pytest.mark.parametrize(
        "conf",
        populate_tests(model_config_reader.qwen3_235b_cp16_tp4 + model_config_reader.qwen3_235b_cp4_tp4),
    )
    def test_matmul_mxfp8_qwen3_235b_grid(self, test_manager, conf, platform_target):
        """Quick validation tests for different LNC degree."""
        if not platform_target.is_trn3():
            pytest.skip("MX is only supported on TRN3.")
        compiler_args = common_dataclasses.CompilerArgs(
            logical_nc_config=2 if conf.run_with_lnc2 else 1,
            platform_target=platform_target,
        )
        self.run_matmul_mxfp8_generic_test(test_manager, compiler_args, conf, gpu_golden_enabled=True)

    def test_matmul_mxfp8_gpt_oss_kv_proj_defaults(self, test_manager, platform_target):
        """GPT-OSS-20B TP4 K/V projection (M=2048, K=2880, N=128) with all defaults."""
        if not platform_target.is_trn3():
            pytest.skip("MX is only supported on TRN3.")

        np.random.seed(42)
        conf = config_helper.TestConfig(M=2048, K=2880, N=128)
        compiler_args = common_dataclasses.CompilerArgs(
            logical_nc_config=2 if conf.run_with_lnc2 else 1,
            platform_target=platform_target,
        )
        self.run_matmul_mxfp8_generic_test(test_manager, compiler_args, conf, gpu_golden_enabled=False)

    @pytest.mark.parametrize(
        "M,K,N",
        [
            (512, 512, 512),
            (2048, 2048, 2048),
            (640, 1600, 3008),
            (1312, 2560, 2880),
            (4096, 4096, 1536),
        ],
        ids=["small_square", "medium_square", "non_divisible_all", "non_divisible_M", "qwen3_qkv_proj"],
    )
    def test_matmul_mxfp8_shape_only_defaults(self, test_manager, platform_target, M, K, N):
        """Test matmul with only shapes specified, letting auto_generate_default configure everything."""
        if not platform_target.is_trn3():
            pytest.skip("MX is only supported on TRN3.")

        np.random.seed(42)
        conf = config_helper.TestConfig(M=M, K=K, N=N)
        compiler_args = common_dataclasses.CompilerArgs(
            logical_nc_config=2 if conf.run_with_lnc2 else 1,
            platform_target=platform_target,
        )
        self.run_matmul_mxfp8_generic_test(test_manager, compiler_args, conf, gpu_golden_enabled=False)

    @pytest.mark.coverage_parametrize(
        m_chain=generate_chain("M"),
        n_chain=generate_chain("N"),
        k_chain=generate_chain("K"),
        lhs_is_swizzled=[True, False],
        rhs_is_swizzled=[True, False],
        lnc_2_shard_rhs=[True, False],
        run_with_lnc2=[True, False],
        lhs_dtype=[
            constants.MatrixPrecision.BFLOAT16,
            constants.MatrixPrecision.MXFP8,
            constants.MatrixPrecision.MXFP8_X4,
        ],
        rhs_dtype=[
            constants.MatrixPrecision.BFLOAT16,
            constants.MatrixPrecision.MXFP8,
            constants.MatrixPrecision.MXFP8_X4,
        ],
        output_dtype=[constants.MatrixPrecision.FP32, constants.MatrixPrecision.BFLOAT16],
        tile_loop_order=['mnk'],
        block_loop_order=['mnk'],
        float8_dtype=['float8_e4m3fn', 'float8_e5m2'],
        lhs_dist=get_dists(num=SWEEP_NUM_VALUES, edge_rate=0.3),
        rhs_dist=get_dists(num=SWEEP_NUM_VALUES, edge_rate=0.3),
        spill_reload=[True, False],
        enable_scale_packing=[True, False],
        psum_copy_in_ratio=[1, 0],
        filter=filter_illegal_combinations,
        coverage="singles",
        enable_automatic_boundary_tests=False,  # TODO: Fix assertions
        enable_invalid_combination_tests=False,  # TODO: Fix assertions
        abbrev=_ABBREVS,
    )
    def test_matmul_mxfp8_sweep(
        self,
        test_manager: test_orchestrator.Orchestrator,
        platform_target,
        m_chain,
        n_chain,
        k_chain,
        run_with_lnc2,
        tile_loop_order,
        block_loop_order,
        float8_dtype,
        lhs_dtype,
        rhs_dtype,
        enable_scale_packing,
        output_dtype,
        lhs_dist,
        rhs_dist,
        is_negative_test_case,
        lhs_is_swizzled,
        rhs_is_swizzled,
        spill_reload,
        lnc_2_shard_rhs,
        psum_copy_in_ratio,
    ):
        if not platform_target.is_trn3():
            pytest.skip("MX is only supported on TRN3.")
        M, tile_m, TILES_IN_BLOCK_M, TILES_IN_LOAD_M = m_chain
        N, tile_n, TILES_IN_BLOCK_N, TILES_IN_LOAD_N = n_chain
        K, tile_k, TILES_IN_BLOCK_K = k_chain
        dists = [lhs_dist[0], rhs_dist[0]]
        params = [json.loads(lhs_dist[1]), json.loads(rhs_dist[1])]
        conf = config_helper.TestConfig(
            M=M,
            N=N,
            K=K,
            TILES_IN_BLOCK_M=TILES_IN_BLOCK_M,
            TILES_IN_BLOCK_N=TILES_IN_BLOCK_N,
            TILES_IN_BLOCK_K=TILES_IN_BLOCK_K,
            TILES_IN_LOAD_M=TILES_IN_LOAD_M,
            TILES_IN_LOAD_N=TILES_IN_LOAD_N,
            tile_m=tile_m,
            tile_n=tile_n,
            tile_k=tile_k,
            tile_loop_order=tile_loop_order,
            block_loop_order=block_loop_order,
            run_with_lnc2=run_with_lnc2,
            float8_dtype=float8_dtype,
            lhs_dtype=lhs_dtype,
            rhs_dtype=rhs_dtype,
            output_dtype=output_dtype,
            dists=dists,
            params=params,
            lhs_is_swizzled=lhs_is_swizzled,
            rhs_is_swizzled=rhs_is_swizzled,
            spill_reload=spill_reload,
            enable_scale_packing=enable_scale_packing,
            lnc_2_shard_rhs=lnc_2_shard_rhs,
        )
        conf.psum_copy_in_ratio = psum_copy_in_ratio
        compiler_args = common_dataclasses.CompilerArgs(
            logical_nc_config=2 if run_with_lnc2 else 1,
            platform_target=platform_target,
        )
        self.run_matmul_mxfp8_generic_test(
            test_manager, compiler_args, conf, is_negative_test=is_negative_test_case, gpu_golden_enabled=False
        )

    def _run_pe_swizzle_sweep_case(
        self,
        test_manager,
        platform_target,
        m_chain,
        n_chain,
        k_chain,
        run_with_lnc2,
        tile_loop_order,
        block_loop_order,
        float8_dtype,
        lhs_dtype,
        rhs_dtype,
        enable_scale_packing,
        output_dtype,
        lhs_dist,
        rhs_dist,
        is_negative_test_case,
        lhs_is_swizzled,
        rhs_is_swizzled,
        spill_reload,
        lnc_2_shard_rhs,
        psum_copy_in_ratio,
        *,
        load_with_PE_swizzle=False,
        quant_scheme="wrapX",
        lhs_orientation=None,
        rhs_orientation=None,
    ):
        """Build the TestConfig for a PE-swizzle sweep case and run it.

        Mirrors test_matmul_mxfp8_sweep's config construction, adding the load-path
        discriminator (load_with_PE_swizzle for wrapX, quant_scheme="1x32" for 1x32).
        lhs_orientation / rhs_orientation default to None (F-by-K); pass
        TensorOrientation.K_BY_F to feed a K-by-F operand through the loader.
        fast_dma_transpose is intentionally never set so these sweeps stay A0-safe.
        """
        M, tile_m, TILES_IN_BLOCK_M, TILES_IN_LOAD_M = m_chain
        N, tile_n, TILES_IN_BLOCK_N, TILES_IN_LOAD_N = n_chain
        K, tile_k, TILES_IN_BLOCK_K = k_chain
        dists = [lhs_dist[0], rhs_dist[0]]
        params = [json.loads(lhs_dist[1]), json.loads(rhs_dist[1])]
        conf = config_helper.TestConfig(
            M=M,
            N=N,
            K=K,
            TILES_IN_BLOCK_M=TILES_IN_BLOCK_M,
            TILES_IN_BLOCK_N=TILES_IN_BLOCK_N,
            TILES_IN_BLOCK_K=TILES_IN_BLOCK_K,
            TILES_IN_LOAD_M=TILES_IN_LOAD_M,
            TILES_IN_LOAD_N=TILES_IN_LOAD_N,
            tile_m=tile_m,
            tile_n=tile_n,
            tile_k=tile_k,
            tile_loop_order=tile_loop_order,
            block_loop_order=block_loop_order,
            run_with_lnc2=run_with_lnc2,
            float8_dtype=float8_dtype,
            lhs_dtype=lhs_dtype,
            rhs_dtype=rhs_dtype,
            output_dtype=output_dtype,
            dists=dists,
            params=params,
            lhs_is_swizzled=lhs_is_swizzled,
            rhs_is_swizzled=rhs_is_swizzled,
            spill_reload=spill_reload,
            enable_scale_packing=enable_scale_packing,
            lnc_2_shard_rhs=lnc_2_shard_rhs,
            load_with_PE_swizzle=load_with_PE_swizzle,
            quant_scheme=quant_scheme,
            lhs_orientation=lhs_orientation,
            rhs_orientation=rhs_orientation,
        )
        conf.psum_copy_in_ratio = psum_copy_in_ratio
        compiler_args = common_dataclasses.CompilerArgs(
            logical_nc_config=2 if run_with_lnc2 else 1,
            platform_target=platform_target,
        )
        self.run_matmul_mxfp8_generic_test(
            test_manager, compiler_args, conf, is_negative_test=is_negative_test_case, gpu_golden_enabled=False
        )

    @pytest.mark.coverage_parametrize(
        m_chain=generate_pe_swizzle_chain("M"),
        n_chain=generate_pe_swizzle_chain("N"),
        k_chain=generate_pe_swizzle_chain("K"),
        lhs_is_swizzled=[True, False],
        rhs_is_swizzled=[True, False],
        lnc_2_shard_rhs=[True, False],
        run_with_lnc2=[True, False],
        lhs_dtype=[
            constants.MatrixPrecision.BFLOAT16,
            constants.MatrixPrecision.MXFP8,
            constants.MatrixPrecision.MXFP8_X4,
        ],
        rhs_dtype=[
            constants.MatrixPrecision.BFLOAT16,
            constants.MatrixPrecision.MXFP8,
            constants.MatrixPrecision.MXFP8_X4,
        ],
        output_dtype=[constants.MatrixPrecision.FP32, constants.MatrixPrecision.BFLOAT16],
        tile_loop_order=['mnk'],
        block_loop_order=['mnk'],
        float8_dtype=['float8_e4m3fn', 'float8_e5m2'],
        lhs_dist=get_dists(num=3, edge_rate=0.3),
        rhs_dist=get_dists(num=3, edge_rate=0.3),
        spill_reload=[True, False],
        enable_scale_packing=[True, False],
        psum_copy_in_ratio=[1, 0],
        filter=filter_pe_swizzle_combinations,
        coverage="singles",
        enable_automatic_boundary_tests=False,
        enable_invalid_combination_tests=False,
        abbrev=_ABBREVS,
    )
    def test_matmul_mxfp8_sweep_wrapx(
        self,
        test_manager: test_orchestrator.Orchestrator,
        platform_target,
        m_chain,
        n_chain,
        k_chain,
        run_with_lnc2,
        tile_loop_order,
        block_loop_order,
        float8_dtype,
        lhs_dtype,
        rhs_dtype,
        enable_scale_packing,
        output_dtype,
        lhs_dist,
        rhs_dist,
        is_negative_test_case,
        lhs_is_swizzled,
        rhs_is_swizzled,
        spill_reload,
        lnc_2_shard_rhs,
        psum_copy_in_ratio,
    ):
        """Coverage sweep for the wrapX PE-swizzle load path (unswizzled BF16, on-chip
        nc_transpose). Same parameter order as test_matmul_mxfp8_sweep, restricted to
        BF16 unswizzled operands so the PE-swizzle loader is exercised. No fast_dma_transpose
        (A0-safe)."""
        if not platform_target.is_trn3():
            pytest.skip("MX is only supported on TRN3.")
        self._run_pe_swizzle_sweep_case(
            test_manager,
            platform_target,
            m_chain,
            n_chain,
            k_chain,
            run_with_lnc2,
            tile_loop_order,
            block_loop_order,
            float8_dtype,
            lhs_dtype,
            rhs_dtype,
            enable_scale_packing,
            output_dtype,
            lhs_dist,
            rhs_dist,
            is_negative_test_case,
            lhs_is_swizzled,
            rhs_is_swizzled,
            spill_reload,
            lnc_2_shard_rhs,
            psum_copy_in_ratio,
            load_with_PE_swizzle=True,
        )

    @pytest.mark.coverage_parametrize(
        m_chain=generate_pe_swizzle_chain("M"),
        n_chain=generate_pe_swizzle_chain("N"),
        # Flexible K: sample on the 128 grid (non-%512), now that the 1x32 loader accepts it.
        k_chain=generate_pe_swizzle_chain("K"),
        lhs_is_swizzled=[True, False],
        rhs_is_swizzled=[True, False],
        lnc_2_shard_rhs=[True, False],
        run_with_lnc2=[True, False],
        lhs_dtype=[
            constants.MatrixPrecision.BFLOAT16,
            constants.MatrixPrecision.MXFP8,
            constants.MatrixPrecision.MXFP8_X4,
        ],
        rhs_dtype=[
            constants.MatrixPrecision.BFLOAT16,
            constants.MatrixPrecision.MXFP8,
            constants.MatrixPrecision.MXFP8_X4,
        ],
        output_dtype=[constants.MatrixPrecision.FP32, constants.MatrixPrecision.BFLOAT16],
        tile_loop_order=['mnk'],
        block_loop_order=['mnk'],
        float8_dtype=['float8_e4m3fn', 'float8_e5m2'],
        lhs_dist=get_dists(num=3, edge_rate=0.3),
        rhs_dist=get_dists(num=3, edge_rate=0.3),
        spill_reload=[True, False],
        enable_scale_packing=[True, False],
        psum_copy_in_ratio=[1, 0],
        # Orientation axes are parametrized on single-char string tokens ("f"/"k")
        # that map to TensorOrientation.{F_BY_K,K_BY_F} in the test body. The token
        # renders as a one-char node-ID value, keeping IDs within the path limit
        # without a special case in the shared test-ID formatter. "f" (rather than
        # None) marks the F-by-K arm: it is behaviorally identical to None on this
        # load path (both resolve to the kernel's F-by-K default).
        lhs_orientation=["f", "k"],
        rhs_orientation=["f", "k"],
        filter=filter_pe_swizzle_combinations,
        coverage="singles",
        enable_automatic_boundary_tests=False,
        enable_invalid_combination_tests=False,
        abbrev=_ABBREVS,
    )
    def test_matmul_mxfp8_sweep_1x32(
        self,
        test_manager: test_orchestrator.Orchestrator,
        platform_target,
        m_chain,
        n_chain,
        k_chain,
        run_with_lnc2,
        tile_loop_order,
        block_loop_order,
        float8_dtype,
        lhs_dtype,
        rhs_dtype,
        enable_scale_packing,
        output_dtype,
        lhs_dist,
        rhs_dist,
        is_negative_test_case,
        lhs_is_swizzled,
        rhs_is_swizzled,
        spill_reload,
        lnc_2_shard_rhs,
        psum_copy_in_ratio,
        lhs_orientation,
        rhs_orientation,
    ):
        """Coverage sweep for the 1x32 PE-swizzle load path (unswizzled BF16, FP32-reinterpret
        nc_transpose). Same parameter order as test_matmul_mxfp8_sweep, restricted to BF16
        unswizzled operands with quant_scheme="1x32". Sweeps both F-by-K and K-by-F operand
        layouts (lhs_orientation / rhs_orientation); K-by-F is the layout the fused backward feeds.
        No fast_dma_transpose (A0-safe)."""
        if not platform_target.is_trn3():
            pytest.skip("MX is only supported on TRN3.")
        # Orientation axes are parametrized on short string tokens ("f"/"k") to keep
        # node IDs within the path-length limit; map them back to TensorOrientation.
        self._run_pe_swizzle_sweep_case(
            test_manager,
            platform_target,
            m_chain,
            n_chain,
            k_chain,
            run_with_lnc2,
            tile_loop_order,
            block_loop_order,
            float8_dtype,
            lhs_dtype,
            rhs_dtype,
            enable_scale_packing,
            output_dtype,
            lhs_dist,
            rhs_dist,
            is_negative_test_case,
            lhs_is_swizzled,
            rhs_is_swizzled,
            spill_reload,
            lnc_2_shard_rhs,
            psum_copy_in_ratio,
            quant_scheme="1x32",
            lhs_orientation=_orientation_from_token(lhs_orientation),
            rhs_orientation=_orientation_from_token(rhs_orientation),
        )

    @pytest.mark.parametrize("conf", populate_tests(GRID_1X32))
    def test_matmul_mxfp8_1x32(self, test_manager, conf, platform_target):
        """Test matmul with 1x32 quantization scheme using FP32 reinterpret PE swizzle."""
        if not platform_target.is_trn3():
            pytest.skip("MX is only supported on TRN3.")
        compiler_args = common_dataclasses.CompilerArgs(
            logical_nc_config=2 if conf.run_with_lnc2 else 1,
            platform_target=platform_target,
        )
        self.run_matmul_mxfp8_generic_test(test_manager, compiler_args, conf, gpu_golden_enabled=False)

    def test_matmul_mxfp8_4096x4096x1536_pe_swizzle_1x32_spill_reload(self, test_manager, platform_target):
        """Test 4096x4096x1536 PE swizzle with 1x32 quantization + spill_reload."""
        if not platform_target.is_trn3():
            pytest.skip("MX is only supported on TRN3.")
        np.random.seed(42)
        conf = config_helper.TestConfig(
            M=4096,
            K=4096,
            N=1536,
            lhs_dtype=constants.MatrixPrecision.BFLOAT16,
            rhs_dtype=constants.MatrixPrecision.BFLOAT16,
            lhs_is_swizzled=False,
            rhs_is_swizzled=False,
            tile_m=128,
            tile_n=512,
            tile_k=512,
            TILES_IN_BLOCK_K=2,
            TILES_IN_BLOCK_M=16,
            TILES_IN_BLOCK_N=3,
            TILES_IN_LOAD_M=4,
            TILES_IN_LOAD_N=1,
            quant_scheme="1x32",
            spill_reload=True,
        )
        compiler_args = common_dataclasses.CompilerArgs(
            logical_nc_config=2 if conf.run_with_lnc2 else 1,
            platform_target=platform_target,
        )
        self.run_matmul_mxfp8_generic_test(test_manager, compiler_args, conf, gpu_golden_enabled=False)

    @pytest.mark.parametrize("K", [512, 896])
    @pytest.mark.parametrize("enable_scale_packing", [False, True])
    @pytest.mark.parametrize(
        "spill_reload",
        [
            False,
            pytest.param(
                True,
                marks=[
                    pytest.mark.fast(cases=[{"K": 896, "enable_scale_packing": False}]),
                    pytest.mark.keep_fast(
                        reason="only fast row compiling a 384 K tail (256+128 sub-tiles, staged copy) "
                        "in the 1x32 K-by-F loader",
                        cases=[{"K": 896, "enable_scale_packing": False}],
                    ),
                ],
            ),
        ],
    )
    def test_matmul_mxfp8_1x32_f_tail(self, test_manager, platform_target, K, enable_scale_packing, spill_reload):
        """Validate F tails without BF16 zero-fill, including spill reload and K remainders."""
        if not platform_target.is_trn3():
            pytest.skip("MX is only supported on TRN3.")
        np.random.seed(42)
        conf = config_helper.TestConfig(
            M=400,
            K=K,
            N=1040,
            lhs_dtype=constants.MatrixPrecision.BFLOAT16,
            rhs_dtype=constants.MatrixPrecision.BFLOAT16,
            lhs_is_swizzled=False,
            rhs_is_swizzled=False,
            lhs_orientation=TensorOrientation.K_BY_F,
            rhs_orientation=TensorOrientation.K_BY_F,
            tile_m=128,
            tile_n=512,
            tile_k=512,
            TILES_IN_BLOCK_K=1 if K == 512 else 2,
            TILES_IN_BLOCK_M=2,
            TILES_IN_BLOCK_N=1,
            TILES_IN_LOAD_M=2,
            TILES_IN_LOAD_N=1,
            run_with_lnc2=False,
            quant_scheme="1x32",
            disable_dma_transpose=True,
            enable_scale_packing=enable_scale_packing,
            spill_reload=spill_reload,
        )
        compiler_args = common_dataclasses.CompilerArgs(
            logical_nc_config=1,
            platform_target=platform_target,
        )
        self.run_matmul_mxfp8_generic_test(test_manager, compiler_args, conf, gpu_golden_enabled=False)

    def test_matmul_mxfp8_single_tile_k_blocks_keep_fp32_psum(self, test_manager, platform_target):
        """Cross-K-block partials with one K tile per block must not round to BF16 in PSUM.

        K=1024 with TILES_IN_BLOCK_K=1 gives two K blocks. Every output sums to
        129.5 in block 0 and -128 in block 1. Rounding the block-0 partial to BF16
        gives 130, so the output becomes 2.0 instead of the exact 1.5. All inputs
        are exact in MXFP8, so the kernel output must equal 1.5 exactly.
        """
        if not platform_target.is_trn3():
            pytest.skip("MX is only supported on TRN3.")
        M, K, N = 128, 1024, 512
        conf = config_helper.TestConfig(
            M=M,
            K=K,
            N=N,
            lhs_dtype=constants.MatrixPrecision.BFLOAT16,
            rhs_dtype=constants.MatrixPrecision.BFLOAT16,
            lhs_is_swizzled=False,
            rhs_is_swizzled=False,
            output_dtype=constants.MatrixPrecision.BFLOAT16,
            tile_m=128,
            tile_n=512,
            tile_k=512,
            TILES_IN_BLOCK_K=1,
            TILES_IN_BLOCK_M=1,
            TILES_IN_BLOCK_N=1,
            TILES_IN_LOAD_M=1,
            TILES_IN_LOAD_N=1,
            run_with_lnc2=False,
        )

        lhs = np.ones((M, K), dtype=np.float32)
        rhs = np.zeros((K, N), dtype=np.float32)
        rhs[0, :] = 128.0
        rhs[32, :] = 1.0
        rhs[64, :] = 0.5
        rhs[512, :] = -128.0
        expected = np.full((M, N), 1.5, dtype=nl.bfloat16)

        def input_generator(test_config):
            kernel_input = build_matmul_inputs(conf)
            kernel_input["lhs"] = lhs.astype(nl.bfloat16)
            kernel_input["rhs"] = np.ascontiguousarray(rhs.T.astype(nl.bfloat16))
            return kernel_input

        def output_tensors(kernel_input):
            return {"out": np.zeros((M, N), dtype=nl.bfloat16)}

        class _ExactValidator(common_dataclasses.CustomValidator):
            @override
            def validate(self, inference_output: npt.NDArray[Any]) -> bool:
                out = inference_output.view(dtype=nl.bfloat16).reshape(M, N)
                if not np.array_equal(out, expected):
                    self._print_with_log(f"Expected 1.5 everywhere, got unique values {np.unique(out)}")
                    return False
                return True

        def comparator(golden_dict, output_tensors):
            return {
                "out": common_dataclasses.CustomValidatorWithOutputTensorData(
                    validator=_ExactValidator,
                    output_ndarray=np.ndarray(shape=(M, N), dtype=nl.bfloat16),
                )
            }

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=matmul_mxfp8_generic_kernel.matmul_mxfp8,
            torch_ref=matmul_mxfp8_torch_ref,
            kernel_input_generator=input_generator,
            output_tensor_descriptor=output_tensors,
        )
        framework.run_test(
            test_config=None,
            compiler_args=common_dataclasses.CompilerArgs(logical_nc_config=1, platform_target=platform_target),
            custom_comparator=comparator,
        )


# ============================================================================
# Pre-quantized 1x32 weights, swizzled vs logical layout, on the Qwen3-32B TP4 shapes
# ============================================================================
#
# The weight-stationary GEMMs of a pre-quantized linear: a BF16 activation [M, K] (quantized in
# the kernel) times a weight pre-quantized either swizzled ([K / 4, N * 4] data, dense [K / 32, N]
# scales) or logical (the weight's own shape, scales blocked along K in place):
#
#     fprop  y  = x @ W.T    W [N, K]                 logical F-by-K: data [N, K], scales [N, K / 32]
#     dgrad  dx = dy @ W     W [K, N] read K-by-F     logical K-by-F: data [K, N], scales [K / 32, N]
#
# Tilings come from the matmul's own cache lookup, which keys both layouts the same, so on
# hardware the pair also measures what the logical layout's load-time transpose costs.

# (M, K, N, name): Qwen3-32B at TP4, micro-batch 2 x 4096 tokens.
_QWEN3_32B_TP4_SHAPES = [
    (8192, 5120, 2560, "qkv"),
    (8192, 2048, 5120, "o_proj"),
    (8192, 5120, 6400, "gate_up"),
    (8192, 6400, 5120, "down"),
]


def _qwen3_prequant_weight_inputs(M, K, N, logical: bool, dgrad: bool, seed=42):
    rng = np.random.default_rng(seed)
    lhs = rng.standard_normal((M, K)).astype(np.float32).astype(nl.bfloat16)
    if dgrad:
        # W as the [K, N] weight of the dgrad GEMM, contracting its dim 0.
        weight = rng.standard_normal((K, N)).astype(np.float32).astype(nl.bfloat16)
        orientation = TensorOrientation.K_BY_F
    else:
        weight = rng.standard_normal((N, K)).astype(np.float32).astype(nl.bfloat16)
        orientation = None
    quantized = quantize_block_mxfp8_torch_ref(
        weight, "float8_e4m3fn", quant_scheme="1x32", src_orientation=orientation, logical_layout=logical
    )
    kernel_input = {
        "lhs": lhs,
        "rhs": quantized["quantized_data_hbm"],
        "rhs_scales": quantized["quantized_scales_hbm"],
        "float8_dtype": "float8_e4m3fn",
        "output_dtype": nl.bfloat16,
        "run_with_lnc2": True,
        "lhs_is_swizzled": False,
        "load_with_PE_swizzle": True,
        "quant_scheme": "1x32",
    }
    if logical and dgrad:
        kernel_input["rhs_orientation"] = TensorOrientation.K_BY_F
    return kernel_input


def _qwen3_prequant_weight_comparator(M, N):
    def comparator(golden_dict, output_tensors):
        golden = golden_dict["out"]

        class _Validator(common_dataclasses.CustomValidator):
            def validate(self, inference_output) -> bool:
                hw = inference_output.view(dtype=golden.dtype).reshape(golden.shape)
                passed, metrics = matmul_utils.check_correctness(hw, golden)
                if not passed:
                    self._print_with_log(f"logical-layout perf validation FAILED: {metrics}")
                return passed

        return {
            "out": common_dataclasses.CustomValidatorWithOutputTensorData(
                validator=_Validator, output_ndarray=np.ndarray((M, N), dtype=golden.dtype)
            )
        }

    return comparator


@pytest.mark.platforms(exclude=[common_dataclasses.Platforms.TRN1, common_dataclasses.Platforms.TRN2])
@pytest.mark.parametrize("M,K,N,name", _QWEN3_32B_TP4_SHAPES, ids=[s[3] for s in _QWEN3_32B_TP4_SHAPES])
@pytest.mark.parametrize("dgrad", [False, True], ids=["fprop", "dgrad"])
@pytest.mark.parametrize("logical", [False, True], ids=["swizzled", "logical"])
def test_matmul_mxfp8_prequant_weight_layout_qwen3_32b(test_manager, platform_target, M, K, N, name, dgrad, logical):
    if not platform_target.is_trn3():
        pytest.skip("MX is only supported on TRN3.")
    if dgrad:
        # The dgrad GEMM of the same linear contracts the forward's N.
        K, N = N, K
    kernel_input = _qwen3_prequant_weight_inputs(M, K, N, logical, dgrad)
    framework = UnitTestFramework(
        test_manager=test_manager,
        kernel_entry=matmul_mxfp8_generic_kernel.matmul_mxfp8,
        torch_ref=matmul_mxfp8_torch_ref,
        kernel_input_generator=lambda _: kernel_input,
        output_tensor_descriptor=lambda _: {"out": np.zeros((M, N), dtype=nl.bfloat16)},
    )
    framework.run_test(
        test_config=None,
        compiler_args=common_dataclasses.CompilerArgs(logical_nc_config=2, platform_target=platform_target),
        custom_comparator=_qwen3_prequant_weight_comparator(M, N),
    )
